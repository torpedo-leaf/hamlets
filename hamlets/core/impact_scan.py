"""Demand-driven candidate body scanning for Impact analysis."""

from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from hamlets.core.facts import (
    BodyFacts,
    CallFact,
    DeclSkeleton,
    ScopeBodyFacts,
    format_call_site,
)
from hamlets.core.graph_primitives import (
    _COMMON_BUILTIN_ATTRS,
    _SCHEMA_METADATA_APIS,
    _SCHEMA_REFL_ATTRS,
    _SCHEMA_REFL_CALL_TAILS,
    FixtureInfo,
    _imported_schema_refl_names,
    class_attrs_by_name,
    classify_schema_attr,
    dotted_name,
    is_kw_only_sentinel,
    is_schema_class,
    make_symbol_id,
    symbol_name,
    symbol_path,
)
from hamlets.schema import EvidenceItem, UnresolvedItem

if TYPE_CHECKING:
    from hamlets.core.graph import SnapshotGraph
    from hamlets.core.impact import ImpactRun

FixtureMap = dict[str, FixtureInfo]
# (receiver owner, member) -> (active type, evidence, sole writing method)
MemberHits = dict[tuple[str, str], list[tuple[str, str, str | None]]]


def _collect_fixtures_for_test_file(
    graph: SnapshotGraph,
    rel_path: str,
    bodies: dict[str, BodyFacts],
    active_classes: set[str],
    target_func_id: str | None,
) -> FixtureMap:
    """Map fixture_name -> (bound_class_ids, calls_or_constructs_target, def_path, def_line)."""
    fixture_files: list[str] = [rel_path]
    cur_dir = PurePosixPath(rel_path).parent
    while True:
        cf = (
            (cur_dir / "conftest.py").as_posix()
            if cur_dir.as_posix() != "."
            else "conftest.py"
        )
        if cf != rel_path and cf in graph.snapshot.path_to_sha:
            fixture_files.append(cf)
        if cur_dir == cur_dir.parent:
            break
        cur_dir = cur_dir.parent

    out: FixtureMap = {}
    for fpath in fixture_files:
        fdecl = graph.snapshot.get_decl(fpath)
        fix_fns = [fn for fn in fdecl.functions if fn.is_fixture]
        if not fix_fns:
            continue
        bf = bodies.get(fpath)
        if bf is None:
            bf = graph.snapshot.get_bodies({fpath}).get(fpath)
            if bf is not None:
                bodies[fpath] = bf
        if not bf:
            continue
        for fn in fix_fns:
            if fn.name in out:
                continue
            sc = graph._find_scope(bf, None, fn.name)
            if not sc:
                continue
            loc_aliases = {
                lt.var_name: lt.type_expr
                for lt in sc.local_types
                if lt.origin == "alias"
            }
            bound_cids: list[str] = []
            hits_target = False
            for lt in sc.local_types:
                if lt.origin in ("ctor", "new", "annotation", "mock_spec"):
                    for cid in graph.resolve_name_in_module(
                        fpath, lt.type_expr, sc.local_imports, loc_aliases
                    ):
                        if cid in graph.classes and cid not in bound_cids:
                            bound_cids.append(cid)
            for cf_call in sc.calls:
                if cf_call.callee_kind == "name":
                    res = graph._resolve_body_name(
                        fpath, cf_call.target_name, sc, cf_call.lineno, loc_aliases
                    )
                    if target_func_id and target_func_id in res:
                        hits_target = True
                    for r in res:
                        if r in graph.classes and r not in bound_cids:
                            bound_cids.append(r)
                        if r in active_classes:
                            hits_target = True
                elif cf_call.callee_kind == "attr":
                    if cf_call.attr_name == "__new__" and cf_call.arg_names:
                        a0 = graph._resolve_body_name(
                            fpath,
                            cf_call.arg_names[0],
                            sc,
                            cf_call.lineno,
                            loc_aliases,
                        )
                        for r in a0:
                            if r in graph.classes and r not in bound_cids:
                                bound_cids.append(r)
                            if r in active_classes:
                                hits_target = True
                    else:
                        res = graph._resolve_body_name(
                            fpath,
                            cf_call.target_name,
                            sc,
                            cf_call.lineno,
                            loc_aliases,
                        )
                        if target_func_id and target_func_id in res:
                            hits_target = True
                        for r in res:
                            if r in graph.classes and r not in bound_cids:
                                bound_cids.append(r)
                            if r in active_classes:
                                hits_target = True
            if bound_cids or hits_target:
                out[fn.name] = FixtureInfo(
                    bound_class_ids=tuple(bound_cids),
                    hits_target=hits_target,
                    def_path=fpath,
                    def_line=fn.lineno,
                )
    return out


@dataclass(frozen=True, slots=True)
class _ScopeScanCtx:
    rel_path: str
    rel_decl: DeclSkeleton
    rel_test_subsys: str | None
    scope: ScopeBodyFacts
    owner_cls_id: str | None
    scope_label: str
    is_test_helper: bool
    loc_aliases: dict[str, str]
    fixture_map: FixtureMap | None
    owner_sites: bool
    tables: dict[str, int]
    schema_owner_kind: str
    is_schema_field: bool
    schema_ctor_classes: frozenset[str]
    metadata_only: bool
    member_hits: MemberHits
    target_subclasses: set[str]
    active_ancestors: set[str]
    open_bases: dict[str, bool]


def _has_kw_false(call: ast.Call, arg_name: str) -> bool:
    return any(
        kw.arg == arg_name
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is False
        for kw in call.keywords
    )


def _inspect_dataclass_init_ast(
    graph: SnapshotGraph, cls_id: str, attr_name: str | None
) -> tuple[bool, bool]:
    """Return (cls_init_enabled, field_init_enabled) via AST inspection of a dataclass."""
    owner = graph.classes.get(cls_id)
    if owner is None:
        return True, True
    try:
        src = graph.snapshot.get_source(owner.path)
        tree = ast.parse(src)
    except (OSError, KeyError, RuntimeError, SyntaxError, ValueError):
        return True, True
    cls_node: ast.ClassDef | None = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ClassDef)
            and node.name == owner.decl.name
            and node.lineno == owner.decl.lineno
        ):
            cls_node = node
            break
    if cls_node is None:
        return True, True
    cls_init_enabled = True
    for dec in cls_node.decorator_list:
        if isinstance(dec, ast.Call):
            tail = (dotted_name(dec.func) or "").rsplit(".", 1)[-1]
            if tail == "dataclass" and _has_kw_false(dec, "init"):
                cls_init_enabled = False
                break
    field_init_enabled = True
    if attr_name:
        for st in cls_node.body:
            if (
                isinstance(st, ast.AnnAssign)
                and isinstance(st.target, ast.Name)
                and st.target.id == attr_name
                and isinstance(st.value, ast.Call)
            ):
                tail = (dotted_name(st.value.func) or "").rsplit(".", 1)[-1]
                if tail == "field" and _has_kw_false(st.value, "init"):
                    field_init_enabled = False
                else:
                    field_init_enabled = True
    return cls_init_enabled, field_init_enabled


def _is_initable_schema_field(
    graph: SnapshotGraph,
    target_cls_id: str | None,
    schema_owner_kind: str,
    attr_name: str | None,
    metadata_only: bool,
) -> bool:
    """True when `attr_name` participates in a synthesized schema constructor."""
    if not (target_cls_id and schema_owner_kind and attr_name) or metadata_only:
        return False
    if schema_owner_kind == "TypedDict" or target_cls_id not in graph.classes:
        return False
    owner = graph.classes[target_cls_id]
    owner_decl = graph.snapshot.get_decl(owner.path)
    attr = class_attrs_by_name(owner.decl).get(attr_name)
    if attr is None or not attr.is_annotated:
        return False
    if is_kw_only_sentinel(attr, owner_decl):
        return False
    if schema_owner_kind == "@dataclass":
        if any(m.name == "__init__" for m in owner.decl.methods):
            return False
        cls_init, field_init = _inspect_dataclass_init_ast(
            graph, target_cls_id, attr_name
        )
        return cls_init and field_init
    if schema_owner_kind == "NamedTuple":
        direct_ok, direct_kind = is_schema_class(owner.decl)
        return (
            direct_ok
            and direct_kind == "NamedTuple"
            and not any(m.name == "__new__" for m in owner.decl.methods)
        )
    if schema_owner_kind.startswith("msgspec.Struct"):
        return not any(m.name == "__init__" for m in owner.decl.methods)
    return False


def _collect_schema_ctor_classes(
    graph: SnapshotGraph,
    target_cls_id: str,
    schema_owner_kind: str,
    attr_name: str,
    active_classes: set[str],
) -> frozenset[str]:
    """Narrow `active_classes` to classes that inherit a synthesized constructor accepting `attr_name`."""
    out: set[str] = {target_cls_id}
    for sub_cid in active_classes:
        if sub_cid == target_cls_id or sub_cid not in graph.classes:
            continue
        mro = graph.get_mro(sub_cid)
        try:
            stop = mro.index(target_cls_id)
        except ValueError:
            continue
        valid = True
        for anc_id in mro[:stop]:
            anc = graph.classes.get(anc_id)
            if anc is None:
                valid = False
                break
            if any(m.name == "__init__" for m in anc.decl.methods):
                valid = False
                break
            if schema_owner_kind == "NamedTuple" and any(
                m.name == "__new__" for m in anc.decl.methods
            ):
                valid = False
                break
            anc_ok, anc_kind = is_schema_class(anc.decl)
            if anc_ok and anc_kind == "@dataclass":
                cls_init, field_init = _inspect_dataclass_init_ast(
                    graph, anc_id, attr_name
                )
                if not cls_init or not field_init:
                    valid = False
                    break
            redecl = class_attrs_by_name(anc.decl).get(attr_name)
            if redecl is not None:
                anc_decl = graph.snapshot.get_decl(anc.path)
                if classify_schema_attr(
                    redecl, anc_decl
                ) != "field" or is_kw_only_sentinel(redecl, anc_decl):
                    valid = False
                    break
        if valid:
            out.add(sub_cid)
    return frozenset(out)


def _scan_scope_calls(run: ImpactRun, sc: _ScopeScanCtx) -> None:
    graph = run.graph
    target = run.target
    target_cls_id = run.target_cls_id
    target_method_name = run.target_method_name
    scope = sc.scope

    for cf in scope.calls:
        if (
            cf.callee_kind == "subscript_call"
            and cf.receiver_expr in sc.tables
            and cf.receiver_expr not in scope.shadowed_names
            and not any(i.alias == cf.receiver_expr for i in scope.local_imports)
        ):
            assert target_cls_id is not None
            run.unresolved.append(
                UnresolvedItem(
                    kind="dynamic_dispatch",
                    path=sc.rel_path,
                    line=cf.lineno,
                    reason=(
                        f"`{cf.target_name}` may select `{symbol_name(target_cls_id)}` "
                        f"(table binding L{sc.tables[cf.receiver_expr]}), "
                        f"unconfirmed path to `{target.symbol}`."
                    ),
                    raw_expr=cf.target_name,
                )
            )

        # Constructor evidence identifies the owner, not an invocation of its method.
        if sc.owner_sites and (
            cf.callee_kind == "name"
            or (cf.callee_kind == "attr" and "." in cf.target_name)
        ):
            res = graph._resolve_body_name(
                sc.rel_path,
                cf.target_name,
                scope,
                cf.lineno,
                sc.loc_aliases,
                cf.site.col_offset,
            )
            if target_cls_id in res:
                run.record_fact_or_test(
                    sc.rel_path,
                    cf.lineno,
                    sc.scope_label,
                    "constructs",
                    f"instantiates `{cf.target_name}(...)` (owner of `{target_method_name}`)",
                    hops=2,
                )
            elif (
                cf.callee_kind == "name"
                and target_cls_id
                and target_method_name in ("forward", "__call__")
            ):
                _record_callable_instance_call(run, sc, cf)
            if cf.callee_kind == "name":
                continue

        if cf.callee_kind == "name":
            _scan_name_call(run, sc, cf)
            continue

        if cf.callee_kind == "self_attr":
            _scan_self_attr_call(run, sc, cf)
            continue

        if (
            cf.callee_kind == "subscript_call"
            and target_cls_id
            and target_method_name in ("forward", "__call__")
        ):
            if sc.owner_cls_id and cf.receiver_expr.startswith("self."):
                sub_types = graph._resolve_scope_local_type(
                    sc.rel_path,
                    scope,
                    cf.receiver_expr,
                    sc.owner_cls_id,
                    lineno=cf.lineno,
                    col_offset=cf.site.col_offset,
                )
                for scid, _ in sub_types:
                    if scid in run.active_classes:
                        run.record_fact_or_test(
                            sc.rel_path,
                            cf.lineno,
                            sc.scope_label,
                            "calls",
                            f"`{cf.receiver_expr}[...](...)` invokes `{symbol_name(scid)}.forward`",
                            is_test_helper=sc.is_test_helper,
                            call=cf,
                        )
            continue

        if cf.callee_kind == "attr":
            _scan_attr_call(run, sc, cf)


def _record_callable_instance_call(
    run: ImpactRun, sc: _ScopeScanCtx, cf: CallFact
) -> None:
    local_rtypes = run.graph._resolve_scope_local_type(
        sc.rel_path,
        sc.scope,
        cf.target_name,
        sc.owner_cls_id,
        sc.fixture_map,
        lineno=cf.lineno,
        col_offset=cf.site.col_offset,
    )
    for rcid, orig in local_rtypes:
        if rcid in run.active_classes and orig != "class_ref":
            rel = "mock_spec_ref" if orig == "mock_spec" else "calls"
            run.record_fact_or_test(
                sc.rel_path,
                cf.lineno,
                sc.scope_label,
                rel,
                f"`{cf.target_name}(...)` invokes `{symbol_name(rcid)}.forward` via {orig}",
                is_test_helper=sc.is_test_helper,
                call=cf,
            )


def _scan_name_call(run: ImpactRun, sc: _ScopeScanCtx, cf: CallFact) -> None:
    res = run.graph._resolve_body_name(
        sc.rel_path,
        cf.target_name,
        sc.scope,
        cf.lineno,
        sc.loc_aliases,
        cf.site.col_offset,
    )
    if run.target_func_id and run.target_func_id in res:
        run.record_fact_or_test(
            sc.rel_path,
            cf.lineno,
            sc.scope_label,
            "calls",
            f"calls `{cf.target_name}(...)`",
            is_test_helper=sc.is_test_helper,
            call=cf,
        )
    elif run.target_cls_id and (
        (run.target_method_name in (None, "__init__") and not run.target_attr_name)
        or sc.is_schema_field
    ):
        ctor_targets = (
            sc.schema_ctor_classes if sc.is_schema_field else run.active_classes
        )
        matched = [r for r in res if r in ctor_targets]
        if matched:
            run.record_fact_or_test(
                sc.rel_path,
                cf.lineno,
                sc.scope_label,
                "constructs",
                f"instantiates `{cf.target_name}(...)` -> {symbol_name(matched[0])}",
                is_test_helper=sc.is_test_helper,
                call=cf,
            )
    elif run.target_cls_id and run.target_method_name in ("forward", "__call__"):
        _record_callable_instance_call(run, sc, cf)


def _scan_self_attr_call(run: ImpactRun, sc: _ScopeScanCtx, cf: CallFact) -> None:
    if not (run.target_cls_id and run.target_method_name and sc.owner_cls_id):
        return
    graph = run.graph
    if cf.attr_name == run.target_method_name:
        rtypes = graph._resolve_scope_local_type(
            sc.rel_path,
            sc.scope,
            "self",
            sc.owner_cls_id,
            lineno=cf.lineno,
            col_offset=cf.site.col_offset,
        )
        matched_self = False
        for rcid, orig in rtypes:
            if rcid in run.active_classes:
                run.record_fact_or_test(
                    sc.rel_path,
                    cf.lineno,
                    sc.scope_label,
                    "calls",
                    f"self.{cf.attr_name}() via {orig}",
                    is_test_helper=sc.is_test_helper,
                    call=cf,
                )
                matched_self = True
                break
        if not matched_self and sc.owner_cls_id in graph.mixin_hosts:
            for hcid in graph.mixin_hosts[sc.owner_cls_id]:
                if hcid in run.active_classes:
                    run.record_fact_or_test(
                        sc.rel_path,
                        cf.lineno,
                        sc.scope_label,
                        "calls",
                        f"self.{cf.attr_name}() via host Mixin MRO ({symbol_name(hcid)})",
                        is_test_helper=sc.is_test_helper,
                        call=cf,
                    )
                    break

    if run.target_method_name in ("forward", "__call__"):
        sub_types, _ = _receiver_types(
            run, sc, f"self.{cf.attr_name}", cf.lineno, cf.site.col_offset
        )
        for scid, orig in sub_types:
            if scid in run.active_classes:
                rel = "mock_spec_ref" if orig == "mock_spec" else "calls"
                run.record_fact_or_test(
                    sc.rel_path,
                    cf.lineno,
                    sc.scope_label,
                    rel,
                    f"`self.{cf.attr_name}(...)` invokes `{symbol_name(scid)}.{run.target_method_name}` via {orig}",
                    is_test_helper=sc.is_test_helper,
                    call=cf,
                )


def _receiver_types(
    run: ImpactRun, sc: _ScopeScanCtx, receiver: str, lineno: int, col_offset: int
) -> tuple[list[tuple[str, str]], bool]:
    types, unresolved = run.graph._resolve_receiver(
        sc.rel_path,
        sc.scope,
        receiver,
        sc.owner_cls_id,
        sc.fixture_map,
        lineno=lineno,
        col_offset=col_offset,
    )
    if (
        sc.owner_cls_id
        and receiver.startswith("self.")
        and not any(
            cid in run.active_classes or origin in ("ctor", "new")
            for cid, origin in types
        )
    ):
        for cid, origin, writer in sc.member_hits.get(
            (sc.owner_cls_id, receiver[5:]), ()
        ):
            if writer is None or writer != sc.scope.owner_func:
                types.append((cid, origin))
                break
    return types, unresolved


def _may_dispatch_to_target(
    graph: SnapshotGraph, sc: _ScopeScanCtx, cid: str, origin: str
) -> bool:
    if origin in ("ctor", "new", "class_ref"):
        return False
    # Member/container/alias/conditional assignments are positive hints, not exclusion proofs.
    if (
        origin
        in (
            "self_attr",
            "container_iter",
            "alias",
            "subscript",
            "cond_ctor",
            "cond_new",
        )
        or cid in sc.active_ancestors
    ):
        return True
    if cid not in sc.open_bases:
        sc.open_bases[cid] = any(
            symbol_name(base) in ("Protocol", "ABC")
            or graph._external_or_unresolved_bases(base, include_markers=True)
            for base in graph.get_mro(cid)
        )
    return sc.open_bases[cid]


def _scan_attr_call(run: ImpactRun, sc: _ScopeScanCtx, cf: CallFact) -> None:
    graph = run.graph
    if run.target_func_id:
        res = graph._resolve_body_name(
            sc.rel_path,
            cf.target_name,
            sc.scope,
            cf.lineno,
            sc.loc_aliases,
            cf.site.col_offset,
        )
        if run.target_func_id in res:
            run.record_fact_or_test(
                sc.rel_path,
                cf.lineno,
                sc.scope_label,
                "calls",
                f"calls `{cf.target_name}(...)`",
                is_test_helper=sc.is_test_helper,
                call=cf,
            )
        return

    if run.target_cls_id and (
        (run.target_method_name in (None, "__init__") and not run.target_attr_name)
        or sc.is_schema_field
    ):
        if cf.attr_name == "__new__" and cf.arg_names and not sc.is_schema_field:
            a0_res = graph._resolve_body_name(
                sc.rel_path, cf.arg_names[0], sc.scope, cf.lineno, sc.loc_aliases
            )
            if any(r in run.active_classes for r in a0_res):
                run.record_fact_or_test(
                    sc.rel_path,
                    cf.lineno,
                    sc.scope_label,
                    "constructs",
                    f"allocates via `{cf.target_name}({cf.arg_names[0]})`",
                    is_test_helper=sc.is_test_helper,
                    call=cf,
                )
                return
        res = graph._resolve_body_name(
            sc.rel_path,
            cf.target_name,
            sc.scope,
            cf.lineno,
            sc.loc_aliases,
            cf.site.col_offset,
        )
        ctor_targets = (
            sc.schema_ctor_classes if sc.is_schema_field else run.active_classes
        )
        if any(r in ctor_targets for r in res):
            run.record_fact_or_test(
                sc.rel_path,
                cf.lineno,
                sc.scope_label,
                "constructs",
                f"instantiates `{cf.target_name}(...)`",
                is_test_helper=sc.is_test_helper,
                call=cf,
            )
            return

    if (
        run.target_cls_id
        and run.target_method_name
        and cf.attr_name == run.target_method_name
    ):
        rtypes, unresolved = _receiver_types(
            run, sc, cf.receiver_expr, cf.lineno, cf.site.col_offset
        )
        if any(cid in run.active_classes for cid, _ in rtypes):
            for rcid, orig in rtypes:
                if rcid not in run.active_classes:
                    continue
                if orig == "mock_spec":
                    run.record_fact_or_test(
                        sc.rel_path,
                        cf.lineno,
                        sc.scope_label,
                        "mock_spec_ref",
                        f"`{cf.receiver_expr}.{cf.attr_name}()` on Mock(spec={symbol_name(rcid)}) (signature only)",
                        is_test_helper=sc.is_test_helper,
                    )
                elif orig == "class_ref":
                    if sc.owner_cls_id and sc.owner_cls_id in sc.target_subclasses:
                        continue
                    run.record_fact_or_test(
                        sc.rel_path,
                        cf.lineno,
                        sc.scope_label,
                        "delegates",
                        f"cross-class unbound delegation `{cf.receiver_expr}.{cf.attr_name}(...)`",
                        is_test_helper=sc.is_test_helper,
                        call=cf,
                    )
                else:
                    run.record_fact_or_test(
                        sc.rel_path,
                        cf.lineno,
                        sc.scope_label,
                        "calls",
                        f"`{cf.receiver_expr}.{cf.attr_name}()` (receiver typed via {orig} -> {symbol_name(rcid)})",
                        is_test_helper=sc.is_test_helper,
                        call=cf,
                    )
        elif (
            sc.rel_test_subsys is None
            and not sc.rel_path.startswith(".")
            and not graph.adapter.is_isolated_subpackage(sc.rel_path, run.target.path)
            and run.target_method_name not in _COMMON_BUILTIN_ATTRS
            and run.target_method_name not in ("__init__", "forward", "__call__")
            and (
                unresolved
                or not rtypes
                or any(_may_dispatch_to_target(graph, sc, *t) for t in rtypes)
            )
        ):
            # NEVER create a Tier-2 fact edge! Record scoped production unresolved ambiguity instead.
            run.ambiguous_attr_sites[sc.rel_path].append(cf.site)


def _scan_scope_value_refs(run: ImpactRun, sc: _ScopeScanCtx) -> None:
    graph = run.graph
    scope = sc.scope
    for vr in scope.value_refs:
        if run.target_func_id and vr.kind == "name":
            res = graph._resolve_body_name(
                sc.rel_path, vr.name, scope, vr.lineno, sc.loc_aliases, vr.col_offset
            )
            if run.target_func_id in res:
                run.record_fact_or_test(
                    sc.rel_path,
                    vr.lineno,
                    sc.scope_label,
                    "callback_ref",
                    f"passes `{vr.name}` as {vr.context} reference",
                    is_test_helper=sc.is_test_helper,
                )
        elif (
            run.target_cls_id
            and run.target_method_name
            and vr.kind == "attr"
            and vr.name == run.target_method_name
        ):
            rtypes, _ = _receiver_types(
                run, sc, vr.receiver_expr, vr.lineno, vr.col_offset
            )
            for rcid, orig in rtypes:
                if rcid in run.active_classes:
                    rel = "mock_spec_ref" if orig == "mock_spec" else "callback_ref"
                    run.record_fact_or_test(
                        sc.rel_path,
                        vr.lineno,
                        sc.scope_label,
                        rel,
                        f"references `{vr.receiver_expr}.{vr.name}` as {vr.context}",
                        is_test_helper=sc.is_test_helper,
                    )
        elif (
            run.target_cls_id
            and run.target_attr_name
            and vr.kind == "attr"
            and vr.name == run.target_attr_name
        ):
            rtypes, _ = _receiver_types(
                run, sc, vr.receiver_expr, vr.lineno, vr.col_offset
            )
            for rcid, orig in rtypes:
                if rcid in run.active_classes:
                    run.record_fact_or_test(
                        sc.rel_path,
                        vr.lineno,
                        sc.scope_label,
                        "attr_ref",
                        f"reads `{vr.receiver_expr}.{vr.name}` (via {orig} -> {symbol_name(rcid)})",
                        is_test_helper=sc.is_test_helper,
                    )

    if (
        run.target_cls_id
        and run.target_attr_name
        and sc.owner_cls_id in run.active_classes
    ):
        for rattr, rline in scope.self_attr_reads:
            if rattr == run.target_attr_name:
                run.record_fact_or_test(
                    sc.rel_path,
                    rline,
                    sc.scope_label,
                    "attr_ref",
                    f"reads `self.{rattr}`",
                    is_test_helper=sc.is_test_helper,
                )
        for sw in scope.self_attr_writes:
            if sw.attr_name == run.target_attr_name:
                run.record_fact_or_test(
                    sc.rel_path,
                    sw.lineno,
                    sc.scope_label,
                    "attr_write",
                    f"writes `self.{sw.attr_name} = {sw.rhs_expr}`",
                    is_test_helper=sc.is_test_helper,
                    guard_frames=sw.guard_frames,
                )


def _scan_scope_dynamic_events(run: ImpactRun, sc: _ScopeScanCtx) -> None:
    graph = run.graph
    is_model_target = graph.adapter.is_model_target(
        run.target.path, run.target_cls_id, graph.class_to_entries
    )
    if (
        is_model_target
        and sc.rel_path in run.cand_files
        and sc.rel_test_subsys is None
        and not graph.adapter.is_isolated_subpackage(sc.rel_path, run.target.path)
    ):
        for cf in sc.scope.calls:
            reason = graph.adapter.match_dynamic_dispatch(cf)
            if reason:
                run.unresolved.append(
                    UnresolvedItem(
                        kind="dynamic_dispatch",
                        path=sc.rel_path,
                        line=cf.lineno,
                        reason=reason,
                        raw_expr=format_call_site(cf.site),
                    )
                )
    for de in sc.scope.dynamic_events:
        if (
            run.target_attr_name
            and de.kind in ("vars_get", "getattr")
            and de.attr_literal == run.target_attr_name
        ):
            if de.kind == "vars_get" and not de.target_expr:
                continue
            rtypes = (
                graph._resolve_scope_local_type(
                    sc.rel_path,
                    sc.scope,
                    de.target_expr,
                    sc.owner_cls_id,
                    sc.fixture_map,
                    lineno=de.lineno,
                )
                if de.target_expr
                else []
            )
            inh_note = (
                "non-inheriting vars(cls).get"
                if de.kind == "vars_get"
                else "inheriting getattr"
            )
            if rtypes:
                if not any(rcid in run.active_classes for rcid, _ in rtypes):
                    continue
                run.record_fact_or_test(
                    sc.rel_path,
                    de.lineno,
                    sc.scope_label,
                    "reflected_attribute",
                    f"reflects `{de.attr_literal}` via {inh_note}: `{de.raw_expr}`",
                    is_test_helper=sc.is_test_helper,
                )
            else:
                tgt_low = de.target_expr.lower()
                tgt_parts = set(tgt_low.replace(".", "_").split("_"))
                generic_cls_recv = de.kind == "vars_get" or bool(
                    tgt_parts & {"cls", "model", "class", "type"}
                )
                if generic_cls_recv or sc.rel_test_subsys is not None:
                    run.record_fact_or_test(
                        sc.rel_path,
                        de.lineno,
                        sc.scope_label,
                        "reflected_attribute",
                        f"reflects `{de.attr_literal}` via {inh_note}: `{de.raw_expr}`",
                        is_test_helper=sc.is_test_helper,
                    )
                else:
                    run.unresolved.append(
                        UnresolvedItem(
                            kind="ambiguous_call",
                            path=sc.rel_path,
                            line=de.lineno,
                            reason=(
                                f"Unresolved reflection `{de.raw_expr}` accesses `{de.attr_literal}` "
                                f"on untyped receiver `{de.target_expr}`."
                            ),
                            raw_expr=de.raw_expr,
                        )
                    )


def _scan_scope_schema_reflection(run: ImpactRun, sc: _ScopeScanCtx) -> None:
    if not (sc.schema_owner_kind and run.target_cls_id):
        return
    graph = run.graph
    scope = sc.scope
    bare_refl, mod_refl = _imported_schema_refl_names(sc.rel_decl, scope)

    for cf in scope.calls:
        api = ""
        if cf.callee_kind == "name":
            api = bare_refl.get(cf.target_name, "")
        elif cf.callee_kind == "attr" and cf.attr_name in _SCHEMA_REFL_CALL_TAILS:
            head_mod = cf.receiver_expr.split(".", 1)[0]
            if head_mod in mod_refl or cf.receiver_expr in mod_refl:
                api = cf.attr_name
        if not api or (sc.metadata_only and api not in _SCHEMA_METADATA_APIS):
            continue
        arg = (
            cf.site.args[0]
            if cf.site.args
            else next(
                (
                    value
                    for key, value in cf.site.keywords
                    if key
                    in ("obj", "class_or_instance", "type_or_instance", "cls", "struct")
                ),
                "",
            )
        )
        if not arg:
            continue
        rtypes = graph._resolve_scope_local_type(
            sc.rel_path,
            scope,
            arg.partition("(")[0],
            sc.owner_cls_id,
            lineno=cf.lineno,
            col_offset=cf.site.col_offset,
        )
        matched_cls = next(
            (symbol_name(cid) for cid, _ in rtypes if cid in run.active_classes), ""
        )
        if matched_cls:
            alias_note = f" [{api}]" if api != cf.target_name.rsplit(".", 1)[-1] else ""
            run.record_fact_or_test(
                sc.rel_path,
                cf.lineno,
                sc.scope_label,
                "schema_reflection",
                f"reflects {sc.schema_owner_kind} `{matched_cls}` via `{cf.target_name}(...)`{alias_note}",
                is_test_helper=sc.is_test_helper,
                call=cf,
            )

    for vr in scope.value_refs:
        if vr.kind == "attr" and vr.name in _SCHEMA_REFL_ATTRS:
            if sc.metadata_only and vr.name not in _SCHEMA_METADATA_APIS:
                continue
            res_c = graph._resolve_body_name(
                sc.rel_path,
                vr.receiver_expr,
                scope,
                vr.lineno,
                sc.loc_aliases,
                vr.col_offset,
            )
            hit = next((r for r in res_c if r in run.active_classes), None)
            if not hit:
                rtypes = graph._resolve_scope_local_type(
                    sc.rel_path,
                    scope,
                    vr.receiver_expr,
                    sc.owner_cls_id,
                    lineno=vr.lineno,
                    col_offset=vr.col_offset,
                )
                hit = next(
                    (rcid for rcid, _ in rtypes if rcid in run.active_classes), None
                )
            if hit:
                run.record_fact_or_test(
                    sc.rel_path,
                    vr.lineno,
                    sc.scope_label,
                    "schema_reflection",
                    f"reflects {sc.schema_owner_kind} `{symbol_name(hit)}` via `{vr.receiver_expr}.{vr.name}`",
                    is_test_helper=sc.is_test_helper,
                )


@dataclass(slots=True)
class _MemberBinding:
    writers: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    has_unknown_write: bool = False


def _member_bindings(
    graph: SnapshotGraph, path: str, body: BodyFacts
) -> dict[tuple[str, str], _MemberBinding]:
    bindings: dict[tuple[str, str], _MemberBinding] = defaultdict(_MemberBinding)
    for scope in body.scopes:
        if not scope.owner_class or not scope.owner_func:
            continue
        holder = make_symbol_id(path, scope.owner_class)
        if holder not in graph.classes:
            continue
        known_writes: set[tuple[str, int]] = set()
        for lt in scope.local_types:
            if (
                not lt.var_name.startswith("self.")
                or lt.origin
                not in ("ctor", "new", "cond_ctor", "cond_new", "annotation")
                or not scope.start_lineno <= lt.lineno <= scope.end_lineno
            ):
                continue
            attr = lt.var_name[5:]
            for cid in graph._resolve_body_name(path, lt.type_expr, scope, lt.lineno):
                if cid in graph.classes:
                    bindings[holder, attr].writers[cid].add(scope.owner_func)
                    if lt.origin != "annotation":
                        known_writes.add((attr, lt.lineno))
        for write in scope.self_attr_writes:
            if (write.attr_name, write.end_lineno) not in known_writes:
                bindings[holder, write.attr_name].has_unknown_write = True
    return bindings


def _member_family(graph: SnapshotGraph, holder: str) -> set[str]:
    family = graph.get_transitive_subclasses(holder)
    family.update(graph.get_mro(holder))
    return family


def _collect_member_hits(run: ImpactRun) -> MemberHits:
    """Expand only from positive bindings, never from an unrelated same-name call."""
    hits: MemberHits = defaultdict(list)
    if not (run.target_method_name or run.target_attr_name):
        return hits
    graph = run.graph
    families: dict[str, set[str]] = {}
    extra: set[str] = set()

    def add(
        holder: str, attr: str, cid: str, origin: str, writer: str | None = None
    ) -> None:
        if holder not in families:
            family = _member_family(graph, holder)
            if graph._is_test_path(symbol_path(holder)) is not None:
                family = {
                    owner
                    for owner in family
                    if graph._is_test_path(symbol_path(owner)) is not None
                }
            families[holder] = family
            extra.update(symbol_path(owner) for owner in family)
        for owner in families[holder]:
            # Within the sole writing method only line-sensitive local facts apply.
            hits[owner, attr].append((cid, origin, writer if owner == holder else None))

    for cid in sorted(run.active_classes):
        for holder, attr in sorted(graph.class_ann_holders.get(cid, ())):
            add(holder, attr, cid, "class_ann")

    pending = run.cand_files
    while pending:
        for path in sorted(pending):
            body = run.bodies.get(path)
            if not body or body.parse_error:
                continue
            bindings = _member_bindings(graph, path, body)
            for (holder, attr), binding in bindings.items():
                for cid, writers in binding.writers.items():
                    if cid in run.active_classes:
                        origin = "member_bind"
                        if binding.has_unknown_write:
                            origin += " (other writes unresolved)"
                        writer = next(iter(writers)) if len(writers) == 1 else None
                        add(holder, attr, cid, origin, writer)
        pending = extra - run.cand_files
        if pending:
            run.cand_files.update(pending)
            run.bodies.update(graph.snapshot.get_bodies(pending))
        extra.clear()
    return hits


def _scan_candidate_bodies(run: ImpactRun) -> None:
    """Scan demand-loaded candidate BodyFacts for callers, constructions, callbacks, reflections, and tests."""
    graph = run.graph
    run.seed_seen_fact_keys()

    schema_owner_kind = ""
    metadata_only = False
    member_hits = _collect_member_hits(run)
    if run.target_cls_id and run.target_cls_id in graph.classes:
        is_sc, sc_kind = graph.classify_schema_class(run.target_cls_id)
        if is_sc and run.target.granularity in ("class_attr", "class"):
            schema_owner_kind = sc_kind
            if run.target_attr_name:
                owner = graph.classes[run.target_cls_id]
                attr = class_attrs_by_name(owner.decl).get(run.target_attr_name)
                if attr:
                    kind = classify_schema_attr(
                        attr, graph.snapshot.get_decl(owner.path)
                    )
                    if kind == "unannotated":
                        schema_owner_kind = ""
                    metadata_only = kind in ("classvar", "initvar")

    is_schema_field = _is_initable_schema_field(
        graph,
        run.target_cls_id,
        schema_owner_kind,
        run.target_attr_name,
        metadata_only,
    )
    schema_ctor_classes = (
        _collect_schema_ctor_classes(
            graph,
            run.target_cls_id,
            schema_owner_kind,
            run.target_attr_name,
            run.active_classes,
        )
        if is_schema_field and run.target_cls_id and run.target_attr_name
        else frozenset()
    )

    target_subclasses = (
        graph.get_transitive_subclasses(run.target_cls_id)
        if run.target_cls_id
        else set()
    )

    active_ancestors = (
        {anc for cid in run.active_classes for anc in graph.get_mro(cid)}
        if run.target_method_name
        else set()
    )
    open_bases: dict[str, bool] = {}

    for rel_path in sorted(run.cand_files):
        bf = run.bodies.get(rel_path)
        if not bf or bf.parse_error:
            if bf and bf.parse_error:
                run.unresolved.append(
                    UnresolvedItem("parse_error", rel_path, 1, bf.parse_error)
                )
            continue

        rel_decl = graph.snapshot.get_decl(rel_path)
        rel_test_subsys = graph._is_test_path(rel_path)
        fixture_map = (
            _collect_fixtures_for_test_file(
                graph, rel_path, run.bodies, run.active_classes, run.target_func_id
            )
            if rel_test_subsys is not None
            else None
        )

        owner_sites = (
            run.target_cls_id is not None
            and run.target_method_name not in (None, "__init__")
            and rel_path != run.target.path
            and rel_test_subsys is None
        )
        tables: dict[str, int] = {}
        if run.target_cls_id and not run.target_attr_name and rel_test_subsys is None:
            for binding in bf.dispatch_bindings:
                if run.target_cls_id in graph.resolve_name_in_module(
                    rel_path, binding.factory
                ):
                    tables.setdefault(binding.table, binding.lineno)

        for scope in bf.scopes:
            owner_cls_id = (
                make_symbol_id(rel_path, scope.owner_class)
                if scope.owner_class
                else None
            )
            scope_label = (
                f"{scope.owner_class}.{scope.owner_func}"
                if scope.owner_class and scope.owner_func
                else (scope.owner_func or scope.owner_class or "<module>")
            )
            sc = _ScopeScanCtx(
                rel_path=rel_path,
                rel_decl=rel_decl,
                rel_test_subsys=rel_test_subsys,
                scope=scope,
                owner_cls_id=owner_cls_id,
                scope_label=scope_label,
                is_test_helper=bool(
                    scope.owner_func and not scope.owner_func.startswith("test_")
                ),
                loc_aliases={
                    lt.var_name: lt.type_expr
                    for lt in scope.local_types
                    if lt.origin == "alias"
                },
                fixture_map=fixture_map,
                owner_sites=owner_sites,
                tables=tables,
                schema_owner_kind=schema_owner_kind,
                is_schema_field=is_schema_field,
                schema_ctor_classes=schema_ctor_classes,
                metadata_only=metadata_only,
                member_hits=member_hits,
                target_subclasses=target_subclasses,
                active_ancestors=active_ancestors,
                open_bases=open_bases,
            )
            direct_before_scope = len(run.direct_tests)

            _scan_scope_calls(run, sc)
            _scan_scope_value_refs(run, sc)
            _scan_scope_dynamic_events(run, sc)
            _scan_scope_schema_reflection(run, sc)

            if (
                fixture_map
                and scope.fixture_params
                and len(run.direct_tests) == direct_before_scope
            ):
                for fp in scope.fixture_params:
                    fixture = fixture_map.get(fp)
                    if fixture and fixture.hits_target:
                        run.record_fact_or_test(
                            rel_path,
                            scope.start_lineno or 1,
                            scope_label,
                            "calls",
                            f"via @pytest.fixture `{fp}` ({PurePosixPath(fixture.def_path).name})",
                            is_test_helper=True,
                        )


def _expand_function_callers_2hop(run: ImpactRun) -> None:
    """Bounded 2-hop reverse caller expansion for function targets."""
    if not (run.target_func_id and run.max_hops >= 2):
        return
    graph = run.graph
    hop1_funcs: list[tuple[str, str]] = []
    for f in run.facts:
        if (
            f.relation in ("calls", "callback_ref")
            and "." not in f.symbol
            and f.symbol != "<module>"
        ):
            fid = make_symbol_id(f.path, f.symbol)
            if fid in graph.functions and (f.path, f.symbol) not in hop1_funcs:
                hop1_funcs.append((f.path, f.symbol))
    if not (0 < len(hop1_funcs) <= 8):
        return

    hop2_files: set[str] = {hp for hp, _ in hop1_funcs}
    hop2_files.update(graph.paths_with_tokens([hfn for _, hfn in hop1_funcs]))
    hop2_bodies = graph.snapshot.get_bodies(hop2_files - set(run.bodies.keys()))
    all_bodies = {**run.bodies, **hop2_bodies}
    target_short = symbol_name(run.target.symbol)

    for hp, hfn in hop1_funcs:
        hfid = make_symbol_id(hp, hfn)
        for p2 in sorted(hop2_files):
            if graph._is_test_path(p2) is not None:
                continue
            bf2 = all_bodies.get(p2)
            if not bf2 or bf2.parse_error:
                continue
            for sc2 in bf2.scopes:
                sc2_lbl = (
                    f"{sc2.owner_class}.{sc2.owner_func}"
                    if sc2.owner_class and sc2.owner_func
                    else (sc2.owner_func or sc2.owner_class or "<module>")
                )
                loc_al2 = {
                    lt.var_name: lt.type_expr
                    for lt in sc2.local_types
                    if lt.origin == "alias"
                }
                for cf2 in sc2.calls:
                    if cf2.callee_kind not in ("name", "attr"):
                        continue
                    res2 = graph._resolve_body_name(
                        p2, cf2.target_name, sc2, cf2.lineno, loc_al2
                    )
                    if hfid not in res2:
                        continue
                    if sc2.owner_class:
                        run.second_hop_hub_classes.add(
                            make_symbol_id(p2, sc2.owner_class)
                        )
                    fkey2 = (p2, cf2.lineno, sc2_lbl, "calls", "")
                    if fkey2 not in run.seen_fact_keys:
                        run.seen_fact_keys.add(fkey2)
                        run.facts.append(
                            EvidenceItem(
                                path=p2,
                                line=cf2.lineno,
                                symbol=sc2_lbl,
                                relation="calls",
                                status="confirmed",
                                confidence="fact",
                                hops=2,
                                via=hfn,
                                detail=f"calls `{hfn}(...)` -> `{target_short}`",
                            )
                        )
