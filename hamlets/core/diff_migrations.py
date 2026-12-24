"""Five-state migration classifier for deleted, moved, and renamed symbols."""

from __future__ import annotations

from hamlets.core.diff_symbols import DeletedSymbolInfo
from hamlets.core.facts import BodyFacts, ScopeBodyFacts
from hamlets.core.graph import SnapshotGraph
from hamlets.core.graph_primitives import (
    SymbolLookupError,
    _resolve_relative_module,
    symbol_path,
)
from hamlets.core.impact_scan import _member_bindings, _member_family, _MemberBinding
from hamlets.schema import MigrationItem, TargetInfo


def _class_writes_self_attr_in_init(
    graph: SnapshotGraph,
    cls_id: str,
    attr_name: str,
) -> bool:
    if cls_id not in graph.classes:
        return False
    mro = graph.get_mro(cls_id)
    paths = {graph.classes[c].path for c in mro if c in graph.classes}
    bodies = graph.snapshot.get_bodies(paths)
    for anc in mro:
        cnode = graph.classes.get(anc)
        if not cnode:
            continue
        bf = bodies.get(cnode.path)
        init_sc = graph._find_scope(bf, cnode.decl.name, "__init__")
        if init_sc and any(w.attr_name == attr_name for w in init_sc.self_attr_writes):
            return True
    return False


def _head_member_reference(
    graph: SnapshotGraph,
    path: str,
    body: BodyFacts,
    caller: str,
    owner: str,
    ds: DeletedSymbolInfo,
    bindings: dict[str, dict[tuple[str, str], _MemberBinding]],
) -> int | None:
    def matches(
        sc: ScopeBodyFacts,
        receiver: str,
        line: int,
        col: int,
        *,
        allow_class_ref: bool = True,
    ) -> bool:
        holder = f"{path}::{sc.owner_class}" if sc.owner_class else None
        types = graph._resolve_scope_local_type(
            path, sc, receiver, holder, lineno=line, col_offset=col
        )
        if any(
            owner in graph.get_mro(cid)
            for cid, orig in types
            if allow_class_ref or orig != "class_ref"
        ):
            return True
        if (
            allow_class_ref
            and not types
            and receiver.rsplit(".", 1)[-1] == ds.owner_cls
        ):
            return True
        if (
            not holder
            or not receiver.startswith("self.")
            or any(origin in ("ctor", "new") for _, origin in types)
        ):
            return False
        attr = receiver[5:]
        active_owners = {owner} | graph.get_transitive_subclasses(owner)
        for writer in _member_family(graph, holder):
            src = symbol_path(writer)
            if (
                graph._is_test_path(src) is not None
                and graph._is_test_path(path) is None
            ):
                continue
            if any(
                (writer, attr) in graph.class_ann_holders.get(cid, ())
                for cid in active_owners
            ):
                return True
            if src not in bindings:
                bf = graph.snapshot.get_bodies({src}).get(src)
                bindings[src] = _member_bindings(graph, src, bf) if bf else {}
            binding = bindings[src].get((writer, attr))
            if binding and any(
                owner in graph.get_mro(cid)
                and (writer != holder or methods != {sc.owner_func})
                for cid, methods in binding.writers.items()
            ):
                return True
        return False

    for scope in body.scopes:
        label = (
            ".".join(filter(None, (scope.owner_class, scope.owner_func))) or "<module>"
        )
        if label != caller:
            continue
        aliases = (
            {
                lt.var_name: lt.type_expr
                for lt in scope.local_types
                if lt.origin == "alias"
            }
            if ds.short_name == "__init__"
            else None
        )
        for cf in scope.calls:
            if ds.short_name == "__init__" and cf.callee_kind in ("name", "attr"):
                if any(
                    owner in graph.get_mro(cid)
                    for cid in graph._resolve_body_name(
                        path,
                        cf.target_name,
                        scope,
                        cf.lineno,
                        aliases,
                        cf.site.col_offset,
                    )
                ):
                    return cf.lineno
            if (
                ds.short_name in ("__call__", "forward")
                and cf.callee_kind == "self_attr"
                and matches(
                    scope, f"self.{cf.attr_name}", cf.lineno, cf.site.col_offset
                )
            ):
                return cf.lineno
            if (
                ds.short_name in ("__call__", "forward")
                and cf.callee_kind == "name"
                and matches(
                    scope,
                    cf.target_name,
                    cf.lineno,
                    cf.site.col_offset,
                    allow_class_ref=False,
                )
            ):
                return cf.lineno
            if (
                cf.callee_kind in ("attr", "self_attr")
                and cf.attr_name == ds.short_name
                and matches(scope, cf.receiver_expr, cf.lineno, cf.site.col_offset)
            ):
                return cf.lineno
        for vr in scope.value_refs:
            if (
                vr.kind == "attr"
                and vr.name == ds.short_name
                and matches(scope, vr.receiver_expr, vr.lineno, vr.col_offset)
            ):
                return vr.lineno
    return None


def _classify_migrations(
    deleted_symbols: list[DeletedSymbolInfo],
    added_by_name: dict[str, list[TargetInfo]],
    old_to_new_path: dict[str, str],
    base_graph: SnapshotGraph,
    head_graph: SnapshotGraph,
) -> list[MigrationItem]:
    """Five-state migration classification for all deleted/moved/renamed symbols."""
    items: list[MigrationItem] = []
    seen: set[tuple[str, str, int, str]] = set()
    head_bindings: dict[str, dict[tuple[str, str], _MemberBinding]] = {}

    for ds in deleted_symbols:
        # Resolve destination symbol if moved/renamed
        new_sym = ds.explicit_new_symbol
        new_path = ds.explicit_new_path
        if not new_sym:
            qual_key = (
                f"{ds.owner_cls}.{ds.short_name}" if ds.owner_cls else ds.short_name
            )
            cands = (
                added_by_name.get(qual_key) or added_by_name.get(ds.short_name) or []
            )
            if cands:
                # Prefer same granularity or function/method match (e.g. staticmethod moved to top-level function)
                new_sym = cands[0].symbol
                new_path = cands[0].path

        head_cls_id = f"{old_to_new_path.get(ds.old_path, ds.old_path)}::{ds.owner_cls}"
        if ds.owner_cls and head_cls_id not in head_graph.classes:
            # A low-similarity move is reported as deletion plus addition by Git.
            owners = {
                t.symbol
                for t in added_by_name.get(ds.owner_cls, ())
                if t.granularity == "class"
            }
            if len(owners) == 1:
                head_cls_id = owners.pop()
        if ds.granularity == "class_attr" and ds.owner_cls:
            if _class_writes_self_attr_in_init(head_graph, head_cls_id, ds.short_name):
                continue

        # Detect surviving module-level re-export in `ds.old_path` (e.g. `from new_mod import moved_sym`)
        if (
            new_sym
            and ds.old_path in head_graph.snapshot.path_to_sha
            and ds.old_path != new_path
        ):
            old_hdecl = head_graph.snapshot.get_decl(ds.old_path)
            for imp in old_hdecl.imports:
                if imp.kind == "from" and imp.name == ds.short_name:
                    res = head_graph.resolve_name_in_module(ds.old_path, imp.alias)
                    if new_sym in res:
                        note = (
                            f"module-scope re-export in `{ds.old_path}:{imp.lineno}` (NOT bound on class `{ds.owner_cls}`)"
                            if ds.granularity == "method" and ds.owner_cls
                            else f"module-scope re-export in `{ds.old_path}:{imp.lineno}` preserving imports of `{ds.short_name}`"
                        )
                        key = (
                            ds.old_symbol,
                            ds.old_path,
                            imp.lineno,
                            "reexported_at_module",
                        )
                        if key not in seen:
                            seen.add(key)
                            items.append(
                                MigrationItem(
                                    old_symbol=ds.old_symbol,
                                    new_symbol=new_sym,
                                    caller_path=ds.old_path,
                                    caller_line=imp.lineno,
                                    caller_symbol=ds.short_name,
                                    state="migrated_via_reexport",
                                    detail=note,
                                    is_test=(
                                        head_graph.adapter.classify_test_subsystem(
                                            ds.old_path
                                        )
                                        is not None
                                    ),
                                )
                            )
                        break

        # Reverse callers of callers never referenced the deleted symbol.
        try:
            base_rep = base_graph.analyze_symbol(ds.old_symbol, max_hops=1)
        except (SymbolLookupError, ValueError):
            continue

        base_callers: list[tuple[str, int, str, str]] = []
        seen_c: set[tuple[str, str]] = set()
        for ev in base_rep.facts_current_context + base_rep.facts_external:
            if ev.hops > 1 or ev.relation == "registry_entry":
                continue
            # Owner construction is a direct reference only to __init__.
            if ds.granularity in ("method", "class_attr") and (
                ev.relation in ("inherits_unmodified", "alias")
                or (ev.relation == "constructs" and ds.short_name != "__init__")
            ):
                continue
            if (ev.path, ev.symbol) not in seen_c:
                seen_c.add((ev.path, ev.symbol))
                base_callers.append((ev.path, ev.line, ev.symbol, ev.relation))
        for th in base_rep.tests_direct:
            # A helper's own reference is direct even when the test is two hops away.
            if ds.granularity in ("method", "class_attr") and (
                th.relation in ("import_ref", "subclass_ref")
                or (
                    ds.short_name != "__init__"
                    and (
                        th.relation == "constructs"
                        or "(owner of " in th.detail
                        or th.detail.startswith(("instantiates `", "allocates via `"))
                    )
                )
            ):
                continue
            if (th.path, th.symbol) not in seen_c:
                seen_c.add((th.path, th.symbol))
                base_callers.append((th.path, th.line, th.symbol, th.relation))

        # Also check direct importers of `old_mod` importing `ds.short_name` in base_graph
        old_mod = base_graph.path_to_mod.get(ds.old_path, "")
        if ds.granularity in ("function", "class") and old_mod:
            for imp_path in sorted(
                base_graph.reverse_module_importers.get(old_mod, ())
            ):
                if imp_path == ds.old_path:
                    continue
                idecl = base_graph.snapshot.get_decl(imp_path)
                for imp in idecl.imports:
                    if imp.kind == "from" and imp.name == ds.short_name:
                        res = base_graph.resolve_name_in_module(imp_path, imp.alias)
                        if ds.old_symbol in res and (imp_path, imp.alias) not in seen_c:
                            seen_c.add((imp_path, imp.alias))
                            base_callers.append(
                                (imp_path, imp.lineno, imp.alias, "import")
                            )

        # Classify each base caller against `head_graph`
        for c_path, c_line, c_sym, _ in base_callers:
            # Skip self-references inside the old file when the old file was deleted or renamed away
            if (
                c_path == ds.old_path
                and ds.old_path not in head_graph.snapshot.path_to_sha
            ):
                continue

            head_c_path = old_to_new_path.get(c_path, c_path)
            if head_c_path not in head_graph.snapshot.path_to_sha:
                key = (ds.old_symbol, c_path, c_line, "caller_deleted")
                if key not in seen:
                    seen.add(key)
                    items.append(
                        MigrationItem(
                            old_symbol=ds.old_symbol,
                            new_symbol=new_sym,
                            caller_path=c_path,
                            caller_line=c_line,
                            caller_symbol=c_sym,
                            state="caller_deleted",
                            detail="caller file deleted in head",
                            snapshot="base",
                            is_test=(
                                head_graph.adapter.classify_test_subsystem(c_path)
                                is not None
                            ),
                        )
                    )
                continue

            # Skip self-file re-export import inside surviving old_path
            if head_c_path == ds.old_path and new_path and head_c_path != new_path:
                # Only skip if the caller doesn't still reference the deleted class method on the class!
                if ds.granularity in ("function", "class"):
                    continue

            h_tokens = head_graph.snapshot.get_tokens(head_c_path)
            h_decl = head_graph.snapshot.get_decl(head_c_path)
            h_body = head_graph.snapshot.get_bodies({head_c_path}).get(head_c_path)

            state: str
            detail: str
            mig_snapshot: str = "head"

            if ds.granularity in ("method", "class_attr") and ds.owner_cls:
                # Check if caller in head still references `short_name` at all
                if (
                    ds.short_name not in ("__init__", "__call__", "forward")
                    and ds.short_name not in h_tokens
                ):
                    state = "ref_removed"
                    detail = f"no longer references `{ds.short_name}` in head"
                    mig_snapshot = "base"
                else:
                    ref_line = (
                        _head_member_reference(
                            head_graph,
                            head_c_path,
                            h_body,
                            c_sym,
                            head_cls_id,
                            ds,
                            head_bindings,
                        )
                        if h_body
                        else None
                    )
                    if ref_line is not None:
                        still_on_cls = False
                        if head_cls_id in head_graph.classes:
                            for anc in head_graph.get_mro(head_cls_id):
                                if (
                                    ds.granularity == "method"
                                    and head_graph.class_defines_method(
                                        anc, ds.short_name
                                    )
                                ):
                                    still_on_cls = True
                                    break
                                if ds.granularity == "class_attr":
                                    anode = head_graph.classes.get(anc)
                                    if anode and any(
                                        a.name == ds.short_name
                                        for a in anode.decl.class_attrs
                                    ):
                                        still_on_cls = True
                                        break
                        if still_on_cls:
                            state = "migrated_via_reexport"
                            detail = f"`{ds.owner_cls}.{ds.short_name}` still resolved via class MRO"
                        else:
                            state = "stale_reference"
                            moved_hint = f" (moved to `{new_sym}`)" if new_sym else ""
                            detail = f"still accesses `{ds.owner_cls}.{ds.short_name}` which no longer exists on `{ds.owner_cls}`{moved_hint}"
                        c_line = ref_line
                    else:
                        # Check if caller now imports/calls the moved top-level function/symbol directly or via re-export
                        resolved_new = head_graph.resolve_name_in_module(
                            head_c_path, ds.short_name
                        )
                        if new_sym and new_sym in resolved_new:
                            imported_via_old = any(
                                imp.kind == "from"
                                and imp.module.endswith(old_mod.split(".")[-1])
                                and imp.name == ds.short_name
                                for imp in h_decl.imports
                            )
                            state = (
                                "migrated_via_reexport"
                                if imported_via_old
                                else "migrated_direct"
                            )
                            detail = f"now resolves `{ds.short_name}` -> `{new_sym}`"
                        else:
                            state = "ref_removed"
                            detail = (
                                f"no longer accesses `{ds.owner_cls}.{ds.short_name}`"
                            )
                            mig_snapshot = "base"
            else:
                # Top-level function or class deleted/moved/renamed
                new_mod = head_graph.path_to_mod.get(new_path, "") if new_path else ""
                # Collect both top-level and local imports in head_c_path
                all_head_imps = list(h_decl.imports)
                if h_body:
                    for sc in h_body.scopes:
                        all_head_imps.extend(sc.local_imports)

                matching_imps = [
                    imp
                    for imp in all_head_imps
                    if (imp.kind == "from" and imp.name == ds.short_name)
                    or (
                        imp.kind == "import"
                        and old_mod
                        and (
                            imp.module == old_mod
                            or imp.module.endswith("." + old_mod.split(".")[-1])
                        )
                    )
                ]
                cur_mod = head_graph.path_to_mod.get(head_c_path, "")
                is_pkg = head_c_path.endswith("/__init__.py")

                if not matching_imps:
                    if ds.short_name not in h_tokens:
                        state = "ref_removed"
                        detail = f"removed import/reference to `{ds.short_name}`"
                        mig_snapshot = "base"
                    else:
                        # Check if star-imported or resolved via another alias
                        res = head_graph.resolve_name_in_module(
                            head_c_path, ds.short_name
                        )
                        if new_sym and new_sym in res:
                            state = "migrated_via_reexport"
                            detail = f"resolves `{ds.short_name}` -> `{new_sym}` via re-export/star import"
                        elif res:
                            state = "migrated_direct"
                            detail = f"resolves `{ds.short_name}` -> `{res[0]}`"
                        else:
                            state = "stale_reference"
                            detail = f"references `{ds.short_name}` in head without valid import/binding"
                else:
                    # Check where the head import points
                    resolved_targets: list[str] = []
                    via_old_mod = False
                    via_new_mod = False
                    imp_line = matching_imps[0].lineno
                    for imp in matching_imps:
                        tmod = _resolve_relative_module(
                            cur_mod, is_pkg, imp.module, imp.level
                        )
                        if tmod == old_mod:
                            via_old_mod = True
                        if new_mod and tmod == new_mod:
                            via_new_mod = True
                        if imp.kind == "from":
                            res = head_graph.resolve_name_in_module(
                                head_c_path, imp.alias, (imp,) if imp.is_local else ()
                            )
                            resolved_targets.extend(res)
                        elif imp.kind == "import":
                            tpath = head_graph.mod_to_path.get(tmod)
                            if tpath:
                                resolved_targets.extend(
                                    head_graph._module_exports(
                                        tpath, ds.short_name, set()
                                    )
                                )

                    if resolved_targets:
                        if via_new_mod and not via_old_mod:
                            state = "migrated_direct"
                            detail = f"updated import directly to `{new_mod}` -> `{resolved_targets[0]}`"
                        elif via_old_mod:
                            state = "migrated_via_reexport"
                            detail = f"imports via surviving re-export in `{old_mod}` -> `{resolved_targets[0]}`"
                        else:
                            # Imported via package __init__.py re-export
                            state = "migrated_via_reexport"
                            detail = (
                                f"resolves via re-export -> `{resolved_targets[0]}`"
                            )
                    else:
                        state = "stale_reference"
                        moved_hint = f" (moved to `{new_sym}`)" if new_sym else ""
                        detail = f"import of `{ds.short_name}` from `{old_mod}` no longer resolves in head{moved_hint}"
                    c_line = imp_line

            key = (ds.old_symbol, head_c_path, c_line, state)
            if key not in seen:
                seen.add(key)
                items.append(
                    MigrationItem(
                        old_symbol=ds.old_symbol,
                        new_symbol=new_sym,
                        caller_path=c_path if mig_snapshot == "base" else head_c_path,
                        caller_line=c_line,
                        caller_symbol=c_sym,
                        state=state,
                        detail=detail,
                        snapshot=mig_snapshot,
                        is_test=(
                            head_graph.adapter.classify_test_subsystem(
                                c_path if mig_snapshot == "base" else head_c_path
                            )
                            is not None
                        ),
                    )
                )

    return items
