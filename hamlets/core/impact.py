"""Single-symbol reverse impact analysis and semantic triage over `SnapshotGraph`.

Separates the multi-stage reverse impact pipeline from `SnapshotGraph`'s core
symbol/MRO resolution primitives, and owns optional-parameter safety folding triage.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from hamlets.core.graph import (
    _COMMON_BUILTIN_ATTRS,
    _SCHEMA_REFL_ATTRS,
    _SCHEMA_REFL_CALL_TAILS,
    _imported_schema_refl_names,
)
from hamlets.core.index import BodyFacts, CallFact, CallSite, GuardFrame
from hamlets.schema import (
    EvidenceItem,
    GuardChainItem,
    ImpactReport,
    TargetInfo,
    TestHit,
    UnresolvedItem,
)

if TYPE_CHECKING:
    from hamlets.core.graph import SnapshotGraph


@dataclass(frozen=True)
class OptionalFoldSummary:
    """Semantic classification of homogeneous optional-parameter constructor sites."""

    target: TargetInfo
    prod_folded: int
    aux_folded: int
    attention_items: tuple[tuple[EvidenceItem, str], ...]
    opt_names: tuple[str, ...]
    min_pos: int | None


def _is_aux_path(path: str) -> bool:
    parts = path.lower().split("/")[:-1]
    return any(p in {"benchmark", "benchmarks", "test", "tests"} for p in parts)


def site_triggers_optional_attention(
    item: EvidenceItem,
    opt_names: set[str],
    min_pos: int | None,
) -> str:
    """Return a non-empty reason if a construct site may interact with added optional params."""
    if item.has_star_kwargs:
        return "passes **kwargs"
    explicit = [kw for kw in item.passed_kwargs if kw in opt_names]
    if explicit:
        return f"explicit {', '.join(explicit[:3])}"
    for site in item.call_sites:
        stars = [a for a in site.args if a.startswith("*")]
        if stars:
            return f"passes {stars[0]}"
        if any(k is None for k, _ in site.keywords):
            return "passes **kwargs"
        kw_hits = [k for k, _ in site.keywords if k in opt_names]
        if kw_hits:
            return f"explicit {', '.join(kw_hits[:3])}"
        n_pos = len(site.args) - len(stars)
        if min_pos is not None and n_pos > min_pos:
            return f"{n_pos} pos args (reaches pos {min_pos})"
    return ""


def triage_optional_param_folds(
    targets: list[TargetInfo],
    facts_by_target: dict[str, list[EvidenceItem]],
    *,
    show_all: bool = False,
) -> tuple[dict[str, OptionalFoldSummary], dict[str, list[str]]]:
    """Compute per-target added parameter names and safe optional-only construct folds."""
    opt_only_targets: dict[str, OptionalFoldSummary] = {}
    added_kws_by_target: dict[str, list[str]] = {}
    for t in targets:
        if t.sig_diff is not None:
            all_added = [p.name for p in (*t.sig_diff.added_required, *t.sig_diff.added_optional)]
            if all_added:
                added_kws_by_target[t.symbol] = all_added
            if t.sig_diff.is_optional_only and not show_all:
                opt_names = {p.name for p in t.sig_diff.added_optional}
                min_pos = min((p.pos_index for p in t.sig_diff.added_optional if p.pos_index is not None), default=None)
                t_items = facts_by_target.get(t.symbol, [])
                ctor_items = [x for x in t_items if x.relation == "constructs" and x.hops == 1]
                other_rels = [x for x in t_items if not (x.relation == "constructs" and x.hops == 1)]
                if ctor_items and not other_rels:
                    prod_f = 0
                    aux_f = 0
                    attn: list[tuple[EvidenceItem, str]] = []
                    for it in ctor_items:
                        reason = site_triggers_optional_attention(it, opt_names, min_pos)
                        if reason:
                            attn.append((it, reason))
                        elif _is_aux_path(it.path):
                            aux_f += 1
                        else:
                            prod_f += 1
                    if prod_f + aux_f >= 4 or (aux_f >= 2 and prod_f == 0):
                        opt_only_targets[t.symbol] = OptionalFoldSummary(
                            target=t,
                            prod_folded=prod_f,
                            aux_folded=aux_f,
                            attention_items=tuple(attn),
                            opt_names=tuple(sorted(opt_names)),
                            min_pos=min_pos,
                        )
        elif t.sig_change:
            for seg in t.sig_change.split(";"):
                seg = seg.strip()
                if seg.startswith("added param: "):
                    kws = [p.strip().split("=", 1)[0].strip() for p in seg[len("added param: ") :].split(",") if p.strip()]
                    if kws:
                        added_kws_by_target[t.symbol] = kws
    return opt_only_targets, added_kws_by_target


def _classify_class_hierarchy(
    graph: SnapshotGraph,
    target_cls_id: str | None,
    target_method_name: str | None,
    target_attr_name: str | None,
    bodies: dict[str, BodyFacts],
    facts: list[EvidenceItem],
    excluded: list[EvidenceItem],
    direct_tests: list[TestHit],
    test_subsystems_seen: set[tuple[str, int, str]],
) -> tuple[set[str], set[str], set[str]]:
    """Classify MRO subclasses (6-state override/skip/rebind) and default class parameter overrides."""
    # Track active vs excluded classes for method targets
    active_classes: set[str] = set()
    excluded_classes: set[str] = set()
    blocked_default_callers: set[str] = set()

    if target_cls_id and target_method_name:
        active_classes.add(target_cls_id)
        subclasses = sorted(graph.get_transitive_subclasses(target_cls_id))
        # Classify every transitive subclass (direct overrides first, then non-overriding)
        direct_override_status: dict[str, str] = {}

        for sub_cid in subclasses:
            snode = graph.classes[sub_cid]
            sub_test_sys = graph._is_test_path(snode.path)
            if sub_test_sys is not None:
                # Keep test doubles physically out of production Facts & Excluded Overrides!
                excluded_classes.add(sub_cid)
                tkey = (snode.path, snode.decl.lineno, snode.decl.name)
                if tkey not in test_subsystems_seen:
                    test_subsystems_seen.add(tkey)
                    direct_tests.append(
                        TestHit(
                            path=snode.path,
                            line=snode.decl.lineno,
                            symbol=snode.decl.name,
                            relation="subclass_ref",
                            hops=1,
                            subsystem=sub_test_sys,
                            detail=f"test subclass of {target_cls_id.split('::', 1)[1]}",
                        )
                    )
                direct_override_status[sub_cid] = "test_double"
                continue
            # 1. Check __init__ instance method rebinding (`self.forward = self.thinker.forward`)
            rebinds = graph.rebind_targets.get((sub_cid, target_method_name), [])
            if rebinds:
                chain, rb_line = rebinds[0]
                direct_override_status[sub_cid] = "rebinds_method"
                excluded_classes.add(sub_cid)
                excluded.append(
                    EvidenceItem(
                        path=snode.path,
                        line=rb_line,
                        symbol=f"{snode.decl.name}.{target_method_name}",
                        relation="rebinds_method",
                        status="excluded",
                        confidence="fact",
                        detail=f"instance attribute rebound to `{chain}` in __init__",
                    )
                )
                continue

            mdecl = graph.class_defines_method(sub_cid, target_method_name)
            if not mdecl:
                continue

            # Inspect BodyFacts of Sub.target_method
            sub_body = bodies.get(snode.path)
            scope = graph._find_scope(sub_body, snode.decl.name, mdecl.symbol_key)
            mro = graph.get_mro(sub_cid)
            calls_target_via_super = False
            skips_target_anchor: str | None = None
            super_line = mdecl.lineno

            if scope:
                for sc in scope.super_calls:
                    if sc.method_name != target_method_name:
                        continue
                    super_line = sc.lineno
                    if sc.anchor_expr is None:
                        # 0-arg super(): next class in MRO defining target_method_name
                        next_provider = graph._next_method_provider(mro, sub_cid, target_method_name)
                        if next_provider == target_cls_id:
                            calls_target_via_super = True
                    else:
                        # 2-arg super(Anchor, self).m(): search MRO strictly AFTER Anchor!
                        anchor_cids = graph._resolve_body_name(snode.path, sc.anchor_expr, scope, sc.lineno)
                        matched_anchor = next((a for a in anchor_cids if a in mro), None)
                        if matched_anchor:
                            next_provider = graph._next_method_provider(mro, matched_anchor, target_method_name)
                            if next_provider == target_cls_id:
                                calls_target_via_super = True
                            else:
                                skips_target_anchor = sc.anchor_expr

                # Also check explicit Base.method(self, ...) call
                if not calls_target_via_super:
                    for cf in scope.calls:
                        if cf.callee_kind == "attr" and cf.attr_name == target_method_name:
                            rtargets = graph._resolve_body_name(snode.path, cf.receiver_expr, scope, cf.lineno)
                            if target_cls_id in rtargets:
                                calls_target_via_super = True
                                super_line = cf.lineno

            if calls_target_via_super:
                direct_override_status[sub_cid] = "overrides_with_super"
                active_classes.add(sub_cid)
                facts.append(
                    EvidenceItem(
                        path=snode.path,
                        line=super_line,
                        symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                        relation="overrides_with_super",
                        status="confirmed",
                        confidence="fact",
                        detail=f"invokes super().{target_method_name}() -> {target_cls_id.split('::', 1)[1]}",
                    )
                )
            elif skips_target_anchor is not None:
                direct_override_status[sub_cid] = "overrides_skipping_target"
                excluded_classes.add(sub_cid)
                excluded.append(
                    EvidenceItem(
                        path=snode.path,
                        line=super_line,
                        symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                        relation="overrides_skipping_target",
                        status="excluded",
                        confidence="fact",
                        detail=f"2-arg super({skips_target_anchor}, self).{target_method_name}() skips {target_cls_id.split('::', 1)[1]}",
                    )
                )
            else:
                direct_override_status[sub_cid] = "overrides_without_super"
                excluded_classes.add(sub_cid)
                excluded.append(
                    EvidenceItem(
                        path=snode.path,
                        line=mdecl.start_lineno,
                        symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                        relation="overrides_without_super",
                        status="excluded",
                        confidence="fact",
                        detail=f"overrides `{target_method_name}` without calling {target_cls_id.split('::', 1)[1]}.{target_method_name}",
                    )
                )

        # Second pass: classify subclasses that do NOT override target_method_name
        for sub_cid in subclasses:
            if sub_cid in direct_override_status:
                continue
            snode = graph.classes[sub_cid]
            mro = graph.get_mro(sub_cid)
            # Walk ancestors strictly between sub_cid and target_cls_id
            blocked_by: str | None = None
            for anc in mro[1:]:
                if anc == target_cls_id:
                    break
                st = direct_override_status.get(anc)
                if st in ("overrides_without_super", "overrides_skipping_target", "rebinds_method"):
                    blocked_by = anc
                    break
            if blocked_by:
                excluded_classes.add(sub_cid)
                excluded.append(
                    EvidenceItem(
                        path=snode.path,
                        line=snode.decl.lineno,
                        symbol=snode.decl.name,
                        relation="excluded_via_intermediate_override",
                        status="excluded",
                        confidence="fact",
                        detail=f"inherits `{target_method_name}` from {blocked_by.split('::', 1)[1]} (not {target_cls_id.split('::', 1)[1]})",
                    )
                )
            else:
                active_classes.add(sub_cid)
                hop_n = mro.index(target_cls_id) if target_cls_id in mro else 1
                facts.append(
                    EvidenceItem(
                        path=snode.path,
                        line=snode.decl.lineno,
                        symbol=snode.decl.name,
                        relation="inherits_unmodified",
                        status="confirmed",
                        confidence="fact",
                        hops=hop_n,
                        detail=f"inherits {target_cls_id.split('::', 1)[1]}.{target_method_name} unmodified ({hop_n}-hop MRO)",
                    )
                )

    elif target_cls_id and target_attr_name:
        # Class-attribute target (e.g. `Glm5NextForConditionalGeneration.supports_...` or `CommonKVReceiver._lifecycle_lock`)
        active_classes.add(target_cls_id)
        for sub_cid in sorted(graph.get_transitive_subclasses(target_cls_id)):
            snode = graph.classes[sub_cid]
            sub_test_sys = graph._is_test_path(snode.path)
            if sub_test_sys is not None:
                tkey = (snode.path, snode.decl.lineno, snode.decl.name)
                if tkey not in test_subsystems_seen:
                    test_subsystems_seen.add(tkey)
                    direct_tests.append(
                        TestHit(
                            path=snode.path,
                            line=snode.decl.lineno,
                            symbol=snode.decl.name,
                            relation="subclass_ref",
                            hops=1,
                            subsystem=sub_test_sys,
                            detail=f"test subclass of {target_cls_id.split('::', 1)[1]}",
                        )
                    )
                continue
            active_classes.add(sub_cid)
            redecl = next((a for a in snode.decl.class_attrs if a.name == target_attr_name), None)
            if redecl:
                facts.append(
                    EvidenceItem(
                        path=snode.path,
                        line=redecl.lineno,
                        symbol=f"{snode.decl.name}.{target_attr_name}",
                        relation="overrides_class_attr",
                        status="confirmed",
                        confidence="fact",
                        detail=f"redeclares `{target_attr_name} = {redecl.value_repr}`",
                    )
                )
            else:
                facts.append(
                    EvidenceItem(
                        path=snode.path,
                        line=snode.decl.lineno,
                        symbol=snode.decl.name,
                        relation="inherits_unmodified",
                        status="confirmed",
                        confidence="fact",
                        detail=f"subclass of {target_cls_id.split('::', 1)[1]} (inherits class attr unless vars()-checked)",
                    )
                )

    elif target_cls_id:
        # Class target (e.g. `Qwen2DecoderLayer` or `Qwen2MLP`)
        active_classes.add(target_cls_id)
        for sub_cid in sorted(graph.get_transitive_subclasses(target_cls_id)):
            snode = graph.classes[sub_cid]
            sub_test_sys = graph._is_test_path(snode.path)
            if sub_test_sys is not None:
                tkey = (snode.path, snode.decl.lineno, snode.decl.name)
                if tkey not in test_subsystems_seen:
                    test_subsystems_seen.add(tkey)
                    direct_tests.append(
                        TestHit(
                            path=snode.path,
                            line=snode.decl.lineno,
                            symbol=snode.decl.name,
                            relation="subclass_ref",
                            hops=1,
                            subsystem=sub_test_sys,
                            detail=f"test subclass of {target_cls_id.split('::', 1)[1]}",
                        )
                    )
                continue
            active_classes.add(sub_cid)
            facts.append(
                EvidenceItem(
                    path=snode.path,
                    line=snode.decl.lineno,
                    symbol=snode.decl.name,
                    relation="inherits_unmodified",
                    status="confirmed",
                    confidence="fact",
                    detail=f"subclass of {target_cls_id.split('::', 1)[1]}",
                )
            )

        # Default class parameter references + explicit keyword override blocking
        # (e.g., Qwen2Model.__init__(..., decoder_layer_type=Qwen2DecoderLayer) overridden by Qwen3Model)
        default_param_hosts: dict[str, set[str]] = defaultdict(set)
        for cid, cnode in graph.classes.items():
            for m in cnode.decl.methods:
                if m.name != "__init__":
                    continue
                for pname, pexpr in m.default_class_args:
                    res = graph.resolve_name_in_module(cnode.path, pexpr)
                    if any(r in active_classes for r in res):
                        default_param_hosts[cid].add(pname)
                        facts.append(
                            EvidenceItem(
                                path=cnode.path,
                                line=m.lineno,
                                symbol=f"{cnode.decl.name}.__init__",
                                relation="default_param_ref",
                                status="confirmed",
                                confidence="fact",
                                detail=f"default parameter `{pname}={pexpr}`",
                            )
                        )
        # Check subclasses of default_param_hosts for explicit keyword overrides
        for host_cid, param_names in default_param_hosts.items():
            for sub_cid in graph.get_transitive_subclasses(host_cid):
                snode = graph.classes[sub_cid]
                sbody = bodies.get(snode.path)
                init_scope = graph._find_scope(sbody, snode.decl.name, "__init__")
                if init_scope:
                    for sc in init_scope.super_calls:
                        if sc.method_name == "__init__" and any(kw in param_names for kw in sc.kwargs_passed):
                            blocked_default_callers.add(sub_cid)
                            excluded.append(
                                EvidenceItem(
                                    path=snode.path,
                                    line=sc.lineno,
                                    symbol=f"{snode.decl.name}.__init__",
                                    relation="overrides_default_param",
                                    status="excluded",
                                    confidence="fact",
                                    detail=f"explicitly overrides `{', '.join(sorted(param_names & set(sc.kwargs_passed)))}` in super().__init__",
                                )
                            )


    return active_classes, excluded_classes, blocked_default_callers


def _scan_candidate_bodies(
    graph: SnapshotGraph,
    target: TargetInfo,
    target_cls_id: str | None,
    target_method_name: str | None,
    target_attr_name: str | None,
    target_func_id: str | None,
    active_classes: set[str],
    cand_files: set[str],
    bodies: dict[str, BodyFacts],
    facts: list[EvidenceItem],
    unresolved: list[UnresolvedItem],
    direct_tests: list[TestHit],
    test_subsystems_seen: set[tuple[str, int, str]],
) -> tuple[dict[str, list[CallSite]], dict[tuple[str, int, str, str], list[CallSite]], set[tuple[str, int, str, str]]]:
    """Scan demand-loaded candidate BodyFacts for callers, constructions, callbacks, reflections, and tests."""
    # Phase 2 scan of candidate BodyFacts for callers, constructions, __call__->forward, callbacks, mocks, tests
    ambiguous_attr_sites: dict[str, list[CallSite]] = defaultdict(list)
    direct_sites: dict[tuple[str, int, str, str], list[CallSite]] = defaultdict(list)
    seen_fact_keys: set[tuple[str, int, str, str]] = {
        (f.path, f.line, f.symbol, f.relation) for f in facts
    }

    def add_fact_or_test(
        path: str,
        line: int,
        sym_label: str,
        relation: str,
        detail: str,
        is_test_helper: bool = False,
        hops: int = 1,
        call: CallFact | None = None,
        guard_frames: tuple[GuardFrame, ...] = (),
    ) -> None:
        subsys = graph.adapter.classify_test_subsystem(path, sym_label)
        if subsys is not None:
            trel = relation
            if relation in ("calls", "constructs", "callback_ref", "delegates"):
                trel = "file_direct_via_helper" if is_test_helper else "direct_call"
            tkey = (path, line, sym_label)
            if tkey not in test_subsystems_seen:
                test_subsystems_seen.add(tkey)
                direct_tests.append(
                    TestHit(
                        path=path,
                        line=line,
                        symbol=sym_label,
                        relation=trel,
                        hops=2 if is_test_helper else hops,
                        subsystem=subsys,
                        detail=detail,
                    )
                )
            return

        fkey = (path, line, sym_label, relation)
        # A line-level relationship can have multiple distinct call expressions.
        if call is not None and (relation in ("calls", "delegates") or (relation == "constructs" and hops == 1)):
            direct_sites[fkey].append(call.site)
        if fkey in seen_fact_keys:
            return
        seen_fact_keys.add(fkey)
        eff_guards = guard_frames or (call.guard_frames if call is not None else ())
        facts.append(
            EvidenceItem(
                path=path,
                line=line,
                symbol=sym_label,
                relation=relation,
                status="confirmed",
                confidence="fact",
                hops=hops,
                detail=detail,
                passed_kwargs=call.kwargs_passed if call else (),
                has_star_kwargs=call.has_star_kwargs if call else False,
                guards=eff_guards,
            )
        )

    schema_owner_kind = ""
    if target_cls_id and target_cls_id in graph.classes:
        is_sc, sc_kind = graph.classify_schema_class(target_cls_id)
        if is_sc and (target.granularity == "class_attr" or target.granularity == "class"):
            schema_owner_kind = sc_kind

    target_subclasses = graph.get_transitive_subclasses(target_cls_id) if target_cls_id else set()

    for rel_path in sorted(cand_files):
        bf = bodies.get(rel_path)
        if not bf or bf.parse_error:
            if bf and bf.parse_error:
                unresolved.append(UnresolvedItem("parse_error", rel_path, 1, bf.parse_error))
            continue

        rel_decl = graph.snapshot.get_decl(rel_path)
        rel_test_subsys = graph._is_test_path(rel_path)
        fixture_map = (
            graph._collect_fixtures_for_test_file(rel_path, bodies, active_classes, target_func_id)
            if rel_test_subsys is not None
            else None
        )

        owner_sites = (
            target_cls_id is not None
            and target_method_name not in (None, "__init__")
            and rel_path != target.path
            and rel_test_subsys is None
        )
        tables: dict[str, int] = {}
        if target_cls_id and not target_attr_name and rel_test_subsys is None:
            for binding in bf.dispatch_bindings:
                if target_cls_id in graph.resolve_name_in_module(rel_path, binding.factory):
                    tables.setdefault(binding.table, binding.lineno)

        for scope in bf.scopes:
            owner_cls_id = f"{rel_path}::{scope.owner_class}" if scope.owner_class else None
            scope_label = (
                f"{scope.owner_class}.{scope.owner_func}"
                if scope.owner_class and scope.owner_func
                else (scope.owner_func or scope.owner_class or "<module>")
            )
            is_test_helper = bool(
                scope.owner_func and not scope.owner_func.startswith("test_")
            )
            loc_aliases = {lt.var_name: lt.type_expr for lt in scope.local_types if lt.origin == "alias"}
            direct_before_scope = len(direct_tests)

            # Check calls (structured guard frames stay lossless on EvidenceItem.guards)
            for cf in scope.calls:
                if (
                    cf.callee_kind == "subscript_call"
                    and cf.receiver_expr in tables
                    and cf.receiver_expr not in scope.shadowed_names
                    and not any(i.alias == cf.receiver_expr for i in scope.local_imports)
                ):
                    # A matching table entry does not prove which key a deployment selects.
                    unresolved.append(UnresolvedItem(
                        kind="dynamic_dispatch", path=rel_path, line=cf.lineno,
                        reason=(
                            f"`{cf.target_name}` may select `{target_cls_id.split('::')[-1]}` "
                            f"(table binding L{tables[cf.receiver_expr]}), "
                            f"unconfirmed path to `{target.symbol}`."
                        ),
                        raw_expr=cf.target_name,
                    ))

                # Constructor evidence identifies the owner, not an invocation of its method.
                if (
                    owner_sites
                    and (cf.callee_kind == "name" or (cf.callee_kind == "attr" and "." in cf.target_name))
                ):
                    res = graph._resolve_body_name(rel_path, cf.target_name, scope, cf.lineno, loc_aliases)
                    if target_cls_id in res:
                        add_fact_or_test(
                            rel_path, cf.lineno, scope_label, "constructs",
                            f"instantiates `{cf.target_name}(...)` (owner of `{target_method_name}`)",
                            hops=2,
                        )
                    elif cf.callee_kind == "name" and target_cls_id and target_method_name in ("forward", "__call__"):
                        local_rtypes = graph._resolve_scope_local_type(
                            rel_path, scope, cf.target_name, owner_cls_id, fixture_map, lineno=cf.lineno
                        )
                        for rcid, orig in local_rtypes:
                            if rcid in active_classes and orig != "class_ref":
                                rel = "mock_spec_ref" if orig == "mock_spec" else "calls"
                                add_fact_or_test(
                                    rel_path, cf.lineno, scope_label, rel,
                                    f"`{cf.target_name}(...)` invokes `{rcid.split('::', 1)[1]}.forward` via {orig}",
                                    is_test_helper=is_test_helper,
                                    call=cf,
                                )
                    if cf.callee_kind == "name":
                        continue

                # 1. Direct name call: `Foo(...)` or `_dispatch_event_loop_once(...)`
                if cf.callee_kind == "name":
                    res = graph._resolve_body_name(rel_path, cf.target_name, scope, cf.lineno, loc_aliases)
                    if target_func_id and target_func_id in res:
                        add_fact_or_test(
                            rel_path, cf.lineno, scope_label, "calls",
                            f"calls `{cf.target_name}(...)`", is_test_helper=is_test_helper,
                            call=cf,
                        )
                    elif target_cls_id and (target_method_name in (None, "__init__")) and not target_attr_name:
                        matched = [r for r in res if r in active_classes]
                        if matched:
                            add_fact_or_test(
                                rel_path, cf.lineno, scope_label, "constructs",
                                f"instantiates `{cf.target_name}(...)` -> {matched[0].split('::', 1)[1]}",
                                is_test_helper=is_test_helper,
                                call=cf,
                            )
                    elif target_cls_id and target_method_name in ("forward", "__call__"):
                        local_rtypes = graph._resolve_scope_local_type(
                            rel_path, scope, cf.target_name, owner_cls_id, fixture_map, lineno=cf.lineno
                        )
                        for rcid, orig in local_rtypes:
                            if rcid in active_classes and orig != "class_ref":
                                rel = "mock_spec_ref" if orig == "mock_spec" else "calls"
                                add_fact_or_test(
                                    rel_path, cf.lineno, scope_label, rel,
                                    f"`{cf.target_name}(...)` invokes `{rcid.split('::', 1)[1]}.forward` via {orig}",
                                    is_test_helper=is_test_helper,
                                    call=cf,
                                )
                    continue

                # 2. `self.<attr>(...)` — could be a method call OR an nn.Module callable submodule (`self.model(...)`)
                if cf.callee_kind == "self_attr":
                    if target_cls_id and target_method_name:
                        # Case 2a: `self.target_method(...)` on an active class, `self: Host` annotation, or Mixin of an active host
                        if cf.attr_name == target_method_name and owner_cls_id:
                            rtypes = graph._resolve_scope_local_type(rel_path, scope, "self", owner_cls_id)
                            matched_self = False
                            for rcid, orig in rtypes:
                                if rcid in active_classes:
                                    add_fact_or_test(
                                        rel_path, cf.lineno, scope_label, "calls",
                                        f"self.{cf.attr_name}() via {orig}", is_test_helper=is_test_helper,
                                        call=cf,
                                    )
                                    matched_self = True
                                    break
                            if not matched_self and owner_cls_id in graph.mixin_hosts:
                                for hcid in graph.mixin_hosts[owner_cls_id]:
                                    if hcid in active_classes:
                                        add_fact_or_test(
                                            rel_path, cf.lineno, scope_label, "calls",
                                            f"self.{cf.attr_name}() via host Mixin MRO ({hcid.split('::', 1)[1]})",
                                            is_test_helper=is_test_helper,
                                            call=cf,
                                        )
                                        break
                        # Case 2b: `nn.Module.__call__`: `self.model(...)` / `self.mlp(...)` -> `.forward`
                        if target_method_name in ("forward", "__call__") and owner_cls_id:
                            sub_types = graph._resolve_scope_local_type(rel_path, scope, f"self.{cf.attr_name}", owner_cls_id)
                            for scid, orig in sub_types:
                                if scid in active_classes:
                                    rel = "mock_spec_ref" if orig == "mock_spec" else "calls"
                                    add_fact_or_test(
                                        rel_path, cf.lineno, scope_label, rel,
                                        f"`self.{cf.attr_name}(...)` invokes `{scid.split('::', 1)[1]}.forward` via nn.Module.__call__",
                                        is_test_helper=is_test_helper, call=cf,
                                    )
                    continue

                # 3. `self.layers[i](...)` subscript call -> `.forward`
                if cf.callee_kind == "subscript_call" and target_cls_id and target_method_name in ("forward", "__call__"):
                    if owner_cls_id and cf.receiver_expr.startswith("self."):
                        sub_types = graph._resolve_scope_local_type(rel_path, scope, cf.receiver_expr, owner_cls_id)
                        for scid, orig in sub_types:
                            if scid in active_classes:
                                add_fact_or_test(
                                    rel_path, cf.lineno, scope_label, "calls",
                                    f"`{cf.receiver_expr}[...](...)` invokes `{scid.split('::', 1)[1]}.forward`",
                                    is_test_helper=is_test_helper, call=cf,
                                )
                    continue

                # 4. General attribute call: `recv.attr(...)`
                if cf.callee_kind == "attr":
                    # 4a. Module-qualified function/class call: `mod.func(...)` or `mod.Cls(...)`
                    if target_func_id:
                        res = graph._resolve_body_name(rel_path, cf.target_name, scope, cf.lineno, loc_aliases)
                        if target_func_id in res:
                            add_fact_or_test(
                                rel_path, cf.lineno, scope_label, "calls",
                                f"calls `{cf.target_name}(...)`", is_test_helper=is_test_helper,
                                call=cf,
                            )
                        continue

                    if target_cls_id and target_method_name in (None, "__init__") and not target_attr_name:
                        # `Cls.__new__(Cls)` / `object.__new__(Cls)`
                        if cf.attr_name == "__new__" and cf.arg_names:
                            a0_res = graph._resolve_body_name(rel_path, cf.arg_names[0], scope, cf.lineno, loc_aliases)
                            if any(r in active_classes for r in a0_res):
                                add_fact_or_test(
                                    rel_path, cf.lineno, scope_label, "constructs",
                                    f"allocates via `{cf.target_name}({cf.arg_names[0]})`",
                                    is_test_helper=is_test_helper,
                                    call=cf,
                                )
                                continue
                        res = graph._resolve_body_name(rel_path, cf.target_name, scope, cf.lineno, loc_aliases)
                        if any(r in active_classes for r in res):
                            add_fact_or_test(
                                rel_path, cf.lineno, scope_label, "constructs",
                                f"instantiates `{cf.target_name}(...)`", is_test_helper=is_test_helper,
                                call=cf,
                            )
                            continue

                    if target_cls_id and target_method_name and cf.attr_name == target_method_name:
                        rtypes = graph._resolve_scope_local_type(
                            rel_path, scope, cf.receiver_expr, owner_cls_id, fixture_map, lineno=cf.lineno
                        )
                        if rtypes:
                            for rcid, orig in rtypes:
                                if rcid not in active_classes:
                                    continue
                                if orig == "mock_spec":
                                    add_fact_or_test(
                                        rel_path, cf.lineno, scope_label, "mock_spec_ref",
                                        f"`{cf.receiver_expr}.{cf.attr_name}()` on Mock(spec={rcid.split('::', 1)[1]}) (signature only)",
                                        is_test_helper=is_test_helper,
                                    )
                                elif orig == "class_ref":
                                    # Skip if already counted as subclass super/Base call
                                    if owner_cls_id and owner_cls_id in target_subclasses:
                                        continue
                                    add_fact_or_test(
                                        rel_path, cf.lineno, scope_label, "delegates",
                                        f"cross-class unbound delegation `{cf.receiver_expr}.{cf.attr_name}(...)`",
                                        is_test_helper=is_test_helper,
                                        call=cf,
                                    )
                                else:
                                    add_fact_or_test(
                                        rel_path, cf.lineno, scope_label, "calls",
                                        f"`{cf.receiver_expr}.{cf.attr_name}()` (receiver typed via {orig} -> {rcid.split('::', 1)[1]})",
                                        is_test_helper=is_test_helper,
                                        call=cf,
                                    )
                        elif (
                            rel_test_subsys is None
                            and not rel_path.startswith(".")
                            and not graph.adapter.is_isolated_subpackage(rel_path, target.path)
                            and target_method_name not in _COMMON_BUILTIN_ATTRS
                            and target_method_name not in ("__init__", "forward", "__call__")
                        ):
                            # NEVER create a Tier-2 fact edge! Record scoped production unresolved ambiguity instead.
                            ambiguous_attr_sites[rel_path].append(cf.site)

            # Check non-call ValueRefFact (callbacks, TypeBasedDispatcher, class-attr refs)
            for vr in scope.value_refs:
                if target_func_id and vr.kind == "name":
                    res = graph._resolve_body_name(rel_path, vr.name, scope, vr.lineno, loc_aliases)
                    if target_func_id in res:
                        add_fact_or_test(
                            rel_path, vr.lineno, scope_label, "callback_ref",
                            f"passes `{vr.name}` as {vr.context} reference", is_test_helper=is_test_helper,
                        )
                elif target_cls_id and target_method_name and vr.kind == "attr" and vr.name == target_method_name:
                    rtypes = graph._resolve_scope_local_type(rel_path, scope, vr.receiver_expr, owner_cls_id, lineno=vr.lineno)
                    for rcid, orig in rtypes:
                        if rcid in active_classes:
                            rel = "mock_spec_ref" if orig == "mock_spec" else "callback_ref"
                            add_fact_or_test(
                                rel_path, vr.lineno, scope_label, rel,
                                f"references `{vr.receiver_expr}.{vr.name}` as {vr.context}",
                                is_test_helper=is_test_helper,
                            )

                elif target_cls_id and target_attr_name and vr.kind == "attr" and vr.name == target_attr_name:
                    rtypes = graph._resolve_scope_local_type(rel_path, scope, vr.receiver_expr, owner_cls_id, lineno=vr.lineno)
                    for rcid, orig in rtypes:
                        if rcid in active_classes:
                            add_fact_or_test(
                                rel_path, vr.lineno, scope_label, "attr_ref",
                                f"reads `{vr.receiver_expr}.{vr.name}` (via {orig} -> {rcid.split('::', 1)[1]})",
                                is_test_helper=is_test_helper,
                            )

            # Same-class / subclass `self.<target_attr>` reads & writes when querying a class_attr
            if target_cls_id and target_attr_name and owner_cls_id in active_classes:
                for rattr, rline in scope.self_attr_reads:
                    if rattr == target_attr_name:
                        add_fact_or_test(
                            rel_path, rline, scope_label, "attr_ref",
                            f"reads `self.{rattr}`", is_test_helper=is_test_helper,
                        )
                for sw in scope.self_attr_writes:
                    if sw.attr_name == target_attr_name:
                        add_fact_or_test(
                            rel_path, sw.lineno, scope_label, "attr_write",
                            f"writes `self.{sw.attr_name} = {sw.rhs_expr}`",
                            is_test_helper=is_test_helper,
                            guard_frames=sw.guard_frames,
                        )

            # Dynamic dispatch & reflected class-attribute events in reachable production files.
            is_model_target = graph.adapter.is_model_target(
                target.path, target_cls_id, graph.class_to_entries
            )
            for de in scope.dynamic_events:
                if (
                    de.kind == "resolve_model_cls"
                    and is_model_target
                    and rel_path in cand_files
                    and rel_test_subsys is None
                    and not graph.adapter.is_isolated_subpackage(rel_path, target.path)
                ):
                    unresolved.append(
                        UnresolvedItem(
                            kind="dynamic_dispatch",
                            path=rel_path,
                            line=de.lineno,
                            reason="Dynamic ModelRegistry.resolve_model_cls call in candidate scope cannot be statically resolved.",
                            raw_expr=de.raw_expr,
                        )
                    )
                elif target_attr_name and de.kind in ("vars_get", "getattr") and de.attr_literal == target_attr_name:
                    # 0-arg `vars().get(...)` inspects locals(), never a class/object attribute.
                    if de.kind == "vars_get" and not de.target_expr:
                        continue
                    rtypes = (
                        graph._resolve_scope_local_type(
                            rel_path, scope, de.target_expr, owner_cls_id, fixture_map, lineno=de.lineno
                        )
                        if de.target_expr
                        else []
                    )
                    if rtypes:
                        if not any(rcid in active_classes for rcid, _ in rtypes):
                            continue
                        inh_note = "non-inheriting vars(cls).get" if de.kind == "vars_get" else "inheriting getattr"
                        add_fact_or_test(
                            rel_path, de.lineno, scope_label, "reflected_attribute",
                            f"reflects `{de.attr_literal}` via {inh_note}: `{de.raw_expr}`",
                            is_test_helper=is_test_helper,
                        )
                    else:
                        tgt_low = de.target_expr.lower()
                        tgt_parts = set(tgt_low.replace(".", "_").split("_"))
                        generic_cls_recv = (
                            de.kind == "vars_get"
                            or tgt_low == "k"
                            or bool(tgt_parts & {"cls", "model", "class", "type"})
                        )
                        if generic_cls_recv or rel_test_subsys is not None:
                            inh_note = "non-inheriting vars(cls).get" if de.kind == "vars_get" else "inheriting getattr"
                            add_fact_or_test(
                                rel_path, de.lineno, scope_label, "reflected_attribute",
                                f"reflects `{de.attr_literal}` via {inh_note}: `{de.raw_expr}`",
                                is_test_helper=is_test_helper,
                            )
                        else:
                            unresolved.append(
                                UnresolvedItem(
                                    kind="ambiguous_call",
                                    path=rel_path,
                                    line=de.lineno,
                                    reason=(
                                        f"Unresolved reflection `{de.raw_expr}` accesses `{de.attr_literal}` "
                                        f"on untyped receiver `{de.target_expr}`."
                                    ),
                                    raw_expr=de.raw_expr,
                                )
                            )

            # Schema-class metadata reflection consumers (`dataclasses.fields(Cls)`, `Cls.__struct_fields__`, etc.)
            if schema_owner_kind and target_cls_id:
                bare_refl, mod_refl = _imported_schema_refl_names(rel_decl, scope)
                container_mentions_owner = False
                for vr in scope.value_refs:
                    if vr.context in ("container", "assign", "arg"):
                        nm = f"{vr.receiver_expr}.{vr.name}" if vr.kind == "attr" else vr.name
                        if any(r in active_classes for r in graph._resolve_body_name(rel_path, nm, scope, vr.lineno, loc_aliases)):
                            container_mentions_owner = True
                            break
                for cf in scope.calls:
                    is_refl_call = False
                    if cf.callee_kind == "name" and cf.target_name in bare_refl:
                        is_refl_call = True
                    elif cf.callee_kind == "attr" and cf.attr_name in _SCHEMA_REFL_CALL_TAILS:
                        head_mod = cf.receiver_expr.split(".", 1)[0]
                        if head_mod in mod_refl or cf.receiver_expr in mod_refl:
                            is_refl_call = True
                    if not is_refl_call:
                        continue
                    matched_cls = ""
                    for aname in cf.arg_names:
                        res_c = graph._resolve_body_name(rel_path, aname, scope, cf.lineno, loc_aliases)
                        hit = next((r for r in res_c if r in active_classes), None)
                        if hit:
                            matched_cls = hit.split("::", 1)[1]
                            break
                        rtypes = graph._resolve_scope_local_type(rel_path, scope, aname, owner_cls_id, lineno=cf.lineno)
                        hit_t = next((rcid for rcid, _ in rtypes if rcid in active_classes), None)
                        if hit_t:
                            matched_cls = hit_t.split("::", 1)[1]
                            break
                    if not matched_cls and container_mentions_owner:
                        matched_cls = target_cls_id.split("::", 1)[1]
                    if matched_cls:
                        add_fact_or_test(
                            rel_path, cf.lineno, scope_label, "schema_reflection",
                            f"reflects {schema_owner_kind} `{matched_cls}` fields via `{cf.target_name}(...)`",
                            is_test_helper=is_test_helper,
                            call=cf,
                        )
                for vr in scope.value_refs:
                    if vr.kind == "attr" and vr.name in _SCHEMA_REFL_ATTRS:
                        res_c = graph._resolve_body_name(rel_path, vr.receiver_expr, scope, vr.lineno, loc_aliases)
                        hit = next((r for r in res_c if r in active_classes), None)
                        if not hit:
                            rtypes = graph._resolve_scope_local_type(rel_path, scope, vr.receiver_expr, owner_cls_id, lineno=vr.lineno)
                            hit = next((rcid for rcid, _ in rtypes if rcid in active_classes), None)
                        if hit:
                            add_fact_or_test(
                                rel_path, vr.lineno, scope_label, "schema_reflection",
                                f"reflects {schema_owner_kind} `{hit.split('::', 1)[1]}` via `{vr.receiver_expr}.{vr.name}`",
                                is_test_helper=is_test_helper,
                            )

            # `@pytest.fixture` fallback: if test scope didn't directly call the target, link via fixture that exercises target
            if fixture_map and scope.fixture_params and len(direct_tests) == direct_before_scope:
                for fp in scope.fixture_params:
                    if fp in fixture_map:
                        _, hits_t, fpath, _ = fixture_map[fp]
                        if hits_t:
                            add_fact_or_test(
                                rel_path,
                                scope.start_lineno or 1,
                                scope_label,
                                "calls",
                                f"via @pytest.fixture `{fp}` ({PurePosixPath(fpath).name})",
                                is_test_helper=True,
                            )


    return ambiguous_attr_sites, direct_sites, seen_fact_keys


def _expand_function_callers_2hop(
    graph: SnapshotGraph,
    target: TargetInfo,
    target_func_id: str | None,
    max_hops: int,
    bodies: dict[str, BodyFacts],
    facts: list[EvidenceItem],
    seen_fact_keys: set[tuple[str, int, str, str]],
    direct_tests: list[TestHit],
    test_subsystems_seen: set[tuple[str, int, str]],
) -> set[str]:
    """Bounded 2-hop reverse caller expansion for function targets."""
    # 2-hop reverse caller expansion for function targets (bounded fan-out <= 8)
    # e.g. `_dispatch_event_loop_once` <- `dispatch_event_loop` <- `Scheduler.run_scheduler_process`
    second_hop_hub_classes: set[str] = set()
    if target_func_id and max_hops >= 2:
        hop1_funcs: list[tuple[str, str]] = []
        for f in facts:
            if f.relation in ("calls", "callback_ref") and "." not in f.symbol and f.symbol != "<module>":
                fid = f"{f.path}::{f.symbol}"
                if fid in graph.functions and (f.path, f.symbol) not in hop1_funcs:
                    hop1_funcs.append((f.path, f.symbol))
        if 0 < len(hop1_funcs) <= 8:
            hop2_files: set[str] = set()
            for hp, hfn in hop1_funcs:
                hop2_files.add(hp)
            hop2_files.update(graph.paths_with_tokens([hfn for _, hfn in hop1_funcs]))
            hop2_bodies = graph.snapshot.get_bodies(hop2_files - set(bodies.keys()))
            all_bodies = {**bodies, **hop2_bodies}
            for hp, hfn in hop1_funcs:
                hfid = f"{hp}::{hfn}"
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
                        loc_al2 = {lt.var_name: lt.type_expr for lt in sc2.local_types if lt.origin == "alias"}
                        for cf2 in sc2.calls:
                            if cf2.callee_kind in ("name", "attr"):
                                res2 = graph._resolve_body_name(p2, cf2.target_name, sc2, cf2.lineno, loc_al2)
                                if hfid in res2:
                                    if sc2.owner_class:
                                        second_hop_hub_classes.add(f"{p2}::{sc2.owner_class}")
                                    fkey2 = (p2, cf2.lineno, sc2_lbl, "calls")
                                    if fkey2 not in seen_fact_keys:
                                        seen_fact_keys.add(fkey2)
                                        facts.append(
                                            EvidenceItem(
                                                path=p2,
                                                line=cf2.lineno,
                                                symbol=sc2_lbl,
                                                relation="calls",
                                                status="confirmed",
                                                confidence="fact",
                                                hops=2,
                                                via=hfn,
                                                detail=f"calls `{hfn}(...)` -> `{target.symbol.split('::', 1)[1]}`",
                                            )
                                        )


    return second_hop_hub_classes


def _collect_target_guard_chains(
    graph: SnapshotGraph,
    target: TargetInfo,
    target_cls_id: str | None,
    target_method_name: str | None,
    bodies: dict[str, BodyFacts],
    ctx: dict[str, str],
) -> list[GuardChainItem]:
    """Extract categorized guard predicates from the target symbol's own body."""
    guard_chains: list[GuardChainItem] = []
    # Target-scope categorized guard chains (for `--symbol` dispatch/branch visibility, e.g. I3)
    if target.granularity in ("function", "method") and target.path in bodies:
        t_cls = target_cls_id.split("::", 1)[1] if target_cls_id else None
        t_fn = target_method_name if target.granularity == "method" else target.symbol.split("::", 1)[1]
        t_scope = graph._find_scope(bodies.get(target.path), t_cls, t_fn)
        if t_scope:
            sym_lbl = target.symbol.split("::", 1)[1]
            seen_g: set[tuple[str, int, str, str]] = set()
            for g in t_scope.guards:
                cat = graph.adapter.classify_guard_category(g.expr, g.kind)
                if cat == "other_runtime" and g.kind != "with_lock":
                    continue
                cs = graph.adapter.evaluate_guard_context(g.expr, cat, ctx)
                gk = (target.path, g.lineno, g.kind, g.expr)
                if gk not in seen_g:
                    seen_g.add(gk)
                    guard_chains.append(
                        GuardChainItem(
                            path=target.path,
                            line=g.lineno,
                            symbol=sym_lbl,
                            kind=g.kind,
                            expr=g.expr,
                            category=cat,
                            inheriting=None,
                            context_status=cs,
                        )
                    )


    return guard_chains


def _rollup_and_partition(
    graph: SnapshotGraph,
    target: TargetInfo,
    target_cls_id: str | None,
    target_func_id: str | None,
    active_classes: set[str],
    excluded_classes: set[str],
    blocked_default_callers: set[str],
    closure_classes: set[str],
    alias_names: set[str],
    cand_files: set[str],
    facts: list[EvidenceItem],
    direct_sites: dict[tuple[str, int, str, str], list[CallSite]],
    ambiguous_attr_sites: dict[str, list[CallSite]],
    unresolved: list[UnresolvedItem],
    direct_tests: list[TestHit],
    ctx: dict[str, str],
    max_hops: int,
) -> tuple[list[EvidenceItem], list[EvidenceItem]]:
    """Roll up entrypoints, partition current_context vs external_impact, and scope unresolved items."""
    # Roll up EntryClass entrypoints for active classes (NEVER walking through excluded overrides!)
    blocked_rollup = blocked_default_callers | excluded_classes
    entrypoints_map, truncated_hops = graph._rollup_entrypoints(
        active_classes, blocked_rollup, max_hops=max_hops
    )
    if truncated_hops:
        unresolved.append(
            UnresolvedItem(
                kind="hop_limit",
                path=target.path,
                line=target.line,
                reason=f"Reverse entrypoint rollup hit max_hops={max_hops}; additional callers beyond depth {max_hops} were not expanded.",
            )
        )

    # Attach entrypoints to facts & split into current_context vs external_impact
    facts_current: list[EvidenceItem] = []
    facts_external: list[EvidenceItem] = []

    for it in facts:
        cls_guess = f"{it.path}::{it.symbol.split('.', 1)[0]}"
        eps = entrypoints_map.get(cls_guess, ())
        # Also check if the file itself registers an EntryClass wrapping an active class
        if not eps:
            for ac in active_classes:
                if ac.startswith(f"{it.path}::"):
                    eps = entrypoints_map.get(ac, ())
                    if eps:
                        break
        sites = direct_sites.get((it.path, it.line, it.symbol, it.relation), [])
        enriched = replace(
            it, entrypoints=eps, target_symbol=it.target_symbol or target.symbol,
            call_sites=tuple(dict.fromkeys(sites)),
        )
        if graph.adapter.matches_context(eps, it.path, ctx):
            facts_current.append(enriched)
        else:
            facts_external.append(enriched)

    # Also surface direct EntryClass entrypoints reached via composition (e.g. Qwen3ForCausalLM, qwen3_embedding.Qwen3Model, MiMoForCausalLM)
    existing_syms = {(x.path, x.symbol) for x in facts_current + facts_external}
    for ac, eps in sorted(entrypoints_map.items()):
        for ep_label in eps:
            arch_clean = ep_label.split(" (", 1)[0]
            for reg in graph.arch_to_entries.get(arch_clean, ()):
                key = (reg.reg_path, reg.arch_name)
                if key in existing_syms:
                    continue
                existing_syms.add(key)
                item = EvidenceItem(
                    path=reg.reg_path,
                    line=reg.reg_line,
                    symbol=reg.arch_name,
                    relation="registry_entry",
                    status="confirmed",
                    confidence="fact",
                    detail=f"registered EntryClass reaching `{ac.split('::', 1)[1]}`",
                    entrypoints=(ep_label,),
                    target_symbol=target.symbol,
                )
                if graph.adapter.matches_context((ep_label,), reg.reg_path, ctx):
                    facts_current.append(item)
                else:
                    facts_external.append(item)

    # Surface existing test files that import any active class/alias directly (if not already in direct_tests)
    direct_test_paths = {t.path for t in direct_tests}
    for p in sorted(cand_files):
        subsys = graph.adapter.classify_test_subsystem(p)
        if subsys is None or p in direct_test_paths:
            continue
        decl = graph.snapshot.get_decl(p)
        for imp in decl.imports:
            if imp.kind == "from":
                res = graph.resolve_name_in_module(p, imp.alias)
                if (target_func_id and target_func_id in res) or any(r in active_classes for r in res):
                    direct_tests.append(
                        TestHit(
                            path=p,
                            line=imp.lineno,
                            symbol=imp.alias,
                            relation="import_ref",
                            hops=1,
                            subsystem=subsys,
                            detail=f"imports `{imp.name}`",
                        )
                    )
                    direct_test_paths.add(p)
                    break

    # Scoped unresolved items:
    # 1. Unresolved bases on target/subclasses
    for cid in sorted(closure_classes):
        for bexpr, bline in graph.unresolved_bases.get(cid, ()):
            unresolved.append(
                UnresolvedItem(
                    kind="unresolved_mro",
                    path=cid.split("::", 1)[0],
                    line=bline,
                    reason=f"Dynamic or unresolvable base class `{bexpr}` on `{cid.split('::', 1)[1]}`",
                    raw_expr=bexpr,
                )
            )
    # 2. Dynamic __all__ touched specifically while resolving target/closure symbols
    target_short_names = {c.split("::", 1)[1] for c in closure_classes} | alias_names
    if target_func_id:
        target_short_names.add(target_func_id.split("::", 1)[1])
    for dp, dname in sorted(graph._dynamic_all_touched):
        if dname in target_short_names:
            unresolved.append(
                UnresolvedItem(
                    kind="dynamic_all",
                    path=dp,
                    line=1,
                    reason=f"Module constructs `__all__` dynamically; star-import of `{dname}` is a candidate.",
                )
            )
    # 3. Scoped dynamic EntryClass registrations (only if in candidate files or when target is in model dir)
    for u in graph.registry_unresolved:
        if u.path in cand_files or graph.adapter.is_model_target(target.path, target_cls_id, graph.class_to_entries):
            unresolved.append(u)
    # 4. Aggregated ambiguous unannotated attribute calls (never promoted to fact edges!)
    for ap, sites in sorted(ambiguous_attr_sites.items()):
        sites.sort(key=lambda site: (site.line, site.col_offset))
        unresolved.append(
            UnresolvedItem(
                kind="ambiguous_call",
                path=ap,
                line=sites[0].line,
                reason=f"receiver unresolved for `{target.symbol}`.",
                count=len(sites),
                call_sites=tuple(sites),
            )
        )

    # Sort direct tests: schema_reflection > direct_call > file_direct_via_helper > subclass_ref > import_ref > mock_spec_ref
    # Primary `test` subsystem ranks ahead of subpackage tests on equal relation.
    rank_map = {
        "schema_reflection": 0,
        "direct_call": 1,
        "file_direct_via_helper": 2,
        "subclass_ref": 3,
        "import_ref": 4,
        "mock_spec_ref": 5,
    }
    direct_tests.sort(
        key=lambda t: (
            rank_map.get(t.relation, 9),
            0 if t.subsystem == "test" else 1,
            t.hops,
            t.path,
            t.line,
        )
    )


    return facts_current, facts_external


def _collect_indirect_test_hubs(
    graph: SnapshotGraph,
    target: TargetInfo,
    target_cls_id: str | None,
    target_func_id: str | None,
    second_hop_hub_classes: set[str],
    facts_current: list[EvidenceItem],
    facts_external: list[EvidenceItem],
    direct_tests: list[TestHit],
) -> list[dict[str, Any]]:
    """Group indirect existing tests by public hub class (strictly below direct_tests)."""
    indirect_test_hubs: list[dict[str, Any]] = []
    direct_test_paths = {t.path for t in direct_tests}
    # Hub-grouped indirect existing tests (strictly separate from & ranked below direct_tests!)
    hub_specs: list[tuple[str, str, str]] = []  # (hub_path, hub_short_name, hub_label)
    seen_hubs: set[tuple[str, str]] = set()

    def add_hub(hpath: str, hname: str) -> None:
        if not hname or hname.startswith("_") or graph._is_test_path(hpath) is not None:
            return
        hk = (hpath, hname)
        if hk not in seen_hubs:
            seen_hubs.add(hk)
            hub_specs.append((hpath, hname, f"{PurePosixPath(hpath).stem}.{hname}"))

    # 1. Public classes reached via 2-hop callers (e.g., Scheduler for _dispatch_event_loop_once)
    for hcid in sorted(second_hop_hub_classes):
        hp, hc = hcid.split("::", 1)
        add_hub(hp, hc)
    # 2. Public parameter-annotated hub classes of a function target (e.g., `scheduler: Scheduler`)
    if target_func_id and target_func_id in graph.functions:
        fnode = graph.functions[target_func_id]
        for _, pexpr in fnode.decl.params_annotations:
            for rcid in graph.resolve_name_in_module(fnode.path, pexpr):
                if rcid in graph.classes:
                    hp, hc = rcid.split("::", 1)
                    add_hub(hp, hc)
    # 3. Direct 1-hop/2-hop public production callers
    for ev in facts_current + facts_external:
        if ev.relation in ("calls", "callback_ref", "constructs"):
            root_sym = ev.symbol.split(".", 1)[0]
            add_hub(ev.path, root_sym)
    # 4. Target's own public class if querying a private/internal method
    if target_cls_id and target_cls_id in graph.classes:
        tp, tc = target_cls_id.split("::", 1)
        add_hub(tp, tc)

    indirect_seen_paths = set(direct_test_paths)
    for hpath, hname, hlabel in hub_specs[:6]:
        hmod = graph.path_to_mod.get(hpath, "")
        if not hmod:
            continue
        cand_test_files = (
            graph.reverse_module_importers.get(hmod, set())
            | graph.reverse_module_importers.get(f"{hmod}.{hname}", set())
        )
        matched_paths: list[str] = []
        sub_counts: dict[str, int] = defaultdict(int)
        for tp in sorted(cand_test_files):
            if tp in indirect_seen_paths:
                continue
            subsys = graph._is_test_path(tp)
            if subsys is None:
                continue
            if hname not in graph.snapshot.get_tokens(tp):
                continue
            matched_paths.append(tp)
            sub_counts[subsys] += 1
        if matched_paths:
            # Sort primary `test/` samples before subpackage tests
            matched_paths.sort(key=lambda p: (0 if graph._is_test_path(p) == "test" else 1, p))
            indirect_test_hubs.append(
                {
                    "hub": hlabel,
                    "count": len(matched_paths),
                    "subsystems": dict(sorted(sub_counts.items())),
                    "samples": matched_paths[:5],
                }
            )
            indirect_seen_paths.update(matched_paths)


    return indirect_test_hubs


def analyze_symbol_impact(
    graph: SnapshotGraph,
    symbol_spec: str,
    context: dict[str, str] | None = None,
    max_hops: int = 4,
    exhaustive: bool = False,
) -> ImpactReport:
    """Run offline demand-driven reverse impact analysis for a single symbol."""
    t0 = time.monotonic()
    ctx = context or {}
    target = graph.resolve_target_spec(symbol_spec)
    graph._dynamic_all_touched.clear()

    facts: list[EvidenceItem] = []
    excluded: list[EvidenceItem] = []
    inferred: list[EvidenceItem] = []
    guard_chains: list[GuardChainItem] = []
    unresolved: list[UnresolvedItem] = []
    direct_tests: list[TestHit] = []
    indirect_test_hubs: list[dict[str, Any]] = []
    test_subsystems_seen: set[tuple[str, int, str]] = set()

    target_cls_id: str | None = None
    target_method_name: str | None = None
    target_attr_name: str | None = None
    target_func_id: str | None = None

    if target.granularity == "method":
        cls_part, meth_part = target.symbol.split("::", 1)[1].split(".", 1)
        target_cls_id = f"{target.path}::{cls_part}"
        target_method_name = meth_part.split("#", 1)[0]
    elif target.granularity == "class_attr":
        cls_part, attr_part = target.symbol.split("::", 1)[1].split(".", 1)
        target_cls_id = f"{target.path}::{cls_part}"
        target_attr_name = attr_part
    elif target.granularity == "class":
        target_cls_id = target.symbol
    elif target.granularity == "function":
        target_func_id = target.symbol

    # Collect closure classes & aliases
    closure_classes: set[str] = set()
    alias_records: list[tuple[str, str, int]] = []
    alias_names: set[str] = set()

    if target_cls_id:
        closure_classes.add(target_cls_id)
        closure_classes.update(graph.get_transitive_subclasses(target_cls_id))
        alias_records = graph._collect_aliases_of_symbol(target_cls_id)
        for ap, aname, aline in alias_records:
            alias_names.add(aname)
            facts.append(
                EvidenceItem(
                    path=ap,
                    line=aline,
                    symbol=aname,
                    relation="alias",
                    status="confirmed",
                    confidence="fact",
                    detail=f"alias of {target_cls_id.split('::', 1)[1]}",
                )
            )
    elif target_func_id:
        alias_records = graph._collect_aliases_of_symbol(target_func_id)
        for ap, aname, aline in alias_records:
            alias_names.add(aname)
            facts.append(
                EvidenceItem(
                    path=ap,
                    line=aline,
                    symbol=aname,
                    relation="alias",
                    status="confirmed",
                    confidence="fact",
                    detail=f"alias of {target_func_id.split('::', 1)[1]}",
                )
            )

    # Phase 2: demand-load BodyFacts ONLY for sound candidate files
    cand_files = graph._sound_candidate_files(target, closure_classes, alias_names, exhaustive)
    bodies = graph.snapshot.get_bodies(cand_files)


    active_classes, excluded_classes, blocked_default_callers = _classify_class_hierarchy(
        graph,
        target_cls_id,
        target_method_name,
        target_attr_name,
        bodies,
        facts,
        excluded,
        direct_tests,
        test_subsystems_seen,
    )

    ambiguous_attr_sites, direct_sites, seen_fact_keys = _scan_candidate_bodies(
        graph,
        target,
        target_cls_id,
        target_method_name,
        target_attr_name,
        target_func_id,
        active_classes,
        cand_files,
        bodies,
        facts,
        unresolved,
        direct_tests,
        test_subsystems_seen,
    )

    second_hop_hub_classes = _expand_function_callers_2hop(
        graph,
        target,
        target_func_id,
        max_hops,
        bodies,
        facts,
        seen_fact_keys,
        direct_tests,
        test_subsystems_seen,
    )

    guard_chains = _collect_target_guard_chains(
        graph, target, target_cls_id, target_method_name, bodies, ctx
    )

    facts_current, facts_external = _rollup_and_partition(
        graph,
        target,
        target_cls_id,
        target_func_id,
        active_classes,
        excluded_classes,
        blocked_default_callers,
        closure_classes,
        alias_names,
        cand_files,
        facts,
        direct_sites,
        ambiguous_attr_sites,
        unresolved,
        direct_tests,
        ctx,
        max_hops,
    )

    indirect_test_hubs = _collect_indirect_test_hubs(
        graph,
        target,
        target_cls_id,
        target_func_id,
        second_hop_hub_classes,
        facts_current,
        facts_external,
        direct_tests,
    )

    # Deduplicate unresolved
    dedup_u: list[UnresolvedItem] = []
    seen_u: set[tuple[str, str, int, str]] = set()
    for u in unresolved:
        uk = (u.kind, u.path, u.line, u.reason)
        if uk not in seen_u:
            seen_u.add(uk)
            dedup_u.append(u)

    query_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return ImpactReport(
        repo={
            "path": str(graph.snapshot.repo),
            "rev": graph.snapshot.resolved_sha,
            "dirty": graph.snapshot.dirty,
            "adapter": graph.adapter.name,
            "runtime_gate_regex": graph.adapter.runtime_gate_pattern().pattern,
        },
        query={
            "mode": "symbol",
            "target": symbol_spec,
            "context": ctx,
            "max_hops": max_hops,
            "exhaustive": exhaustive,
        },
        targets=[target],
        facts_current_context=facts_current,
        facts_external=facts_external,
        excluded_overrides=excluded,
        inferred=inferred,
        guard_chains=guard_chains,
        unresolved=dedup_u,
        tests_direct=direct_tests,
        tests_indirect_grouped=indirect_test_hubs,
        stats={
            "total_py_files": graph.snapshot.stats.total_py_files,
            "unique_blobs": graph.snapshot.stats.unique_blobs,
            "cache_hits": graph.snapshot.stats.cache_hits,
            "cache_misses": graph.snapshot.stats.cache_misses,
            "candidate_body_files": len(cand_files),
            "snapshot_load_ms": graph.snapshot.stats.load_ms,
            "phase1_graph_ms": graph.phase1_ms,
            "query_ms": query_ms,
        },
    )
