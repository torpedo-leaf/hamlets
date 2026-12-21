"""Override and inheritance classification for Impact analysis."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from hamlets.core.graph_primitives import symbol_name
from hamlets.schema import EvidenceItem

if TYPE_CHECKING:
    from hamlets.core.impact import ImpactRun


def _classify_method_subclasses(run: ImpactRun) -> None:
    graph = run.graph
    target_cls_id = run.target_cls_id
    target_method_name = run.target_method_name
    assert target_cls_id is not None and target_method_name is not None

    run.active_classes.add(target_cls_id)
    subclasses = sorted(graph.get_transitive_subclasses(target_cls_id))
    direct_override_status: dict[str, str] = {}
    target_short = symbol_name(target_cls_id)

    for sub_cid in subclasses:
        snode = graph.classes[sub_cid]
        sub_test_sys = graph._is_test_path(snode.path)
        if sub_test_sys is not None:
            # Keep test doubles physically out of production Facts & Excluded Overrides!
            run.excluded_classes.add(sub_cid)
            run.record_test_subclass(
                snode.path,
                snode.decl.lineno,
                snode.decl.name,
                sub_test_sys,
                target_cls_id,
            )
            direct_override_status[sub_cid] = "test_double"
            continue

        rebinds = graph.rebind_targets.get((sub_cid, target_method_name), [])
        if rebinds:
            chain, rb_line = rebinds[0]
            direct_override_status[sub_cid] = "rebinds_method"
            run.excluded_classes.add(sub_cid)
            run.excluded.append(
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

        sub_body = run.bodies.get(snode.path)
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
                    next_provider = graph._next_method_provider(
                        mro, sub_cid, target_method_name
                    )
                    if next_provider == target_cls_id:
                        calls_target_via_super = True
                else:
                    anchor_cids = graph._resolve_body_name(
                        snode.path, sc.anchor_expr, scope, sc.lineno
                    )
                    matched_anchor = next((a for a in anchor_cids if a in mro), None)
                    if matched_anchor:
                        next_provider = graph._next_method_provider(
                            mro, matched_anchor, target_method_name
                        )
                        if next_provider == target_cls_id:
                            calls_target_via_super = True
                        else:
                            skips_target_anchor = sc.anchor_expr

            if not calls_target_via_super:
                for cf in scope.calls:
                    if cf.callee_kind == "attr" and cf.attr_name == target_method_name:
                        rtargets = graph._resolve_body_name(
                            snode.path, cf.receiver_expr, scope, cf.lineno
                        )
                        if target_cls_id in rtargets:
                            calls_target_via_super = True
                            super_line = cf.lineno

        if calls_target_via_super:
            direct_override_status[sub_cid] = "overrides_with_super"
            run.active_classes.add(sub_cid)
            run.facts.append(
                EvidenceItem(
                    path=snode.path,
                    line=super_line,
                    symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                    relation="overrides_with_super",
                    status="confirmed",
                    confidence="fact",
                    detail=f"invokes super().{target_method_name}() -> {target_short}",
                )
            )
        elif skips_target_anchor is not None:
            direct_override_status[sub_cid] = "overrides_skipping_target"
            run.excluded_classes.add(sub_cid)
            run.excluded.append(
                EvidenceItem(
                    path=snode.path,
                    line=super_line,
                    symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                    relation="overrides_skipping_target",
                    status="excluded",
                    confidence="fact",
                    detail=f"2-arg super({skips_target_anchor}, self).{target_method_name}() skips {target_short}",
                )
            )
        else:
            direct_override_status[sub_cid] = "overrides_without_super"
            run.excluded_classes.add(sub_cid)
            run.excluded.append(
                EvidenceItem(
                    path=snode.path,
                    line=mdecl.start_lineno,
                    symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                    relation="overrides_without_super",
                    status="excluded",
                    confidence="fact",
                    detail=f"overrides `{target_method_name}` without calling {target_short}.{target_method_name}",
                )
            )

    # Second pass: classify subclasses that do NOT override target_method_name
    for sub_cid in subclasses:
        if sub_cid in direct_override_status:
            continue
        snode = graph.classes[sub_cid]
        mro = graph.get_mro(sub_cid)
        blocked_by: str | None = None
        for anc in mro[1:]:
            if anc == target_cls_id:
                break
            st = direct_override_status.get(anc)
            if st in (
                "overrides_without_super",
                "overrides_skipping_target",
                "rebinds_method",
            ):
                blocked_by = anc
                break
        if blocked_by:
            run.excluded_classes.add(sub_cid)
            run.excluded.append(
                EvidenceItem(
                    path=snode.path,
                    line=snode.decl.lineno,
                    symbol=snode.decl.name,
                    relation="excluded_via_intermediate_override",
                    status="excluded",
                    confidence="fact",
                    detail=f"inherits `{target_method_name}` from {symbol_name(blocked_by)} (not {target_short})",
                )
            )
        else:
            run.active_classes.add(sub_cid)
            hop_n = mro.index(target_cls_id) if target_cls_id in mro else 1
            run.facts.append(
                EvidenceItem(
                    path=snode.path,
                    line=snode.decl.lineno,
                    symbol=snode.decl.name,
                    relation="inherits_unmodified",
                    status="confirmed",
                    confidence="fact",
                    hops=hop_n,
                    detail=f"inherits {target_short}.{target_method_name} unmodified ({hop_n}-hop MRO)",
                )
            )


def _classify_class_attr_subclasses(run: ImpactRun) -> None:
    graph = run.graph
    target_cls_id = run.target_cls_id
    target_attr_name = run.target_attr_name
    assert target_cls_id is not None and target_attr_name is not None

    run.active_classes.add(target_cls_id)
    target_short = symbol_name(target_cls_id)
    for sub_cid in sorted(graph.get_transitive_subclasses(target_cls_id)):
        snode = graph.classes[sub_cid]
        sub_test_sys = graph._is_test_path(snode.path)
        if sub_test_sys is not None:
            run.record_test_subclass(
                snode.path,
                snode.decl.lineno,
                snode.decl.name,
                sub_test_sys,
                target_cls_id,
            )
            continue
        run.active_classes.add(sub_cid)
        redecl = next(
            (a for a in snode.decl.class_attrs if a.name == target_attr_name), None
        )
        if redecl:
            run.facts.append(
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
            run.facts.append(
                EvidenceItem(
                    path=snode.path,
                    line=snode.decl.lineno,
                    symbol=snode.decl.name,
                    relation="inherits_unmodified",
                    status="confirmed",
                    confidence="fact",
                    detail=f"subclass of {target_short} (inherits class attr unless vars()-checked)",
                )
            )


def _classify_class_subclasses(run: ImpactRun) -> None:
    graph = run.graph
    target_cls_id = run.target_cls_id
    assert target_cls_id is not None

    run.active_classes.add(target_cls_id)
    target_short = symbol_name(target_cls_id)
    for sub_cid in sorted(graph.get_transitive_subclasses(target_cls_id)):
        snode = graph.classes[sub_cid]
        sub_test_sys = graph._is_test_path(snode.path)
        if sub_test_sys is not None:
            run.record_test_subclass(
                snode.path,
                snode.decl.lineno,
                snode.decl.name,
                sub_test_sys,
                target_cls_id,
            )
            continue
        run.active_classes.add(sub_cid)
        run.facts.append(
            EvidenceItem(
                path=snode.path,
                line=snode.decl.lineno,
                symbol=snode.decl.name,
                relation="inherits_unmodified",
                status="confirmed",
                confidence="fact",
                detail=f"subclass of {target_short}",
            )
        )

    # Default class parameter references + explicit keyword override blocking
    default_param_hosts: dict[str, set[str]] = defaultdict(set)
    for cid, cnode in graph.classes.items():
        for m in cnode.decl.methods:
            if m.name != "__init__":
                continue
            for pname, pexpr in m.default_class_args:
                res = graph.resolve_name_in_module(cnode.path, pexpr)
                if any(r in run.active_classes for r in res):
                    default_param_hosts[cid].add(pname)
                    run.facts.append(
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
    for host_cid, param_names in default_param_hosts.items():
        for sub_cid in graph.get_transitive_subclasses(host_cid):
            snode = graph.classes[sub_cid]
            sbody = run.bodies.get(snode.path)
            init_scope = graph._find_scope(sbody, snode.decl.name, "__init__")
            if not init_scope:
                continue
            for sc in init_scope.super_calls:
                if sc.method_name == "__init__" and any(
                    kw in param_names for kw in sc.kwargs_passed
                ):
                    run.blocked_default_callers.add(sub_cid)
                    run.excluded.append(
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


def _classify_class_hierarchy(run: ImpactRun) -> None:
    """Classify MRO subclasses (6-state override/skip/rebind) and default class parameter overrides."""
    if run.target_cls_id and run.target_method_name:
        _classify_method_subclasses(run)
    elif run.target_cls_id and run.target_attr_name:
        _classify_class_attr_subclasses(run)
    elif run.target_cls_id:
        _classify_class_subclasses(run)
