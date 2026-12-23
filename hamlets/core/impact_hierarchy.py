"""Override and inheritance classification for Impact analysis."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from hamlets.core.graph_primitives import symbol_name
from hamlets.schema import EvidenceItem

if TYPE_CHECKING:
    from hamlets.core.facts import BodyFacts
    from hamlets.core.impact import ImpactRun


@dataclass(frozen=True, slots=True)
class _SuperReachResult:
    reached: bool
    hops: int = 0
    via_cids: tuple[str, ...] = ()
    first_call_line: int = 0
    first_call_kind: str = "super"  # "super" | "direct_base"
    skips_target_anchor: str | None = None
    stopped_at_cid: str | None = None


def _get_body(run: ImpactRun, rel_path: str) -> BodyFacts | None:
    body = run.bodies.get(rel_path)
    if body is None:
        loaded = run.graph.snapshot.get_bodies({rel_path})
        body = loaded.get(rel_path)
        if body is not None:
            run.bodies[rel_path] = body
    return body


def _trace_mro_reachability(
    run: ImpactRun,
    mro: tuple[str, ...],
    start_cid: str,
    target_cls_id: str,
    target_method_name: str,
) -> _SuperReachResult:
    """Propagate super()/direct-base reachability from `start_cid` along receiver `mro`.

    Uses shortest-hop BFS over provider classes so direct (1-hop) and indirect
    (multi-hop) chains remain distinct and cyclic bases cannot loop.
    """
    graph = run.graph
    target_mro_idx = mro.index(target_cls_id) if target_cls_id in mro else -1

    def outgoing(
        cur_cid: str, *, record_skip: bool
    ) -> tuple[list[tuple[str, int, str]], tuple[str, int] | None]:
        cnode = graph.classes.get(cur_cid)
        mdecl = graph.class_defines_method(cur_cid, target_method_name)
        if not cnode or not mdecl:
            return [], None
        scope = graph._find_scope(
            _get_body(run, cnode.path), cnode.decl.name, mdecl.symbol_key
        )
        if not scope:
            return [], None

        edges: list[tuple[str, int, str]] = []
        skip_anchor: tuple[str, int] | None = None

        for sc in scope.super_calls:
            if sc.method_name != target_method_name:
                continue
            if sc.anchor_expr is None:
                nxt = graph._next_method_provider(mro, cur_cid, target_method_name)
                if nxt is not None:
                    edges.append((nxt, sc.lineno, "super"))
            else:
                anchor_cids = graph._resolve_body_name(
                    cnode.path, sc.anchor_expr, scope, sc.lineno
                )
                matched_anchor = next((a for a in anchor_cids if a in mro), None)
                if matched_anchor is not None:
                    nxt = graph._next_method_provider(
                        mro, matched_anchor, target_method_name
                    )
                    if nxt is not None:
                        edges.append((nxt, sc.lineno, "super"))
                    if (
                        record_skip
                        and skip_anchor is None
                        and target_mro_idx >= 0
                        and mro.index(matched_anchor) >= target_mro_idx
                    ):
                        skip_anchor = (sc.anchor_expr, sc.lineno)

        for cf in scope.calls:
            if cf.callee_kind != "attr" or cf.attr_name != target_method_name:
                continue
            rtargets = graph._resolve_body_name(
                cnode.path, cf.receiver_expr, scope, cf.lineno
            )
            for rt in rtargets:
                if rt == target_cls_id:
                    edges.append((rt, cf.lineno, "direct_base"))
                elif rt in mro and rt != cur_cid:
                    provider = (
                        rt
                        if graph.class_defines_method(rt, target_method_name)
                        is not None
                        else graph._next_method_provider(
                            graph.get_mro(rt), rt, target_method_name
                        )
                    )
                    if provider is not None:
                        edges.append((provider, cf.lineno, "direct_base"))

        return edges, skip_anchor

    start_edges, start_skip = outgoing(start_cid, record_skip=True)
    for nxt, line, kind in start_edges:
        if nxt == target_cls_id:
            return _SuperReachResult(
                reached=True,
                hops=1,
                via_cids=(),
                first_call_line=line,
                first_call_kind=kind,
            )

    visited: set[str] = {start_cid}
    q: deque[tuple[str, tuple[str, ...], int, str]] = deque()
    for nxt, line, kind in start_edges:
        if nxt not in visited:
            visited.add(nxt)
            q.append((nxt, (), line, kind))

    stopped_at: str | None = start_cid if not start_edges else None
    while q:
        cur_cid, via_cids, first_line, first_kind = q.popleft()
        nxt_edges, _ = outgoing(cur_cid, record_skip=False)
        if not nxt_edges and stopped_at is None:
            stopped_at = cur_cid
        for nxt, _ln, _k in nxt_edges:
            if nxt == target_cls_id:
                return _SuperReachResult(
                    reached=True,
                    hops=len(via_cids) + 2,
                    via_cids=(*via_cids, cur_cid),
                    first_call_line=first_line,
                    first_call_kind=first_kind,
                )
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, (*via_cids, cur_cid), first_line, first_kind))

    return _SuperReachResult(
        reached=False,
        first_call_line=start_skip[1] if start_skip else 0,
        skips_target_anchor=start_skip[0] if start_skip else None,
        stopped_at_cid=stopped_at,
    )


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
                    confidence="static_only",
                    detail=f"instance attribute rebound to `{chain}` in __init__",
                )
            )
            continue

        mdecl = graph.class_defines_method(sub_cid, target_method_name)
        if not mdecl:
            continue

        mro = graph.get_mro(sub_cid)
        reach = _trace_mro_reachability(
            run, mro, sub_cid, target_cls_id, target_method_name
        )
        super_line = reach.first_call_line or mdecl.lineno

        if reach.reached:
            direct_override_status[sub_cid] = "overrides_with_super"
            run.active_classes.add(sub_cid)
            via_str = " -> ".join(symbol_name(c) for c in reach.via_cids)
            if reach.hops == 1:
                detail = (
                    f"invokes super().{target_method_name}() -> {target_short}"
                    if reach.first_call_kind == "super"
                    else f"invokes {target_short}.{target_method_name}()"
                )
            elif reach.first_call_kind == "super":
                detail = f"invokes super().{target_method_name}() -> {via_str} -> {target_short} (indirect)"
            else:
                tail_via = " -> ".join(symbol_name(c) for c in reach.via_cids[1:])
                hop_chain = (
                    f"{tail_via} -> {target_short}" if tail_via else target_short
                )
                detail = (
                    f"invokes {symbol_name(reach.via_cids[0])}.{target_method_name}() "
                    f"-> {hop_chain} (indirect)"
                )
            run.facts.append(
                EvidenceItem(
                    path=snode.path,
                    line=super_line,
                    symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                    relation="overrides_with_super",
                    status="confirmed",
                    confidence="fact",
                    hops=reach.hops,
                    via=via_str,
                    detail=detail,
                )
            )
        elif reach.skips_target_anchor is not None:
            direct_override_status[sub_cid] = "overrides_skipping_target"
            run.excluded_classes.add(sub_cid)
            run.excluded.append(
                EvidenceItem(
                    path=snode.path,
                    line=super_line,
                    symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                    relation="overrides_skipping_target",
                    status="excluded",
                    confidence="static_only",
                    detail=f"2-arg super({reach.skips_target_anchor}, self).{target_method_name}() skips {target_short}",
                )
            )
        else:
            direct_override_status[sub_cid] = "overrides_without_super"
            run.excluded_classes.add(sub_cid)
            if reach.stopped_at_cid and reach.stopped_at_cid != sub_cid:
                detail = (
                    f"static delegation stops at {symbol_name(reach.stopped_at_cid)} "
                    f"(no static call to {target_short}.{target_method_name})"
                )
            else:
                detail = (
                    f"overrides `{target_method_name}` "
                    f"(no static super() or base call to {target_short}.{target_method_name})"
                )
            run.excluded.append(
                EvidenceItem(
                    path=snode.path,
                    line=mdecl.start_lineno,
                    symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                    relation="overrides_without_super",
                    status="excluded",
                    confidence="static_only",
                    detail=detail,
                )
            )

    # Second pass: classify subclasses that do NOT override target_method_name
    for sub_cid in subclasses:
        if sub_cid in direct_override_status:
            continue
        snode = graph.classes[sub_cid]
        mro = graph.get_mro(sub_cid)
        rebind_blocker: str | None = None
        for anc in mro[1:]:
            if anc == target_cls_id:
                break
            if direct_override_status.get(anc) == "rebinds_method":
                rebind_blocker = anc
                break
        if rebind_blocker:
            run.excluded_classes.add(sub_cid)
            run.excluded.append(
                EvidenceItem(
                    path=snode.path,
                    line=snode.decl.lineno,
                    symbol=snode.decl.name,
                    relation="excluded_via_intermediate_override",
                    status="excluded",
                    confidence="static_only",
                    detail=f"inherits `{target_method_name}` from {symbol_name(rebind_blocker)} (no static call to {target_short})",
                )
            )
            continue

        first_provider = graph._next_method_provider(mro, sub_cid, target_method_name)
        if first_provider is None or first_provider == target_cls_id:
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
            continue

        reach = _trace_mro_reachability(
            run, mro, first_provider, target_cls_id, target_method_name
        )
        if reach.reached:
            run.active_classes.add(sub_cid)
            via_chain = (first_provider, *reach.via_cids)
            via_str = " -> ".join(symbol_name(c) for c in via_chain)
            hop_n = (
                mro.index(target_cls_id) if target_cls_id in mro else len(via_chain) + 1
            )
            run.facts.append(
                EvidenceItem(
                    path=snode.path,
                    line=snode.decl.lineno,
                    symbol=snode.decl.name,
                    relation="inherits_unmodified",
                    status="confirmed",
                    confidence="fact",
                    hops=hop_n,
                    via=via_str,
                    detail=f"inherits {symbol_name(first_provider)}.{target_method_name} -> {target_short}.{target_method_name} via {via_str}",
                )
            )
        else:
            blocker = reach.stopped_at_cid or first_provider
            run.excluded_classes.add(sub_cid)
            detail = (
                f"inherits `{target_method_name}` from {symbol_name(first_provider)} "
                f"(static chain stops at {symbol_name(blocker)}, no static call to {target_short})"
                if blocker != first_provider
                else f"inherits `{target_method_name}` from {symbol_name(first_provider)} (no static call to {target_short})"
            )
            run.excluded.append(
                EvidenceItem(
                    path=snode.path,
                    line=snode.decl.lineno,
                    symbol=snode.decl.name,
                    relation="excluded_via_intermediate_override",
                    status="excluded",
                    confidence="static_only",
                    detail=detail,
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
                            confidence="static_only",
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
