"""Post-scan Impact analysis: guard chains, entrypoint rollup, partitioning, and indirect test hubs."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import replace
from heapq import nsmallest
from itertools import islice
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from hamlets.core.graph_primitives import (
    make_symbol_id,
    split_symbol_id,
    symbol_name,
    symbol_path,
)
from hamlets.schema import (
    EvidenceItem,
    GuardChainItem,
    TestHit,
    UnresolvedItem,
    _IndirectTestGroups,
)

if TYPE_CHECKING:
    from hamlets.core.graph import SnapshotGraph
    from hamlets.core.impact import ImpactRun


def _collect_target_guard_chains(run: ImpactRun) -> None:
    """Extract categorized guard predicates from the target symbol's own body."""
    target = run.target
    if (
        target.granularity not in ("function", "method")
        or target.path not in run.bodies
    ):
        return
    t_cls = symbol_name(run.target_cls_id) if run.target_cls_id else None
    t_fn = (
        run.target_method_name
        if target.granularity == "method"
        else symbol_name(target.symbol)
    )
    if t_fn is None:
        return
    t_scope = run.graph._find_scope(run.bodies.get(target.path), t_cls, t_fn)
    if not t_scope:
        return
    sym_lbl = symbol_name(target.symbol)
    seen_g: set[tuple[str, int, str, str]] = set()
    for g in t_scope.guards:
        cat = run.graph.adapter.classify_guard_category(g.expr, g.kind)
        if cat == "other_runtime" and g.kind != "with_lock":
            continue
        cs = run.graph.adapter.evaluate_guard_context(g.expr, cat, run.ctx)
        gk = (target.path, g.lineno, g.kind, g.expr)
        if gk not in seen_g:
            seen_g.add(gk)
            run.guard_chains.append(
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


def _rollup_entrypoints(
    graph: SnapshotGraph,
    seed_classes: set[str],
    blocked_default_arg_callers: set[str],
    max_hops: int = 4,
) -> tuple[dict[str, tuple[str, ...]], bool]:
    """Walk reverse composition/inheritance/registry edges from seed_classes to registered entrypoint names."""
    if not graph.class_to_entries:
        return {}, False

    rev_compose = graph.get_rev_compose()
    result: dict[str, tuple[str, ...]] = {}
    truncated_any = False

    for start in seed_classes:
        eps: list[str] = []
        visited: set[str] = {start}
        q: deque[tuple[str, int]] = deque([(start, 0)])
        while q:
            cur, depth = q.popleft()
            cur_path = symbol_path(cur)
            for entry in graph.class_to_entries.get(cur, ()):
                label = entry.arch_name
                if (
                    entry.reg_path != cur_path
                    or len(graph.arch_to_entries.get(entry.arch_name, ())) > 1
                ):
                    label = f"{entry.arch_name} ({PurePosixPath(entry.reg_path).name})"
                if label not in eps:
                    eps.append(label)
            if depth >= max_hops:
                truncated_any = True
                continue
            for nxt in rev_compose.get(cur, ()):
                if nxt in blocked_default_arg_callers:
                    continue
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, depth + 1))
            for sub in graph.reverse_subclasses_direct.get(cur, ()):
                if sub in blocked_default_arg_callers:
                    continue
                if sub not in visited:
                    visited.add(sub)
                    q.append((sub, depth + 1))
        if eps:
            result[start] = tuple(eps)

    return result, truncated_any


def _rollup_and_partition(
    run: ImpactRun,
) -> tuple[list[EvidenceItem], list[EvidenceItem]]:
    """Roll up entrypoints, partition current_context vs external_impact, and scope unresolved items."""
    graph = run.graph
    target = run.target

    blocked_rollup = run.blocked_default_callers | run.excluded_classes
    entrypoints_map, truncated_hops = _rollup_entrypoints(
        graph, run.active_classes, blocked_rollup, max_hops=run.max_hops
    )
    if truncated_hops:
        run.unresolved.append(
            UnresolvedItem(
                kind="hop_limit",
                target_symbol=target.symbol,
                path=target.path,
                line=target.line,
                reason=f"Reverse entrypoint rollup hit max_hops={run.max_hops}; additional callers beyond depth {run.max_hops} were not expanded.",
            )
        )

    facts_current: list[EvidenceItem] = []
    facts_external: list[EvidenceItem] = []

    for it in run.facts:
        cls_guess = make_symbol_id(it.path, it.symbol.split(".", 1)[0])
        eps = entrypoints_map.get(cls_guess, ())
        if not eps:
            for ac in run.active_classes:
                if symbol_path(ac) == it.path:
                    eps = entrypoints_map.get(ac, ())
                    if eps:
                        break
        sites = run.direct_sites.get((it.path, it.line, it.symbol, it.relation), [])
        enriched = replace(
            it,
            entrypoints=eps,
            target_symbol=it.target_symbol or target.symbol,
            call_sites=tuple(dict.fromkeys(sites)),
        )
        if graph.adapter.matches_context(eps, it.path, run.ctx):
            facts_current.append(enriched)
        else:
            facts_external.append(enriched)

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
                    detail=f"registered entrypoint reaching `{symbol_name(ac)}`",
                    entrypoints=(ep_label,),
                    target_symbol=target.symbol,
                )
                if graph.adapter.matches_context((ep_label,), reg.reg_path, run.ctx):
                    facts_current.append(item)
                else:
                    facts_external.append(item)

    direct_test_paths = {t.path for t in run.direct_tests}
    for p in sorted(run.cand_files):
        subsys = graph.adapter.classify_test_subsystem(p)
        if subsys is None or p in direct_test_paths:
            continue
        decl = graph.snapshot.get_decl(p)
        for imp in decl.imports:
            if imp.kind == "from":
                res = graph.resolve_name_in_module(p, imp.alias)
                if (run.target_func_id and run.target_func_id in res) or any(
                    r in run.active_classes for r in res
                ):
                    run.direct_tests.append(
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

    _collect_scoped_unresolved(run)

    rank_map = {
        "schema_reflection": 0,
        "direct_call": 1,
        "file_direct_via_helper": 2,
        "subclass_ref": 3,
        "import_ref": 4,
        "mock_spec_ref": 5,
    }
    run.direct_tests.sort(
        key=lambda t: (
            rank_map.get(t.relation, 9),
            0 if t.subsystem == "test" else 1,
            t.hops,
            t.path,
            t.line,
        )
    )

    return facts_current, facts_external


def _collect_scoped_unresolved(run: ImpactRun) -> None:
    graph = run.graph
    target = run.target

    # Scan-time dispatch and reflection gaps belong to this target; file parse
    # failures and registry diagnostics remain shared across symbol queries.
    for i, item in enumerate(run.unresolved):
        if item.kind in ("dynamic_dispatch", "ambiguous_call"):
            run.unresolved[i] = replace(item, target_symbol=target.symbol)

    for cid in sorted(run.closure_classes):
        cpath, cname = split_symbol_id(cid)
        for bexpr, bline in graph.unresolved_bases.get(cid, ()):
            run.unresolved.append(
                UnresolvedItem(
                    kind="unresolved_mro",
                    target_symbol=target.symbol,
                    path=cpath,
                    line=bline,
                    reason=f"Dynamic or unresolvable base class `{bexpr}` on `{cname}`",
                    raw_expr=bexpr,
                )
            )

    target_short_names = {symbol_name(c) for c in run.closure_classes} | run.alias_names
    if run.target_func_id:
        target_short_names.add(symbol_name(run.target_func_id))
    for dp, dname in sorted(graph._dynamic_all_touched):
        if dname in target_short_names:
            run.unresolved.append(
                UnresolvedItem(
                    kind="dynamic_all",
                    target_symbol=target.symbol,
                    path=dp,
                    line=1,
                    reason=f"Module constructs `__all__` dynamically; star-import of `{dname}` is a candidate.",
                )
            )

    for u in graph.registry_unresolved:
        if u.path in run.cand_files or graph.adapter.is_model_target(
            target.path, run.target_cls_id, graph.class_to_entries
        ):
            run.unresolved.append(u)

    for ap, sites in sorted(run.ambiguous_attr_sites.items()):
        sites.sort(key=lambda site: (site.line, site.col_offset))
        run.unresolved.append(
            UnresolvedItem(
                kind="ambiguous_call",
                target_symbol=target.symbol,
                path=ap,
                line=sites[0].line,
                reason=f"receiver unresolved for `{target.symbol}`.",
                count=len(sites),
                call_sites=tuple(sites),
            )
        )


def _group_indirect_tests(
    paths_by_hub: dict[str, dict[str, str]],
) -> _IndirectTestGroups:
    groups = _IndirectTestGroups(paths_by_hub)
    labels: dict[str, str] = {}
    parents: dict[str, list[str]] = {}
    for hub_id in paths_by_hub:
        path, name = split_symbol_id(hub_id)
        module = PurePosixPath(path)
        labels[hub_id] = f"{module.stem}.{name}"
        parents[hub_id] = list(module.parent.parts)
    while True:
        counts = Counter(labels.values())
        collisions = [hid for hid, label in labels.items() if counts[label] > 1]
        if not any(parents[hid] for hid in collisions):
            # Dots in filenames may also collide with directory separators.
            for hid in collisions:
                labels[hid] = hid
            break
        for hid in collisions:
            if parents[hid]:
                labels[hid] = f"{parents[hid].pop()}.{labels[hid]}"

    for hub_id, paths in paths_by_hub.items():
        groups.append(
            {
                "hub": labels[hub_id],
                "count": len(paths),
                "subsystems": dict(sorted(Counter(paths.values()).items())),
                "samples": nsmallest(5, paths, key=lambda p: (paths[p] != "test", p)),
            }
        )
    return groups


def _collect_indirect_test_hubs(
    run: ImpactRun,
    facts_current: list[EvidenceItem],
    facts_external: list[EvidenceItem],
) -> list[dict[str, Any]]:
    """Group indirect existing tests by public hub class (strictly below direct_tests)."""
    graph = run.graph
    paths_by_hub: dict[str, dict[str, str]] = {}
    indirect_seen_paths = {t.path for t in run.direct_tests}
    hub_specs: dict[tuple[str, str], None] = {}

    def add_hub(hpath: str, hname: str) -> None:
        if not hname or hname.startswith("_") or graph._is_test_path(hpath) is not None:
            return
        hub_specs[hpath, hname] = None

    for hcid in sorted(run.second_hop_hub_classes):
        hp, hc = split_symbol_id(hcid)
        add_hub(hp, hc)
    if run.target_func_id and run.target_func_id in graph.functions:
        fnode = graph.functions[run.target_func_id]
        for _, pexpr in fnode.decl.params_annotations:
            for rcid in graph.resolve_name_in_module(fnode.path, pexpr):
                if rcid in graph.classes:
                    hp, hc = split_symbol_id(rcid)
                    add_hub(hp, hc)
    for ev in facts_current + facts_external:
        if ev.relation in ("calls", "callback_ref", "constructs"):
            root_sym = ev.symbol.split(".", 1)[0]
            add_hub(ev.path, root_sym)
    if run.target_cls_id and run.target_cls_id in graph.classes:
        tp, tc = split_symbol_id(run.target_cls_id)
        add_hub(tp, tc)

    for hpath, hname in islice(hub_specs, 6):
        hmod = graph.path_to_mod.get(hpath, "")
        if not hmod:
            continue
        cand_test_files = graph.reverse_module_importers.get(
            hmod, set()
        ) | graph.reverse_module_importers.get(f"{hmod}.{hname}", set())
        matched_paths: dict[str, str] = {}
        for tp in cand_test_files:
            if tp in indirect_seen_paths:
                continue
            subsys = graph._is_test_path(tp)
            if subsys is None:
                continue
            if hname not in graph.snapshot.get_tokens(tp):
                continue
            matched_paths[tp] = subsys
        if matched_paths:
            paths_by_hub[make_symbol_id(hpath, hname)] = matched_paths
            indirect_seen_paths.update(matched_paths)

    return _group_indirect_tests(paths_by_hub)
