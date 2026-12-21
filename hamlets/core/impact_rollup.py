"""Entrypoint rollup and context partitioning for Impact analysis."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from hamlets.core.impact_state import ImpactRun
from hamlets.schema import EvidenceItem, TestHit, UnresolvedItem

if TYPE_CHECKING:
    from hamlets.core.graph import SnapshotGraph


def _rollup_entrypoints(
    graph: SnapshotGraph,
    seed_classes: set[str],
    blocked_default_arg_callers: set[str],
    max_hops: int = 4,
) -> tuple[dict[str, tuple[str, ...]], bool]:
    """Walk reverse composition/inheritance/registry edges from seed_classes to EntryClass names."""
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
            for entry in graph.class_to_entries.get(cur, ()):
                label = entry.arch_name
                if (
                    entry.reg_path != cur.split("::", 1)[0]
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

    # Roll up EntryClass entrypoints for active classes (NEVER walking through excluded overrides!)
    blocked_rollup = run.blocked_default_callers | run.excluded_classes
    entrypoints_map, truncated_hops = _rollup_entrypoints(
        graph, run.active_classes, blocked_rollup, max_hops=run.max_hops
    )
    if truncated_hops:
        run.unresolved.append(
            UnresolvedItem(
                kind="hop_limit",
                path=target.path,
                line=target.line,
                reason=f"Reverse entrypoint rollup hit max_hops={run.max_hops}; additional callers beyond depth {run.max_hops} were not expanded.",
            )
        )

    # Attach entrypoints to facts & split into current_context vs external_impact
    facts_current: list[EvidenceItem] = []
    facts_external: list[EvidenceItem] = []

    for it in run.facts:
        cls_guess = f"{it.path}::{it.symbol.split('.', 1)[0]}"
        eps = entrypoints_map.get(cls_guess, ())
        if not eps:
            for ac in run.active_classes:
                if ac.startswith(f"{it.path}::"):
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

    # Also surface direct EntryClass entrypoints reached via composition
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
                if graph.adapter.matches_context((ep_label,), reg.reg_path, run.ctx):
                    facts_current.append(item)
                else:
                    facts_external.append(item)

    # Surface existing test files that import any active class/alias directly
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

    # Sort direct tests: schema_reflection > direct_call > file_direct_via_helper > subclass_ref > import_ref > mock_spec_ref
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

    # 1. Unresolved bases on target/subclasses
    for cid in sorted(run.closure_classes):
        for bexpr, bline in graph.unresolved_bases.get(cid, ()):
            run.unresolved.append(
                UnresolvedItem(
                    kind="unresolved_mro",
                    path=cid.split("::", 1)[0],
                    line=bline,
                    reason=f"Dynamic or unresolvable base class `{bexpr}` on `{cid.split('::', 1)[1]}`",
                    raw_expr=bexpr,
                )
            )

    # 2. Dynamic __all__ touched specifically while resolving target/closure symbols
    target_short_names = {
        c.split("::", 1)[1] for c in run.closure_classes
    } | run.alias_names
    if run.target_func_id:
        target_short_names.add(run.target_func_id.split("::", 1)[1])
    for dp, dname in sorted(graph._dynamic_all_touched):
        if dname in target_short_names:
            run.unresolved.append(
                UnresolvedItem(
                    kind="dynamic_all",
                    path=dp,
                    line=1,
                    reason=f"Module constructs `__all__` dynamically; star-import of `{dname}` is a candidate.",
                )
            )

    # 3. Scoped dynamic EntryClass registrations
    for u in graph.registry_unresolved:
        if u.path in run.cand_files or graph.adapter.is_model_target(
            target.path, run.target_cls_id, graph.class_to_entries
        ):
            run.unresolved.append(u)

    # 4. Aggregated ambiguous unannotated attribute calls (never promoted to fact edges!)
    for ap, sites in sorted(run.ambiguous_attr_sites.items()):
        sites.sort(key=lambda site: (site.line, site.col_offset))
        run.unresolved.append(
            UnresolvedItem(
                kind="ambiguous_call",
                path=ap,
                line=sites[0].line,
                reason=f"receiver unresolved for `{target.symbol}`.",
                count=len(sites),
                call_sites=tuple(sites),
            )
        )
