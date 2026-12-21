"""Single-symbol reverse impact analysis and semantic triage over `SnapshotGraph`.

Separates the multi-stage reverse impact pipeline from `SnapshotGraph`'s core
symbol/MRO resolution primitives, and owns optional-parameter safety folding triage.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from hamlets.core.impact_guards import _collect_target_guard_chains
from hamlets.core.impact_hierarchy import _classify_class_hierarchy
from hamlets.core.impact_optional import OptionalFoldSummary as OptionalFoldSummary
from hamlets.core.impact_optional import _is_aux_path as _is_aux_path
from hamlets.core.impact_optional import (
    site_triggers_optional_attention as site_triggers_optional_attention,
)
from hamlets.core.impact_optional import (
    triage_optional_param_folds as triage_optional_param_folds,
)
from hamlets.core.impact_rollup import _rollup_and_partition
from hamlets.core.impact_scan import (
    _expand_function_callers_2hop,
    _scan_candidate_bodies,
)
from hamlets.core.impact_state import ImpactRun
from hamlets.core.impact_tests import _collect_indirect_test_hubs
from hamlets.schema import EvidenceItem, ImpactReport, UnresolvedItem

if TYPE_CHECKING:
    from hamlets.core.graph import SnapshotGraph

__all__ = [
    "OptionalFoldSummary",
    "analyze_symbol_impact",
    "site_triggers_optional_attention",
    "triage_optional_param_folds",
]


def _collect_closure_and_aliases(run: ImpactRun) -> None:
    if run.target_cls_id:
        run.closure_classes.add(run.target_cls_id)
        run.closure_classes.update(
            run.graph.get_transitive_subclasses(run.target_cls_id)
        )
        canonical_id = run.target_cls_id
    elif run.target_func_id:
        canonical_id = run.target_func_id
    else:
        return

    short_name = canonical_id.split("::", 1)[1]
    for ap, aname, aline in run.graph._collect_aliases_of_symbol(canonical_id):
        run.alias_names.add(aname)
        run.facts.append(
            EvidenceItem(
                path=ap,
                line=aline,
                symbol=aname,
                relation="alias",
                status="confirmed",
                confidence="fact",
                detail=f"alias of {short_name}",
            )
        )


def _dedup_unresolved(items: list[UnresolvedItem]) -> list[UnresolvedItem]:
    dedup: list[UnresolvedItem] = []
    seen: set[tuple[str, str, int, str]] = set()
    for item in items:
        key = (item.kind, item.path, item.line, item.reason)
        if key not in seen:
            seen.add(key)
            dedup.append(item)
    return dedup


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

    run = ImpactRun.create(
        graph,
        target,
        ctx=ctx,
        max_hops=max_hops,
        exhaustive=exhaustive,
    )
    _collect_closure_and_aliases(run)

    # Phase 2: demand-load BodyFacts ONLY for sound candidate files
    run.cand_files = graph._sound_candidate_files(
        target, run.closure_classes, run.alias_names, exhaustive
    )
    run.bodies = graph.snapshot.get_bodies(run.cand_files)

    _classify_class_hierarchy(run)
    _scan_candidate_bodies(run)
    _expand_function_callers_2hop(run)
    _collect_target_guard_chains(run)
    facts_current, facts_external = _rollup_and_partition(run)
    indirect_test_hubs = _collect_indirect_test_hubs(run, facts_current, facts_external)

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
        excluded_overrides=run.excluded,
        inferred=run.inferred,
        guard_chains=run.guard_chains,
        unresolved=_dedup_unresolved(run.unresolved),
        tests_direct=run.direct_tests,
        tests_indirect_grouped=indirect_test_hubs,
        stats={
            "total_py_files": graph.snapshot.stats.total_py_files,
            "unique_blobs": graph.snapshot.stats.unique_blobs,
            "cache_hits": graph.snapshot.stats.cache_hits,
            "cache_misses": graph.snapshot.stats.cache_misses,
            "candidate_body_files": len(run.cand_files),
            "snapshot_load_ms": graph.snapshot.stats.load_ms,
            "phase1_graph_ms": graph.phase1_ms,
            "query_ms": query_ms,
        },
    )
