"""Single-symbol reverse impact analysis and semantic triage over `SnapshotGraph`.

Owns the shared `ImpactRun` execution state and orchestrates hierarchy
classification, demand-driven body scanning, guard chains, entrypoint rollup,
and indirect test hub collection.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from hamlets.core.facts import BodyFacts, CallFact, CallSite, GuardFrame
from hamlets.core.graph_primitives import make_symbol_id, symbol_name
from hamlets.core.impact_hierarchy import _classify_class_hierarchy
from hamlets.core.impact_optional import OptionalFoldSummary as OptionalFoldSummary
from hamlets.core.impact_optional import _is_aux_path as _is_aux_path
from hamlets.core.impact_optional import (
    site_triggers_optional_attention as site_triggers_optional_attention,
)
from hamlets.core.impact_optional import (
    triage_optional_param_folds as triage_optional_param_folds,
)
from hamlets.core.impact_rollup import (
    _collect_indirect_test_hubs,
    _collect_target_guard_chains,
    _rollup_and_partition,
)
from hamlets.core.impact_scan import (
    _expand_function_callers_2hop,
    _scan_candidate_bodies,
)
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

__all__ = [
    "ImpactRun",
    "OptionalFoldSummary",
    "analyze_symbol_impact",
    "site_triggers_optional_attention",
    "triage_optional_param_folds",
]


@dataclass
class ImpactRun:
    """Mutable execution state shared across the stages of `analyze_symbol_impact`."""

    graph: SnapshotGraph
    target: TargetInfo
    ctx: dict[str, str]
    max_hops: int
    exhaustive: bool
    target_cls_id: str | None = None
    target_method_name: str | None = None
    target_attr_name: str | None = None
    target_func_id: str | None = None

    closure_classes: set[str] = field(default_factory=set)
    alias_names: set[str] = field(default_factory=set)
    cand_files: set[str] = field(default_factory=set)
    bodies: dict[str, BodyFacts] = field(default_factory=dict)
    active_classes: set[str] = field(default_factory=set)
    excluded_classes: set[str] = field(default_factory=set)
    blocked_default_callers: set[str] = field(default_factory=set)
    second_hop_hub_classes: set[str] = field(default_factory=set)

    facts: list[EvidenceItem] = field(default_factory=list)
    excluded: list[EvidenceItem] = field(default_factory=list)
    inferred: list[EvidenceItem] = field(default_factory=list)
    guard_chains: list[GuardChainItem] = field(default_factory=list)
    unresolved: list[UnresolvedItem] = field(default_factory=list)
    direct_tests: list[TestHit] = field(default_factory=list)
    test_subsystems_seen: set[tuple[str, int, str, str, str]] = field(
        default_factory=set
    )
    ambiguous_attr_sites: dict[str, list[CallSite]] = field(
        default_factory=lambda: defaultdict(list)
    )
    direct_sites: dict[tuple[str, int, str, str], list[CallSite]] = field(
        default_factory=lambda: defaultdict(list)
    )
    seen_fact_keys: set[tuple[str, int, str, str, str]] = field(default_factory=set)

    @classmethod
    def create(
        cls,
        graph: SnapshotGraph,
        target: TargetInfo,
        *,
        ctx: dict[str, str],
        max_hops: int,
        exhaustive: bool,
    ) -> ImpactRun:
        target_cls_id: str | None = None
        target_method_name: str | None = None
        target_attr_name: str | None = None
        target_func_id: str | None = None

        tail = symbol_name(target.symbol)
        if target.granularity == "method":
            cls_part, meth_part = tail.split(".", 1)
            target_cls_id = make_symbol_id(target.path, cls_part)
            target_method_name = meth_part.split("#", 1)[0]
        elif target.granularity == "class_attr":
            cls_part, attr_part = tail.split(".", 1)
            target_cls_id = make_symbol_id(target.path, cls_part)
            target_attr_name = attr_part
        elif target.granularity == "class":
            target_cls_id = target.symbol
        elif target.granularity == "function":
            target_func_id = target.symbol

        return cls(
            graph=graph,
            target=target,
            ctx=ctx,
            max_hops=max_hops,
            exhaustive=exhaustive,
            target_cls_id=target_cls_id,
            target_method_name=target_method_name,
            target_attr_name=target_attr_name,
            target_func_id=target_func_id,
        )

    def seed_seen_fact_keys(self) -> None:
        self.seen_fact_keys.update(
            (
                f.path,
                f.line,
                f.symbol,
                f.relation,
                f.detail if f.relation == "schema_reflection" else "",
            )
            for f in self.facts
        )

    def record_test_subclass(
        self, path: str, line: int, cls_name: str, subsystem: str, target_cls_id: str
    ) -> None:
        tkey = (path, line, cls_name, "subclass_ref", "")
        if tkey in self.test_subsystems_seen:
            return
        self.test_subsystems_seen.add(tkey)
        self.direct_tests.append(
            TestHit(
                path=path,
                line=line,
                symbol=cls_name,
                relation="subclass_ref",
                hops=1,
                subsystem=subsystem,
                detail=f"test subclass of {symbol_name(target_cls_id)}",
            )
        )

    def record_fact_or_test(
        self,
        path: str,
        line: int,
        sym_label: str,
        relation: str,
        detail: str,
        *,
        is_test_helper: bool = False,
        hops: int = 1,
        call: CallFact | None = None,
        guard_frames: tuple[GuardFrame, ...] = (),
    ) -> None:
        subsys = self.graph.adapter.classify_test_subsystem(path, sym_label)
        if subsys is not None:
            # Owner constructions (hops > 1) identify an enclosing class, not a direct test of a method.
            if relation == "constructs" and hops > 1:
                return
            trel = relation
            if relation in ("calls", "constructs", "callback_ref", "delegates"):
                trel = "file_direct_via_helper" if is_test_helper else "direct_call"
            tkey = (
                path,
                line,
                sym_label,
                trel,
                detail if trel == "schema_reflection" else "",
            )
            if tkey not in self.test_subsystems_seen:
                self.test_subsystems_seen.add(tkey)
                self.direct_tests.append(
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
        if call is not None and (
            relation in ("calls", "delegates")
            or (relation == "constructs" and hops == 1)
        ):
            self.direct_sites[fkey].append(call.site)
        dedup_key = (
            path,
            line,
            sym_label,
            relation,
            detail if relation == "schema_reflection" else "",
        )
        if dedup_key in self.seen_fact_keys:
            return
        self.seen_fact_keys.add(dedup_key)
        eff_guards = guard_frames or (call.guard_frames if call is not None else ())
        self.facts.append(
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

    short_name = symbol_name(canonical_id)
    for alias in run.graph._collect_aliases_of_symbol(canonical_id):
        run.alias_names.add(alias.alias_name)
        run.facts.append(
            EvidenceItem(
                path=alias.path,
                line=alias.lineno,
                symbol=alias.alias_name,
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
            "guard_category_priority": list(graph.adapter.guard_category_priority()),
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
