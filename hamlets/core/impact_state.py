"""Shared internal state for the single-symbol reverse impact pipeline."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from hamlets.core.facts import BodyFacts, CallFact, CallSite, GuardFrame
from hamlets.schema import (
    EvidenceItem,
    GuardChainItem,
    TargetInfo,
    TestHit,
    UnresolvedItem,
)

if TYPE_CHECKING:
    from hamlets.core.graph import SnapshotGraph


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
    test_subsystems_seen: set[tuple[str, int, str]] = field(default_factory=set)
    ambiguous_attr_sites: dict[str, list[CallSite]] = field(
        default_factory=lambda: defaultdict(list)
    )
    direct_sites: dict[tuple[str, int, str, str], list[CallSite]] = field(
        default_factory=lambda: defaultdict(list)
    )
    seen_fact_keys: set[tuple[str, int, str, str]] = field(default_factory=set)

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
            (f.path, f.line, f.symbol, f.relation) for f in self.facts
        )

    def record_test_subclass(
        self, path: str, line: int, cls_name: str, subsystem: str, target_cls_id: str
    ) -> None:
        tkey = (path, line, cls_name)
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
                detail=f"test subclass of {target_cls_id.split('::', 1)[1]}",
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
            trel = relation
            if relation in ("calls", "constructs", "callback_ref", "delegates"):
                trel = "file_direct_via_helper" if is_test_helper else "direct_call"
            tkey = (path, line, sym_label)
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
        if fkey in self.seen_fact_keys:
            return
        self.seen_fact_keys.add(fkey)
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
