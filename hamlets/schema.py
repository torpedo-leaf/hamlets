"""Versioned output schema and thin renderer entrypoints for Hamlets."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from hamlets.core.facts import CallSite, GuardFrame

SCHEMA_VERSION = "0.1.0"


def adaptive_brief_budget(changed_py_files: int) -> int:
    """Diff-only adaptive byte budget shared by Hamlets and equal-budget lexical baselines."""
    if changed_py_files <= 3:
        return 4096
    if changed_py_files <= 10:
        return 8192
    if changed_py_files <= 24:
        return 12288
    return 16384


@dataclass(frozen=True, slots=True)
class AddedParamSpec:
    name: str
    pos_index: int | None = (
        None  # 0-based caller positional index (excluding bound self/cls)
    )
    kwonly: bool = False
    has_default: bool = False
    default_repr: str = ""


@dataclass(frozen=True, slots=True)
class SigDiff:
    added_required: tuple[AddedParamSpec, ...] = ()
    added_optional: tuple[AddedParamSpec, ...] = ()
    removed: tuple[str, ...] = ()
    reordered: tuple[str, ...] = ()
    default_changed: tuple[str, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not (
            self.added_required
            or self.added_optional
            or self.removed
            or self.reordered
            or self.default_changed
        )

    @property
    def is_optional_only(self) -> bool:
        return (
            bool(self.added_optional)
            and not self.added_required
            and not self.removed
            and not self.reordered
            and not self.default_changed
        )


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    path: str
    line: int
    symbol: str
    relation: str  # calls|constructs|inherits_unmodified|overrides_with_super|overrides_without_super|overrides_skipping_target|rebinds_method|excluded_via_intermediate_override|delegates|callback_ref|mock_spec_ref|alias|registry_entry|attr_ref|attr_write|reflected_attribute|overrides_class_attr|schema_reflection
    status: str  # confirmed|excluded|inferred
    confidence: str  # fact|static_only|inferred
    detail: str = ""
    hops: int = 1
    entrypoints: tuple[str, ...] = ()
    via: str = ""
    target_symbol: str = ""
    passed_kwargs: tuple[str, ...] = ()
    has_star_kwargs: bool = False
    snapshot: str = "head"
    call_sites: tuple[CallSite, ...] = ()
    guards: tuple[GuardFrame, ...] = ()


@dataclass(frozen=True, slots=True)
class UnresolvedItem:
    kind: str  # dynamic_registry|adapter_drift|ambiguous_call|parse_error|unresolved_mro|dynamic_all|dynamic_dispatch|multi_writer_attr|hop_limit|target_cap
    path: str
    line: int
    reason: str
    raw_expr: str = ""
    count: int = 1
    call_sites: tuple[CallSite, ...] = ()
    target_symbol: str = ""


@dataclass(frozen=True, slots=True)
class TestHit:
    path: str
    line: int
    symbol: str
    relation: str  # schema_reflection|direct_call|file_direct_via_helper|indirect|mock_spec_ref|import_ref|added_test_file|added_test_func
    hops: int
    subsystem: str = "test"
    detail: str = ""
    target_symbols: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TargetInfo:
    symbol: str
    path: str
    line: int
    end_line: int
    granularity: str  # method|function|class|class_attr|module
    mro: tuple[str, ...] = ()
    change_kind: str = ""  # modified|added|deleted|moved|renamed|""
    fallback_reason: str = ""
    sig_change: str = ""
    sig_diff: SigDiff | None = None
    modified_hunks: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True, slots=True)
class GuardChainItem:
    path: str
    line: int
    symbol: str
    kind: str  # if|early_return_neg|ifexp|comp_if|return_bool|with_lock|attr_write_link|vars_get|getattr|class_attr_decl
    expr: str
    category: str = "other_runtime"
    inheriting: bool | None = None  # False for vars(cls).get, True for getattr
    via: str = ""
    context_status: str = ""  # known_match|unconfirmed_input|unconfirmed_runtime|""


@dataclass(frozen=True, slots=True)
class MigrationItem:
    old_symbol: str
    new_symbol: str  # "" if deleted without replacement
    caller_path: str
    caller_line: int
    caller_symbol: str
    state: str  # caller_deleted|ref_removed|migrated_direct|migrated_via_reexport|stale_reference
    detail: str = ""
    snapshot: str = "head"
    is_test: bool | None = None


def _evidence_dict(item: EvidenceItem | UnresolvedItem) -> dict[str, Any]:
    data = asdict(item)
    if not item.call_sites:
        del data["call_sites"]
    if isinstance(item, EvidenceItem) and not item.guards:
        del data["guards"]
    return data


def _target_dict(item: TargetInfo) -> dict[str, Any]:
    data = asdict(item)
    if item.sig_diff is None:
        del data["sig_diff"]
    if not item.modified_hunks:
        del data["modified_hunks"]
    return data


def _test_hit_dict(item: TestHit) -> dict[str, Any]:
    data = asdict(item)
    if not item.target_symbols:
        del data["target_symbols"]
    return data


class _IndirectTestGroups(list[dict[str, Any]]):
    """Public samples plus private, unsampled test subsystems by canonical hub."""

    def __init__(self, paths_by_hub: dict[str, dict[str, str]]) -> None:
        super().__init__()
        self._paths_by_hub = paths_by_hub


@dataclass
class ImpactReport:
    schema_version: str = SCHEMA_VERSION
    repo: dict[str, Any] = field(default_factory=dict)
    query: dict[str, Any] = field(default_factory=dict)
    targets: list[TargetInfo] = field(default_factory=list)
    facts_current_context: list[EvidenceItem] = field(default_factory=list)
    facts_external: list[EvidenceItem] = field(default_factory=list)
    excluded_overrides: list[EvidenceItem] = field(default_factory=list)
    inferred: list[EvidenceItem] = field(default_factory=list)
    guard_chains: list[GuardChainItem] = field(default_factory=list)
    migrations: list[MigrationItem] = field(default_factory=list)
    unresolved: list[UnresolvedItem] = field(default_factory=list)
    tests_direct: list[TestHit] = field(default_factory=list)
    tests_added_in_diff: list[TestHit] = field(default_factory=list)
    tests_indirect_grouped: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def _indirect_hub_paths(self) -> dict[str, dict[str, str]]:
        groups = self.tests_indirect_grouped
        return groups._paths_by_hub if isinstance(groups, _IndirectTestGroups) else {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "repo": self.repo,
            "query": self.query,
            "targets": [_target_dict(t) for t in self.targets],
            "facts": {
                "current_context": [
                    _evidence_dict(x) for x in self.facts_current_context
                ],
                "external_impact": [_evidence_dict(x) for x in self.facts_external],
                "excluded_overrides": [
                    _evidence_dict(x) for x in self.excluded_overrides
                ],
            },
            "inferred": [_evidence_dict(x) for x in self.inferred],
            "guard_chains": [asdict(g) for g in self.guard_chains],
            "migrations": [asdict(m) for m in self.migrations],
            "unresolved": [_evidence_dict(u) for u in self.unresolved],
            "tests": {
                "direct_existing": [_test_hit_dict(t) for t in self.tests_direct],
                "added_in_diff": [_test_hit_dict(t) for t in self.tests_added_in_diff],
                "indirect_existing_grouped": self.tests_indirect_grouped,
            },
            "stats": self.stats,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False) + "\n"

    def to_summary(self, *, show_all: bool = False, verbose: bool = False) -> str:
        from hamlets.render import render_impact

        return render_impact(
            self, max_bytes=None, show_all=show_all, verbose=verbose, agent_mode=False
        )

    def to_agent_brief(
        self,
        max_bytes: int | None = None,
        *,
        include_cli_hint: bool = False,
        show_all: bool = False,
        verbose: bool = False,
    ) -> str:
        """Compact tiered brief. Only an explicit `max_bytes` enforces a UTF-8 byte cap."""
        from hamlets.render import render_impact

        return render_impact(
            self,
            max_bytes=max_bytes,
            include_cli_hint=include_cli_hint,
            show_all=show_all,
            verbose=verbose,
            agent_mode=True,
        )


@dataclass(frozen=True, slots=True)
class FocusEntry:
    path: str
    line: int
    symbol: str
    relation: str
    status: str  # selected|candidate|shared_dependency|excluded_override|alias|folded
    confidence: str  # fact|input_inferred|static_only|unconfirmed
    condition: str = ""
    detail: str = ""
    chain: tuple[str, ...] = ()
    rev: str = ""
    desired_match: bool = False
    via: str = ""
    tier: int = 0  # 0=decision/entry/candidate/override/alias, 1=backbone/shared-base, 2=deep-leaf


@dataclass(frozen=True, slots=True)
class FoldedBranch:
    path: str
    line: int
    symbol: str
    condition: str
    excluded_by: str
    detail: str = ""
    rev: str = ""


@dataclass(frozen=True, slots=True)
class UnconfirmedCondition:
    expr: str
    path: str
    line: int
    symbol: str
    category: str = "runtime_config"
    reason: str = ""
    desired_value: str | None = None


@dataclass
class FocusGroup:
    name: str  # model|scheduler|attention_backend|speculative
    title: str
    selected: list[FocusEntry] = field(default_factory=list)
    candidates: list[FocusEntry] = field(default_factory=list)
    shared_dependencies: list[FocusEntry] = field(default_factory=list)
    excluded_overrides: list[FocusEntry] = field(default_factory=list)
    aliases: list[FocusEntry] = field(default_factory=list)
    folded_branches: list[FoldedBranch] = field(default_factory=list)
    unconfirmed_conditions: list[UnconfirmedCondition] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "selected": [asdict(x) for x in self.selected],
            "candidates": [asdict(x) for x in self.candidates],
            "shared_dependencies": [asdict(x) for x in self.shared_dependencies],
            "excluded_overrides": [asdict(x) for x in self.excluded_overrides],
            "aliases": [asdict(x) for x in self.aliases],
            "folded_branches": [asdict(x) for x in self.folded_branches],
            "unconfirmed_conditions": [asdict(x) for x in self.unconfirmed_conditions],
            "notes": list(self.notes),
        }


@dataclass
class FocusReport:
    schema_version: str = SCHEMA_VERSION
    repo: dict[str, Any] = field(default_factory=dict)
    deployment: dict[str, Any] = field(default_factory=dict)
    groups: dict[str, FocusGroup] = field(default_factory=dict)
    unresolved: list[UnresolvedItem] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "repo": self.repo,
            "deployment": self.deployment,
            "groups": {k: g.to_dict() for k, g in self.groups.items()},
            "unresolved": [_evidence_dict(u) for u in self.unresolved],
            "stats": self.stats,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False) + "\n"

    def _input_lines(self) -> list[str]:
        usage = self.deployment.get("input_usage")
        lines = []
        for kind in ("confirmed", "desired"):
            values = self.deployment.get(kind) or {}
            if not values:
                continue
            prefix = "Desired (ranking only) " if kind == "desired" else ""
            if usage is None:
                lines.append(f"{prefix}Inputs: {values}")
                continue
            selectors, unused = {}, {}
            by_group: dict[str, dict[str, Any]] = {}
            for key, value in values.items():
                item = usage[kind][key]
                if item.get("selector"):
                    selectors[key] = value
                if not item["reads"] and not item.get("selector"):
                    unused[key] = value
                for group, expressions in item["reads"].items():
                    labels = self.deployment.get("input_labels") or {}
                    label = labels.get(f"{group}:{key}") or labels.get(key) or key
                    by_group.setdefault(group, {})[label] = value
            if selectors:
                lines.append(f"{prefix}Selectors: {selectors}")
            for group, inputs in by_group.items():
                lines.append(f"{prefix}Read by {group}: {inputs}")
            if unused:
                lines.append(
                    f"{prefix}Not read (unused by active focus groups): {unused}"
                )
        if not self.groups and not self.unresolved:
            lines.append(
                "Choose a target with --arch, --model-config, --role, --attn-backend or --spec."
            )
        return lines

    def to_summary(self, *, show_folded: bool = False, verbose: bool = False) -> str:
        from hamlets.render import render_focus

        return render_focus(
            self, max_bytes=None, show_folded=show_folded, verbose=verbose
        )

    def adaptive_budget(self) -> int:
        """Adaptive byte budget scaled by active group count and branching uncertainty."""
        n_groups = len(self.groups)
        n_forks = sum(
            len(g.candidates) + len(g.unconfirmed_conditions)
            for g in self.groups.values()
        )
        if n_groups >= 4 or n_forks >= 6:
            return 6144
        return 4096

    def to_agent_brief(
        self,
        max_bytes: int | None = None,
        *,
        show_folded: bool = False,
        verbose: bool = False,
    ) -> str:
        """Keep all requested groups. Only an explicit `max_bytes` enforces a UTF-8 byte cap."""
        from hamlets.render import render_focus

        return render_focus(
            self, max_bytes=max_bytes, show_folded=show_folded, verbose=verbose
        )


@dataclass(frozen=True, slots=True)
class LocateItem:
    symbol: str
    path: str
    line: int
    end_line: int
    granularity: str  # class|method|function|class_attr
    mro: tuple[str, ...] = ()
    signature: str = ""
    note: str = ""


@dataclass
class LocateReport:
    schema_version: str = SCHEMA_VERSION
    mode: str = "locate"
    repo: dict[str, Any] = field(default_factory=dict)
    query: dict[str, Any] = field(default_factory=dict)
    items: list[LocateItem] = field(default_factory=list)
    truncated: bool = False
    total_matches: int = 0
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "mode": self.mode,
            "repo": self.repo,
            "query": self.query,
            "total_matches": self.total_matches,
            "truncated": self.truncated,
            "items": [asdict(item) for item in self.items],
            "stats": self.stats,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False) + "\n"

    def to_summary(self) -> str:
        from hamlets.render import render_locate

        return render_locate(self, max_bytes=None)

    def to_agent_brief(self, *, max_bytes: int | None = None) -> str:
        from hamlets.render import render_locate

        return render_locate(self, max_bytes=max_bytes)
