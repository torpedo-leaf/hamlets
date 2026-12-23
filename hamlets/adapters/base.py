"""Adapter seams and default generic implementation for Hamlets.

Core analysis modules depend ONLY on these protocols and `GenericAdapter`, never on
any framework-specific adapter implementation.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from hamlets.schema import FocusReport, UnresolvedItem

if TYPE_CHECKING:
    from hamlets.core.facts import CallFact
    from hamlets.core.graph import SnapshotGraph


_GENERIC_RUNTIME_GATED_RE = re.compile(
    r"(envs\.[A-Z0-9_]+|os\.environ|get_bool_env_var|get_int_env_var|getenv|"
    r"_is_gfx\w*|_is_hip\b|_is_cuda\b|_is_npu\b|_is_rocm\b|_is_sm\d+|"
    r"is_hopper|is_blackwell|is_cuda|is_hip|is_npu|is_rocm|is_gfx\w*|torch\.cuda)"
)


@dataclass(frozen=True)
class RegistryEntry:
    arch_name: str
    class_id: str  # canonical "path::ClassName"
    reg_path: str
    reg_line: int
    reexported: bool = False
    is_conditional: bool = False


@dataclass(frozen=True)
class FocusRequest:
    confirmed: dict[str, Any] = field(default_factory=dict)
    desired: dict[str, Any] = field(default_factory=dict)
    model_config_path: Path | None = None


@runtime_checkable
class RepoConventions(Protocol):
    """Repository conventions seam shared across generic and framework-specific adapters."""

    name: str

    def discover_model_registry(
        self, graph: SnapshotGraph
    ) -> tuple[
        dict[str, list[RegistryEntry]],
        dict[str, list[RegistryEntry]],
        list[UnresolvedItem],
    ]: ...

    def classify_test_subsystem(
        self, rel_path: str, symbol_name: str = ""
    ) -> str | None: ...

    def is_isolated_subpackage(self, candidate_path: str, target_path: str) -> bool: ...

    def is_model_target(
        self,
        target_path: str,
        target_cls_id: str | None,
        class_to_entries: dict[str, list[RegistryEntry]],
    ) -> bool: ...

    def matches_context(
        self, entrypoints: tuple[str, ...], path: str, context: dict[str, str]
    ) -> bool: ...

    def classify_guard_category(self, expr: str, kind: str = "") -> str: ...

    def guard_category_priority(self) -> tuple[str, ...]: ...

    def evaluate_guard_context(
        self, expr: str, category: str, context: dict[str, str]
    ) -> str: ...

    def runtime_gate_pattern(self) -> re.Pattern[str]: ...

    def input_display_label(self, key: str, expressions: Iterable[str]) -> str: ...

    def submodule_factory_names(self) -> frozenset[str]: ...

    def match_dynamic_dispatch(self, call: CallFact) -> str | None: ...


@runtime_checkable
class FocusProvider(Protocol):
    """Single-entry seam allowing framework adapters to compose core graph & evaluator primitives."""

    def analyze_focus(
        self, graph: SnapshotGraph, request: FocusRequest
    ) -> FocusReport: ...


def _generic_guard_context(expr: str, context: dict[str, str]) -> str:
    if any(re.search(rf"\b{re.escape(key)}\b", expr) for key in context):
        return "unconfirmed_input"
    return ""


class GenericAdapter:
    """Default framework-agnostic Python repository conventions."""

    name = "generic"

    def discover_model_registry(
        self, graph: SnapshotGraph
    ) -> tuple[
        dict[str, list[RegistryEntry]],
        dict[str, list[RegistryEntry]],
        list[UnresolvedItem],
    ]:
        return {}, {}, []

    def classify_test_subsystem(
        self, rel_path: str, symbol_name: str = ""
    ) -> str | None:
        p = PurePosixPath(rel_path)
        parts = p.parts
        if parts and parts[0] == "test":
            return "test"
        if "tests" in parts:
            return "tests"
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            return "test"
        return None

    def is_isolated_subpackage(self, candidate_path: str, target_path: str) -> bool:
        return False

    def is_model_target(
        self,
        target_path: str,
        target_cls_id: str | None,
        class_to_entries: dict[str, list[RegistryEntry]],
    ) -> bool:
        return bool(target_cls_id and target_cls_id in class_to_entries)

    def matches_context(
        self, entrypoints: tuple[str, ...], path: str, context: dict[str, str]
    ) -> bool:
        if not context:
            return False
        arch = context.get("arch") or context.get("architecture")
        if arch:
            if arch in entrypoints:
                return True
            stem = PurePosixPath(path).stem.lower()
            if stem and stem in arch.lower() and len(stem) >= 4:
                return True
        return False

    def classify_guard_category(self, expr: str, kind: str = "") -> str:
        low = expr.lower()
        if kind in ("vars_get", "class_attr_decl"):
            return "reflected_attr"
        if (
            kind == "with_lock"
            or "_lock" in low
            or "rlock" in low
            or "nullcontext" in low
        ):
            return "lock_concurrency"
        if "os.environ" in low or "os.getenv" in low:
            return "env_var"
        return "other_runtime"

    def guard_category_priority(self) -> tuple[str, ...]:
        return ("reflected_attr", "lock_concurrency", "env_var", "other_runtime")

    def evaluate_guard_context(
        self, expr: str, category: str, context: dict[str, str]
    ) -> str:
        return _generic_guard_context(expr, context)

    def runtime_gate_pattern(self) -> re.Pattern[str]:
        return _GENERIC_RUNTIME_GATED_RE

    def input_display_label(self, key: str, expressions: Iterable[str]) -> str:
        return key

    def submodule_factory_names(self) -> frozenset[str]:
        return frozenset()

    def match_dynamic_dispatch(self, call: CallFact) -> str | None:
        return None

    def focus_preload_paths(
        self,
        all_paths: set[str],
        *,
        include_models: bool = True,
        include_spec: bool = True,
    ) -> set[str]:
        return set()

    def analyze_focus(self, graph: SnapshotGraph, request: FocusRequest) -> FocusReport:
        has_selector = bool(
            request.model_config_path is not None
            or any(v is not None for v in request.confirmed.values())
            or any(v is not None for v in request.desired.values())
        )
        unresolved = (
            [
                UnresolvedItem(
                    kind="adapter_drift",
                    path="",
                    line=0,
                    reason=(
                        "The `generic` adapter provides repository conventions for `impact`, "
                        "not framework-specific Focus subsystem hooks."
                    ),
                )
            ]
            if has_selector
            else []
        )
        return FocusReport(
            repo={
                "path": str(graph.snapshot.repo),
                "rev": graph.snapshot.resolved_sha,
                "dirty": graph.snapshot.dirty,
                "adapter": self.name,
                "runtime_gate_regex": self.runtime_gate_pattern().pattern,
            },
            deployment={
                "confirmed": dict(request.confirmed),
                "desired": dict(request.desired),
                "input_usage": {
                    "confirmed": {k: {"reads": {}} for k in request.confirmed},
                    "desired": {k: {"reads": {}} for k in request.desired},
                },
                "input_labels": {},
                "missing": [],
                "model_config_path": str(request.model_config_path)
                if request.model_config_path
                else None,
            },
            groups={},
            unresolved=unresolved,
            stats={
                "phase1_ms": graph.phase1_ms,
                "focus_ms": 0.0,
                "ast_files_parsed": 0,
                "total_py_files": graph.snapshot.stats.total_py_files,
                "cache_hits": graph.snapshot.stats.cache_hits,
                "cache_misses": graph.snapshot.stats.cache_misses,
            },
        )
