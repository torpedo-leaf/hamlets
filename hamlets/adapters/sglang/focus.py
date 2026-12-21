"""SGLang Focus orchestration composing core SnapshotGraph + TriStateEvaluator across 4 subsystems."""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hamlets.adapters.sglang.focus_attention import _analyze_attention_group
from hamlets.adapters.sglang.focus_model import _analyze_model_group
from hamlets.adapters.sglang.focus_scheduler import _analyze_scheduler_group
from hamlets.adapters.sglang.focus_spec import _analyze_speculative_group
from hamlets.core.ast_support import load_model_config_architectures
from hamlets.core.graph import SnapshotGraph
from hamlets.schema import FocusGroup, FocusReport, UnresolvedItem

if TYPE_CHECKING:
    from hamlets.adapters.sglang.adapter import SGLangAdapter


class _ExpressionBindings(dict[str, Any]):
    """Only successful evaluation lookups count. Membership and display-only .get() do not."""

    def __init__(self, adapter: SGLangAdapter | None, inputs: dict[str, Any]) -> None:
        bindings = (
            adapter.focus_bindings(inputs)
            if adapter
            else {k: (k, v) for k, v in inputs.items()}
        )
        super().__init__((expr, value) for expr, (_, value) in bindings.items())
        self.sources = {expr: key for expr, (key, _) in bindings.items()}
        self.reads: set[str] = set()

    def __getitem__(self, expr: str) -> Any:
        value = super().__getitem__(expr)
        self.reads.add(expr)
        return value


def analyze_sglang_focus(
    graph: SnapshotGraph,
    adapter: SGLangAdapter | None = None,
    *,
    confirmed: dict[str, Any] | None = None,
    desired: dict[str, Any] | None = None,
    model_config_path: Path | None = None,
) -> FocusReport:
    """Run Focus analysis over an already-built `SnapshotGraph`.

    Preserves explicit `None` and `_`-prefixed user bindings in `confirmed` / `desired`.
    """
    t0 = time.monotonic()
    # Preserve explicit None values in confirmed/desired (distinguish omitted vs explicit None)
    conf: dict[str, Any] = dict(confirmed or {})
    des: dict[str, Any] = dict(desired or {})
    unresolved: list[UnresolvedItem] = []
    model_config_arch_candidates: list[str] = []

    if model_config_path is not None and not conf.get("arch"):
        try:
            archs = load_model_config_architectures(model_config_path)
            if len(archs) == 1:
                conf["arch"] = archs[0]
            elif len(archs) > 1:
                model_config_arch_candidates = archs
            else:
                unresolved.append(
                    UnresolvedItem(
                        kind="missing_model_arch",
                        path=str(model_config_path),
                        line=1,
                        reason="Model config JSON does not declare any `architectures` entries.",
                    )
                )
        except (OSError, json.JSONDecodeError) as exc:
            unresolved.append(
                UnresolvedItem(
                    kind="parse_error",
                    path=str(model_config_path),
                    line=1,
                    reason=f"Cannot read model config JSON: {exc}",
                )
            )

    expected_keys = (
        "arch",
        "role",
        "pp_size",
        "overlap",
        "role_switch",
        "attn_backend",
        "spec",
    )
    missing_keys = [
        k
        for k in expected_keys
        if (k not in conf or conf[k] is None) and (k not in des or des[k] is None)
    ]

    from hamlets.adapters.sglang.adapter import SGLangAdapter

    adapter = (
        adapter
        if adapter is not None
        else (graph.adapter if isinstance(graph.adapter, SGLangAdapter) else None)
    )
    confirmed_exprs = _ExpressionBindings(adapter, conf)
    desired_exprs = _ExpressionBindings(adapter, des)
    usage: dict[str, dict[str, dict[str, Any]]] = {
        "confirmed": {k: {"reads": {}} for k in conf},
        "desired": {k: {"reads": {}} for k in des},
    }
    rev = graph.snapshot.resolved_sha
    ast_cache: dict[str, ast.Module] = {}
    groups: dict[str, FocusGroup] = {}

    def collect(
        group: FocusGroup | None, gaps: list[UnresolvedItem], selector: str = ""
    ) -> None:
        unresolved.extend(gaps)
        if group is None:
            return
        groups[group.name] = group
        if selector and not (selector == "arch" and model_config_arch_candidates):
            kind = "confirmed" if conf.get(selector) is not None else "desired"
            if selector in usage[kind]:
                usage[kind][selector]["selector"] = group.name
        for kind, bindings in (
            ("confirmed", confirmed_exprs),
            ("desired", desired_exprs),
        ):
            for expr in sorted(bindings.reads):
                reads = usage[kind][bindings.sources[expr]]["reads"]
                reads.setdefault(group.name, []).append(expr)
            bindings.reads.clear()

    supplied = {
        k for inputs in (conf, des) for k, value in inputs.items() if value is not None
    }
    model = "arch" in supplied or model_config_path is not None
    attention = "attn_backend" in supplied
    speculative = "spec" in supplied
    # Raw expressions can explicitly bind None, unlike omitted structured options.
    bindings = supplied | confirmed_exprs.keys() | desired_exprs.keys()
    scheduler_keys = {
        "role",
        "role_switch",
        "overlap",
        "scheduler.disaggregation_mode",
        "scheduler.server_args.enable_pd_role_switch",
        "get_schedule().launches_before_result",
        "scheduler.enable_overlap_mlx",
    }
    # PP constrains other queries too. Only a standalone PP query requests event loops.
    pp_only = bool(bindings & {"pp_size", "get_parallel().pp_size"}) and not (
        model or attention or speculative
    )

    if model:
        collect(
            *_analyze_model_group(
                graph,
                adapter,
                conf,
                des,
                confirmed_exprs,
                desired_exprs,
                model_config_arch_candidates,
                ast_cache,
                rev,
            ),
            selector="arch",
        )
    if bindings & scheduler_keys or pp_only:
        collect(
            *_analyze_scheduler_group(
                graph, adapter, confirmed_exprs, desired_exprs, ast_cache, rev
            )
        )
    if attention:
        collect(
            *_analyze_attention_group(
                graph,
                adapter,
                conf,
                des,
                confirmed_exprs,
                desired_exprs,
                ast_cache,
                rev,
            ),
            selector="attn_backend",
        )
    if speculative:
        collect(
            *_analyze_speculative_group(
                graph,
                adapter,
                conf,
                des,
                confirmed_exprs,
                desired_exprs,
                ast_cache,
                rev,
            ),
            selector="spec",
        )

    dedup_unres: list[UnresolvedItem] = []
    seen_u: set[tuple[str, str, int, str]] = set()
    for u in unresolved:
        k = (u.kind, u.path, u.line, u.reason)
        if k not in seen_u:
            seen_u.add(k)
            dedup_unres.append(u)

    input_labels: dict[str, str] = {}
    for kind in ("confirmed", "desired"):
        for key, item in usage[kind].items():
            for grp_name, exprs in item["reads"].items():
                lbl = (
                    adapter.input_display_label(key, exprs)
                    if adapter is not None
                    else key
                )
                if lbl != key:
                    input_labels[f"{grp_name}:{key}"] = lbl

    return FocusReport(
        repo={
            "path": str(graph.snapshot.repo),
            "rev": rev,
            "dirty": graph.snapshot.dirty,
            "adapter": adapter.name if adapter else "generic",
            "runtime_gate_regex": adapter.runtime_gate_pattern().pattern
            if adapter
            else "",
        },
        deployment={
            "confirmed": dict(conf),
            "desired": dict(des),
            "input_usage": usage,
            "input_labels": input_labels,
            "missing": missing_keys,
            "model_config_path": str(model_config_path) if model_config_path else None,
        },
        groups=groups,
        unresolved=dedup_unres,
        stats={
            "phase1_ms": graph.phase1_ms,
            "focus_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "ast_files_parsed": len(ast_cache),
            "total_py_files": graph.snapshot.stats.total_py_files,
            "cache_hits": graph.snapshot.stats.cache_hits,
            "cache_misses": graph.snapshot.stats.cache_misses,
        },
    )
