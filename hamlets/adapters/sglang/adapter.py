"""SGLang repository adapter: model registry, test separation, guards, and deployment conventions.

Strictly follows `sglang/srt/models/registry.py`'s non-recursive `pkgutil.iter_modules`
discovery (`if not ispkg`), physically isolated from `sglang/multimodal_gen/`.
Never imports or executes target code.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from hamlets.adapters.base import FocusRequest, RegistryEntry
from hamlets.schema import FocusReport, UnresolvedItem

if TYPE_CHECKING:
    from hamlets.adapters.sglang.spec_profile import SpecProfile
    from hamlets.core.facts import CallFact
    from hamlets.core.graph import SnapshotGraph


_SGLANG_RUNTIME_GATED_RE = re.compile(
    r"(SGLANG_[A-Z0-9_]+|envs\.[A-Z0-9_]+|os\.environ|get_bool_env_var|get_int_env_var|getenv|"
    r"_is_gfx\w*|_is_hip\b|_is_cuda\b|_is_npu\b|_is_rocm\b|_is_sm\d+|"
    r"is_hopper|is_blackwell|is_cuda|is_hip|is_npu|is_rocm|is_gfx\w*|torch\.cuda)"
)


@dataclass(frozen=True)
class AttentionFactoryEntry:
    backend_name: str
    path: str
    func_name: str
    line: int


class SGLangAdapter:
    name = "sglang"
    _ROOT_PREFIXES: tuple[str, ...] = ("python/sglang/srt", "sglang/srt")

    @classmethod
    def detect_root_prefix(
        cls,
        paths: Iterable[str],
        *,
        extra_model_dirs: tuple[str, ...] = (),
        extra_attn_registries: tuple[str, ...] = (),
    ) -> str | None:
        """Detect the active SGLang root prefix strictly from root-relative snapshot paths."""
        path_list = list(paths)
        for pref in cls._ROOT_PREFIXES:
            lead = pref + "/"
            if any(p.startswith(lead) for p in path_list):
                return pref
        if extra_model_dirs or extra_attn_registries:
            return cls._ROOT_PREFIXES[0]
        return None

    @classmethod
    def matches_snapshot_paths(
        cls,
        paths: Iterable[str],
        *,
        extra_model_dirs: tuple[str, ...] = (),
        extra_attn_registries: tuple[str, ...] = (),
    ) -> bool:
        """Detect SGLang layout strictly from root-relative snapshot paths."""
        return (
            cls.detect_root_prefix(
                paths,
                extra_model_dirs=extra_model_dirs,
                extra_attn_registries=extra_attn_registries,
            )
            is not None
        )

    def __init__(
        self,
        extra_model_dirs: tuple[str, ...] = (),
        extra_attn_registries: tuple[str, ...] = (),
        *,
        root_prefix: str = "python/sglang/srt",
    ) -> None:
        self.root_prefix: str = root_prefix.rstrip("/")
        self._test_kit_parts: tuple[str, ...] = (
            *PurePosixPath(self.root_prefix).parent.parts,
            "test",
        )
        # Primary non-recursive model package directory matching srt/models/registry.py
        self.model_dirs: tuple[str, ...] = (
            f"{self.root_prefix}/models",
            *extra_model_dirs,
        )
        self.attention_registry_paths: tuple[str, ...] = (
            f"{self.root_prefix}/layers/attention/attention_registry.py",
            *extra_attn_registries,
        )
        self.scheduler_path: str = f"{self.root_prefix}/managers/scheduler.py"
        self.scheduler_dispatch_func: str = "dispatch_event_loop"
        self.scheduler_class: str = "Scheduler"
        self.spec_info_path: str = f"{self.root_prefix}/speculative/spec_info.py"
        self.spec_registry_path: str = (
            f"{self.root_prefix}/speculative/spec_registry.py"
        )
        self.spec_algo_class: str = "SpeculativeAlgorithm"

    def _is_direct_model_module(self, rel_path: str) -> bool:
        """Non-recursive check matching `pkgutil.iter_modules` (`if not ispkg`)."""
        p = PurePosixPath(rel_path)
        if p.name in ("__init__.py", "registry.py"):
            return False
        parent = p.parent.as_posix()
        for mdir in self.model_dirs:
            if parent == mdir.rstrip("/"):
                return True
        return False

    def focus_preload_paths(
        self,
        all_paths: set[str],
        *,
        include_models: bool = True,
        include_spec: bool = True,
    ) -> set[str]:
        """Minimal seed set for lazy Focus graphs (avoids deserializing unused subsystems)."""
        seeds: set[str] = set()
        base_paths: list[str] = [self.scheduler_path, *self.attention_registry_paths]
        if include_spec:
            base_paths.extend((self.spec_info_path, self.spec_registry_path))
        for p in base_paths:
            if p in all_paths:
                seeds.add(p)
        if include_models:
            dir_prefixes = tuple(d.rstrip("/") + "/" for d in self.model_dirs)
            for p in all_paths:
                if p.startswith(dir_prefixes) or "/models/" in p:
                    seeds.add(p)
        return seeds

    def is_isolated_subpackage(self, candidate_path: str, target_path: str) -> bool:
        return (
            "multimodal_gen" in candidate_path and "multimodal_gen" not in target_path
        )

    def is_model_target(
        self,
        target_path: str,
        target_cls_id: str | None,
        class_to_entries: dict[str, list[RegistryEntry]],
    ) -> bool:
        return self._is_direct_model_module(target_path) or bool(
            target_cls_id and target_cls_id in class_to_entries
        )

    def runtime_gate_pattern(self) -> re.Pattern[str]:
        return _SGLANG_RUNTIME_GATED_RE

    def input_display_label(self, key: str, expressions: Iterable[str]) -> str:
        if key == "role" and "scheduler.disaggregation_mode" in expressions:
            return "PD worker role"
        return key

    def submodule_factory_names(self) -> frozenset[str]:
        return self.LAYER_FACTORY_NAMES

    def match_dynamic_dispatch(self, call: CallFact) -> str | None:
        if (
            call.attr_name == "resolve_model_cls"
            or call.target_name == "resolve_model_cls"
        ):
            return (
                "Dynamic ModelRegistry.resolve_model_cls call in candidate scope "
                "cannot be statically resolved."
            )
        return None

    def discover_model_registry(
        self, graph: SnapshotGraph
    ) -> tuple[
        dict[str, list[RegistryEntry]],
        dict[str, list[RegistryEntry]],
        list[UnresolvedItem],
    ]:
        """Scan configured model dirs for static/dynamic `EntryClass` bindings.

        Returns:
          - arch_to_entries: arch_name -> list[RegistryEntry]
          - class_to_entries: canonical "path::ClassName" -> list[RegistryEntry]
          - unresolved: dynamic or unresolvable EntryClass registrations
        """
        arch_to_entries: dict[str, list[RegistryEntry]] = {}
        class_to_entries: dict[str, list[RegistryEntry]] = {}
        unresolved: list[UnresolvedItem] = []

        for rel_path in sorted(graph.snapshot.path_to_sha.keys()):
            if not self._is_direct_model_module(rel_path):
                continue
            decl = graph.snapshot.get_decl(rel_path)
            if decl.parse_error:
                unresolved.append(
                    UnresolvedItem(
                        kind="parse_error",
                        path=rel_path,
                        line=1,
                        reason=f"Cannot inspect model registration: {decl.parse_error}",
                    )
                )
                continue

            entry_bindings = sorted(
                (b for b in decl.top_bindings if b.name == "EntryClass"),
                key=lambda b: b.lineno,
            )
            mod_entries: list[RegistryEntry] = []
            mod_unresolved: list[UnresolvedItem] = []
            for b in entry_bindings:
                if b.kind == "dynamic" or not b.items:
                    if not b.is_conditional:
                        # Unconditional dynamic rebinding overwrites prior bindings and clears stale unresolved items
                        mod_entries.clear()
                        mod_unresolved.clear()
                    else:
                        # Conditional dynamic override downgrades all prior static entries to candidate
                        mod_entries = [
                            RegistryEntry(
                                arch_name=e.arch_name,
                                class_id=e.class_id,
                                reg_path=e.reg_path,
                                reg_line=e.reg_line,
                                reexported=e.reexported,
                                is_conditional=True,
                            )
                            for e in mod_entries
                        ]
                    mod_unresolved.append(
                        UnresolvedItem(
                            kind="dynamic_registry",
                            path=rel_path,
                            line=b.lineno,
                            reason="EntryClass is bound dynamically and cannot be resolved statically without executing target code.",
                            raw_expr=b.raw_expr,
                        )
                    )
                    continue

                if not b.is_conditional:
                    # Unconditional static assignment resets prior conditional/static entries and clears stale unresolved items
                    mod_entries.clear()
                    mod_unresolved.clear()
                else:
                    # Conditional static override downgrades prior entries to candidate
                    mod_entries = [
                        RegistryEntry(
                            arch_name=e.arch_name,
                            class_id=e.class_id,
                            reg_path=e.reg_path,
                            reg_line=e.reg_line,
                            reexported=e.reexported,
                            is_conditional=True,
                        )
                        for e in mod_entries
                    ]

                def _resolve_entry_item_at_line(
                    item_expr: str,
                    at_lineno: int,
                    visited: frozenset[str] = frozenset(),
                ) -> tuple[list[tuple[str, bool]], bool]:
                    """Recursively resolve `item_expr` respecting top-level binding order before `at_lineno`.

                    Returns `(list[(cid, is_conditional)], saw_dynamic)`. Conditionality propagates
                    along alias chains (e.g. `Alias = First; if flag: Alias = Later; EntryClass = Alias`).
                    """
                    if "." not in item_expr and item_expr not in visited:
                        prior = sorted(
                            (
                                tb
                                for tb in decl.top_bindings
                                if tb.name == item_expr and tb.lineno < at_lineno
                            ),
                            key=lambda tb: tb.lineno,
                        )
                        if prior:
                            eff_targets: list[tuple[str, int, bool]] = []
                            saw_dynamic = False
                            for pb in prior:
                                if pb.kind in ("name", "attr") and pb.items:
                                    if not pb.is_conditional:
                                        eff_targets = [(pb.items[0], pb.lineno, False)]
                                        saw_dynamic = False
                                    else:
                                        # Conditional override downgrades prior bindings to conditional.
                                        eff_targets = [
                                            (t, ln, True) for t, ln, _ in eff_targets
                                        ]
                                        eff_targets.append(
                                            (pb.items[0], pb.lineno, True)
                                        )
                                else:
                                    if not pb.is_conditional:
                                        eff_targets.clear()
                                    else:
                                        eff_targets = [
                                            (t, ln, True) for t, ln, _ in eff_targets
                                        ]
                                    saw_dynamic = True
                            out_map: dict[str, bool] = {}
                            next_visited = visited | {item_expr}
                            for tgt, tgt_line, hop_cond in eff_targets:
                                sub_items, sub_dyn = _resolve_entry_item_at_line(
                                    tgt, tgt_line, next_visited
                                )
                                saw_dynamic = saw_dynamic or sub_dyn
                                for cid, sub_cond in sub_items:
                                    eff_cond = hop_cond or sub_cond
                                    out_map[cid] = (
                                        out_map[cid] or eff_cond
                                        if cid in out_map
                                        else eff_cond
                                    )
                            return list(out_map.items()), saw_dynamic
                    return [
                        (cid, False)
                        for cid in graph.resolve_name_in_module(rel_path, item_expr)
                    ], False

                for raw_item in b.items:
                    resolved, item_dynamic = _resolve_entry_item_at_line(
                        raw_item, b.lineno
                    )
                    if item_dynamic or not resolved:
                        mod_unresolved.append(
                            UnresolvedItem(
                                kind="dynamic_registry",
                                path=rel_path,
                                line=b.lineno,
                                reason=f"EntryClass item `{raw_item}` could not be resolved to a static class definition.",
                                raw_expr=b.raw_expr,
                            )
                        )
                        if not resolved:
                            continue
                    for cid, item_cond in resolved:
                        cpath, cname = cid.split("::", 1)
                        arch_name = cname.split(".")[-1]
                        mod_entries.append(
                            RegistryEntry(
                                arch_name=arch_name,
                                class_id=cid,
                                reg_path=rel_path,
                                reg_line=b.lineno,
                                reexported=(cpath != rel_path),
                                is_conditional=(
                                    b.is_conditional or item_cond or item_dynamic
                                ),
                            )
                        )

            unresolved.extend(mod_unresolved)
            for entry in mod_entries:
                arch_to_entries.setdefault(entry.arch_name, []).append(entry)
                class_to_entries.setdefault(entry.class_id, []).append(entry)

        return arch_to_entries, class_to_entries, unresolved

    @staticmethod
    def _is_test_symbol(symbol_name: str) -> bool:
        if not symbol_name:
            return False
        parts = symbol_name.split(".")
        func = parts[-1]
        cls = parts[0] if len(parts) > 1 else ""
        return (
            func.startswith("test_")
            or cls.startswith("Test")
            or cls.endswith("TestCase")
            or func.endswith("TestCase")
        )

    def classify_test_subsystem(
        self, rel_path: str, symbol_name: str = ""
    ) -> str | None:
        """Return subsystem tag if `(rel_path, symbol_name)` is an executable test, else None.

        Separates shared test infrastructure under `python/sglang/test/` (e.g. `test_utils.py`,
        which hosts reusable benchmark/runtime helpers alongside `CustomTestCase`) from executable
        test cases so cross-file production/benchmark callers are not misrouted out of `facts_external`.
        """
        p = PurePosixPath(rel_path)
        parts = p.parts
        if parts and parts[0] == "test":
            return "test"
        # Shared helper/kit modules inside `<pkg>/test/`: only executable test symbols count as tests
        tk_len = len(self._test_kit_parts)
        if len(parts) >= tk_len and parts[:tk_len] == self._test_kit_parts:
            if symbol_name:
                return "subpackage_test" if self._is_test_symbol(symbol_name) else None
            # File-level: treat pure `test_*` modules except shared `test_utils.py` as tests
            if p.name == "test_utils.py" or "kits" in parts or "mock_model" in parts:
                return None
            return (
                "subpackage_test"
                if (p.name.startswith("test_") or p.name.endswith("_test.py"))
                else None
            )
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            if "multimodal_gen" in parts:
                return "multimodal_gen_test"
            if "kernels" in parts:
                return "kernels_test"
            return "subpackage_test"
        if "tests" in parts:
            return "tests"
        return None

    def matches_context(
        self, entrypoints: tuple[str, ...], path: str, context: dict[str, str]
    ) -> bool:
        """Grouping/sorting helper ONLY — never filters out callers or tests."""
        if not context:
            return False
        arch = context.get("arch") or context.get("architecture")
        if arch:
            if arch in entrypoints:
                return True
            arch_low = arch.lower()
            stem = PurePosixPath(path).stem.lower()
            if stem and stem in arch_low and len(stem) >= 4:
                return True
        return False

    def classify_guard_category(self, expr: str, kind: str = "") -> str:
        """Tag a guard predicate with a coarse SGLang category (non-pruning)."""
        low = expr.lower()
        if kind in ("vars_get", "class_attr_decl"):
            return "model_capability"
        if (
            kind == "with_lock"
            or "_lock" in low
            or "rlock" in low
            or "nullcontext" in low
        ):
            return "lock_concurrency"
        if (
            "vars(" in low
            or "supports_" in low
            or "is_multimodal" in low
            or "model_config" in low
        ):
            return "model_capability"
        if (
            "speculative" in low
            or "draft_config" in low
            or "is_draft_model" in low
            or "eagle" in low
        ):
            return "speculative"
        if (
            "disagg" in low
            or "bootstrap_room" in low
            or "bootstrap_host" in low
            or "pd_role" in low
            or "language_only" in low
            or "defer_decode_allocation" in low
            or "state_type" in low
        ):
            return "disagg_role"
        if "pp_size" in low or "overlap" in low or "dp_size" in low or "tp_size" in low:
            return "scheduler_dispatch"
        if (
            "session_id" in low
            or "session_params" in low
            or "need_wait_for_mm_inputs" in low
            or "obj." in low
            or "item." in low
            or "req." in low
        ):
            return "request_field"
        if "envs." in low or "os.environ" in low or "os.getenv" in low:
            return "env_var"
        if kind == "getattr":
            # Inspect the full first argument expression of `getattr(recv, attr, ...)`, not the attr name.
            recv_low = ""
            try:
                parsed = ast.parse(expr, mode="eval").body
                if isinstance(parsed, ast.Call) and parsed.args:
                    recv_low = ast.unparse(parsed.args[0]).lower()
            except SyntaxError:
                recv_low = low.split("(", 1)[-1].split(",", 1)[0]
            if "cls" in recv_low:
                return "model_capability"
        return "other_runtime"

    def guard_category_priority(self) -> tuple[str, ...]:
        return (
            "model_capability",
            "speculative",
            "request_field",
            "lock_concurrency",
            "disagg_role",
            "scheduler_dispatch",
            "env_var",
            "other_runtime",
        )

    def evaluate_guard_context(
        self, expr: str, category: str, context: dict[str, str]
    ) -> str:
        """Non-pruning annotation comparing a guard against optional user-provided context."""
        if not context:
            return ""
        low = expr.lower()
        if category == "request_field":
            return "unconfirmed_runtime"
        if category == "disagg_role" and "role" in context:
            role = context["role"].lower()
            if "disaggregation_mode" in low:
                if f'"{role}"' in low or f"'{role}'" in low or f".{role}" in low:
                    return "known_match"
                for other in ("null", "prefill", "decode"):
                    if other != role and (
                        f'"{other}"' in low or f"'{other}'" in low or f".{other}" in low
                    ):
                        return "other_context"
            return "unconfirmed_input"
        if category == "scheduler_dispatch":
            if "pp_size" in low and "pp_size" in context:
                return "known_match"
            if "overlap" in low and "overlap" in context:
                return "known_match"
            return "unconfirmed_input"
        if category == "speculative":
            if (
                "draft" in low
                and "draft_arch" not in context
                and "draft_model" not in context
            ):
                return "unconfirmed_input"
            spec_val = (
                context.get("spec") or context.get("speculative_algorithm") or ""
            ).lower()
            if spec_val and spec_val in low:
                return "known_match"
            return "unconfirmed_input"
        if category == "model_capability":
            if (
                "draft_config" in low
                and "draft_arch" not in context
                and "draft_model" not in context
            ):
                return "unconfirmed_input"
            arch = context.get("arch") or context.get("architecture")
            if arch and arch in expr:
                return "known_match"
            return "unconfirmed_input"
        return "unconfirmed_input"

    def discover_attention_backends(
        self, graph: SnapshotGraph
    ) -> tuple[dict[str, list[AttentionFactoryEntry]], list[UnresolvedItem]]:
        """Statically scan `@register_attention_backend("<name>")` decorators (zero execution)."""
        backends: dict[str, list[AttentionFactoryEntry]] = {}
        unresolved: list[UnresolvedItem] = []

        for rel_path in self.attention_registry_paths:
            if rel_path not in graph.snapshot.path_to_sha:
                continue
            try:
                src = graph.snapshot.get_source(rel_path)
                tree = ast.parse(src, filename=rel_path)
            except (KeyError, SyntaxError) as exc:
                unresolved.append(
                    UnresolvedItem(
                        kind="parse_error",
                        path=rel_path,
                        line=1,
                        reason=f"Cannot parse attention registry: {exc}",
                    )
                )
                continue

            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for dec in node.decorator_list:
                    if not isinstance(dec, ast.Call):
                        continue
                    fname = ""
                    if isinstance(dec.func, ast.Name):
                        fname = dec.func.id
                    elif isinstance(dec.func, ast.Attribute):
                        fname = dec.func.attr
                    if fname != "register_attention_backend":
                        continue
                    if (
                        dec.args
                        and isinstance(dec.args[0], ast.Constant)
                        and isinstance(dec.args[0].value, str)
                    ):
                        bname = dec.args[0].value
                        backends.setdefault(bname, []).append(
                            AttentionFactoryEntry(
                                backend_name=bname,
                                path=rel_path,
                                func_name=node.name,
                                line=node.lineno,
                            )
                        )
                    else:
                        unresolved.append(
                            UnresolvedItem(
                                kind="dynamic_registry",
                                path=rel_path,
                                line=dec.lineno,
                                reason="Dynamic @register_attention_backend argument cannot be resolved statically.",
                                raw_expr=ast.unparse(dec),
                            )
                        )
        return backends, unresolved

    def derive_spec_profile(
        self, graph: SnapshotGraph, ast_cache: dict[str, ast.Module]
    ) -> SpecProfile:
        from hamlets.adapters.sglang.spec_profile import derive_spec_profile

        return derive_spec_profile(graph, self, ast_cache)

    def focus_bindings(self, src: dict[str, Any]) -> dict[str, tuple[str, Any]]:
        """Map each canonical expression to its originating input and normalized value.

        Explicit expressions override aliases, including when the explicit value is None.
        Speculative `self.is_*()` predicates are derived from snapshot AST and scoped
        exclusively to `SpeculativeAlgorithm.create_worker` rather than injected globally.
        """
        dst: dict[str, tuple[str, Any]] = {}
        if "role" in src and src["role"] is not None:
            role = str(src["role"]).strip().lower()
            dst["scheduler.disaggregation_mode"] = ("role", role)
            dst["server_args.disaggregation_mode"] = ("role", role)
        if "pp_size" in src and src["pp_size"] is not None:
            pp = int(src["pp_size"])
            dst["get_parallel().pp_size"] = ("pp_size", pp)
            dst["server_args.pp_size"] = ("pp_size", pp)
            dst["self.pp_group.world_size"] = ("pp_size", pp)
        if "overlap" in src and src["overlap"] is not None:
            ov = bool(src["overlap"])
            dst["get_schedule().launches_before_result"] = ("overlap", ov)
            dst["server_args.disable_overlap_schedule"] = ("overlap", not ov)
        if "role_switch" in src and src["role_switch"] is not None:
            rs = bool(src["role_switch"])
            dst["scheduler.server_args.enable_pd_role_switch"] = ("role_switch", rs)
            dst["get_disagg().enable_pd_role_switch"] = ("role_switch", rs)
            dst["server_args.enable_pd_role_switch"] = ("role_switch", rs)
        if "spec" in src and src["spec"] is not None:
            spec_up = str(src["spec"]).strip().upper()
            dst["server_args.speculative_algorithm"] = ("spec", spec_up)
            dst["get_spec().speculative_algorithm"] = ("spec", spec_up)
            dst["get_spec().algorithm"] = ("spec", spec_up)
        # Forward arbitrary `--set` / `--desired` expression bindings verbatim (including explicit None & _flags)
        reserved = {
            "arch",
            "role",
            "pp_size",
            "overlap",
            "role_switch",
            "attn_backend",
            "spec",
        }
        for k, v in src.items():
            if k not in reserved:
                dst[k] = (k, v)
        return dst

    STR_COMPARABLE_ENUMS: frozenset[str] = frozenset({"DisaggregationMode"})
    LAYER_FACTORY_NAMES: frozenset[str] = frozenset({"make_layers", "make_pp_layers"})

    def make_evaluator(
        self,
        graph: SnapshotGraph,
        rel_path: str,
        confirmed_env: Any,
        desired_env: Any = None,
    ) -> Any:
        from hamlets.core.eval import TriStateEvaluator

        return TriStateEvaluator(
            graph,
            rel_path,
            confirmed_env,
            desired_env,
            str_comparable_enums=self.STR_COMPARABLE_ENUMS,
            layer_factory_names=self.LAYER_FACTORY_NAMES,
        )

    def analyze_focus(self, graph: SnapshotGraph, request: FocusRequest) -> FocusReport:
        from hamlets.adapters.sglang.focus import analyze_sglang_focus

        return analyze_sglang_focus(
            graph,
            self,
            confirmed=request.confirmed,
            desired=request.desired,
            model_config_path=request.model_config_path,
        )
