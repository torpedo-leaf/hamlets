"""Stateless library-first Python API for Hamlets."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hamlets.adapters import FocusProvider, FocusRequest, create_adapter
from hamlets.core.cache import BlobAstCache
from hamlets.core.diff import analyze_diff as _analyze_diff_core
from hamlets.core.graph import SnapshotGraph
from hamlets.core.index import extract_decl_and_tokens
from hamlets.core.snapshot import SourceSnapshot
from hamlets.schema import FocusReport, ImpactReport


def _annotate_added_since_base(
    repo_path: Path,
    report: ImpactReport,
    base: str,
    *,
    rev_cache: dict[str, str | None] | None = None,
    decl_cache: dict[tuple[str, str], Any] | None = None,
) -> None:
    if not report.targets:
        return
    t0 = report.targets[0]
    try:
        if rev_cache is not None and base in rev_cache:
            resolved_base = rev_cache[base]
        else:
            rev_proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo_path),
                    "rev-parse",
                    "--verify",
                    f"{base}^{{commit}}",
                ],
                capture_output=True,
                text=True,
            )
            resolved_base = (
                rev_proc.stdout.strip() if rev_proc.returncode == 0 else None
            )
            if rev_cache is not None:
                rev_cache[base] = resolved_base
        if not resolved_base:
            return
        dkey = (resolved_base, t0.path)
        if decl_cache is not None and dkey in decl_cache:
            base_decl = decl_cache[dkey]
        else:
            proc = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo_path),
                    "cat-file",
                    "-p",
                    f"{resolved_base}:{t0.path}",
                ],
                capture_output=True,
            )
            base_decl = (
                extract_decl_and_tokens(proc.stdout)[0]
                if proc.returncode == 0
                else None
            )
            if decl_cache is not None:
                decl_cache[dkey] = base_decl
        exists_in_base = base_decl is not None and _symbol_exists_in_decl(
            base_decl, t0.symbol, t0.granularity
        )
        report.query["base"] = base
        report.query["added_since_base"] = not exists_in_base
    except (
        AttributeError,
        OSError,
        subprocess.SubprocessError,
        UnicodeError,
        ValueError,
    ) as exc:
        report.query["base_annotation_error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }


class HamletsSession:
    """Reusable single-process session sharing Snapshot, SnapshotGraph, and BodyFacts across queries.

    Starts lazily for `focus` queries and promotes on demand to a full Phase 1 graph on the first
    `impact` query, eliminating repeated snapshot loads and graph builds in multi-query workflows.
    """

    def __init__(
        self,
        repo: str | Path,
        *,
        rev: str | None = None,
        adapter: str = "sglang",
        extra_model_dirs: tuple[str, ...] = (),
        extra_attn_registries: tuple[str, ...] = (),
        cache_path: Path | None = None,
        lazy: bool = True,
    ) -> None:
        self.repo_path = Path(repo).resolve()
        self.rev = rev
        self.adapter = create_adapter(
            adapter,
            extra_model_dirs=extra_model_dirs,
            extra_attn_registries=extra_attn_registries,
        )
        self._cache = BlobAstCache(cache_path)
        self._lazy_init = lazy
        self._snapshot: SourceSnapshot | None = None
        self._graph: SnapshotGraph | None = None
        self._models_preloaded: bool = False
        self._spec_preloaded: bool = False
        self._base_rev_cache: dict[str, str | None] = {}
        self._base_decl_cache: dict[tuple[str, str], Any] = {}
        self._closed = False

    def __enter__(self) -> HamletsSession:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._cache.close()

    def _ensure_graph(
        self,
        *,
        for_impact: bool,
        include_models: bool = True,
        include_spec: bool = True,
    ) -> SnapshotGraph:
        if self._closed:
            raise RuntimeError("HamletsSession is closed")
        preload_fn = getattr(self.adapter, "focus_preload_paths", None)

        def _call_preload(
            paths: set[str], *, inc_models: bool, inc_spec: bool
        ) -> set[str]:
            assert preload_fn is not None
            try:
                return set(
                    preload_fn(
                        paths,
                        include_models=inc_models,
                        include_spec=inc_spec,
                    )
                )
            except TypeError:
                return set(preload_fn(paths, include_models=inc_models))

        if self._graph is None:
            if not for_impact and self._lazy_init and preload_fn is not None:
                preload_holder: list[set[str]] = []

                def _filter_paths(all_paths: set[str]) -> set[str]:
                    selected = _call_preload(
                        all_paths,
                        inc_models=include_models,
                        inc_spec=include_spec,
                    )
                    preload_holder.append(selected)
                    return selected

                self._snapshot = (
                    SourceSnapshot.from_git_rev(
                        self.repo_path,
                        self.rev,
                        self._cache,
                        eager_path_filter=_filter_paths,
                        load_tokens=False,
                    )
                    if self.rev
                    else SourceSnapshot.from_worktree(
                        self.repo_path,
                        self._cache,
                        eager_path_filter=_filter_paths,
                        load_tokens=False,
                    )
                )
                self._graph = SnapshotGraph(
                    self._snapshot,
                    adapter=self.adapter,
                    lazy=True,
                    preload_paths=preload_holder[0] if preload_holder else None,
                    discover_registry=include_models,
                )
                self._models_preloaded = include_models
                self._spec_preloaded = include_spec
            else:
                self._snapshot = (
                    SourceSnapshot.from_git_rev(self.repo_path, self.rev, self._cache)
                    if self.rev
                    else SourceSnapshot.from_worktree(self.repo_path, self._cache)
                )
                self._graph = SnapshotGraph(self._snapshot, adapter=self.adapter)
                self._models_preloaded = True
                self._spec_preloaded = True
            return self._graph

        if for_impact:
            self._graph.ensure_full_impact_graph()
            self._models_preloaded = True
            self._spec_preloaded = True
        else:
            need_models = include_models and not self._models_preloaded
            need_spec = include_spec and not self._spec_preloaded
            if (
                (need_models or need_spec)
                and preload_fn is not None
                and self._snapshot is not None
            ):
                seeds = _call_preload(
                    set(self._snapshot.path_to_sha.keys()),
                    inc_models=need_models,
                    inc_spec=need_spec,
                )
                self._graph.ensure_paths_indexed(seeds)
            if need_models:
                self._graph.ensure_registry()
                self._models_preloaded = True
            if need_spec:
                self._spec_preloaded = True
        return self._graph

    def analyze_symbol(
        self,
        symbol: str,
        *,
        base: str | None = None,
        context: dict[str, str] | None = None,
        max_hops: int = 4,
        exhaustive: bool = False,
    ) -> ImpactReport:
        graph = self._ensure_graph(for_impact=True)
        report = graph.analyze_symbol(
            symbol,
            context=context,
            max_hops=max_hops,
            exhaustive=exhaustive,
        )
        if base:
            _annotate_added_since_base(
                self.repo_path,
                report,
                base,
                rev_cache=self._base_rev_cache,
                decl_cache=self._base_decl_cache,
            )
        return report

    def analyze_symbols(
        self,
        symbols: Sequence[str],
        *,
        base: str | None = None,
        context: dict[str, str] | None = None,
        max_hops: int = 4,
        exhaustive: bool = False,
    ) -> list[ImpactReport]:
        if not symbols:
            return []
        self._ensure_graph(for_impact=True)
        return [
            self.analyze_symbol(
                sym,
                base=base,
                context=context,
                max_hops=max_hops,
                exhaustive=exhaustive,
            )
            for sym in symbols
        ]

    def analyze_focus(
        self,
        *,
        arch: str | None = None,
        model_config: str | Path | None = None,
        role: str | None = None,
        pp_size: int | None = None,
        overlap: bool | None = None,
        role_switch: bool | None = None,
        attn_backend: str | None = None,
        spec: str | None = None,
        confirmed: dict[str, Any] | None = None,
        desired: dict[str, Any] | None = None,
    ) -> FocusReport:
        if self._closed:
            raise RuntimeError("HamletsSession is closed")
        if not isinstance(self.adapter, FocusProvider):
            adp_name = getattr(self.adapter, "name", type(self.adapter).__name__)
            raise ValueError(f"Adapter `{adp_name}` does not support focus analysis")
        merged_conf: dict[str, Any] = dict(confirmed or {})
        if arch is not None:
            merged_conf["arch"] = arch
        if role is not None:
            if not isinstance(role, str):
                raise ValueError(f"`role` must be a string, got {type(role).__name__}")
            merged_conf["role"] = role.lower()
        if pp_size is not None:
            if isinstance(pp_size, bool):
                raise ValueError("`pp_size` must be an integer, not bool")
            merged_conf["pp_size"] = int(pp_size)
        if overlap is not None:
            if not isinstance(overlap, bool):
                raise ValueError(
                    f"`overlap` must be a boolean, got {type(overlap).__name__}"
                )
            merged_conf["overlap"] = overlap
        if role_switch is not None:
            if not isinstance(role_switch, bool):
                raise ValueError(
                    f"`role_switch` must be a boolean, got {type(role_switch).__name__}"
                )
            merged_conf["role_switch"] = role_switch
        if attn_backend is not None:
            if not isinstance(attn_backend, str):
                raise ValueError(
                    f"`attn_backend` must be a string, got {type(attn_backend).__name__}"
                )
            merged_conf["attn_backend"] = attn_backend
        if spec is not None:
            if not isinstance(spec, str):
                raise ValueError(f"`spec` must be a string, got {type(spec).__name__}")
            merged_conf["spec"] = spec

        des_map = dict(desired or {})
        include_models = (
            merged_conf.get("arch") is not None
            or des_map.get("arch") is not None
            or model_config is not None
        )
        include_spec = (
            merged_conf.get("spec") is not None or des_map.get("spec") is not None
        )
        graph = self._ensure_graph(
            for_impact=False,
            include_models=include_models,
            include_spec=include_spec,
        )
        cfg_path = Path(model_config).expanduser().resolve() if model_config else None
        req = FocusRequest(
            confirmed=merged_conf,
            desired=des_map,
            model_config_path=cfg_path,
        )
        return self.adapter.analyze_focus(graph, req)

    def analyze_diff(
        self,
        *,
        base: str = "HEAD",
        head: str | None = None,
        diff_mode: str = "exact",
        context: dict[str, str] | None = None,
        max_hops: int = 4,
        exhaustive: bool = False,
        max_targets: int | None = None,
        path_prefixes: tuple[str, ...] = (),
    ) -> ImpactReport:
        if self._closed:
            raise RuntimeError("HamletsSession is closed")
        # Reuse and retain the session's snapshot/graph when diffing against the session's head.
        eff_head_graph: SnapshotGraph | None = None
        if head is None and self.rev is None:
            eff_head_graph = self._ensure_graph(for_impact=True)
        elif head is not None and self.rev is not None:
            if head == self.rev:
                eff_head_graph = self._ensure_graph(for_impact=True)
            else:
                eff_head_graph = self._graph
        return _analyze_diff_core(
            self.repo_path,
            base=base,
            head=head,
            diff_mode=diff_mode,
            adapter=self.adapter,
            context=context,
            max_hops=max_hops,
            exhaustive=exhaustive,
            max_targets=max_targets,
            path_prefixes=path_prefixes,
            _cache=self._cache,
            _head_graph=eff_head_graph,
            _reuse_snapshot=self._snapshot,
        )


def analyze_diff(
    repo: str | Path,
    *,
    base: str = "HEAD",
    head: str | None = None,
    diff_mode: str = "exact",
    adapter: str = "sglang",
    extra_model_dirs: tuple[str, ...] = (),
    context: dict[str, str] | None = None,
    max_hops: int = 4,
    cache_path: Path | None = None,
    exhaustive: bool = False,
    max_targets: int | None = None,
    path_prefixes: tuple[str, ...] = (),
) -> ImpactReport:
    """Run offline pure-AST dual-snapshot Git diff impact analysis."""
    adp = create_adapter(adapter, extra_model_dirs=extra_model_dirs)
    return _analyze_diff_core(
        repo,
        base=base,
        head=head,
        diff_mode=diff_mode,
        adapter=adp,
        context=context,
        max_hops=max_hops,
        cache_path=cache_path,
        exhaustive=exhaustive,
        max_targets=max_targets,
        path_prefixes=path_prefixes,
    )


def _symbol_exists_in_decl(decl: Any, target_sym: str, granularity: str) -> bool:
    tail = target_sym.split("::", 1)[1] if "::" in target_sym else target_sym
    if granularity == "function":
        return any(fn.name == tail for fn in decl.functions)
    if granularity == "class":
        return any(c.name == tail for c in decl.classes)
    if granularity == "method" and "." in tail:
        cname, mkey = tail.split(".", 1)
        for c in decl.classes:
            if c.name == cname:
                return any(m.symbol_key == mkey or m.name == mkey for m in c.methods)
        return False
    if granularity == "class_attr" and "." in tail:
        cname, aname = tail.split(".", 1)
        for c in decl.classes:
            if c.name == cname:
                return any(a.name == aname for a in c.class_attrs)
        return False
    return True


def analyze_symbol(
    repo: str | Path,
    symbol: str,
    *,
    rev: str | None = None,
    base: str | None = None,
    adapter: str = "sglang",
    extra_model_dirs: tuple[str, ...] = (),
    context: dict[str, str] | None = None,
    max_hops: int = 4,
    cache_path: Path | None = None,
    exhaustive: bool = False,
) -> ImpactReport:
    """Run offline pure-AST reverse impact analysis for a single symbol."""
    with HamletsSession(
        repo,
        rev=rev,
        adapter=adapter,
        extra_model_dirs=extra_model_dirs,
        cache_path=cache_path,
        lazy=False,
    ) as sess:
        return sess.analyze_symbol(
            symbol,
            base=base,
            context=context,
            max_hops=max_hops,
            exhaustive=exhaustive,
        )


def analyze_symbols(
    repo: str | Path,
    symbols: Sequence[str],
    *,
    rev: str | None = None,
    base: str | None = None,
    adapter: str = "sglang",
    extra_model_dirs: tuple[str, ...] = (),
    context: dict[str, str] | None = None,
    max_hops: int = 4,
    cache_path: Path | None = None,
    exhaustive: bool = False,
) -> list[ImpactReport]:
    """Run reverse impact analysis for multiple symbols sharing one Snapshot and SnapshotGraph."""
    if not symbols:
        return []
    with HamletsSession(
        repo,
        rev=rev,
        adapter=adapter,
        extra_model_dirs=extra_model_dirs,
        cache_path=cache_path,
        lazy=False,
    ) as sess:
        return sess.analyze_symbols(
            symbols,
            base=base,
            context=context,
            max_hops=max_hops,
            exhaustive=exhaustive,
        )


def analyze_focus(
    repo: str | Path,
    *,
    rev: str | None = None,
    adapter: str = "sglang",
    extra_model_dirs: tuple[str, ...] = (),
    extra_attn_registries: tuple[str, ...] = (),
    arch: str | None = None,
    model_config: str | Path | None = None,
    role: str | None = None,
    pp_size: int | None = None,
    overlap: bool | None = None,
    role_switch: bool | None = None,
    attn_backend: str | None = None,
    spec: str | None = None,
    confirmed: dict[str, Any] | None = None,
    desired: dict[str, Any] | None = None,
    cache_path: Path | None = None,
) -> FocusReport:
    """Run offline pure-AST deployment Focus analysis via the selected adapter's FocusProvider."""
    with HamletsSession(
        repo,
        rev=rev,
        adapter=adapter,
        extra_model_dirs=extra_model_dirs,
        extra_attn_registries=extra_attn_registries,
        cache_path=cache_path,
        lazy=True,
    ) as sess:
        return sess.analyze_focus(
            arch=arch,
            model_config=model_config,
            role=role,
            pp_size=pp_size,
            overlap=overlap,
            role_switch=role_switch,
            attn_backend=attn_backend,
            spec=spec,
            confirmed=confirmed,
            desired=desired,
        )
