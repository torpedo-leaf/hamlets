"""Stateless library-first Python API for Hamlets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hamlets.adapters.sglang import SGLangAdapter
from hamlets.core.diff import analyze_diff as _analyze_diff_core
from hamlets.core.focus import analyze_focus as _analyze_focus_core
from hamlets.core.resolve import SnapshotGraph
from hamlets.core.snapshot import BlobAstCache, SourceSnapshot
from hamlets.schema import FocusReport, ImpactReport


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
    adp = SGLangAdapter(extra_model_dirs=extra_model_dirs) if adapter == "sglang" else None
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
    repo_path = Path(repo).resolve()
    cache = BlobAstCache(cache_path)
    try:
        snap = (
            SourceSnapshot.from_git_rev(repo_path, rev, cache)
            if rev
            else SourceSnapshot.from_worktree(repo_path, cache)
        )
        adp = SGLangAdapter(extra_model_dirs=extra_model_dirs) if adapter == "sglang" else None
        graph = SnapshotGraph(snap, adapter=adp)
        report = graph.analyze_symbol(
            symbol,
            context=context,
            max_hops=max_hops,
            exhaustive=exhaustive,
        )
        if base and report.targets:
            t0 = report.targets[0]
            try:
                base_snap = SourceSnapshot.from_git_rev(repo_path, base, cache)
                if t0.path not in base_snap.path_to_sha:
                    exists_in_base = False
                else:
                    exists_in_base = _symbol_exists_in_decl(base_snap.get_decl(t0.path), t0.symbol, t0.granularity)
                report.query["base"] = base
                report.query["added_since_base"] = not exists_in_base
            except Exception:
                pass
        return report
    finally:
        cache.close()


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
    """Run offline pure-AST deployment Focus analysis (three-valued partial evaluation)."""
    return _analyze_focus_core(
        repo,
        rev=rev,
        adapter=adapter,
        extra_model_dirs=extra_model_dirs,
        extra_attn_registries=extra_attn_registries,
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
        cache_path=cache_path,
    )
