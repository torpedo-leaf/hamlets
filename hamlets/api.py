"""Stateless library-first Python API for Hamlets."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

from hamlets.adapters import FocusProvider, FocusRequest, create_adapter
from hamlets.core.diff import analyze_diff as _analyze_diff_core
from hamlets.core.index import extract_file_facts
from hamlets.core.graph import SnapshotGraph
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
    repo_path = Path(repo).resolve()
    cache = BlobAstCache(cache_path)
    try:
        snap = (
            SourceSnapshot.from_git_rev(repo_path, rev, cache)
            if rev
            else SourceSnapshot.from_worktree(repo_path, cache)
        )
        adp = create_adapter(adapter, extra_model_dirs=extra_model_dirs)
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
                rev_proc = subprocess.run(
                    ["git", "-C", str(repo_path), "rev-parse", "--verify", f"{base}^{{commit}}"],
                    capture_output=True,
                    text=True,
                )
                if rev_proc.returncode == 0:
                    resolved_base = rev_proc.stdout.strip()
                    proc = subprocess.run(
                        ["git", "-C", str(repo_path), "cat-file", "-p", f"{resolved_base}:{t0.path}"],
                        capture_output=True,
                    )
                    if proc.returncode != 0:
                        exists_in_base = False
                    else:
                        base_decl, _, _ = extract_file_facts(proc.stdout)
                        exists_in_base = _symbol_exists_in_decl(base_decl, t0.symbol, t0.granularity)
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
    """Run offline pure-AST deployment Focus analysis via the selected adapter's FocusProvider."""
    repo_path = Path(repo).resolve()
    cache = BlobAstCache(cache_path)
    try:
        snap = (
            SourceSnapshot.from_git_rev(repo_path, rev, cache)
            if rev
            else SourceSnapshot.from_worktree(repo_path, cache)
        )
        adp = create_adapter(
            adapter,
            extra_model_dirs=extra_model_dirs,
            extra_attn_registries=extra_attn_registries,
        )
        graph = SnapshotGraph(snap, adapter=adp)

        merged_conf: dict[str, Any] = dict(confirmed or {})
        if arch is not None:
            merged_conf["arch"] = arch
        if role is not None:
            merged_conf["role"] = role.lower()
        if pp_size is not None:
            merged_conf["pp_size"] = int(pp_size)
        if overlap is not None:
            merged_conf["overlap"] = bool(overlap)
        if role_switch is not None:
            merged_conf["role_switch"] = bool(role_switch)
        if attn_backend is not None:
            merged_conf["attn_backend"] = attn_backend
        if spec is not None:
            merged_conf["spec"] = spec

        cfg_path = Path(model_config).expanduser().resolve() if model_config else None
        req = FocusRequest(
            confirmed=merged_conf,
            desired=dict(desired or {}),
            model_config_path=cfg_path,
        )
        assert isinstance(adp, FocusProvider)
        return adp.analyze_focus(graph, req)
    finally:
        cache.close()
