"""Candidate frontier and reverse-importer helpers for SnapshotGraph."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from hamlets.core.graph_primitives import _COMMON_BUILTIN_ATTRS
from hamlets.schema import TargetInfo

if TYPE_CHECKING:
    from hamlets.core.graph import SnapshotGraph


def paths_with_tokens(graph: SnapshotGraph, tokens: Iterable[str]) -> set[str]:
    """Demand-scan snapshot token sets for the requested identifiers and memoize per token."""
    tok_list = [t for t in tokens if t]
    if not tok_list:
        return set()
    uncached = [t for t in dict.fromkeys(tok_list) if t not in graph._token_hits_cache]
    if uncached:
        if len(graph.snapshot.tokens) < len(graph._sha_to_paths):
            graph.snapshot.ensure_decls(
                graph.snapshot.path_to_sha.keys(), load_tokens=True
            )
        hits_by_tok: dict[str, set[str]] = {t: set() for t in uncached}
        sha_to_paths = graph._sha_to_paths
        snap_tokens = graph.snapshot.tokens
        if len(uncached) == 1:
            t0 = uncached[0]
            dst = hits_by_tok[t0]
            for sha, paths in sha_to_paths.items():
                toks = snap_tokens.get(sha)
                if toks and t0 in toks:
                    dst.update(paths)
        else:
            for sha, paths in sha_to_paths.items():
                toks = snap_tokens.get(sha)
                if not toks:
                    continue
                for t in uncached:
                    if t in toks:
                        hits_by_tok[t].update(paths)
        graph._token_hits_cache.update(hits_by_tok)
    out: set[str] = set()
    for t in tok_list:
        out.update(graph._token_hits_cache[t])
    return out


def collect_aliases_of_symbol(
    graph: SnapshotGraph, canonical_id: str
) -> list[tuple[str, str, int]]:
    """Return [(path, alias_name, lineno)] for all module-level aliases resolving to canonical_id."""
    rev = graph._reverse_aliases_cache
    if rev is None:
        rev = defaultdict(list)
        for p in graph._paths_with_aliases:
            decl = graph.snapshot.get_decl(p)
            for al in decl.top_aliases:
                res = graph.resolve_name_in_module(p, al.source_expr)
                self_id = f"{p}::{al.target_name}"
                for target_id in res:
                    if target_id != self_id:
                        rev[target_id].append((p, al.target_name, al.lineno))
        graph._reverse_aliases_cache = rev
    return list(rev.get(canonical_id, ()))


def reverse_importers_closure(
    graph: SnapshotGraph, paths: set[str], max_depth: int = 2
) -> set[str]:
    """All files that import (directly or via re-export) any module in `paths`."""
    out: set[str] = set(paths)
    frontier = set(paths)
    for _ in range(max_depth):
        nxt: set[str] = set()
        for p in frontier:
            mod = graph.path_to_mod.get(p)
            if not mod:
                continue
            for imp_p in graph.reverse_module_importers.get(mod, ()):
                if imp_p not in out:
                    out.add(imp_p)
                    nxt.add(imp_p)
            anc_mod = mod
            parent_mod = mod.rsplit(".", 1)[0] if "." in mod else ""
            while "." in anc_mod:
                anc_mod, sub_name = anc_mod.rsplit(".", 1)
                for bare_imp in graph.reverse_bare_pkg_importers.get(anc_mod, ()):
                    if bare_imp not in out:
                        out.add(bare_imp)
                        nxt.add(bare_imp)
                if anc_mod == parent_mod:
                    pkg_path = graph.mod_to_path.get(anc_mod)
                    if pkg_path and pkg_path not in out:
                        pdecl = graph.snapshot.get_decl(pkg_path)
                        if pdecl.has_dynamic_all or (
                            pdecl.static_all is not None
                            and sub_name in pdecl.static_all
                        ):
                            out.add(pkg_path)
                            nxt.add(pkg_path)
        frontier = nxt
        if not frontier:
            break
    return out


def sound_candidate_files(
    graph: SnapshotGraph,
    target: TargetInfo,
    closure_classes: set[str],
    alias_names: set[str],
    exhaustive: bool,
) -> set[str]:
    """Compute the sound candidate file set for Phase 2 BodyFacts loading."""
    if exhaustive:
        return set(graph.snapshot.path_to_sha.keys())

    cands: set[str] = {target.path}
    base_paths: set[str] = {target.path}

    # 1. All files defining classes in Closure(TargetCls) + their aliases + Mixin hosts
    for cid in closure_classes:
        cpath = cid.split("::", 1)[0]
        cands.add(cpath)
        base_paths.add(cpath)
        for holder_p, _, _, _, _ in graph.submod_holders.get(cid, ()):
            cands.add(holder_p)
            base_paths.add(holder_p)
        for host_cid in graph.mixin_hosts.get(cid, ()):
            hp = host_cid.split("::", 1)[0]
            cands.add(hp)
            base_paths.add(hp)
        for anc in graph.get_mro(cid)[1:]:
            ap = anc.split("::", 1)[0]
            cands.add(ap)
            base_paths.add(ap)

    # 2. All files importing any module in base_paths (up to 2-hop re-export)
    cands.update(reverse_importers_closure(graph, base_paths, max_depth=2))

    # 3. Token frontier for class names, alias names, and non-ubiquitous method/function names
    tok_seeds: set[str] = set(alias_names)
    for cid in closure_classes:
        tok_seeds.add(cid.split("::", 1)[1])
    sym_tail = target.symbol.split("::", 1)[1]
    if target.granularity == "function":
        tok_seeds.add(sym_tail)
    elif target.granularity == "method":
        mname = sym_tail.split(".", 1)[1].split("#", 1)[0]
        if (
            mname not in ("__init__", "forward", "__call__")
            and mname not in _COMMON_BUILTIN_ATTRS
        ):
            tok_seeds.add(mname)
    elif target.granularity == "class":
        tok_seeds.add(sym_tail)
    elif target.granularity == "class_attr":
        aname = sym_tail.split(".", 1)[1]
        if aname not in _COMMON_BUILTIN_ATTRS:
            tok_seeds.add(aname)

    cands.update(paths_with_tokens(graph, tok_seeds))

    # 4. Include test files under candidate conftest.py dirs referencing fixture names
    extra_fix_cands: set[str] = set()
    fix_queries: list[tuple[str, str]] = []
    for cp in cands:
        if PurePosixPath(cp).name != "conftest.py":
            continue
        cdir = PurePosixPath(cp).parent.as_posix()
        cdir_prefix = "" if cdir == "." else cdir + "/"
        cdecl = graph.snapshot.get_decl(cp)
        for fn in cdecl.functions:
            if fn.is_fixture:
                fix_queries.append((fn.name, cdir_prefix))
    if fix_queries:
        paths_with_tokens(graph, [fn_name for fn_name, _ in fix_queries])
        for fn_name, cdir_prefix in fix_queries:
            for tp in graph._token_hits_cache.get(fn_name, ()):
                if (
                    not cdir_prefix or tp.startswith(cdir_prefix)
                ) and graph._is_test_path(tp) is not None:
                    extra_fix_cands.add(tp)
    cands.update(extra_fix_cands)

    return cands
