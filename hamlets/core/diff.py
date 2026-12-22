"""Dual-snapshot Git diff engine, 5-state migration classifier, and cross-method guard chain analyzer.

Pure AST + Git subprocess only; never imports/executes target code or writes into target repo.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hamlets.adapters.base import GenericAdapter, RepoConventions
from hamlets.core.cache import BlobAstCache
from hamlets.core.diff_guards import _extract_guard_chains
from hamlets.core.diff_migrations import _classify_migrations
from hamlets.core.diff_symbols import (
    DeletedSymbolInfo as DeletedSymbolInfo,
)
from hamlets.core.diff_symbols import (
    _extract_changed_symbols,
    _is_test_file,
)
from hamlets.core.git_diff import (
    parse_git_diff,
    resolve_diff_revisions,
)
from hamlets.core.graph import SnapshotGraph
from hamlets.core.graph_primitives import SymbolLookupError, normalize_rel_path
from hamlets.core.snapshot import SourceSnapshot
from hamlets.schema import (
    EvidenceItem,
    ImpactReport,
    TargetInfo,
    TestHit,
    UnresolvedItem,
)


def _matches_path_prefixes(path: str, prefixes: tuple[str, ...]) -> bool:
    if not prefixes:
        return True
    norm_p = normalize_rel_path(path)
    for raw in prefixes:
        pref = normalize_rel_path(raw)
        if not pref:
            continue
        if (
            norm_p == pref
            or norm_p.startswith(pref.rstrip("/") + "/")
            or f"/{pref.rstrip('/')}/" in f"/{norm_p}/"
        ):
            return True
    return False


def _adapters_compatible(a: RepoConventions, b: RepoConventions) -> bool:
    if a is b:
        return True
    return (
        type(a) is type(b)
        and a.name == b.name
        and getattr(a, "root_prefix", None) == getattr(b, "root_prefix", None)
        and getattr(a, "model_dirs", None) == getattr(b, "model_dirs", None)
        and getattr(a, "attention_registry_paths", None)
        == getattr(b, "attention_registry_paths", None)
    )


def analyze_diff(
    repo: str | Path,
    *,
    base: str = "HEAD",
    head: str | None = None,
    diff_mode: str = "exact",
    adapter: RepoConventions | None = None,
    adapter_resolver: Callable[[set[str], set[str]], RepoConventions] | None = None,
    context: dict[str, str] | None = None,
    max_hops: int = 4,
    cache_path: Path | None = None,
    exhaustive: bool = False,
    max_targets: int | None = None,
    path_prefixes: tuple[str, ...] = (),
    _cache: BlobAstCache | None = None,
    _head_graph: SnapshotGraph | None = None,
    _reuse_snapshot: SourceSnapshot | None = None,
) -> ImpactReport:
    """Run dual-snapshot Git diff impact, 5-state migration, and cross-method guard chain analysis."""
    t0 = time.monotonic()
    repo_path = Path(repo).resolve()
    if not repo_path.exists():
        raise FileNotFoundError(f"Repository path not found: {repo_path}")
    ctx = context or {}
    effective_base, effective_head = resolve_diff_revisions(
        repo_path, base, head, diff_mode
    )
    changes = parse_git_diff(repo_path, effective_base, effective_head)

    owns_cache = _cache is None
    cache = _cache if _cache is not None else BlobAstCache(cache_path)
    try:
        t_snap = time.monotonic()
        # Only reuse an existing head_graph for an immutable Git revision whose resolved SHA
        # matches AND whose adapter matches the effective diff adapter (computed over base U head).
        can_reuse_head_snap = (
            _head_graph is not None
            and effective_head is not None
            and _head_graph.snapshot.rev is not None
            and _head_graph.snapshot.resolved_sha == effective_head
        )
        if can_reuse_head_snap:
            assert _head_graph is not None
            head_snap = _head_graph.snapshot
        else:
            head_snap = (
                SourceSnapshot.from_git_rev(
                    repo_path, effective_head, cache, reuse_from=_reuse_snapshot
                )
                if effective_head
                else SourceSnapshot.from_worktree(
                    repo_path, cache, reuse_from=_reuse_snapshot
                )
            )
        # Share immutable SHA-addressed decls/tokens from head_snap for all unchanged blobs
        base_snap = SourceSnapshot.from_git_rev(
            repo_path, effective_base, cache, reuse_from=head_snap
        )
        snap_ms = round((time.monotonic() - t_snap) * 1000.0, 2)

        head_paths = set(head_snap.path_to_sha)
        base_paths = set(base_snap.path_to_sha)
        union_paths = head_paths | base_paths

        base_adapter = adapter
        if adapter is None:
            if adapter_resolver is not None:
                adapter = adapter_resolver(head_paths, union_paths)
                base_adapter = adapter_resolver(base_paths, union_paths)
            elif can_reuse_head_snap and _head_graph is not None:
                adapter = _head_graph.adapter
                base_adapter = adapter

        if (
            can_reuse_head_snap
            and _head_graph is not None
            and (adapter is None or _adapters_compatible(_head_graph.adapter, adapter))
        ):
            _head_graph.ensure_full_impact_graph()
            head_graph = _head_graph
        else:
            head_graph = SnapshotGraph(head_snap, adapter=adapter)

        extracted = _extract_changed_symbols(changes, base_snap, head_graph, adapter)
        targets = extracted.targets
        deleted_symbols = extracted.deleted
        added_by_name = extracted.added_by_name
        added_tests = extracted.added_tests
        changed_head_scopes = extracted.changed_head_scopes
        old_to_new_path = extracted.old_to_new_path

        # 1. 5-state migration classification for all deleted/moved/renamed symbols
        # Build base_graph lazily ONLY when deleted/moved/renamed symbols actually exist.
        base_graph: SnapshotGraph | None = None
        if deleted_symbols:
            base_graph = SnapshotGraph(base_snap, adapter=base_adapter)
            migrations = _classify_migrations(
                deleted_symbols, added_by_name, old_to_new_path, base_graph, head_graph
            )
        else:
            migrations = []

        # Optional subsystem slicing (`--path`): keep full migration resolution above, then narrow queried targets
        if path_prefixes:
            targets = [
                t for t in targets if _matches_path_prefixes(t.path, path_prefixes)
            ]
            deleted_symbols = [
                ds
                for ds in deleted_symbols
                if _matches_path_prefixes(ds.old_path, path_prefixes)
            ]
            changed_head_scopes = [
                sc
                for sc in changed_head_scopes
                if _matches_path_prefixes(sc.path, path_prefixes)
            ]
            target_old_syms = {ds.old_symbol for ds in deleted_symbols}
            migrations = [m for m in migrations if m.old_symbol in target_old_syms]

        # 2. Cross-method guard chains & reflected attribute checks
        guard_chains, guard_unresolved = _extract_guard_chains(
            head_graph, changed_head_scopes, targets, ctx, adapter
        )

        # 3. Reverse impact analysis across surviving/modified/added targets on head_graph
        facts_current: list[EvidenceItem] = []
        facts_external: list[EvidenceItem] = []
        excluded: list[EvidenceItem] = []
        unresolved: list[UnresolvedItem] = list(guard_unresolved)
        direct_tests: list[TestHit] = []
        seen_fc: set[tuple[str, int, str, str, str]] = set()
        seen_fe: set[tuple[str, int, str, str, str]] = set()
        seen_ex: set[tuple[str, int, str, str, str]] = set()
        seen_dt: set[tuple[str, int, str]] = set()

        # Build exclusion set of diff-added tests (never mix into pre-existing direct_tests!)
        added_test_files = {
            t.path for t in added_tests if t.relation == "added_test_file"
        }
        added_test_syms = {
            (t.path, t.symbol) for t in added_tests if t.relation == "added_test_func"
        }

        # Query targets that exist in head_graph (prioritize sig_change / renamed / modified ahead of added)
        queryable = [
            t
            for t in targets
            if t.granularity != "module"
            and t.change_kind != "deleted"
            and t.path in head_graph.snapshot.path_to_sha
        ]
        ck_prio = {"renamed": 0, "modified": 1, "added": 2, "": 3}
        queryable.sort(
            key=lambda t: (
                0 if t.sig_change else 1,
                ck_prio.get(t.change_kind, 4),
                t.path,
                t.line,
            )
        )
        # Also query `__init__` of any class whose class_attr was deleted (to catch subclasses overriding `__init__` without super!),
        # and collect surviving Schema owner classes for deleted class_attrs so metadata reflection consumers stay covered.
        extra_init_specs: list[str] = []
        extra_schema_specs: list[str] = []
        for ds in deleted_symbols:
            if ds.granularity == "class_attr" and ds.owner_cls:
                hp = old_to_new_path.get(ds.old_path, ds.old_path)
                cid = f"{hp}::{ds.owner_cls}"
                if cid in head_graph.classes and head_graph.class_defines_method(
                    cid, "__init__"
                ):
                    spec = f"{hp}::{ds.owner_cls}.__init__"
                    if all(t.symbol != spec for t in queryable):
                        extra_init_specs.append(spec)
                if (
                    cid in head_graph.classes
                    and head_graph.classify_schema_class(cid)[0]
                ):
                    if (
                        all(t.symbol != cid for t in queryable)
                        and cid not in extra_schema_specs
                    ):
                        extra_schema_specs.append(cid)

        # Query ALL queryable targets by default (never silently drop targets past 25!).
        # Only cap if `max_targets` is explicitly requested, and record dropped targets visibly.
        dropped_targets: list[TargetInfo] = []
        if max_targets is not None and max_targets > 0 and len(queryable) > max_targets:
            selected_queryable = queryable[:max_targets]
            dropped_targets = queryable[max_targets:]
            unresolved.append(
                UnresolvedItem(
                    kind="target_cap",
                    path=dropped_targets[0].path,
                    line=dropped_targets[0].line,
                    reason=(
                        f"{len(dropped_targets)} changed target(s) skipped due to explicit max_targets={max_targets} "
                        f"(first: {dropped_targets[0].symbol})"
                    ),
                    count=len(dropped_targets),
                )
            )
        else:
            selected_queryable = queryable

        specs_to_query = [t.symbol for t in selected_queryable] + extra_init_specs
        queried_specs: list[str] = []
        indirect_by_hub: dict[str, set[str]] = defaultdict(set)
        for spec in specs_to_query:
            try:
                sub_rep = head_graph.analyze_symbol(
                    spec, context=ctx, max_hops=max_hops, exhaustive=exhaustive
                )
            except (SymbolLookupError, ValueError):
                continue
            queried_specs.append(spec)
            for it in sub_rep.facts_current_context:
                tsym = it.target_symbol or spec
                k = (it.path, it.line, it.symbol, it.relation, tsym)
                if k not in seen_fc:
                    seen_fc.add(k)
                    facts_current.append(it)
            for it in sub_rep.facts_external:
                tsym = it.target_symbol or spec
                k = (it.path, it.line, it.symbol, it.relation, tsym)
                if k not in seen_fe:
                    seen_fe.add(k)
                    facts_external.append(it)
            for it in sub_rep.excluded_overrides:
                tsym = it.target_symbol or spec
                k = (it.path, it.line, it.symbol, it.relation, tsym)
                if k not in seen_ex:
                    seen_ex.add(k)
                    excluded.append(it)
            unresolved.extend(sub_rep.unresolved)
            for th in sub_rep.tests_direct:
                if (
                    th.path in added_test_files
                    or (th.path, th.symbol) in added_test_syms
                ):
                    continue
                tk = (th.path, th.line, th.symbol)
                if tk not in seen_dt:
                    seen_dt.add(tk)
                    direct_tests.append(th)
            for grp in sub_rep.tests_indirect_grouped:
                hub_lbl = grp["hub"]
                for sp in grp.get("samples", ()):
                    if sp not in added_test_files:
                        indirect_by_hub[hub_lbl].add(sp)
                # Preserve accurate total count from single-hub queries via metadata key
                if grp.get("count", 0) > len(indirect_by_hub[hub_lbl]):
                    indirect_by_hub[hub_lbl].add(f"__count__:{grp['count']}")

        for sspec in extra_schema_specs:
            try:
                sub_rep = head_graph.analyze_symbol(
                    sspec, context=ctx, max_hops=1, exhaustive=exhaustive
                )
            except (SymbolLookupError, ValueError):
                continue
            for it in sub_rep.facts_current_context:
                if it.relation != "schema_reflection":
                    continue
                k = (
                    it.path,
                    it.line,
                    it.symbol,
                    it.relation,
                    it.target_symbol or sspec,
                )
                if k not in seen_fc:
                    seen_fc.add(k)
                    facts_current.append(it)
            for it in sub_rep.facts_external:
                if it.relation != "schema_reflection":
                    continue
                k = (
                    it.path,
                    it.line,
                    it.symbol,
                    it.relation,
                    it.target_symbol or sspec,
                )
                if k not in seen_fe:
                    seen_fe.add(k)
                    facts_external.append(it)
            for th in sub_rep.tests_direct:
                if th.relation != "schema_reflection":
                    continue
                if (
                    th.path in added_test_files
                    or (th.path, th.symbol) in added_test_syms
                ):
                    continue
                tk = (th.path, th.line, th.symbol)
                if tk not in seen_dt:
                    seen_dt.add(tk)
                    direct_tests.append(th)

        # Also pull pre-existing tests that referenced deleted/moved symbols from base_graph (excluding added tests)
        for m in migrations:
            subsys = _is_test_file(m.caller_path, adapter)
            if subsys and m.caller_path not in added_test_files:
                tk = (m.caller_path, m.caller_line, m.caller_symbol)
                if tk not in seen_dt:
                    seen_dt.add(tk)
                    direct_tests.append(
                        TestHit(
                            path=m.caller_path,
                            line=m.caller_line,
                            symbol=m.caller_symbol,
                            relation="import_ref",
                            hops=1,
                            subsystem=subsys,
                            detail=f"migration status: {m.state}",
                        )
                    )

        # Deduplicate unresolved
        dedup_u: list[UnresolvedItem] = []
        seen_u: set[tuple[str, str, int, str]] = set()
        for u in unresolved:
            uk = (u.kind, u.path, u.line, u.reason)
            if uk not in seen_u:
                seen_u.add(uk)
                dedup_u.append(u)

        rank_map = {
            "direct_call": 0,
            "file_direct_via_helper": 1,
            "schema_reflection": 2,
            "subclass_ref": 3,
            "import_ref": 4,
            "mock_spec_ref": 5,
        }
        direct_tests.sort(
            key=lambda t: (
                rank_map.get(t.relation, 9),
                0 if t.subsystem == "test" else 1,
                t.hops,
                t.path,
                t.line,
            )
        )

        direct_paths_final = {t.path for t in direct_tests} | added_test_files
        tests_indirect_grouped: list[dict[str, Any]] = []
        for hub_lbl, raw_set in sorted(indirect_by_hub.items()):
            reported_cnt = 0
            samples: list[str] = []
            for entry in sorted(raw_set):
                if entry.startswith("__count__:"):
                    reported_cnt = max(reported_cnt, int(entry.split(":", 1)[1]))
                elif entry not in direct_paths_final:
                    samples.append(entry)
            if samples:
                cnt = max(reported_cnt, len(samples))
                sub_counts: dict[str, int] = defaultdict(int)
                for sp in samples:
                    sub_counts[_is_test_file(sp, adapter) or "test"] += 1
                tests_indirect_grouped.append(
                    {
                        "hub": hub_lbl,
                        "count": cnt,
                        "subsystems": dict(sorted(sub_counts.items())),
                        "samples": samples[:5],
                    }
                )
        tests_indirect_grouped.sort(key=lambda g: (-g["count"], g["hub"]))

        total_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return ImpactReport(
            repo={
                "path": str(repo_path),
                "rev": effective_head or f"{head_snap.resolved_sha}+WORKTREE",
                "base_rev": effective_base,
                "dirty": head_snap.dirty,
                "adapter": adapter.name if adapter else "generic",
                "runtime_gate_regex": (
                    adapter if adapter is not None else GenericAdapter()
                )
                .runtime_gate_pattern()
                .pattern,
                "guard_category_priority": list(
                    (
                        adapter if adapter is not None else GenericAdapter()
                    ).guard_category_priority()
                ),
            },
            query={
                "mode": "diff",
                "base": base,
                "head": head or "WORKTREE",
                "diff_mode": diff_mode,
                "context": ctx,
                "max_hops": max_hops,
                "exhaustive": exhaustive,
                "changed_py_files": len(changes),
                **({"path_prefixes": list(path_prefixes)} if path_prefixes else {}),
            },
            targets=targets,
            facts_current_context=facts_current,
            facts_external=facts_external,
            excluded_overrides=excluded,
            guard_chains=guard_chains,
            migrations=migrations,
            unresolved=dedup_u,
            tests_direct=direct_tests,
            tests_added_in_diff=added_tests,
            tests_indirect_grouped=tests_indirect_grouped,
            stats={
                "total_py_files": head_snap.stats.total_py_files,
                "targets_total": len(targets),
                "targets_queryable": len(queryable),
                "targets_queried": len(queried_specs),
                "targets_dropped_by_cap": len(dropped_targets),
                "queried_symbols": queried_specs,
                "facts_external_total": len(facts_external),
                "tests_direct_files_total": len({t.path for t in direct_tests}),
                "base_cache_hits": base_snap.stats.cache_hits,
                "base_cache_misses": base_snap.stats.cache_misses,
                "head_cache_hits": head_snap.stats.cache_hits,
                "head_cache_misses": head_snap.stats.cache_misses,
                "snapshots_load_ms": snap_ms,
                "head_phase1_ms": head_graph.phase1_ms,
                "base_phase1_ms": base_graph.phase1_ms
                if base_graph is not None
                else 0.0,
                "total_ms": total_ms,
            },
        )
    finally:
        if owns_cache:
            cache.close()
