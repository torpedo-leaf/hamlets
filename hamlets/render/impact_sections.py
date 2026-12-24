"""Shared section builders (tests, migrations, guard chains) for Impact renderers."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from hamlets.render.common import (
    _is_migration_test,
    _subsystem_distribution,
    clip_boundary,
    is_runtime_gated,
    normalize_guard_expr,
    rel_path,
    subsystem_affinity,
)

if TYPE_CHECKING:
    from hamlets.schema import (
        GuardChainItem,
        MigrationItem,
        TestHit,
    )


def _is_import_only_test(t: TestHit) -> bool:
    return t.relation == "import_ref" and not t.detail.startswith("migration status:")


def _direct_test_counts(tests: list[TestHit]) -> str:
    non_import = [t for t in tests if not _is_import_only_test(t)]
    non_import_files = {t.path for t in non_import}
    import_only_files = {
        t.path for t in tests if _is_import_only_test(t)
    } - non_import_files
    base = f"{len(non_import)} direct hits / {len(non_import_files)} direct files"
    if import_only_files:
        return f"{base}, {len(import_only_files)} import-only"
    return base


def _build_test_lines(
    tests_direct: list[TestHit],
    tests_added: list[TestHit],
    tests_indirect: list[dict[str, Any]],
    target_paths: set[str],
    base_prefix: str,
    *,
    show_all: bool,
    max_direct_files: int | None = None,
) -> tuple[list[str], int, int]:
    lines: list[str] = []
    schema_tests = [t for t in tests_direct if t.relation == "schema_reflection"]
    direct_call_tests = [
        t
        for t in tests_direct
        if t.relation in ("direct_call", "file_direct_via_helper")
    ]
    other_tests = [
        t
        for t in tests_direct
        if t.relation
        not in ("schema_reflection", "direct_call", "file_direct_via_helper")
    ]

    per_file_direct: dict[str, list[TestHit]] = defaultdict(list)
    for th in schema_tests + direct_call_tests:
        per_file_direct[th.path].append(th)

    def rank_file(fp: str) -> tuple[int, int, int, int, int, int, str]:
        hits = per_file_direct[fp]
        th0 = hits[0]
        is_schema = 0 if any(h.relation == "schema_reflection" for h in hits) else 1
        is_manual = 1 if "/manual/" in fp.lower() else 0
        aff = subsystem_affinity(fp, target_paths)
        has_direct = (
            0
            if any(h.relation in ("schema_reflection", "direct_call") for h in hits)
            else 1
        )
        return (
            is_schema,
            0 if th0.subsystem == "test" else 1,
            is_manual,
            -aff,
            -len(hits),
            has_direct,
            fp,
        )

    def dir_bucket(fp: str) -> str:
        parts = fp.split("/")[:-1]
        return "/".join(parts[:4]) if parts else ""

    def rr_files(fps_all: list[str]) -> list[str]:
        buckets: dict[str, list[str]] = defaultdict(list)
        for fp in fps_all:
            buckets[dir_bucket(fp)].append(fp)
        for fps in buckets.values():
            fps.sort(key=rank_file)
        ordered = sorted(buckets.values(), key=lambda fps: rank_file(fps[0]))
        out: list[str] = []
        max_len = max((len(fps) for fps in ordered), default=0)
        for depth in range(max_len):
            for fps in ordered:
                if depth < len(fps):
                    out.append(fps[depth])
        return out

    high_aff = [
        fp
        for fp in per_file_direct
        if subsystem_affinity(fp, target_paths) > 0 and "/manual/" not in fp.lower()
    ]
    other_aff = [fp for fp in per_file_direct if fp not in set(high_aff)]
    ordered_files = rr_files(high_aff) + sorted(other_aff, key=rank_file)

    default_cap = 7 if max_direct_files is None else max_direct_files
    limit = len(ordered_files) if show_all else default_cap
    for fp in ordered_files[:limit]:
        hits = per_file_direct[fp]
        th = hits[0]
        sub_tag = f", {th.subsystem}" if th.subsystem != "test" else ""
        more_tag = f" (+{len(hits) - 1} sites)" if len(hits) > 1 else ""
        lines.append(
            f"  - `{rel_path(th.path, base_prefix)}:{th.line}` :: `{th.symbol}` [{th.relation}, hops={th.hops}{sub_tag}]{more_tag}"
        )
    if len(ordered_files) > limit:
        dist = _subsystem_distribution(ordered_files[limit:])
        lines.append(
            f"  - ... +{len(ordered_files) - limit} more direct test files ({dist}; --all to expand)"
        )

    if other_tests:
        uniq_other: list[str] = []
        for t in other_tests:
            if t.path not in per_file_direct and t.path not in uniq_other:
                uniq_other.append(t.path)
        if uniq_other:
            olim = len(uniq_other) if show_all else 4
            samples = ", ".join(
                f"`{rel_path(p, base_prefix)}`" for p in uniq_other[:olim]
            )
            extra = (
                f", +{len(uniq_other) - olim} more" if len(uniq_other) > olim else ""
            )
            lines.append(
                f"  - Other test files referencing target ({len(uniq_other)}): {samples}{extra}"
            )

    ind_lim = len(tests_indirect) if show_all else 3
    for grp in tests_indirect[:ind_lim]:
        lines.append(
            f"  - Indirect hub `{grp['hub']}` ({grp['count']} candidate test files): {', '.join(f'`{s}`' for s in grp['samples'][:2])}"
        )
    if tests_added:
        uniq_added = list(dict.fromkeys(t.path for t in tests_added))
        lines.append(
            f"  - Added in diff (excluded from existing recall): {', '.join(f'`{p}`' for p in uniq_added[:3])}"
            + (f" (+{len(uniq_added) - 3} more)" if len(uniq_added) > 3 else "")
        )
    total_direct_files = len(ordered_files)
    shown_direct_files = min(limit, total_direct_files)
    return lines, total_direct_files, shown_direct_files


def _build_migration_lines(
    migrations: list[MigrationItem],
    base_prefix: str,
    *,
    show_all: bool,
) -> list[str]:
    if not migrations:
        return []
    mig_rank = {
        "stale_reference": 0,
        "migrated_via_reexport": 1,
        "migrated_direct": 2,
        "ref_removed": 3,
        "caller_deleted": 4,
    }
    prod_migs = [m for m in migrations if not _is_migration_test(m)]
    test_migs = [m for m in migrations if _is_migration_test(m)]

    def fmt(m: MigrationItem) -> str:
        old_s = m.old_symbol.split("::", 1)[-1]
        new_s = m.new_symbol.split("::", 1)[-1] if m.new_symbol else ""
        if m.state == "stale_reference":
            det = f"missing; moved to `{m.new_symbol}`" if m.new_symbol else m.detail
        elif "module-scope re-export" in m.detail:
            det = m.detail
        elif m.state == "migrated_via_reexport":
            det = f"via re-export -> `{new_s}`" if new_s else m.detail
        elif m.state == "migrated_direct":
            det = f"migrated -> `{new_s}`" if new_s else m.detail
        else:
            det = m.detail
        snap = "[base] " if m.snapshot == "base" else ""
        return f"  - [{m.state}] {snap}`{rel_path(m.caller_path, base_prefix)}:{m.caller_line}` :: `{m.caller_symbol}` <- `{old_s}` ({det})"

    lines: list[str] = []
    prod_sorted = sorted(
        prod_migs,
        key=lambda m: (mig_rank.get(m.state, 9), m.caller_path, m.caller_line),
    )
    prod_active = [
        m
        for m in prod_sorted
        if m.state in ("stale_reference", "migrated_via_reexport", "migrated_direct")
    ]
    prod_removed = [
        m
        for m in prod_sorted
        if m.state
        not in ("stale_reference", "migrated_via_reexport", "migrated_direct")
    ]
    for m in prod_active:
        lines.append(fmt(m))

    test_other: list[str] = []
    if test_migs:
        if show_all or len(test_migs) <= 2:
            for m in sorted(
                test_migs,
                key=lambda m: (mig_rank.get(m.state, 9), m.caller_path, m.caller_line),
            ):
                (lines if m.state == "stale_reference" else test_other).append(fmt(m))
        else:
            by_st: dict[str, list[MigrationItem]] = defaultdict(list)
            for m in test_migs:
                by_st[m.state].append(m)
            for st in sorted(by_st, key=lambda s: mig_rank.get(s, 9)):
                uniq = sorted({m.caller_path for m in by_st[st]})
                samples = ", ".join(f"`{rel_path(p, base_prefix)}`" for p in uniq[:4])
                extra = f", +{len(uniq) - 4} more" if len(uniq) > 4 else ""
                row = f"  - [test/{st}] {len(uniq)} test file(s) affected: {samples}{extra}"
                (lines if st == "stale_reference" else test_other).append(row)

    seen_rem: set[tuple[str, str]] = set()
    for m in prod_removed:
        rk = (m.caller_path, m.old_symbol)
        if rk not in seen_rem:
            seen_rem.add(rk)
            lines.append(fmt(m))
    lines.extend(test_other)
    return lines


_DEFAULT_GUARD_CATEGORY_PRIORITY: tuple[str, ...] = (
    "reflected_attr",
    "lock_concurrency",
    "env_var",
    "other_runtime",
)


def _guard_category_sort_key(
    category: str,
    rank_map: dict[str, int],
    unknown_bucket: int,
    other_bucket: int,
) -> tuple[int, str]:
    if category == "other_runtime":
        return (other_bucket, category)
    if category in rank_map:
        return (rank_map[category], category)
    return (unknown_bucket, category)


def _guard_section_label(
    shown: int, total: int, max_bytes: int | None
) -> tuple[str, str]:
    if max_bytes is not None:
        # The byte packer reports the actual shown/total in its footer.
        return "Sampled guard", f"{total} total"
    return "guard", f"{shown}/{total}" if shown < total else str(total)


def _build_guard_chain_lines(
    guard_chains: list[GuardChainItem],
    base_prefix: str,
    *,
    show_all: bool,
    verbose: bool,
    max_bytes: int | None = None,
    gate_pattern: Any = None,
    category_priority: Sequence[str] | None = None,
) -> list[str]:
    if not guard_chains:
        return []
    g_rank = {
        "vars_get": 0,
        "with_lock": 1,
        "early_return_neg": 2,
        "if": 3,
        "return_bool": 4,
        "attr_write_link": 5,
        "getattr": 6,
        "comp_if": 7,
        "ifexp": 8,
        "class_attr_decl": 9,
    }
    prio = (
        tuple(c for c in category_priority if isinstance(c, str))
        if category_priority
        else _DEFAULT_GUARD_CATEGORY_PRIORITY
    )
    known_high = [c for c in prio if c != "other_runtime"]
    cat_rank = {c: idx for idx, c in enumerate(known_high)}
    unknown_bucket = len(known_high)
    other_bucket = unknown_bucket + 1

    def priority(g: GuardChainItem) -> tuple[int, int, tuple[int, str]]:
        if g.kind == "class_attr_decl":
            tier = 2
        elif (
            bool(g.via)
            or g.category != "other_runtime"
            or g.kind in ("vars_get", "with_lock", "attr_write_link", "getattr")
        ):
            tier = 0
        else:
            tier = 1
        return (
            tier,
            g_rank.get(g.kind, 9),
            _guard_category_sort_key(
                g.category, cat_rank, unknown_bucket, other_bucket
            ),
        )

    g_sorted = sorted(guard_chains, key=lambda g: (priority(g), g.path, g.line))
    lines: list[str] = []
    seen_decl: dict[str, int] = {}
    decl_cap = 2 if max_bytes is not None else 3
    max_lines = 12 if max_bytes is None and not show_all else None
    if max_lines is not None and len(g_sorted) > max_lines:
        # Sample across the tied priority tier rather than hiding later callers.
        cutoff = priority(g_sorted[max_lines - 1])
        start = bisect_left(g_sorted, cutoff, key=priority)
        stop = bisect_right(g_sorted, cutoff, key=priority)
        slots = max_lines - start
        if slots > 1 and stop > max_lines and cutoff[0] < 2:
            for i in range(1, slots):
                g_sorted[start + i] = g_sorted[
                    start + i * (stop - start - 1) // (slots - 1)
                ]
    for g in g_sorted:
        if max_lines is not None and len(lines) >= max_lines:
            break
        if not show_all and g.kind == "class_attr_decl":
            ak = g.symbol.rsplit(".", 1)[-1]
            if seen_decl.get(ak, 0) >= decl_cap:
                continue
            seen_decl[ak] = seen_decl.get(ak, 0) + 1
        inh = (
            ""
            if g.inheriting is None
            else (" [non-inheriting]" if not g.inheriting else " [inheriting]")
        )
        cs = f" [{g.context_status}]" if g.context_status else ""
        expr_norm = normalize_guard_expr(g.expr)
        rt = " [runtime-gated]" if is_runtime_gated(expr_norm, gate_pattern) else ""
        expr_out = expr_norm if verbose else clip_boundary(expr_norm, 100)
        lines.append(
            f"  - [{g.category}/{g.kind}]{inh}{cs}{rt} `{rel_path(g.path, base_prefix)}:{g.line}` :: `{g.symbol}`: `{expr_out}`"
        )
    return lines
