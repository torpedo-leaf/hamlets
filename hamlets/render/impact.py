"""Summary and compact agent-brief renderers for `ImpactReport` (symbol & diff modes)."""

from __future__ import annotations

from collections import defaultdict
from functools import partial
from typing import TYPE_CHECKING, Any

from hamlets.core.impact import (
    OptionalFoldSummary,
    site_triggers_optional_attention,
    triage_optional_param_folds,
)
from hamlets.render.common import (
    _collapse_cross_target_sites,
    _emit_grouped_constructors_and_items,
    _format_evidence_line,
    _is_migration_test,
    _navigation_only,
    _pack_sections_with_budget,
    _split_active_nav,
    _subsystem_distribution,
    _truncate_utf8,
    clip_boundary,
    common_path_prefix,
    compile_runtime_gate_pattern,
    format_call_summary,
    format_hunks,
    is_aux_path,
    is_runtime_gated,
    normalize_guard_expr,
    rel_path,
    split_unresolved_by_affinity,
    subsystem_affinity,
)

if TYPE_CHECKING:
    from hamlets.schema import (
        EvidenceItem,
        GuardChainItem,
        ImpactReport,
        MigrationItem,
        TargetInfo,
        TestHit,
        UnresolvedItem,
    )


def render_impact(
    report: ImpactReport,
    *,
    max_bytes: int | None = None,
    include_cli_hint: bool = False,
    show_all: bool = False,
    verbose: bool = False,
    agent_mode: bool = False,
) -> str:
    """Unified compact Impact renderer for both `summary` and `agent` formats."""
    from hamlets.schema import adaptive_brief_budget

    if max_bytes is not None and max_bytes <= 0:
        n_files = int(report.query.get("changed_py_files") or len({t.path for t in report.targets}) or 1)
        max_bytes = adaptive_brief_budget(n_files)

    is_diff = (
        report.query.get("mode") == "diff"
        or bool(report.migrations)
        or any(bool(t.change_kind) for t in report.targets)
    )
    if is_diff:
        return _render_impact_diff(
            report,
            max_bytes=max_bytes,
            include_cli_hint=include_cli_hint,
            show_all=show_all,
            verbose=verbose,
        )
    return _render_impact_symbol(
        report,
        max_bytes=max_bytes,
        include_cli_hint=include_cli_hint,
        show_all=show_all,
        verbose=verbose,
        agent_mode=agent_mode,
    )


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
    direct_call_tests = [t for t in tests_direct if t.relation in ("direct_call", "file_direct_via_helper")]
    other_tests = [t for t in tests_direct if t.relation not in ("schema_reflection", "direct_call", "file_direct_via_helper")]

    per_file_direct: dict[str, list[TestHit]] = defaultdict(list)
    for th in schema_tests + direct_call_tests:
        per_file_direct[th.path].append(th)

    def rank_file(fp: str) -> tuple[int, int, int, int, int, int, str]:
        hits = per_file_direct[fp]
        th0 = hits[0]
        is_schema = 0 if any(h.relation == "schema_reflection" for h in hits) else 1
        is_manual = 1 if "/manual/" in fp.lower() else 0
        aff = subsystem_affinity(fp, target_paths)
        has_direct = 0 if any(h.relation in ("schema_reflection", "direct_call") for h in hits) else 1
        return (is_schema, 0 if th0.subsystem == "test" else 1, is_manual, -aff, -len(hits), has_direct, fp)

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

    high_aff = [fp for fp in per_file_direct if subsystem_affinity(fp, target_paths) > 0 and "/manual/" not in fp.lower()]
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
        lines.append(f"  - ... +{len(ordered_files) - limit} more direct test files ({dist}; --all to expand)")

    if other_tests:
        uniq_other: list[str] = []
        for t in other_tests:
            if t.path not in per_file_direct and t.path not in uniq_other:
                uniq_other.append(t.path)
        if uniq_other:
            olim = len(uniq_other) if show_all else 4
            samples = ", ".join(f"`{rel_path(p, base_prefix)}`" for p in uniq_other[:olim])
            extra = f", +{len(uniq_other) - olim} more" if len(uniq_other) > olim else ""
            lines.append(f"  - Other test files referencing target ({len(uniq_other)}): {samples}{extra}")

    ind_lim = len(tests_indirect) if show_all else 3
    for grp in tests_indirect[:ind_lim]:
        lines.append(f"  - Indirect hub `{grp['hub']}` ({grp['count']} tests): {', '.join(f'`{s}`' for s in grp['samples'][:2])}")
    if tests_added:
        uniq_added = list(dict.fromkeys(t.path for t in tests_added))
        lines.append(
            f"  - Added in diff (excluded from existing recall): {', '.join(f'`{p}`' for p in uniq_added[:3])}"
            + (f" (+{len(uniq_added) - 3} more)" if len(uniq_added) > 3 else "")
        )
    total_direct_files = len(ordered_files)
    shown_direct_files = min(limit, total_direct_files)
    return lines, total_direct_files, shown_direct_files


def _render_impact_symbol(
    report: ImpactReport,
    *,
    max_bytes: int | None,
    include_cli_hint: bool,
    show_all: bool,
    verbose: bool,
    agent_mode: bool,
) -> str:
    target = report.targets[0] if report.targets else None
    target_paths = {t.path for t in report.targets}
    all_paths = [t.path for t in report.targets] + [
        x.path for x in (report.facts_current_context + report.facts_external + report.excluded_overrides)
    ]
    base_prefix = common_path_prefix(all_paths)

    rev = str(report.repo.get("rev", ""))[:12]
    dirty = " (dirty)" if report.repo.get("dirty") else ""
    adapter = report.repo.get("adapter", "")
    gate_pattern = compile_runtime_gate_pattern(report.repo)
    fmt_ev = partial(_format_evidence_line, gate_pattern=gate_pattern)
    emit_grp = partial(_emit_grouped_constructors_and_items, gate_pattern=gate_pattern)
    ctx = report.query.get("context") or {}
    ctx_part = f" | context={','.join(f'{k}={v}' for k, v in ctx.items())}" if ctx else ""
    base_part = f" | base: {base_prefix}" if base_prefix else ""
    cap = f" (<={max_bytes}B)" if max_bytes is not None else ""

    head_lines: list[str] = [
        f"Hamlets {report.schema_version}{cap} | rev={rev}{dirty} | adapter={adapter}{ctx_part}{base_part}"
    ]
    target_cap = len(report.targets) if max_bytes is None else max(6, min(30, int(round(6 * max(1.0, max_bytes / 3072.0)))))
    for t in report.targets[:target_cap]:
        ck = f", {t.change_kind}" if t.change_kind else ""
        fb = f" [fallback: {t.fallback_reason}]" if t.fallback_reason else ""
        head_lines.append(
            f"Target: `{rel_path(t.path, base_prefix)}:{t.line}-{t.end_line}` :: `{t.symbol.split('::', 1)[-1]}` ({t.granularity}{ck}){fb}"
        )
        if t.mro and len(report.targets) <= 2:
            head_lines.append(f"  MRO: `{' -> '.join(t.mro)}`")
    dropped_targets = max(0, len(report.targets) - target_cap)
    if dropped_targets:
        head_lines.append(f"  ... +{dropped_targets} more targets")

    # Zero-external-caller diagnostic & added_in_diff guidance (only for real single-symbol queries)
    all_facts = report.facts_current_context + report.facts_external
    cross_file_facts = [it for it in all_facts if it.path not in target_paths and not _navigation_only(it)]
    same_file_facts = [it for it in all_facts if it.path in target_paths and not _navigation_only(it)]
    high_sig_unres = list(report.unresolved) if show_all else [u for u in report.unresolved if u.kind != "multi_writer_attr"]
    primary_unres, other_unres = split_unresolved_by_affinity(high_sig_unres, target_paths)
    added_in_base = bool(report.query.get("added_since_base"))
    _NON_CALLER_RELS = ("inherits_unmodified", "alias")
    direct_cross_callers = [
        it for it in cross_file_facts
        if it.hops == 1 and it.relation not in _NON_CALLER_RELS
    ]
    same_file_callers = [it for it in same_file_facts if it.relation not in _NON_CALLER_RELS]
    if len(report.targets) == 1 and added_in_base and not direct_cross_callers:
        base_ref = report.query.get("base", "HEAD")
        head_lines.append(
            f"Status: added_in_diff (absent in base={base_ref}, direct_external_callers=0, "
            f"same_file_callers={len(same_file_callers)}, unresolved_same_name={len(other_unres)})"
        )
        head_lines.append(
            "  Hint: New symbol in diff — query its calling entrypoint with `--symbol` or run `hamlets impact --diff` for full diff impact."
        )
    elif (
        len(report.targets) == 1
        and not direct_cross_callers
        and not cross_file_facts
        and not report.excluded_overrides
        and not primary_unres
        and not report.guard_chains
        and max_bytes is None
    ):
        if not same_file_callers or (target and target.symbol.rsplit(".", 1)[-1].startswith("_")):
            head_lines.append(
                f"Status: external_callers=0 (same_file_callers={len(same_file_callers)}, "
                f"unresolved_same_name={len(other_unres)})"
            )
            if target and target.symbol.rsplit(".", 1)[-1].startswith("_"):
                head_lines.append(
                    "  Hint: Private symbol with 0 cross-file callers; if added in a diff, inspect its calling entrypoint or pass `--diff`."
                )

    header = "\n".join(head_lines) + "\n"

    cur_active, cur_nav = _split_active_nav(report.facts_current_context)
    ext_active, ext_nav = _split_active_nav(report.facts_external)
    cur_ctx_set = set(report.facts_current_context)
    call_groups_cap = None if (max_bytes is None or show_all or verbose) else 3

    def build_group_lines(items: list[EvidenceItem]) -> list[str]:
        if not items:
            return []
        inh_groups: dict[str, list[EvidenceItem]] = defaultdict(list)
        cross_items: list[EvidenceItem] = []
        same_calls: dict[tuple[str, str, str], list[EvidenceItem]] = defaultdict(list)
        same_other: list[EvidenceItem] = []
        for it in items:
            if it.relation == "inherits_unmodified":
                inh_groups[it.detail].append(it)
            elif it.path not in target_paths:
                cross_items.append(it)
            elif it.relation == "calls":
                same_calls[(it.path, it.symbol, it.target_symbol)].append(it)
            else:
                same_other.append(it)

        cross_items.sort(key=lambda it: (is_aux_path(it.path), it.hops, it.path, it.line))
        same_other.sort(key=lambda it: (it.hops, it.path, it.line))

        rows = emit_grp(
            cross_items,
            base_prefix,
            group_constructors=(max_bytes is None),
            verbose=verbose,
            single_target=(len(report.targets) == 1),
            max_groups=call_groups_cap,
            cur_ctx_set=cur_ctx_set,
        )
        # Single same-file calls stay inline; repeated same-file calls fold behind cross-file subclasses
        repeated_same: list[str] = []
        for (p, caller_sym, _tsym), grp in sorted(same_calls.items()):
            grp_s = sorted(grp, key=lambda x: x.line)
            if len(grp_s) == 1:
                rows.append(
                    fmt_ev(
                        grp_s[0],
                        base_prefix,
                        verbose=verbose,
                        single_target=(len(report.targets) == 1),
                        max_groups=call_groups_cap,
                    )
                )
            else:
                lns = ",".join(str(x.line) for x in grp_s[:5])
                more = f",+{len(grp_s) - 5}" if len(grp_s) > 5 else ""
                sites = tuple(s for item in grp_s for s in item.call_sites)
                det = format_call_summary(sites, max_groups=call_groups_cap) if sites else grp_s[0].detail
                repeated_same.append(f"  - `{rel_path(p, base_prefix)}:{lns}{more}` :: `{caller_sym}` [calls x{len(grp_s)}] ({det})")

        for det, grp in sorted(
            inh_groups.items(),
            key=lambda kv: (0 if any(x.path not in target_paths for x in kv[1]) else 1, -len(kv[1]), kv[0]),
        ):
            grp_s = sorted(grp, key=lambda x: (0 if x.path not in target_paths else 1, x.path, x.line))
            if len(grp_s) == 1 or show_all:
                for it in grp_s:
                    rows.append(fmt_ev(it, base_prefix, verbose=verbose, single_target=(len(report.targets) == 1)))
            else:
                lim = 7
                members = ", ".join(f"`{x.symbol}` (`{rel_path(x.path, base_prefix)}:{x.line}`)" for x in grp_s[:lim])
                extra = f", +{len(grp_s) - lim} more" if len(grp_s) > lim else ""
                rows.append(f"  - Subclasses ({len(grp_s)}, {det}): {members}{extra}")

        rows.extend(repeated_same)
        rows.extend(
            emit_grp(
                same_other,
                base_prefix,
                group_constructors=(max_bytes is None),
                verbose=verbose,
                single_target=(len(report.targets) == 1),
                max_groups=call_groups_cap,
                cur_ctx_set=cur_ctx_set,
            )
        )
        return rows

    sections: list[tuple[str, str, list[str], float]] = []
    totals: dict[str, int] = {}

    cur_lines = build_group_lines(cur_active)
    if cur_lines:
        sections.append(("current", f"\n[Current Context Impact] ({len(cur_active)})", cur_lines, 0.34))
        totals["current"] = len(cur_lines)

    ext_lines = build_group_lines(ext_active)
    if ext_lines:
        sections.append(("active", f"\n[External Impact] ({len(ext_active)})", ext_lines, 0.36))
        totals["active"] = len(ext_lines)

    excl_lines = [
        fmt_ev(it, base_prefix, verbose=verbose, single_target=(len(report.targets) == 1))
        for it in report.excluded_overrides
    ]
    if excl_lines:
        sections.append(("excl", f"\n[Excluded Overrides (do NOT invoke target)] ({len(report.excluded_overrides)})", excl_lines, 0.16))
        totals["excl"] = len(report.excluded_overrides)

    def fmt_unres(u: UnresolvedItem) -> str:
        cnt = f" (x{u.count})" if u.count > 1 else ""
        rp = rel_path(u.path, base_prefix)
        if u.call_sites:
            reason = "receiver unresolved" if len(report.targets) == 1 else u.reason
            cs = format_call_summary(u.call_sites, max_groups=call_groups_cap)
            return f"  - `{rp}:{u.line}` [{u.kind}]{cnt}: {reason} | {cs}"
        return f"  - `{rp}:{u.line}` [{u.kind}]{cnt}: {u.reason}"

    unres_cap = len(primary_unres) if max_bytes is None else max(3, min(12, int(round(3 * max(1.0, max_bytes / 3072.0)))))
    unres_lines = [fmt_unres(u) for u in primary_unres[:unres_cap]]
    if unres_lines:
        sections.append(("unres", f"\n[Unresolved Boundaries] ({len(primary_unres)})", unres_lines, 0.18))
        totals["unres"] = len(primary_unres)

    guard_lines = _build_guard_chain_lines(
        report.guard_chains,
        base_prefix,
        show_all=show_all,
        verbose=verbose,
        cap_class_attr_decl=(max_bytes is not None),
        gate_pattern=compile_runtime_gate_pattern(report.repo),
    )
    if guard_lines:
        sections.append(("guard", f"\n[Guard Chains & Reflected Checks] ({len(report.guard_chains)})", guard_lines, 0.18))
        totals["guard"] = len(guard_lines)

    if report.inferred:
        inf_lines = [fmt_ev(it, base_prefix, verbose=verbose, single_target=True) for it in report.inferred]
        sections.append(("inferred", f"\n[Inferred / Indirect] ({len(report.inferred)})", inf_lines, 0.10))
        totals["inferred"] = len(inf_lines)

    nav_all = cur_nav + ext_nav
    if nav_all:
        # In `to_summary()` keep full navigation list unless very large (>12); in agent mode sample to 4.
        if show_all:
            nav_lim = len(nav_all)
        elif not agent_mode and max_bytes is None:
            nav_lim = len(nav_all) if len(nav_all) <= 12 else 6
        else:
            nav_lim = 4 if max_bytes is None else max(2, min(12, int(round(3 * max(1.0, max_bytes / 3072.0)))))
        nav_sample = list(nav_all[:nav_lim])
        if len(nav_all) > len(nav_sample) and len({it.relation for it in nav_sample}) == 1:
            alt = next((it for it in nav_all if it.relation != nav_sample[0].relation), None)
            if alt:
                nav_sample[-1] = alt
        nav_lines = [
            f"  - `{rel_path(it.path, base_prefix)}:{it.line}` :: `{it.symbol}` [{it.relation}]"
            for it in nav_sample
        ]
        sections.append(("related", f"\n[Owner construction & model entries] ({len(nav_all)})", nav_lines, 0.12))
        totals["related"] = len(nav_all)

    diff_test_cap = None if max_bytes is None else max(4, min(20, int(round(5 * max(1.0, max_bytes / 3072.0)))))
    test_lines, total_direct_files, shown_direct_files = _build_test_lines(
        report.tests_direct,
        report.tests_added_in_diff,
        report.tests_indirect_grouped,
        target_paths,
        base_prefix,
        show_all=show_all,
        max_direct_files=diff_test_cap,
    )
    if test_lines:
        sections.append(
            ("tests", f"\n[Existing Tests — navigation aid, not coverage proof] ({len(report.tests_direct)} hits / {total_direct_files} files)", test_lines, 0.16)
        )
        totals["tests"] = len(test_lines)

    if show_all:
        other_lim = len(other_unres)
    elif not agent_mode and max_bytes is None:
        other_lim = len(other_unres) if len(other_unres) <= 12 else 5
    elif max_bytes is None:
        other_lim = 3
    else:
        other_lim = max(0, unres_cap - len(unres_lines))

    if other_unres and other_lim > 0:
        other_lines = [fmt_unres(u) for u in other_unres[:other_lim]]
        sections.append(("same_name", f"\n[Other unresolved same-name calls] ({len(other_unres)})", other_lines, 0.06))
        totals["same_name"] = len(other_unres)
    elif other_unres:
        totals["same_name"] = len(other_unres)

    base_notes: list[str] = []
    if dropped_targets:
        base_notes.append(f"{len(report.targets) - dropped_targets}/{len(report.targets)} targets")
    if shown_direct_files < total_direct_files:
        base_notes.append(f"direct_tests {shown_direct_files}/{total_direct_files} files")

    if max_bytes is not None:
        return _pack_sections_with_budget(
            header,
            sections,
            totals,
            max_bytes=max_bytes,
            base_notes=base_notes,
            include_cli_hint=include_cli_hint,
            has_deleted_targets=False,
        )

    out = header
    for key, title, rows, _ in sections:
        out += title + "\n" + "\n".join(rows) + "\n"
        if key == "same_name" and len(other_unres) > len(rows):
            dist = _subsystem_distribution(u.path for u in other_unres[len(rows) :])
            out += f"  - ... +{len(other_unres) - len(rows)} more in other subsystems ({dist}; --all to expand)\n"

    notes = list(base_notes)
    for key, total in totals.items():
        sec_rows = next((r for k, _, r, _ in sections if k == key), [])
        if len(sec_rows) < total:
            notes.append(f"{key} {len(sec_rows)}/{total}")
    if notes:
        if include_cli_hint:
            out += f"\n> Sampled ({', '.join(notes)}): run `hamlets impact --symbol <path>::<QualName>` to drill down.\n"
        else:
            out += f"\n> Sampled ({', '.join(notes)}): pass `--all` or `--format json` to expand.\n"
    return out


def _render_impact_diff(
    report: ImpactReport,
    *,
    max_bytes: int | None,
    include_cli_hint: bool,
    show_all: bool,
    verbose: bool,
) -> str:
    target_paths = {t.path for t in report.targets}
    target_by_sym = {t.symbol: t for t in report.targets}
    all_paths = [t.path for t in report.targets] + [
        x.path for x in (report.facts_current_context + report.facts_external + report.excluded_overrides)
    ]
    base_prefix = common_path_prefix(all_paths)

    cur_ctx_set = set(report.facts_current_context)
    all_facts = report.facts_current_context + report.facts_external
    raw_active, raw_nav = _split_active_nav(all_facts)
    active_facts = _collapse_cross_target_sites(raw_active)
    nav_facts = _collapse_cross_target_sites(raw_nav)

    # Index active facts & excluded overrides by target_symbol
    facts_by_target: dict[str, list[EvidenceItem]] = defaultdict(list)
    excl_by_target: dict[str, list[EvidenceItem]] = defaultdict(list)
    for it in active_facts:
        facts_by_target[it.target_symbol or ""].append(it)
    for it in report.excluded_overrides:
        excl_by_target[it.target_symbol or ""].append(it)

    schema_tests_by_cls: dict[str, list[TestHit]] = defaultdict(list)
    for th in report.tests_direct:
        if th.relation == "schema_reflection":
            schema_tests_by_cls[th.detail].append(th)

    # Consume semantic optional-param folding triage from analysis layer (`core/impact.py`).
    opt_only_targets, added_kws_by_target = triage_optional_param_folds(
        report.targets, facts_by_target, show_all=show_all
    )

    # Partition targets into L1 (external impact / schema / migration / overrides),
    # L2a (optional-param constructor fold), L2b (added_in_diff internal-only), and quiet local-only
    l1_targets: list[TargetInfo] = []
    optional_summaries: list[OptionalFoldSummary] = []
    internal_added_targets: list[TargetInfo] = []
    quiet_modified_targets: list[TargetInfo] = []

    t_prio = {"deleted": 0, "renamed": 1, "modified": 2, "added": 3, "": 4}
    sorted_targets = sorted(
        report.targets,
        key=lambda t: (
            0 if (t.sig_diff and not t.sig_diff.is_optional_only) else 1,
            t_prio.get(t.change_kind, 5),
            t.path,
            t.line,
        ),
    )

    for t in sorted_targets:
        if t.symbol in opt_only_targets:
            optional_summaries.append(opt_only_targets[t.symbol])
            continue
        t_facts = facts_by_target.get(t.symbol, [])
        t_excl = excl_by_target.get(t.symbol, [])
        ext_prod = [x for x in t_facts if x.path not in target_paths and not is_aux_path(x.path)]
        direct_ext_prod = [x for x in ext_prod if x.hops == 1]
        has_schema = any(x.relation == "schema_reflection" for x in t_facts) or (
            t.granularity == "class_attr"
            and any(f"`{t.symbol.split('::', 1)[-1].split('.', 1)[0]}`" in det for det in schema_tests_by_cls)
        )
        # For newly added symbols in diff, 2-hop callers routed through a modified diff entrypoint
        # are already surfaced under that entrypoint; require direct 1-hop external prod impact or
        # structural relations to promote an added symbol to L1.
        eff_ext = direct_ext_prod if t.change_kind == "added" else ext_prod
        has_non_internal = bool(
            eff_ext
            or t_excl
            or has_schema
            or any(x.relation in ("overrides_with_super", "inherits_unmodified", "reflected_attribute") for x in t_facts)
        )
        has_breaking_sig = bool(
            (t.sig_diff is not None and not t.sig_diff.is_optional_only)
            or (t.sig_diff is None and bool(t.sig_change))
        )
        if t.change_kind == "added" and not has_non_internal:
            internal_added_targets.append(t)
        elif has_non_internal or t.change_kind in ("deleted", "renamed") or has_breaking_sig or t_facts:
            l1_targets.append(t)
        else:
            quiet_modified_targets.append(t)

    # Rank L1 targets with external production impact ahead of aux-only (test/bench) or deleted-only targets
    def _l1_target_rank(t: TargetInfo) -> tuple[int, int, int, str, int]:
        tf = facts_by_target.get(t.symbol, [])
        has_prod = any(x.path not in target_paths and not is_aux_path(x.path) for x in tf)
        has_excl = bool(excl_by_target.get(t.symbol))
        has_sig_break = bool(
            (t.sig_diff is not None and not t.sig_diff.is_optional_only)
            or (t.sig_diff is None and bool(t.sig_change))
        )
        return (
            0 if (has_prod or has_excl or has_sig_break) else 1,
            0 if t.change_kind in ("deleted", "renamed") else 1,
            t_prio.get(t.change_kind, 5),
            t.path,
            t.line,
        )

    l1_targets.sort(key=_l1_target_rank)

    orphan_targets = [sym for sym in facts_by_target if sym not in target_by_sym]

    # Auto zoom-out for mega diffs (>10 L1 targets, unless --all)
    zoom_out = (not show_all) and (len(l1_targets) > 10 or (max_bytes is not None and len(l1_targets) > 8))
    call_groups_cap = None if (max_bytes is None or show_all or verbose) else 3

    raw_rev = str(report.repo.get("rev", ""))
    rev = f"{raw_rev[:8]}+WT" if raw_rev.endswith("+WORKTREE") else raw_rev[:12]
    base_rev = str(report.repo.get("base_rev", report.query.get("base", "")))[:12]
    diff_mode = report.query.get("diff_mode", "exact")
    adapter = report.repo.get("adapter", "")
    gate_pattern = compile_runtime_gate_pattern(report.repo)
    fmt_ev = partial(_format_evidence_line, gate_pattern=gate_pattern)
    emit_grp = partial(_emit_grouped_constructors_and_items, gate_pattern=gate_pattern)
    ctx = report.query.get("context") or {}
    ctx_s = f" | context={','.join(f'{k}={v}' for k, v in ctx.items())}" if ctx else ""
    paths_s = f" | path={','.join(report.query.get('path_prefixes', ()))}" if report.query.get("path_prefixes") else ""
    base_p_s = f" | base: {base_prefix}" if base_prefix else ""
    cap = f" (<={max_bytes}B)" if max_bytes is not None else ""
    zoom_s = " | view=overview" if zoom_out else ""

    total_diff_files = int(report.query.get("changed_py_files") or len(target_paths))
    files_lbl = (
        f"{len(target_paths)}/{total_diff_files} files"
        if report.query.get("path_prefixes") and len(target_paths) != total_diff_files
        else f"{total_diff_files} files"
    )
    head_lines = [
        f"Hamlets {report.schema_version}{cap} | {adapter} | {diff_mode} {base_rev}..{rev}{ctx_s}{paths_s}{base_p_s}{zoom_s}",
        (
            f"Changed: {len(report.targets)} symbols in {files_lbl} "
            f"({len(l1_targets)} external/active, {len(optional_summaries)} optional-param, "
            f"{len(internal_added_targets)} internal-added, {len(quiet_modified_targets)} local-only)"
        ),
    ]
    header = "\n".join(head_lines) + "\n"

    mig_lines = _build_migration_lines(report.migrations, base_prefix, show_all=show_all)

    l1_lines: list[str] = []
    deferred_aux: list[EvidenceItem] = []
    folded_l1_items = 0

    def emit_target_block(t: TargetInfo | None, sym: str, t_facts: list[EvidenceItem], t_excl: list[EvidenceItem]) -> None:
        nonlocal folded_l1_items
        short = sym.split("::", 1)[1] if "::" in sym else (sym or "<unassigned>")
        if t is not None:
            ck = f"{t.change_kind}" if t.change_kind else t.granularity
            hunk_s = format_hunks(t)
            sig_s = f" [{t.sig_change}]" if t.sig_change else ""
            if (
                t.sig_diff is not None
                and not t.sig_diff.is_optional_only
                and t.sig_diff.added_optional
                and t.sig_diff.reordered
                and not t.sig_diff.added_required
                and not t.sig_diff.removed
                and not t.sig_diff.default_changed
            ):
                mpos = min((p.pos_index for p in t.sig_diff.added_optional if p.pos_index is not None), default=None)
                if mpos is not None:
                    sig_s += f" [inserted at pos {mpos}; shifts {len(t.sig_diff.reordered)} params]"
            t_hdr = f"[{ck}] `{rel_path(t.path, base_prefix)}` :: `{short}` ({t.granularity}, {hunk_s}){sig_s}"
        elif sym:
            tp = sym.split("::", 1)[0] if "::" in sym else ""
            t_hdr = f"[linked] `{rel_path(tp, base_prefix)}` :: `{short}`" if tp else f"[linked] `{short}`"
        else:
            t_hdr = ""

        ext_prod = [x for x in t_facts if x.path not in target_paths and not is_aux_path(x.path) and x.relation != "inherits_unmodified"]
        in_diff = [x for x in t_facts if x.path in target_paths and x.relation != "inherits_unmodified"]
        aux_only = [x for x in t_facts if x.path not in target_paths and is_aux_path(x.path) and x.relation != "inherits_unmodified"]
        inh_list = [x for x in t_facts if x.relation == "inherits_unmodified"]

        # Conservative L1-local folding for mid-inserted optional default params:
        # Target stays in L1 (reordered shift warning preserved), while constructor sites whose
        # observed call_sites prove `pos_count <= min_inserted_pos` with no `*args`/`**kwargs`
        # and no affected kwarg are folded in-place when numerous (>=4).
        mid_insert_folded_line = ""
        mid_insert_attention: list[tuple[EvidenceItem, str]] = []
        if (
            not show_all
            and t is not None
            and t.sig_diff is not None
            and not t.sig_diff.is_optional_only
            and t.sig_diff.added_optional
            and t.sig_diff.reordered
            and not t.sig_diff.added_required
            and not t.sig_diff.removed
            and not t.sig_diff.default_changed
        ):
            opt_names = {p.name for p in t.sig_diff.added_optional}
            min_pos = min((p.pos_index for p in t.sig_diff.added_optional if p.pos_index is not None), default=None)
            all_ctor_candidates = [x for x in (ext_prod + aux_only) if x.relation == "constructs" and x.hops == 1]
            if min_pos is not None and len(all_ctor_candidates) >= 4:
                safe_prod: list[EvidenceItem] = []
                safe_aux: list[EvidenceItem] = []
                attn_list: list[tuple[EvidenceItem, str]] = []
                for it in all_ctor_candidates:
                    if not it.call_sites:
                        attn_list.append((it, "call args unavailable"))
                        continue
                    reason = site_triggers_optional_attention(it, opt_names, min_pos)
                    if reason:
                        attn_list.append((it, reason))
                    elif is_aux_path(it.path):
                        safe_aux.append(it)
                    else:
                        safe_prod.append(it)
                if len(safe_prod) + len(safe_aux) >= 4:
                    folded_set = set(safe_prod) | set(safe_aux) | {it for it, _ in attn_list}
                    ext_prod = [x for x in ext_prod if x not in folded_set]
                    aux_only = [x for x in aux_only if x not in folded_set]
                    mid_insert_attention = attn_list
                    mid_insert_folded_line = (
                        f"  - folded {len(safe_prod) + len(safe_aux)} constructs "
                        f"({len(safe_prod)} prod, {len(safe_aux)} test/bench; all pos<={min_pos}, "
                        f"no *args/**kwargs or new kw — pass --all to expand)"
                    )

        if aux_only:
            deferred_aux.extend(aux_only)

        matching_schema_tests: list[TestHit] = []
        if t is not None and t.granularity == "class_attr" and "." in short:
            owner_cls = short.split(".", 1)[0]
            for det, hits in schema_tests_by_cls.items():
                if f"`{owner_cls}`" in det:
                    matching_schema_tests.extend(hits)
        elif t is not None and t.granularity == "class":
            for det, hits in schema_tests_by_cls.items():
                if f"`{short}`" in det:
                    matching_schema_tests.extend(hits)

        has_breaking_sig_hdr = bool(
            t is not None
            and (
                (t.sig_diff is not None and not t.sig_diff.is_optional_only)
                or (t.sig_diff is None and bool(t.sig_change))
            )
        )
        if not (ext_prod or in_diff or inh_list or t_excl or matching_schema_tests or mid_insert_folded_line or mid_insert_attention):
            if t is not None and (t.change_kind in ("deleted", "renamed") or has_breaking_sig_hdr):
                l1_lines.append(t_hdr)
            return

        if t_hdr:
            l1_lines.append(t_hdr)
        if mid_insert_folded_line:
            l1_lines.append(mid_insert_folded_line)
        for it, reason in mid_insert_attention:
            l1_lines.append(
                fmt_ev(
                    it,
                    base_prefix,
                    verbose=verbose,
                    max_groups=call_groups_cap,
                    relevant_kwargs={p.name for p in t.sig_diff.added_optional} if (t and t.sig_diff) else None,
                )
                + f" [attention: {reason}]"
            )
        ext_prod.sort(
            key=lambda it: (
                0 if it in cur_ctx_set else 1,
                0 if it.relation == "schema_reflection" else (1 if it.relation in ("calls", "overrides_with_super", "delegates") else 2),
                it.hops,
                it.path,
                it.line,
            )
        )
        added_kws = added_kws_by_target.get(sym, [])
        rel_kw_set = set(added_kws) if (t is not None and t.sig_diff and t.sig_diff.is_optional_only) else None

        def omits_for(it: EvidenceItem) -> str:
            kw_only = not it.call_sites or (len(it.call_sites) == 1 and not it.call_sites[0].args)
            if it.relation == "calls" and it.hops == 1 and added_kws and not it.has_star_kwargs and kw_only:
                miss = [kw for kw in added_kws if kw not in it.passed_kwargs]
                if miss:
                    shown = ", ".join(miss[:4])
                    extra = f" (+{len(miss) - 4})" if len(miss) > 4 else ""
                    return f" [omits `{shown}`{extra}]"
            return ""

        if zoom_out:
            for it in ext_prod[:2]:
                l1_lines.append(
                    fmt_ev(
                        it, base_prefix, verbose=verbose, max_groups=call_groups_cap,
                        relevant_kwargs=rel_kw_set, omits_note=omits_for(it),
                    )
                )
            if len(ext_prod) > 2:
                folded_l1_items += len(ext_prod) - 2
                dist = _subsystem_distribution(x.path for x in ext_prod[2:])
                l1_lines.append(f"  - +{len(ext_prod) - 2} more prod impact ({dist})")
            summary_bits: list[str] = []
            if inh_list:
                summary_bits.append(f"{len(inh_list)} inheriting subclasses")
            if t_excl:
                summary_bits.append(f"{len(t_excl)} excluded overrides")
            if in_diff:
                summary_bits.append(f"{len(in_diff)} in-diff refs")
            if aux_only:
                summary_bits.append(f"{len(aux_only)} bench/aux")
            if summary_bits:
                l1_lines.append(f"  - summary: {', '.join(summary_bits)}")
            for st in matching_schema_tests[:2]:
                l1_lines.append(f"  - [schema_test] `{rel_path(st.path, base_prefix)}:{st.line}` :: `{st.symbol}` ({st.detail})")
            return

        prod_cap = len(ext_prod) if show_all else 8
        l1_lines.extend(
            emit_grp(
                ext_prod[:prod_cap],
                base_prefix,
                group_constructors=(max_bytes is None),
                verbose=verbose,
                single_target=False,
                max_groups=call_groups_cap,
                relevant_kwargs=rel_kw_set,
                omits_fn=omits_for,
                cur_ctx_set=cur_ctx_set,
            )
        )
        if len(ext_prod) > prod_cap:
            folded_l1_items += len(ext_prod) - prod_cap
            dist = _subsystem_distribution(x.path for x in ext_prod[prod_cap:])
            l1_lines.append(f"  - +{len(ext_prod) - prod_cap} more prod impact ({dist}; --all to expand)")

        for st in matching_schema_tests[: (len(matching_schema_tests) if show_all else 3)]:
            l1_lines.append(f"  - [schema_test] `{rel_path(st.path, base_prefix)}:{st.line}` :: `{st.symbol}` ({st.detail})")

        if inh_list:
            inh_sorted = sorted(inh_list, key=lambda x: (0 if x.path not in target_paths else 1, x.path, x.line))
            lim = len(inh_sorted) if show_all else 6
            members = ", ".join(f"`{x.symbol}` (`{rel_path(x.path, base_prefix)}:{x.line}`)" for x in inh_sorted[:lim])
            extra = f", +{len(inh_sorted) - lim} more" if len(inh_sorted) > lim else ""
            l1_lines.append(f"  - Subclasses ({len(inh_sorted)}, inherits_unmodified): {members}{extra}")

        if t_excl:
            ex_lim = len(t_excl) if show_all else 4
            for ex in t_excl[:ex_lim]:
                l1_lines.append(fmt_ev(ex, base_prefix, verbose=verbose))
            if len(t_excl) > ex_lim:
                l1_lines.append(f"  - +{len(t_excl) - ex_lim} more excluded overrides")

        if in_diff:
            if show_all or len(in_diff) <= 2:
                for it in in_diff:
                    l1_lines.append(
                        fmt_ev(
                            it, base_prefix, verbose=verbose, max_groups=call_groups_cap,
                            relevant_kwargs=rel_kw_set, omits_note=omits_for(it),
                        )
                        + " [in-diff]"
                    )
            else:
                lns = ",".join(str(x.line) for x in sorted(in_diff, key=lambda x: x.line)[:5])
                syms = sorted({x.symbol for x in in_diff})
                sym_lbl = ", ".join(f"`{s}`" for s in syms[:2]) + (f" +{len(syms) - 2}" if len(syms) > 2 else "")
                rel_tag = "calls" if all(x.relation == "calls" for x in in_diff) else "refs"
                l1_lines.append(
                    f"  - in-diff `{rel_path(in_diff[0].path, base_prefix)}:{lns}` :: {sym_lbl} [{rel_tag} x{len(in_diff)}] (--all to expand)"
                )

    for t in l1_targets:
        emit_target_block(t, t.symbol, facts_by_target.get(t.symbol, []), excl_by_target.get(t.symbol, []))
    for sym in orphan_targets:
        emit_target_block(None, sym, facts_by_target.get(sym, []), excl_by_target.get(sym, []))

    guard_lines = _build_guard_chain_lines(
        report.guard_chains,
        base_prefix,
        show_all=show_all,
        verbose=verbose,
        cap_class_attr_decl=(max_bytes is not None),
        gate_pattern=compile_runtime_gate_pattern(report.repo),
    )

    high_sig_unres = list(report.unresolved) if show_all else [u for u in report.unresolved if u.kind != "multi_writer_attr"]
    seen_u: set[tuple[str, int, str, str]] = set()
    dedup_unres: list[UnresolvedItem] = []
    for u in high_sig_unres:
        uk = (u.path, u.line, u.kind, u.call_sites[0].callee if u.call_sites else "")
        if uk not in seen_u:
            seen_u.add(uk)
            dedup_unres.append(u)
    primary_unres, other_unres = split_unresolved_by_affinity(dedup_unres, target_paths)

    def fmt_unres(u: UnresolvedItem) -> str:
        cnt = f" (x{u.count})" if u.count > 1 else ""
        rp = rel_path(u.path, base_prefix)
        reason = u.reason.replace(base_prefix, "") if base_prefix else u.reason
        if u.call_sites:
            cs = format_call_summary(u.call_sites, max_groups=call_groups_cap)
            return f"  - `{rp}:{u.line}` [{u.kind}]{cnt}: {reason} | {cs}"
        return f"  - `{rp}:{u.line}` [{u.kind}]{cnt}: {reason}"

    unres_lines = [fmt_unres(u) for u in primary_unres]

    # Build L2: Optional-param folded constructs & internal-only added symbols
    l2_lines: list[str] = []
    for opt in optional_summaries:
        t = opt.target
        short = t.symbol.split("::", 1)[1] if "::" in t.symbol else t.symbol
        pos_s = f", min_pos={opt.min_pos}" if opt.min_pos is not None else ""
        l2_lines.append(
            f"[sig +optional] `{rel_path(t.path, base_prefix)}` :: `{short}` ({format_hunks(t)}) "
            f"[{', '.join(opt.opt_names)}{pos_s}]"
        )
        total_folded = opt.prod_folded + opt.aux_folded
        if total_folded:
            l2_lines.append(
                f"  - folded {total_folded} constructs ({opt.prod_folded} prod, {opt.aux_folded} test/bench; "
                f"none pass new kw or overlap pos — pass --all to expand)"
            )
        for it, reason in opt.attention_items:
            l2_lines.append(
                fmt_ev(
                    it, base_prefix, verbose=verbose, max_groups=call_groups_cap,
                    relevant_kwargs=set(opt.opt_names),
                )
                + f" [attention: {reason}]"
            )

    if internal_added_targets:
        if show_all:
            for t in internal_added_targets:
                short = t.symbol.split("::", 1)[1] if "::" in t.symbol else t.symbol
                l2_lines.append(f"  - [added_in_diff · internal] `{rel_path(t.path, base_prefix)}:{t.line}` :: `{short}`")
        else:
            by_file: dict[str, list[str]] = defaultdict(list)
            for t in internal_added_targets:
                short = t.symbol.split("::", 1)[1] if "::" in t.symbol else t.symbol
                by_file[rel_path(t.path, base_prefix)].append(short)
            parts = [
                f"`{fp}` ({', '.join(syms[:3])}{f' +{len(syms)-3}' if len(syms) > 3 else ''})"
                for fp, syms in sorted(by_file.items())[:4]
            ]
            extra = f", +{len(by_file) - 4} files" if len(by_file) > 4 else ""
            l2_lines.append(
                f"[added_in_diff · internal only] {len(internal_added_targets)} symbols (0 external callers): {'; '.join(parts)}{extra}"
            )

    if deferred_aux:
        if show_all or len(deferred_aux) <= 4:
            for it in sorted(deferred_aux, key=lambda x: (x.path, x.line)):
                l2_lines.append(fmt_ev(it, base_prefix, verbose=verbose, max_groups=call_groups_cap))
        else:
            l2_lines.append(f"  - [+{len(deferred_aux)} test/bench constructs & calls — pass --all to expand]")

    if quiet_modified_targets:
        for t in quiet_modified_targets:
            short = t.symbol.split("::", 1)[1] if "::" in t.symbol else t.symbol
            l2_lines.append(
                f"  - [modified · 0 external callers] `{rel_path(t.path, base_prefix)}` :: `{short}` ({t.granularity}, {format_hunks(t)})"
            )

    # Separate Owner construction & model entries section (preserves clear prod vs aux ordering)
    nav_sorted = sorted(nav_facts, key=lambda it: (is_aux_path(it.path), 0 if it in cur_ctx_set else 1, it.path, it.line))
    nav_lines: list[str] = []
    if nav_sorted:
        nav_lim = len(nav_sorted) if show_all else (6 if max_bytes is None else max(3, min(12, int(round(3 * max(1.0, max_bytes / 3072.0))))))
        nav_sample = list(nav_sorted[:nav_lim])
        if len(nav_sorted) > len(nav_sample) and len({it.relation for it in nav_sample}) == 1:
            alt = next((it for it in nav_sorted if it.relation != nav_sample[0].relation), None)
            if alt:
                nav_sample[-1] = alt
        for it in nav_sample:
            nav_lines.append(fmt_ev(it, base_prefix, verbose=verbose, max_groups=call_groups_cap))

    diff_test_cap = None if max_bytes is None else max(4, min(20, int(round(5 * max(1.0, max_bytes / 3072.0)))))
    test_lines, total_direct_files, shown_direct_files = _build_test_lines(
        report.tests_direct,
        report.tests_added_in_diff,
        report.tests_indirect_grouped,
        target_paths,
        base_prefix,
        show_all=show_all,
        max_direct_files=diff_test_cap,
    )

    other_lim = len(other_unres) if show_all else 3
    other_lines = [fmt_unres(u) for u in other_unres[:other_lim]] if other_unres else []

    sections: list[tuple[str, str, list[str], float]] = []
    totals: dict[str, int] = {}
    if mig_lines:
        prod_mig_cnt = sum(1 for m in report.migrations if not _is_migration_test(m))
        mig_cnt_lbl = f"{prod_mig_cnt} prod" if prod_mig_cnt != len(report.migrations) else str(len(report.migrations))
        sections.append(("mig", f"\n== L1 · Migrations & Stale References ({mig_cnt_lbl}) ==", mig_lines, 0.34))
        totals["mig"] = len(mig_lines)
    if l1_lines:
        sections.append(("active", "\n== L1 · External Impact, Overrides & Schema ==", l1_lines, 0.40))
        totals["active"] = len(l1_lines)
    if guard_lines:
        sections.append(("guard", f"\n== L1 · Guard Chains & Reflected Checks ({len(report.guard_chains)}) ==", guard_lines, 0.20))
        totals["guard"] = len(guard_lines)
    if unres_lines:
        sections.append(("unres", f"\n== L1 · Unresolved Boundaries ({len(primary_unres)}) ==", unres_lines, 0.18))
        totals["unres"] = len(primary_unres)
    if l2_lines:
        sections.append(("l2", "\n== L2 · Optional-Param Constructs & Internal Wiring ==", l2_lines, 0.14))
        totals["l2"] = len(l2_lines)
    if nav_lines:
        sections.append(("related", f"\n== L2 · Owner construction & model entries ({len(nav_sorted)}) ==", nav_lines, 0.12))
        totals["related"] = len(nav_sorted)
    if test_lines:
        sections.append(
            ("tests", f"\n== L3 · Existing Tests — navigation aid, not coverage proof ({len(report.tests_direct)} hits / {total_direct_files} files) ==", test_lines, 0.16)
        )
        totals["tests"] = len(test_lines)
    if other_lines:
        sections.append(("same_name", f"\n== Other Unresolved Same-Name Calls ({len(other_unres)}) ==", other_lines, 0.06))
        totals["same_name"] = len(other_unres)

    has_deleted = any(t.change_kind == "deleted" for t in report.targets)
    base_notes: list[str] = []
    if folded_l1_items:
        base_notes.append(f"l1_folded +{folded_l1_items}")
    opt_folded = sum(o.prod_folded + o.aux_folded for o in optional_summaries)
    if opt_folded:
        base_notes.append(f"optional_constructs_folded {opt_folded}")
    if shown_direct_files < total_direct_files:
        base_notes.append(f"direct_tests {shown_direct_files}/{total_direct_files} files")

    if max_bytes is not None:
        return _pack_sections_with_budget(
            header,
            sections,
            totals,
            max_bytes=max_bytes,
            base_notes=base_notes,
            include_cli_hint=include_cli_hint,
            has_deleted_targets=has_deleted,
        )

    out = header
    for key, title, rows, _ in sections:
        out += title + "\n" + "\n".join(rows) + "\n"
        if key == "same_name" and len(other_unres) > len(rows):
            dist = _subsystem_distribution(u.path for u in other_unres[len(rows) :])
            out += f"  - ... +{len(other_unres) - len(rows)} more in other subsystems ({dist}; --all to expand)\n"

    notes = list(base_notes)
    for key, total in totals.items():
        sec_rows = next((r for k, _, r, _ in sections if k == key), [])
        if len(sec_rows) < total:
            notes.append(f"{key} {len(sec_rows)}/{total}")
    if notes:
        if include_cli_hint:
            rev_note = " (use `--rev HEAD` for deleted symbols)" if has_deleted else ""
            out += f"\n> Sampled ({', '.join(notes)}): run `hamlets impact --symbol <path>::<QualName>`{rev_note} to drill down.\n"
        else:
            out += f"\n> Sampled ({', '.join(notes)}): pass `--all` or `--format json` to expand.\n"
    return out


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
    prod_sorted = sorted(prod_migs, key=lambda m: (mig_rank.get(m.state, 9), m.caller_path, m.caller_line))
    prod_active = [m for m in prod_sorted if m.state in ("stale_reference", "migrated_via_reexport", "migrated_direct")]
    prod_removed = [m for m in prod_sorted if m.state not in ("stale_reference", "migrated_via_reexport", "migrated_direct")]
    for m in prod_active:
        lines.append(fmt(m))

    test_other: list[str] = []
    if test_migs:
        if show_all or len(test_migs) <= 2:
            for m in sorted(test_migs, key=lambda m: (mig_rank.get(m.state, 9), m.caller_path, m.caller_line)):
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


def _build_guard_chain_lines(
    guard_chains: list[GuardChainItem],
    base_prefix: str,
    *,
    show_all: bool,
    verbose: bool,
    cap_class_attr_decl: bool = False,
    gate_pattern: Any = None,
) -> list[str]:
    if not guard_chains:
        return []
    g_rank = {
        "vars_get": 0,
        "class_attr_decl": 1,
        "attr_write_link": 2,
        "with_lock": 3,
        "getattr": 4,
        "ifexp": 5,
        "early_return_neg": 6,
        "return_bool": 7,
        "if": 8,
        "comp_if": 9,
    }
    cat_rank = {
        "model_capability": 0,
        "speculative": 1,
        "request_field": 2,
        "lock_concurrency": 3,
        "disagg_role": 4,
        "env_var": 5,
        "other_runtime": 6,
    }
    high = [
        g for g in guard_chains
        if g.kind in ("vars_get", "class_attr_decl", "attr_write_link", "with_lock", "getattr", "ifexp")
        or g.category != "other_runtime"
    ]
    pool = guard_chains if (show_all or not high) else high
    g_sorted = sorted(pool, key=lambda g: (g_rank.get(g.kind, 9), cat_rank.get(g.category, 9), g.path, g.line))
    lines: list[str] = []
    seen_decl: dict[str, int] = {}
    decl_cap = 2 if cap_class_attr_decl else 3
    for g in g_sorted:
        if not show_all and g.kind == "class_attr_decl":
            ak = g.symbol.rsplit(".", 1)[-1]
            if seen_decl.get(ak, 0) >= decl_cap:
                continue
            seen_decl[ak] = seen_decl.get(ak, 0) + 1
        inh = "" if g.inheriting is None else (" [non-inheriting]" if not g.inheriting else " [inheriting]")
        cs = f" [{g.context_status}]" if g.context_status else ""
        expr_norm = normalize_guard_expr(g.expr)
        rt = " [runtime-gated]" if is_runtime_gated(expr_norm, gate_pattern) else ""
        expr_out = expr_norm if verbose else clip_boundary(expr_norm, 100)
        lines.append(
            f"  - [{g.category}/{g.kind}]{inh}{cs}{rt} `{rel_path(g.path, base_prefix)}:{g.line}` :: `{g.symbol}`: `{expr_out}`"
        )
    return lines
