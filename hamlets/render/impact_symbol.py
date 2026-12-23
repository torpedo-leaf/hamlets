"""Single-symbol Impact report renderer (summary and compact agent brief)."""

from __future__ import annotations

from collections import defaultdict
from functools import partial
from typing import TYPE_CHECKING

from hamlets.render.budget import _pack_sections_with_budget
from hamlets.render.common import (
    _emit_grouped_constructors_and_items,
    _format_evidence_line,
    _navigation_only,
    _split_active_nav,
    _subsystem_distribution,
    common_path_prefix,
    compile_runtime_gate_pattern,
    format_call_summary,
    is_aux_path,
    rel_path,
    split_unresolved_by_affinity,
)
from hamlets.render.impact_sections import (
    _build_guard_chain_lines,
    _build_test_lines,
    _direct_test_counts,
    _guard_section_label,
)

if TYPE_CHECKING:
    from hamlets.schema import EvidenceItem, ImpactReport, UnresolvedItem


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
        x.path
        for x in (
            report.facts_current_context
            + report.facts_external
            + report.excluded_overrides
        )
    ]
    base_prefix = common_path_prefix(all_paths)

    rev = str(report.repo.get("rev", ""))[:12]
    dirty = " (dirty)" if report.repo.get("dirty") else ""
    adapter = report.repo.get("adapter", "")
    gate_pattern = compile_runtime_gate_pattern(report.repo)
    fmt_ev = partial(_format_evidence_line, gate_pattern=gate_pattern)
    emit_grp = partial(_emit_grouped_constructors_and_items, gate_pattern=gate_pattern)
    ctx = report.query.get("context") or {}
    ctx_part = (
        f" | context={','.join(f'{k}={v}' for k, v in ctx.items())}" if ctx else ""
    )
    base_part = f" | base: {base_prefix}" if base_prefix else ""
    cap = f" (<={max_bytes}B)" if max_bytes is not None else ""

    head_lines: list[str] = [
        f"Hamlets {report.schema_version}{cap} | rev={rev}{dirty} | adapter={adapter}{ctx_part}{base_part}"
    ]
    target_cap = (
        len(report.targets)
        if max_bytes is None
        else max(6, min(30, int(round(6 * max(1.0, max_bytes / 3072.0)))))
    )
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
    cross_file_facts = [
        it
        for it in all_facts
        if it.path not in target_paths and not _navigation_only(it)
    ]
    same_file_facts = [
        it for it in all_facts if it.path in target_paths and not _navigation_only(it)
    ]
    high_sig_unres = (
        list(report.unresolved)
        if show_all
        else [u for u in report.unresolved if u.kind != "multi_writer_attr"]
    )
    primary_unres, other_unres = split_unresolved_by_affinity(
        high_sig_unres, target_paths
    )
    added_in_base = bool(report.query.get("added_since_base"))
    _NON_CALLER_RELS = ("inherits_unmodified", "alias")
    direct_cross_callers = [
        it
        for it in cross_file_facts
        if it.hops == 1 and it.relation not in _NON_CALLER_RELS
    ]
    same_file_callers = [
        it for it in same_file_facts if it.relation not in _NON_CALLER_RELS
    ]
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
        if not same_file_callers or (
            target and target.symbol.rsplit(".", 1)[-1].startswith("_")
        ):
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

        cross_items.sort(
            key=lambda it: (is_aux_path(it.path), it.hops, it.path, it.line)
        )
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
                det = (
                    format_call_summary(sites, max_groups=call_groups_cap)
                    if sites
                    else grp_s[0].detail
                )
                repeated_same.append(
                    f"  - `{rel_path(p, base_prefix)}:{lns}{more}` :: `{caller_sym}` [calls x{len(grp_s)}] ({det})"
                )

        for det, grp in sorted(
            inh_groups.items(),
            key=lambda kv: (
                0 if any(x.path not in target_paths for x in kv[1]) else 1,
                -len(kv[1]),
                kv[0],
            ),
        ):
            grp_s = sorted(
                grp,
                key=lambda x: (0 if x.path not in target_paths else 1, x.path, x.line),
            )
            if len(grp_s) == 1 or show_all:
                for it in grp_s:
                    rows.append(
                        fmt_ev(
                            it,
                            base_prefix,
                            verbose=verbose,
                            single_target=(len(report.targets) == 1),
                        )
                    )
            else:
                lim = 7
                members = ", ".join(
                    f"`{x.symbol}` (`{rel_path(x.path, base_prefix)}:{x.line}`)"
                    for x in grp_s[:lim]
                )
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
        sections.append(
            (
                "current",
                f"\n[Current Context Impact] ({len(cur_active)})",
                cur_lines,
                0.34,
            )
        )
        totals["current"] = len(cur_lines)

    ext_lines = build_group_lines(ext_active)
    if ext_lines:
        sections.append(
            ("active", f"\n[External Impact] ({len(ext_active)})", ext_lines, 0.36)
        )
        totals["active"] = len(ext_lines)

    excl_lines = [
        fmt_ev(
            it, base_prefix, verbose=verbose, single_target=(len(report.targets) == 1)
        )
        for it in report.excluded_overrides
    ]
    if excl_lines:
        sections.append(
            (
                "excl",
                f"\n[Excluded Overrides (no static call to target)] ({len(report.excluded_overrides)})",
                excl_lines,
                0.16,
            )
        )
        totals["excl"] = len(report.excluded_overrides)

    def fmt_unres(u: UnresolvedItem) -> str:
        cnt = f" (x{u.count})" if u.count > 1 else ""
        loc = f"`{rel_path(u.path, base_prefix)}:{u.line}` " if u.path else ""
        if u.call_sites:
            reason = "receiver unresolved" if len(report.targets) == 1 else u.reason
            cs = format_call_summary(u.call_sites, max_groups=call_groups_cap)
            return f"  - {loc}[{u.kind}]{cnt}: {reason} | {cs}"
        return f"  - {loc}[{u.kind}]{cnt}: {u.reason}"

    unres_cap = (
        len(primary_unres)
        if max_bytes is None
        else max(3, min(12, int(round(3 * max(1.0, max_bytes / 3072.0)))))
    )
    unres_lines = [fmt_unres(u) for u in primary_unres[:unres_cap]]
    if unres_lines:
        sections.append(
            (
                "unres",
                f"\n[Unresolved Boundaries] ({len(primary_unres)})",
                unres_lines,
                0.18,
            )
        )
        totals["unres"] = len(primary_unres)

    guard_lines = _build_guard_chain_lines(
        report.guard_chains,
        base_prefix,
        show_all=show_all,
        verbose=verbose,
        max_bytes=max_bytes,
        gate_pattern=gate_pattern,
        category_priority=report.repo.get("guard_category_priority"),
    )
    if guard_lines:
        guard_key, guard_count = _guard_section_label(
            len(guard_lines), len(report.guard_chains), max_bytes
        )
        sections.append(
            (
                guard_key,
                f"\n[Guard Chains & Reflected Checks] ({guard_count})",
                guard_lines,
                0.18,
            )
        )
        totals[guard_key] = len(report.guard_chains)

    if report.inferred:
        inf_lines = [
            fmt_ev(it, base_prefix, verbose=verbose, single_target=True)
            for it in report.inferred
        ]
        sections.append(
            (
                "inferred",
                f"\n[Inferred / Indirect] ({len(report.inferred)})",
                inf_lines,
                0.10,
            )
        )
        totals["inferred"] = len(inf_lines)

    nav_all = cur_nav + ext_nav
    if nav_all:
        # In `to_summary()` keep full navigation list unless very large (>12); in agent mode sample to 4.
        if show_all:
            nav_lim = len(nav_all)
        elif not agent_mode and max_bytes is None:
            nav_lim = len(nav_all) if len(nav_all) <= 12 else 6
        else:
            nav_lim = (
                4
                if max_bytes is None
                else max(2, min(12, int(round(3 * max(1.0, max_bytes / 3072.0)))))
            )
        nav_sample = list(nav_all[:nav_lim])
        if (
            len(nav_all) > len(nav_sample)
            and len({it.relation for it in nav_sample}) == 1
        ):
            alt = next(
                (it for it in nav_all if it.relation != nav_sample[0].relation), None
            )
            if alt:
                nav_sample[-1] = alt
        nav_lines = [
            f"  - `{rel_path(it.path, base_prefix)}:{it.line}` :: `{it.symbol}` [{it.relation}]"
            for it in nav_sample
        ]
        sections.append(
            (
                "related",
                f"\n[Owner construction & model entries] ({len(nav_all)})",
                nav_lines,
                0.12,
            )
        )
        totals["related"] = len(nav_all)

    diff_test_cap = (
        None
        if max_bytes is None
        else max(4, min(20, int(round(5 * max(1.0, max_bytes / 3072.0)))))
    )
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
            (
                "tests",
                f"\n[Existing Tests — navigation aid, not coverage proof] ({_direct_test_counts(report.tests_direct)})",
                test_lines,
                0.16,
            )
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
        sections.append(
            (
                "same_name",
                f"\n[Other unresolved same-name calls] ({len(other_unres)})",
                other_lines,
                0.06,
            )
        )
        totals["same_name"] = len(other_unres)
    elif other_unres:
        totals["same_name"] = len(other_unres)

    base_notes: list[str] = []
    if dropped_targets:
        base_notes.append(
            f"{len(report.targets) - dropped_targets}/{len(report.targets)} targets"
        )
    if shown_direct_files < total_direct_files:
        base_notes.append(
            f"direct_tests {shown_direct_files}/{total_direct_files} files"
        )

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
