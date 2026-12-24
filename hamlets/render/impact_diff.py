"""Dual-snapshot diff Impact report renderer (summary and compact agent brief)."""

from __future__ import annotations

from collections import defaultdict
from functools import partial
from typing import TYPE_CHECKING

from hamlets.core.impact_optional import (
    OptionalFoldSummary,
    site_triggers_optional_attention,
    triage_optional_param_folds,
)
from hamlets.render.budget import _pack_sections_with_budget
from hamlets.render.common import (
    _collapse_cross_target_sites,
    _emit_grouped_constructors_and_items,
    _format_evidence_line,
    _is_migration_test,
    _split_active_nav,
    _subsystem_distribution,
    common_path_prefix,
    compile_runtime_gate_pattern,
    format_call_summary,
    format_hunks,
    is_aux_path,
    rel_path,
    split_unresolved_by_affinity,
    subsystem_affinity,
)
from hamlets.render.impact_sections import (
    _build_guard_chain_lines,
    _build_migration_lines,
    _build_test_lines,
    _direct_test_counts,
    _guard_section_label,
)

if TYPE_CHECKING:
    from hamlets.schema import (
        EvidenceItem,
        ImpactReport,
        TargetInfo,
        TestHit,
        UnresolvedItem,
    )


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
        x.path
        for x in (
            report.facts_current_context
            + report.facts_external
            + report.excluded_overrides
        )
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

    schema_tests_by_target: dict[str, list[TestHit]] = defaultdict(list)
    schema_tests_legacy_by_cls: dict[str, list[TestHit]] = defaultdict(list)
    for th in report.tests_direct:
        if th.relation == "schema_reflection":
            if th.target_symbols:
                for tsym in th.target_symbols:
                    schema_tests_by_target[tsym].append(th)
            else:
                schema_tests_legacy_by_cls[th.detail].append(th)

    def _schema_tests_for_target(t: TargetInfo) -> list[TestHit]:
        hits = list(schema_tests_by_target.get(t.symbol, ()))
        if schema_tests_legacy_by_cls:
            short_t = t.symbol.split("::", 1)[-1]
            if t.granularity == "class_attr" and "." in short_t:
                owner_cls = short_t.split(".", 1)[0]
                for det, lhits in schema_tests_legacy_by_cls.items():
                    if f"`{owner_cls}`" in det:
                        hits.extend(lhits)
            elif t.granularity == "class":
                for det, lhits in schema_tests_legacy_by_cls.items():
                    if f"`{short_t}`" in det:
                        hits.extend(lhits)
        return hits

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
        ext_prod = [
            x for x in t_facts if x.path not in target_paths and not is_aux_path(x.path)
        ]
        direct_ext_prod = [x for x in ext_prod if x.hops == 1]
        has_schema = any(x.relation == "schema_reflection" for x in t_facts) or bool(
            _schema_tests_for_target(t)
        )
        # For newly added symbols in diff, 2-hop callers routed through a modified diff entrypoint
        # are already surfaced under that entrypoint; require direct 1-hop external prod impact or
        # structural relations to promote an added symbol to L1.
        eff_ext = direct_ext_prod if t.change_kind == "added" else ext_prod
        has_non_internal = bool(
            eff_ext
            or t_excl
            or has_schema
            or any(
                x.relation
                in (
                    "overrides_with_super",
                    "inherits_unmodified",
                    "reflected_attribute",
                )
                for x in t_facts
            )
        )
        has_breaking_sig = bool(
            (t.sig_diff is not None and not t.sig_diff.is_optional_only)
            or (t.sig_diff is None and bool(t.sig_change))
        )
        if t.change_kind == "added" and not has_non_internal:
            internal_added_targets.append(t)
        elif (
            has_non_internal
            or t.change_kind in ("deleted", "renamed")
            or has_breaking_sig
            or t_facts
        ):
            l1_targets.append(t)
        else:
            quiet_modified_targets.append(t)

    # Rank L1 targets with external production impact ahead of aux-only (test/bench) or deleted-only targets
    def _l1_target_rank(t: TargetInfo) -> tuple[int, int, int, str, int]:
        tf = facts_by_target.get(t.symbol, [])
        has_prod = any(
            x.path not in target_paths
            and not is_aux_path(x.path)
            and x.relation != "inherits_unmodified"
            for x in tf
        )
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

    # Auto zoom-out only when truly external/structural L1 targets exceed threshold
    # (in-diff-only or inherits_unmodified-only targets should not force overview folding).
    def _counts_for_zoom_out(t: TargetInfo) -> bool:
        tf = facts_by_target.get(t.symbol, [])
        has_ext_prod = any(
            x.path not in target_paths
            and not is_aux_path(x.path)
            and x.relation != "inherits_unmodified"
            for x in tf
        )
        has_excl = bool(excl_by_target.get(t.symbol))
        has_schema = any(x.relation == "schema_reflection" for x in tf) or bool(
            _schema_tests_for_target(t)
        )
        has_sig_break = bool(
            (t.sig_diff is not None and not t.sig_diff.is_optional_only)
            or (t.sig_diff is None and bool(t.sig_change))
        )
        return (
            has_ext_prod
            or has_excl
            or has_schema
            or has_sig_break
            or t.change_kind in ("deleted", "renamed")
        )

    external_l1_count = sum(1 for t in l1_targets if _counts_for_zoom_out(t))
    zoom_out = (not show_all) and (
        external_l1_count > 10 or (max_bytes is not None and external_l1_count > 8)
    )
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
    paths_s = (
        f" | path={','.join(report.query.get('path_prefixes', ()))}"
        if report.query.get("path_prefixes")
        else ""
    )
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
    skipped = report.stats.get("non_py_files_skipped", 0)
    if skipped:
        head_lines[-1] += f" | {skipped} non-Python files skipped"
    header = "\n".join(head_lines) + "\n"

    mig_lines = _build_migration_lines(
        report.migrations, base_prefix, show_all=show_all
    )

    l1_lines: list[str] = []
    deferred_aux: list[EvidenceItem] = []
    folded_l1_items = 0

    def emit_target_block(
        t: TargetInfo | None,
        sym: str,
        t_facts: list[EvidenceItem],
        t_excl: list[EvidenceItem],
    ) -> None:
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
                mpos = min(
                    (
                        p.pos_index
                        for p in t.sig_diff.added_optional
                        if p.pos_index is not None
                    ),
                    default=None,
                )
                if mpos is not None:
                    sig_s += f" [inserted at pos {mpos}; shifts {len(t.sig_diff.reordered)} params]"
            t_hdr = f"[{ck}] `{rel_path(t.path, base_prefix)}` :: `{short}` ({t.granularity}, {hunk_s}){sig_s}"
        elif sym:
            tp = sym.split("::", 1)[0] if "::" in sym else ""
            t_hdr = (
                f"[linked] `{rel_path(tp, base_prefix)}` :: `{short}`"
                if tp
                else f"[linked] `{short}`"
            )
        else:
            t_hdr = ""

        ext_prod = [
            x
            for x in t_facts
            if x.path not in target_paths
            and not is_aux_path(x.path)
            and x.relation != "inherits_unmodified"
        ]
        in_diff = [
            x
            for x in t_facts
            if x.path in target_paths and x.relation != "inherits_unmodified"
        ]
        aux_only = [
            x
            for x in t_facts
            if x.path not in target_paths
            and is_aux_path(x.path)
            and x.relation != "inherits_unmodified"
        ]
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
            min_pos = min(
                (
                    p.pos_index
                    for p in t.sig_diff.added_optional
                    if p.pos_index is not None
                ),
                default=None,
            )
            all_ctor_candidates = [
                x
                for x in (ext_prod + aux_only)
                if x.relation == "constructs" and x.hops == 1
            ]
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
                    folded_set = (
                        set(safe_prod) | set(safe_aux) | {it for it, _ in attn_list}
                    )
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

        matching_schema_tests: list[TestHit] = (
            _schema_tests_for_target(t) if t is not None else []
        )

        has_breaking_sig_hdr = bool(
            t is not None
            and (
                (t.sig_diff is not None and not t.sig_diff.is_optional_only)
                or (t.sig_diff is None and bool(t.sig_change))
            )
        )
        if not (
            ext_prod
            or in_diff
            or inh_list
            or t_excl
            or matching_schema_tests
            or mid_insert_folded_line
            or mid_insert_attention
        ):
            if t is not None and (
                t.change_kind in ("deleted", "renamed") or has_breaking_sig_hdr
            ):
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
                    relevant_kwargs={p.name for p in t.sig_diff.added_optional}
                    if (t and t.sig_diff)
                    else None,
                )
                + f" [attention: {reason}]"
            )
        aff_paths = {t.path} if t is not None else target_paths
        ext_prod.sort(
            key=lambda it: (
                0 if it in cur_ctx_set else 1,
                0
                if it.relation == "schema_reflection"
                else (
                    1
                    if it.relation in ("calls", "overrides_with_super", "delegates")
                    else 2
                ),
                it.hops,
                -subsystem_affinity(it.path, aff_paths),
                it.path,
                it.line,
            )
        )
        added_kws = added_kws_by_target.get(sym, [])
        raw_field_name = (
            t.symbol.split("::", 1)[-1].split(".", 1)[1]
            if (
                t is not None
                and t.granularity == "class_attr"
                and t.change_kind == "added"
                and "." in t.symbol.split("::", 1)[-1]
            )
            else ""
        )
        # Skip Python name-mangled private attributes (`__foo`) whose synthesized kwarg differs.
        added_field_name = (
            ""
            if raw_field_name.startswith("__") and not raw_field_name.endswith("__")
            else raw_field_name
        )
        rel_kw_set = (
            set(added_kws)
            if (t is not None and t.sig_diff and t.sig_diff.is_optional_only)
            else ({added_field_name} if added_field_name else None)
        )

        def omits_for(it: EvidenceItem) -> str:
            kw_only = not it.call_sites or (
                len(it.call_sites) == 1 and not it.call_sites[0].args
            )
            if (
                it.relation == "calls"
                and it.hops == 1
                and added_kws
                and not it.has_star_kwargs
                and kw_only
            ):
                miss = [kw for kw in added_kws if kw not in it.passed_kwargs]
                if miss:
                    shown = ", ".join(miss[:4])
                    extra = f" (+{len(miss) - 4})" if len(miss) > 4 else ""
                    return f" [omits `{shown}`{extra}]"
            if (
                added_field_name
                and it.relation == "constructs"
                and it.hops == 1
                and not it.has_star_kwargs
                and kw_only
                and added_field_name not in it.passed_kwargs
            ):
                return f" [omits `{added_field_name}`]"
            return ""

        if zoom_out:
            for it in ext_prod[:2]:
                l1_lines.append(
                    fmt_ev(
                        it,
                        base_prefix,
                        verbose=verbose,
                        max_groups=call_groups_cap,
                        relevant_kwargs=rel_kw_set,
                        omits_note=omits_for(it),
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
                l1_lines.append(
                    f"  - [schema_test] `{rel_path(st.path, base_prefix)}:{st.line}` :: `{st.symbol}` ({st.detail})"
                )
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
            l1_lines.append(
                f"  - +{len(ext_prod) - prod_cap} more prod impact ({dist}; --all to expand)"
            )

        for st in matching_schema_tests[
            : (len(matching_schema_tests) if show_all else 3)
        ]:
            l1_lines.append(
                f"  - [schema_test] `{rel_path(st.path, base_prefix)}:{st.line}` :: `{st.symbol}` ({st.detail})"
            )

        if inh_list:
            inh_sorted = sorted(
                inh_list,
                key=lambda x: (0 if x.path not in target_paths else 1, x.path, x.line),
            )
            lim = len(inh_sorted) if show_all else 6
            members = ", ".join(
                f"`{x.symbol}` (`{rel_path(x.path, base_prefix)}:{x.line}`)"
                for x in inh_sorted[:lim]
            )
            extra = f", +{len(inh_sorted) - lim} more" if len(inh_sorted) > lim else ""
            l1_lines.append(
                f"  - Subclasses ({len(inh_sorted)}, inherits_unmodified): {members}{extra}"
            )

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
                            it,
                            base_prefix,
                            verbose=verbose,
                            max_groups=call_groups_cap,
                            relevant_kwargs=rel_kw_set,
                            omits_note=omits_for(it),
                        )
                        + " [in-diff]"
                    )
            else:
                lns = ",".join(
                    str(x.line) for x in sorted(in_diff, key=lambda x: x.line)[:5]
                )
                syms = sorted({x.symbol for x in in_diff})
                sym_lbl = ", ".join(f"`{s}`" for s in syms[:2]) + (
                    f" +{len(syms) - 2}" if len(syms) > 2 else ""
                )
                rel_tag = (
                    "calls" if all(x.relation == "calls" for x in in_diff) else "refs"
                )
                l1_lines.append(
                    f"  - in-diff `{rel_path(in_diff[0].path, base_prefix)}:{lns}` :: {sym_lbl} [{rel_tag} x{len(in_diff)}] (--all to expand)"
                )

    for t in l1_targets:
        emit_target_block(
            t,
            t.symbol,
            facts_by_target.get(t.symbol, []),
            excl_by_target.get(t.symbol, []),
        )
    for sym in orphan_targets:
        emit_target_block(
            None, sym, facts_by_target.get(sym, []), excl_by_target.get(sym, [])
        )

    guard_lines = _build_guard_chain_lines(
        report.guard_chains,
        base_prefix,
        show_all=show_all,
        verbose=verbose,
        max_bytes=max_bytes,
        gate_pattern=gate_pattern,
        category_priority=report.repo.get("guard_category_priority"),
    )

    high_sig_unres = (
        list(report.unresolved)
        if show_all
        else [u for u in report.unresolved if u.kind != "multi_writer_attr"]
    )
    seen_u_target: set[tuple[str, int, str, str, str]] = set()
    seen_u_display: set[tuple[str, int, str, str, str]] = set()
    unresolved_calls: dict[str, int] = defaultdict(int)
    dedup_unres: list[UnresolvedItem] = []
    for u in high_sig_unres:
        callee = u.call_sites[0].callee if u.call_sites else ""
        detail_key = callee if u.call_sites else u.raw_expr
        tk = (u.path, u.line, u.kind, detail_key, u.target_symbol)
        if tk not in seen_u_target:
            seen_u_target.add(tk)
            if u.target_symbol and u.kind in ("ambiguous_call", "dynamic_dispatch"):
                unresolved_calls[u.target_symbol] += u.count
        # Reflection / non-call ambiguous items at the same site should not repeat per diff target;
        # keep target_symbol for target-specific diagnostics (dynamic_dispatch, dynamic_all, unresolved_mro).
        dk = (
            (u.path, u.line, u.kind, detail_key, "")
            if (not u.call_sites and u.kind == "ambiguous_call")
            else (u.path, u.line, u.kind, detail_key, u.target_symbol)
        )
        if dk not in seen_u_display:
            seen_u_display.add(dk)
            dedup_unres.append(u)
    primary_unres, other_unres = split_unresolved_by_affinity(dedup_unres, target_paths)

    def fmt_unres(u: UnresolvedItem) -> str:
        cnt = f" (x{u.count})" if u.count > 1 else ""
        loc = f"`{rel_path(u.path, base_prefix)}:{u.line}` " if u.path else ""
        reason = u.reason.replace(base_prefix, "") if base_prefix else u.reason
        if u.call_sites:
            cs = format_call_summary(u.call_sites, max_groups=call_groups_cap)
            return f"  - {loc}[{u.kind}]{cnt}: {reason} | {cs}"
        return f"  - {loc}[{u.kind}]{cnt}: {reason}"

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
                    it,
                    base_prefix,
                    verbose=verbose,
                    max_groups=call_groups_cap,
                    relevant_kwargs=set(opt.opt_names),
                )
                + f" [attention: {reason}]"
            )

    if internal_added_targets:
        if show_all:
            for t in internal_added_targets:
                short = t.symbol.split("::", 1)[1] if "::" in t.symbol else t.symbol
                l2_lines.append(
                    f"  - [added_in_diff · internal] `{rel_path(t.path, base_prefix)}:{t.line}` :: `{short}`"
                )
        else:
            by_file: dict[str, list[str]] = defaultdict(list)
            for t in internal_added_targets:
                short = t.symbol.split("::", 1)[1] if "::" in t.symbol else t.symbol
                by_file[rel_path(t.path, base_prefix)].append(short)
            parts = [
                f"`{fp}` ({', '.join(syms[:3])}{f' +{len(syms) - 3}' if len(syms) > 3 else ''})"
                for fp, syms in sorted(by_file.items())[:4]
            ]
            extra = f", +{len(by_file) - 4} files" if len(by_file) > 4 else ""
            l2_lines.append(
                f"[added_in_diff · internal only] {len(internal_added_targets)} symbols (0 external callers): {'; '.join(parts)}{extra}"
            )

    if deferred_aux:
        if show_all or len(deferred_aux) <= 4:
            for it in sorted(deferred_aux, key=lambda x: (x.path, x.line)):
                l2_lines.append(
                    fmt_ev(it, base_prefix, verbose=verbose, max_groups=call_groups_cap)
                )
        else:
            l2_lines.append(
                f"  - [+{len(deferred_aux)} test/bench constructs & calls — pass --all to expand]"
            )

    if quiet_modified_targets:
        for t in quiet_modified_targets:
            short = t.symbol.split("::", 1)[1] if "::" in t.symbol else t.symbol
            count = unresolved_calls.get(t.symbol, 0)
            callers = (
                f"0 resolved external callers ({count} unresolved)"
                if count
                else "0 external callers"
            )
            l2_lines.append(
                f"  - [modified · {callers}] `{rel_path(t.path, base_prefix)}` :: `{short}` ({t.granularity}, {format_hunks(t)})"
            )

    # Separate Owner construction & model entries section (preserves clear prod vs aux ordering)
    nav_aff = {
        p: subsystem_affinity(p, target_paths) for p in {it.path for it in nav_facts}
    }
    nav_sorted = sorted(
        nav_facts,
        key=lambda it: (
            is_aux_path(it.path),
            0 if it in cur_ctx_set else 1,
            -nav_aff[it.path],
            it.path,
            it.line,
        ),
    )
    nav_lines: list[str] = []
    if nav_sorted:
        nav_lim = (
            len(nav_sorted)
            if show_all
            else (
                6
                if max_bytes is None
                else max(3, min(12, int(round(3 * max(1.0, max_bytes / 3072.0)))))
            )
        )
        nav_sample = list(nav_sorted[:nav_lim])
        if (
            len(nav_sorted) > len(nav_sample)
            and len({it.relation for it in nav_sample}) == 1
        ):
            alt = next(
                (it for it in nav_sorted if it.relation != nav_sample[0].relation), None
            )
            if alt:
                nav_sample[-1] = alt
        for it in nav_sample:
            nav_lines.append(
                fmt_ev(it, base_prefix, verbose=verbose, max_groups=call_groups_cap)
            )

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

    other_lim = len(other_unres) if show_all else 3
    other_lines = [fmt_unres(u) for u in other_unres[:other_lim]] if other_unres else []

    sections: list[tuple[str, str, list[str], float]] = []
    totals: dict[str, int] = {}
    if mig_lines:
        prod_mig_cnt = sum(1 for m in report.migrations if not _is_migration_test(m))
        mig_cnt_lbl = (
            f"{prod_mig_cnt} prod"
            if prod_mig_cnt != len(report.migrations)
            else str(len(report.migrations))
        )
        sections.append(
            (
                "mig",
                f"\n== L1 · Migrations & Stale References ({mig_cnt_lbl}) ==",
                mig_lines,
                0.34,
            )
        )
        totals["mig"] = len(mig_lines)
    if l1_lines:
        sections.append(
            (
                "active",
                "\n== L1 · External Impact, Overrides & Schema ==",
                l1_lines,
                0.40,
            )
        )
        totals["active"] = len(l1_lines)
    if guard_lines:
        guard_key, guard_count = _guard_section_label(
            len(guard_lines), len(report.guard_chains), max_bytes
        )
        sections.append(
            (
                guard_key,
                f"\n== L1 · Guard Chains & Reflected Checks ({guard_count}) ==",
                guard_lines,
                0.20,
            )
        )
        totals[guard_key] = len(report.guard_chains)
    if unres_lines:
        sections.append(
            (
                "unres",
                f"\n== L1 · Unresolved Boundaries ({len(primary_unres)}) ==",
                unres_lines,
                0.18,
            )
        )
        totals["unres"] = len(primary_unres)
    if l2_lines:
        sections.append(
            (
                "l2",
                "\n== L2 · Optional-Param Constructs & Internal Wiring ==",
                l2_lines,
                0.14,
            )
        )
        totals["l2"] = len(l2_lines)
    if nav_lines:
        sections.append(
            (
                "related",
                f"\n== L2 · Owner construction & model entries ({len(nav_sorted)}) ==",
                nav_lines,
                0.12,
            )
        )
        totals["related"] = len(nav_sorted)
    if test_lines:
        sections.append(
            (
                "tests",
                f"\n== L3 · Existing Tests — navigation aid, not coverage proof ({_direct_test_counts(report.tests_direct)}) ==",
                test_lines,
                0.16,
            )
        )
        totals["tests"] = len(test_lines)
    if other_lines:
        sections.append(
            (
                "same_name",
                f"\n== Other Unresolved Same-Name Calls ({len(other_unres)}) ==",
                other_lines,
                0.06,
            )
        )
        totals["same_name"] = len(other_unres)

    has_deleted = any(t.change_kind == "deleted" for t in report.targets)
    raw_base_rev = str(
        report.repo.get("base_rev") or report.query.get("base") or "HEAD"
    )
    deleted_rev_hint = (
        raw_base_rev[:12]
        if len(raw_base_rev) == 40
        and all(c in "0123456789abcdef" for c in raw_base_rev.lower())
        else raw_base_rev
    )
    base_notes: list[str] = []
    if folded_l1_items:
        base_notes.append(f"l1_folded +{folded_l1_items}")
    opt_folded = sum(o.prod_folded + o.aux_folded for o in optional_summaries)
    if opt_folded:
        base_notes.append(f"optional_constructs_folded {opt_folded}")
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
            has_deleted_targets=has_deleted,
            deleted_rev_hint=deleted_rev_hint,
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
            rev_note = (
                f" (use `--rev {deleted_rev_hint}` for deleted symbols)"
                if has_deleted
                else ""
            )
            out += f"\n> Sampled ({', '.join(notes)}): run `hamlets impact --symbol <path>::<QualName>`{rev_note} to drill down.\n"
        else:
            out += f"\n> Sampled ({', '.join(notes)}): pass `--all` or `--format json` to expand.\n"
    return out
