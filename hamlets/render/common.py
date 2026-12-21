"""Shared formatting, path folding, guard normalization, and UTF-8 budget helpers."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Iterable

from hamlets.core.index import CallSite, GuardFrame

if TYPE_CHECKING:
    from hamlets.schema import (
        EvidenceItem,
        FocusEntry,
        FocusGroup,
        FocusReport,
        GuardChainItem,
        ImpactReport,
        MigrationItem,
        TargetInfo,
        TestHit,
        UnresolvedItem,
    )

_STOP_TOKENS = frozenset(
    {"python", "py", "__init__", "test", "tests", "unit", "registered", "manual", "src", "lib", "srt"}
)

_RUNTIME_GATED_RE = re.compile(
    r"(envs\.[A-Z0-9_]+|os\.environ|get_bool_env_var|get_int_env_var|getenv|"
    r"_is_gfx\w*|_is_hip\b|_is_cuda\b|_is_npu\b|_is_rocm\b|_is_sm\d+|"
    r"is_hopper|is_blackwell|is_cuda|is_hip|is_npu|is_rocm|is_gfx\w*|torch\.cuda)"
)


def is_aux_path(path: str) -> bool:
    parts = path.lower().split("/")[:-1]
    return any(p in {"benchmark", "benchmarks", "test", "tests"} for p in parts)


def is_test_path_simple(path: str) -> bool:
    parts = path.split("/")
    fname = parts[-1] if parts else ""
    return (
        (bool(parts) and parts[0] == "test")
        or "tests" in parts
        or fname.startswith("test_")
        or fname.endswith("_test.py")
    )


def _is_migration_test(m: MigrationItem) -> bool:
    if m.is_test is not None:
        return m.is_test
    return is_test_path_simple(m.caller_path)


def path_tokens(path: str) -> set[str]:
    toks: set[str] = set()
    for seg in path.lower().replace(".", "/").split("/"):
        if len(seg) >= 2 and seg not in _STOP_TOKENS:
            toks.add(seg)
            for sub in seg.split("_"):
                if len(sub) >= 3 and sub not in _STOP_TOKENS:
                    toks.add(sub)
    return toks


def subsystem_label(path: str) -> str:
    parts = [p for p in path.split("/") if p]
    if not parts:
        return "root"
    for idx, seg in enumerate(parts[:-1]):
        if seg in ("srt", "src", "lib") and idx + 1 < len(parts) - 1:
            return parts[idx + 1]
    if parts[0] in ("test", "tests"):
        for seg in parts[1:-1]:
            if seg not in ("registered", "unit", "manual", "srt"):
                return seg
        return "test"
    return parts[-2] if len(parts) >= 2 else parts[0]


def _shared_dir_prefix(paths: Iterable[str]) -> str:
    dirs = [p.split("/")[:-1] for p in paths if p and "/" in p]
    if len(dirs) < 2:
        return ""
    pref = list(dirs[0])
    for parts in dirs[1:]:
        n = min(len(pref), len(parts))
        i = 0
        while i < n and pref[i] == parts[i]:
            i += 1
        pref = pref[:i]
        if not pref:
            return ""
    return "/".join(pref) + "/"


def subsystem_affinity(path: str, target_paths: set[str]) -> int:
    if not target_paths:
        return 0
    if path in target_paths:
        return 3
    t_dirs = {p.rsplit("/", 1)[0] for p in target_paths if "/" in p}
    p_dir = path.rsplit("/", 1)[0] if "/" in path else ""
    if p_dir and any(
        p_dir == td or p_dir.startswith(td + "/") or td.startswith(p_dir + "/")
        for td in t_dirs
    ):
        return 2
    best = 0
    for tp in target_paths:
        shared = _shared_dir_prefix((path, tp))
        p_rel = path[len(shared) :] if shared and path.startswith(shared) else path
        t_rel = tp[len(shared) :] if shared and tp.startswith(shared) else tp
        overlap = len(path_tokens(t_rel) & path_tokens(p_rel))
        if overlap > best:
            best = overlap
    return min(2, best)


def common_path_prefix(paths: Iterable[str]) -> str:
    """Compute a shared directory prefix (ending in `/`) when it meaningfully shortens paths."""
    clean = [p for p in paths if p and "/" in p]
    if not clean:
        return ""
    prod = [p for p in clean if not p.startswith(("test/", "tests/", "benchmark/", "benchmarks/"))]
    pool = prod if prod else clean
    split_dirs = [p.split("/")[:-1] for p in pool]
    if not split_dirs:
        return ""
    prefix_parts = list(split_dirs[0])
    for parts in split_dirs[1:]:
        n = min(len(prefix_parts), len(parts))
        i = 0
        while i < n and prefix_parts[i] == parts[i]:
            i += 1
        prefix_parts = prefix_parts[:i]
        if not prefix_parts:
            break
    if not prefix_parts:
        return ""
    prefix = "/".join(prefix_parts) + "/"
    if len(prefix) < 12 and len(prefix_parts) < 2:
        return ""
    return prefix


def rel_path(path: str, base_prefix: str) -> str:
    if base_prefix and path.startswith(base_prefix):
        return path[len(base_prefix) :]
    return path


def compile_runtime_gate_pattern(repo_meta: dict[str, Any] | None) -> re.Pattern[str]:
    raw = (repo_meta or {}).get("runtime_gate_regex")
    if isinstance(raw, str) and raw:
        try:
            return re.compile(raw)
        except re.error:
            pass
    return _RUNTIME_GATED_RE


def is_runtime_gated(expr: str, pattern: re.Pattern[str] | None = None) -> bool:
    pat = pattern if pattern is not None else _RUNTIME_GATED_RE
    return bool(expr and pat.search(expr))


def _strip_outer_parens(expr: str) -> str:
    s = expr.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        balanced = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    balanced = False
                    break
        if balanced and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def normalize_guard_expr(expr: str) -> str:
    """Normalize boolean operators (`&&` -> `and`) and simple double negations."""
    s = re.sub(r"\s*&&\s*", " and ", expr.strip())
    s = _strip_outer_parens(s)
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"\bnot\s*\(\s*not\s+([A-Za-z0-9_.]+)\s*\)", r"\1", s)
        s = re.sub(r"\bnot\s*\(\s*([A-Za-z0-9_.]+)\s+is\s+not\s+None\s*\)", r"\1 is None", s)
        s = re.sub(r"\bnot\s*\(\s*([A-Za-z0-9_.]+)\s+is\s+None\s*\)", r"\1 is not None", s)
        s = re.sub(r"\bnot\s*\(\s*([A-Za-z0-9_.]+)\s*!=\s*([A-Za-z0-9_.'\"-]+)\s*\)", r"\1 == \2", s)
        s = re.sub(r"\bnot\s*\(\s*([A-Za-z0-9_.]+)\s*==\s*([A-Za-z0-9_.'\"-]+)\s*\)", r"\1 != \2", s)
        s = _strip_outer_parens(s)
    return s


def negate_guard_expr(expr: str) -> str:
    clean = normalize_guard_expr(expr)
    if clean.startswith("not "):
        inner = clean[4:].strip()
        if " and " not in inner and " or " not in inner:
            return _strip_outer_parens(inner)
    m = re.fullmatch(r"([A-Za-z0-9_.]+)\s+is\s+not\s+None", clean)
    if m:
        return f"{m.group(1)} is None"
    m = re.fullmatch(r"([A-Za-z0-9_.]+)\s+is\s+None", clean)
    if m:
        return f"{m.group(1)} is not None"
    if " " not in clean:
        return f"not {clean}"
    return f"not ({clean})"


def clip_boundary(text: str, limit: int) -> str:
    """Truncate text on expression/word boundaries, never mid-identifier."""
    if len(text) <= limit:
        return text
    if limit <= 6:
        return text[:limit]
    window = text[: limit - 3]
    for sep in (" and ", " or ", ", ", " | "):
        idx = window.rfind(sep)
        if idx >= max(12, limit // 3):
            return window[:idx].rstrip() + " ..."
    sp = window.rfind(" ")
    if sp >= max(8, limit // 4):
        return window[:sp].rstrip(" (,") + " ..."
    return window + "..."


def format_guards(
    frames: tuple[GuardFrame, ...],
    *,
    verbose: bool = False,
    max_chars: int | None = 110,
    gate_pattern: re.Pattern[str] | None = None,
) -> str:
    """Render structured guard frames with current branch positive condition first."""
    if not frames:
        return ""
    positives: list[str] = []
    locks: list[str] = []
    prior_negs: list[str] = []
    early_negs: list[str] = []

    for fr in frames:
        ex = normalize_guard_expr(fr.expr)
        if not ex:
            continue
        if fr.kind == "positive":
            positives.append(ex)
        elif fr.kind == "with_lock":
            locks.append(f"with {ex}")
        elif fr.kind == "prior_branch_neg":
            prior_negs.append(negate_guard_expr(ex))
        elif fr.kind == "early_return_neg":
            early_negs.append(negate_guard_expr(ex))

    ordered: list[str] = []
    if positives:
        ordered.append(positives[-1])
        for p in reversed(positives[:-1]):
            if p not in ordered:
                ordered.append(p)
    for lk in reversed(locks):
        if lk not in ordered:
            ordered.append(lk)

    tail_notes: list[str] = []
    if verbose:
        for neg in reversed(early_negs):
            if neg not in ordered:
                ordered.append(neg)
        for neg in reversed(prior_negs):
            if neg not in ordered:
                ordered.append(neg)
    else:
        if not ordered:
            all_negs = early_negs + prior_negs
            if all_negs:
                ordered.append(all_negs[-1])
                if len(all_negs) > 1:
                    tail_notes.append(f"+{len(all_negs) - 1} prior")
        else:
            if early_negs:
                inner_e = early_negs[-1]
                if len(inner_e) <= 36 and len(early_negs) == 1:
                    ordered.append(inner_e)
                else:
                    tail_notes.append(f"+{len(early_negs)} early-return")
            if prior_negs:
                tail_notes.append(
                    f"+{len(prior_negs)} prior elif" if len(prior_negs) == 1 else f"+{len(prior_negs)} prior elifs"
                )

    joined = " and ".join(ordered)
    if max_chars is not None and not verbose:
        if positives and len(positives[-1]) <= max_chars:
            kept = [ordered[0]]
            for clause in ordered[1:]:
                cand = " and ".join([*kept, clause])
                if len(cand) <= max_chars:
                    kept.append(clause)
                else:
                    tail_notes.append("+outer")
                    break
            joined = " and ".join(kept)
        else:
            joined = clip_boundary(joined, max_chars)

    if tail_notes:
        joined = f"{joined} ({', '.join(tail_notes)})"
    if any(is_runtime_gated(fr.expr, gate_pattern) for fr in frames):
        joined = f"[runtime-gated] {joined}"
    return joined


def format_call_summary(
    sites: tuple[CallSite, ...],
    *,
    include_callee: bool = True,
    max_groups: int | None = None,
    relevant_kwargs: set[str] | None = None,
) -> str:
    """Compact call-site syntax summary. Full expressions remain in JSON."""
    if not sites:
        return ""

    def label(expr: str) -> str:
        return expr if len(expr) <= 48 and all(x.isidentifier() for x in expr.split(".")) else "…"

    counts = Counter(site.line for site in sites)
    groups: dict[tuple[str, str], list[str]] = {}
    for site in sites:
        stars = [arg for arg in site.args if arg.startswith("*")]
        parts = [f"{len(site.args) - len(stars)} pos"]
        parts.extend("*" + label(arg[1:]) for arg in stars)
        if not site.keywords:
            parts.append("no keywords")
        elif relevant_kwargs is not None:
            rel_parts: list[str] = []
            unrelated = 0
            for key, value in site.keywords:
                if key is None:
                    rel_parts.append("**" + label(value))
                elif key in relevant_kwargs:
                    rel_parts.append(f"{key}={label(value)}")
                else:
                    unrelated += 1
            if rel_parts:
                parts.extend(rel_parts)
                if unrelated:
                    parts.append(f"+{unrelated} other kw")
            else:
                parts.append(f"{unrelated} kw (none affected)")
        elif len(site.keywords) > 8:
            star_kws = ["**" + label(v) for k, v in site.keywords if k is None]
            named = [k for k, _ in site.keywords if k is not None]
            preview = ", ".join(named[:4])
            parts.append(f"{len(named)} kw ({preview}, +{len(named) - 4})")
            parts.extend(star_kws)
        elif len(site.keywords) > 1 and all(key == value for key, value in site.keywords):
            parts.append("kw: " + ", ".join(value for _, value in site.keywords))
        else:
            for key, value in site.keywords:
                parts.append(f"{key}={label(value)}" if key else "**" + label(value))
        loc = str(site.line) if counts[site.line] == 1 else f"{site.line}:{site.col_offset}"
        callee = label(site.callee)
        if callee == "…" and "." in site.callee:
            callee += "." + site.callee.rsplit(".", 1)[-1]
        groups.setdefault((callee, ", ".join(parts)), []).append(loc)

    fragments = []
    previous = ""
    shown = 0
    for (callee, shape), coords in groups.items():
        if max_groups is not None and len(fragments) == max_groups:
            break
        prefix = f"{callee} " if callee != previous and (include_callee or len(sites) > 1) else ""
        locations = f"L{','.join(coords[:4])}: " if len(sites) > 1 else ""
        fragments.append(prefix + locations + shape)
        previous = callee
        shown += min(4, len(coords))
    text = " | ".join(fragments)
    if shown < len(sites):
        text += f" | +{len(sites) - shown} sites in JSON"
    return text


def format_hunks(target: TargetInfo) -> str:
    if not target.modified_hunks:
        return f"L{target.line}-{target.end_line}"
    span = target.end_line - target.line
    if span <= 8:
        return f"L{target.line}-{target.end_line}"
    parts: list[str] = []
    for s, e in target.modified_hunks[:3]:
        parts.append(f"L{s}" if s == e else f"L{s}-{e}")
    if len(target.modified_hunks) > 3:
        parts.append(f"+{len(target.modified_hunks) - 3}")
    return f"hunks {','.join(parts)} in L{target.line}-{target.end_line}"


def _navigation_only(item: EvidenceItem) -> bool:
    return item.relation == "registry_entry" or (item.relation == "constructs" and item.hops == 2)


def _split_active_nav(items: list[EvidenceItem]) -> tuple[list[EvidenceItem], list[EvidenceItem]]:
    active: list[EvidenceItem] = []
    nav: list[EvidenceItem] = []
    for it in items:
        (nav if _navigation_only(it) else active).append(it)
    return active, nav


def _collapse_cross_target_sites(items: list[EvidenceItem]) -> list[EvidenceItem]:
    """Collapse duplicate same-site constructs / reflected_attribute across sibling modified targets."""
    site_groups: dict[tuple[str, int, str, str, int], list[EvidenceItem]] = {}
    order: list[tuple[str, int, str, str, int] | EvidenceItem] = []
    for it in items:
        if it.relation in ("constructs", "reflected_attribute"):
            sk = (it.path, it.line, it.symbol, it.relation, it.hops)
            if sk not in site_groups:
                site_groups[sk] = [it]
                order.append(sk)
            else:
                site_groups[sk].append(it)
        else:
            order.append(it)

    out: list[EvidenceItem] = []
    for entry in order:
        if not isinstance(entry, tuple):
            out.append(entry)
            continue
        grp = site_groups[entry]
        if len(grp) == 1:
            out.append(grp[0])
            continue
        base = grp[0]
        if base.relation == "constructs":
            owners: list[str] = []
            for g in grp:
                m_name = g.target_symbol.rsplit(".", 1)[-1]
                if m_name and m_name not in owners:
                    owners.append(m_name)
            prefix = base.detail.split(" (owner of ", 1)[0]
            if owners:
                shown_o = ", ".join(f"`{o}`" for o in owners[:3])
                extra_o = f", +{len(owners) - 3}" if len(owners) > 3 else ""
                merged_det = f"{prefix} (owner of {shown_o}{extra_o})"
            else:
                merged_det = f"{base.detail} (+{len(grp) - 1} targets)"
        else:
            merged_det = f"{base.detail} (+{len(grp) - 1} targets)"
        out.append(replace(base, detail=merged_det))
    return out


def split_unresolved_by_affinity(
    unresolved: list[UnresolvedItem],
    target_paths: set[str],
) -> tuple[list[UnresolvedItem], list[UnresolvedItem]]:
    """Keep same-subsystem production ambiguous calls in primary; push cross-subsystem noise to secondary."""

    def method(u: UnresolvedItem) -> str:
        return u.call_sites[0].callee.rsplit(".", 1)[-1]

    ambiguous_paths: dict[str, set[str]] = {}
    for u in unresolved:
        if u.kind == "ambiguous_call" and u.call_sites:
            ambiguous_paths.setdefault(method(u), set()).add(u.path)

    primary: list[UnresolvedItem] = []
    other: list[UnresolvedItem] = []
    for u in unresolved:
        if (
            u.kind == "ambiguous_call"
            and u.call_sites
            and u.path not in target_paths
            and len(ambiguous_paths[method(u)]) > 1
        ):
            aff = subsystem_affinity(u.path, target_paths)
            # Keep same-subsystem production polymorphic calls (same directory or strong token match in prod dirs)
            in_subdir = "/" in u.path and any("/" in tp for tp in target_paths)
            if in_subdir and aff >= 2 and not is_aux_path(u.path):
                primary.append(u)
            else:
                other.append(u)
        else:
            primary.append(u)

    unres_prio = {
        "target_cap": 0,
        "dynamic_registry": 1,
        "unresolved_mro": 2,
        "dynamic_all": 3,
        "dynamic_dispatch": 4,
        "ambiguous_call": 5,
        "hop_limit": 6,
        "parse_error": 7,
    }
    primary.sort(
        key=lambda u: (
            unres_prio.get(u.kind, 9),
            is_aux_path(u.path),
            -subsystem_affinity(u.path, target_paths),
            u.path,
            u.line,
        )
    )
    other.sort(
        key=lambda u: (
            is_aux_path(u.path),
            -subsystem_affinity(u.path, target_paths),
            u.path,
            u.line,
        )
    )
    return primary, other


def _subsystem_distribution(paths: Iterable[str], limit: int = 4) -> str:
    counts = Counter(subsystem_label(p) for p in paths)
    if not counts:
        return ""
    top = counts.most_common(limit)
    parts = [f"{sub} {cnt}" for sub, cnt in top]
    rem = sum(counts.values()) - sum(cnt for _, cnt in top)
    if rem > 0:
        parts.append(f"other {rem}")
    return ", ".join(parts)


def _describe_item(
    it: EvidenceItem,
    *,
    verbose: bool = False,
    single_target: bool = False,
    max_groups: int | None = None,
    relevant_kwargs: set[str] | None = None,
    omits_note: str = "",
    gate_pattern: re.Pattern[str] | None = None,
) -> str:
    ep = f" -> entry: {', '.join(it.entrypoints[:2])}" if it.entrypoints else ""
    det = ""
    if it.relation == "overrides_without_super" and single_target:
        det = ""
    elif it.detail:
        det = f" ({it.detail})"
    if it.call_sites:
        cs = format_call_summary(
            it.call_sites,
            include_callee=False,
            max_groups=max_groups,
            relevant_kwargs=relevant_kwargs,
        )
        det += f" | {cs}"
    elif it.relation == "constructs" and (it.passed_kwargs or it.has_star_kwargs):
        if relevant_kwargs is not None:
            hits = [k for k in it.passed_kwargs if k in relevant_kwargs]
            if hits or it.has_star_kwargs:
                parts = list(hits) + (["**"] if it.has_star_kwargs else [])
                det += f" | keywords: {', '.join(parts)}"
        else:
            kws = list(it.passed_kwargs)
            if it.has_star_kwargs:
                kws.append("**")
            if len(kws) > 8:
                det += f" | keywords: {', '.join(kws[:5])}, +{len(kws) - 5}"
            else:
                det += f" | keywords: {', '.join(kws)}"
    gtxt = format_guards(it.guards, verbose=verbose, gate_pattern=gate_pattern)
    guard_part = f" [guard: {gtxt}]" if gtxt else ""
    return f"[{it.relation}]{ep}{det}{omits_note}{guard_part}"


def _format_evidence_line(
    it: EvidenceItem,
    base_prefix: str,
    *,
    verbose: bool = False,
    single_target: bool = False,
    max_groups: int | None = None,
    relevant_kwargs: set[str] | None = None,
    omits_note: str = "",
    gate_pattern: re.Pattern[str] | None = None,
) -> str:
    snap = "[base] " if it.snapshot == "base" else ""
    rp = rel_path(it.path, base_prefix)
    desc = _describe_item(
        it,
        verbose=verbose,
        single_target=single_target,
        max_groups=max_groups,
        relevant_kwargs=relevant_kwargs,
        omits_note=omits_note,
        gate_pattern=gate_pattern,
    )
    return f"  - {snap}`{rp}:{it.line}` :: `{it.symbol}` {desc}"


def _emit_grouped_constructors_and_items(
    items: list[EvidenceItem],
    base_prefix: str,
    *,
    group_constructors: bool,
    verbose: bool,
    single_target: bool,
    max_groups: int | None,
    relevant_kwargs: set[str] | None = None,
    omits_fn: Any = None,
    cur_ctx_set: set[EvidenceItem] | None = None,
    gate_pattern: re.Pattern[str] | None = None,
) -> list[str]:
    """Emit items while grouping repeated constructors that share identical syntax/evidence."""
    rows: list[str] = []
    ctx_s = cur_ctx_set or set()

    def ctor_key(it: EvidenceItem) -> tuple[bool, bool, EvidenceItem]:
        return (it in ctx_s, is_aux_path(it.path), replace(it, path="", line=0, symbol=""))

    ctor_groups: dict[tuple[bool, bool, EvidenceItem], dict[tuple[str, str], list[int]]] = {}
    if group_constructors:
        for it in items:
            if it.relation == "constructs":
                callers = ctor_groups.setdefault(ctor_key(it), {})
                callers.setdefault((it.path, it.symbol), []).append(it.line)

    for it in items:
        if group_constructors and it.relation == "constructs":
            callers = ctor_groups.pop(ctor_key(it), None)
            if not callers:
                continue
            desc = _describe_item(
                it,
                verbose=verbose,
                single_target=single_target,
                max_groups=max_groups,
                relevant_kwargs=relevant_kwargs,
                gate_pattern=gate_pattern,
            )
            snap = "[base] " if it.snapshot == "base" else ""
            shared = len(callers) > 1 and bool(it.detail or it.passed_kwargs or it.has_star_kwargs or it.call_sites)
            if shared:
                rows.append(f"  - {snap}{desc}")
            for (path, symbol), locs in callers.items():
                rp = rel_path(path, base_prefix)
                loc_s = ",".join(map(str, sorted(locs)))
                site = f"`{rp}:{loc_s}` :: `{symbol}`"
                rows.append(f"    - {site}" if shared else f"  - {snap}{site} {desc}")
            continue

        omits_note = omits_fn(it) if omits_fn else ""
        rows.append(
            _format_evidence_line(
                it,
                base_prefix,
                verbose=verbose,
                single_target=single_target,
                max_groups=max_groups,
                relevant_kwargs=relevant_kwargs,
                omits_note=omits_note,
                gate_pattern=gate_pattern,
            )
        )
    return rows


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    suffix = f"\n... [truncated at {max_bytes}B]\n"
    sb = suffix.encode("utf-8")
    if max_bytes <= len(sb):
        return suffix[:max_bytes]
    cut = encoded[: max_bytes - len(sb)]
    while cut:
        try:
            return cut.decode("utf-8") + suffix
        except UnicodeDecodeError:
            cut = cut[:-1]
    return suffix


def _pack_sections_with_budget(
    header: str,
    sections: list[tuple[str, str, list[str], float]],
    totals: dict[str, int],
    *,
    max_bytes: int,
    base_notes: list[str],
    include_cli_hint: bool,
    has_deleted_targets: bool,
) -> str:
    def make_footer(omitted: list[str]) -> str:
        ledger = ", ".join(omitted)
        if include_cli_hint:
            rev_note = " (use `--rev HEAD` for deleted symbols)" if has_deleted_targets else ""
            return f"\n> Truncated ({ledger}): run `hamlets impact --symbol <path>::<QualName>`{rev_note} to drill down.\n"
        return f"\n> Truncated view ({ledger}): expand with `--all` or `--format json`.\n"

    worst = base_notes + [f"{k} {n}/{n}" for k, n in totals.items() if n]
    footer_reserve = len(make_footer(worst).encode("utf-8")) if worst else 0
    remaining = max(0, max_bytes - len(header.encode("utf-8")) - footer_reserve)
    shown_counts = {key: 0 for key, _, _, _ in sections}
    used = dict(shown_counts)
    pending = list(sections)

    while pending:
        sec = min(pending, key=lambda part: used[part[0]] / part[3])
        key, title, rows, _ = sec
        idx = shown_counts[key]
        if idx >= len(rows):
            pending.remove(sec)
            continue
        cost = len(rows[idx].encode("utf-8")) + 1
        if idx == 0:
            cost += len(title.encode("utf-8")) + 1
        if cost > remaining:
            pending.remove(sec)
            continue
        remaining -= cost
        used[key] += cost
        shown_counts[key] += 1
        if shown_counts[key] == len(rows):
            pending.remove(sec)

    out = header
    for key, title, rows, _ in sections:
        if shown_counts[key]:
            out += title + "\n" + "\n".join(rows[: shown_counts[key]]) + "\n"

    notes = list(base_notes)
    for key, total in totals.items():
        shown = shown_counts.get(key, 0)
        if shown < total:
            notes.append(f"{key} {shown}/{total}")
    if notes:
        out += make_footer(notes)
    return _truncate_utf8(out, max_bytes)
