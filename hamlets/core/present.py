"""Pure presentation, triage, folding, and compact rendering layer for Hamlets.

Transforms lossless ImpactReport / FocusReport data structures into high-signal,
low-noise views without re-inferring static relationships or making safety verdicts.
"""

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
    {"python", "sglang", "srt", "py", "__init__", "test", "tests", "unit", "registered", "manual", "src", "lib"}
)

_RUNTIME_GATED_RE = re.compile(
    r"(SGLANG_[A-Z0-9_]+|os\.environ|get_bool_env_var|get_int_env_var|getenv|"
    r"_is_gfx\w*|_is_hip\b|_is_cuda\b|_is_npu\b|_is_rocm\b|_is_sm\d+|"
    r"is_hopper|is_blackwell|is_cuda|is_hip|is_npu|is_rocm|is_gfx\w*|torch\.cuda)"
)


def is_aux_path(path: str) -> bool:
    parts = path.lower().split("/")[:-1]
    return any(p in {"benchmark", "benchmarks", "test", "tests"} for p in parts)


def is_test_path_simple(path: str) -> bool:
    parts = path.split("/")
    fname = parts[-1] if parts else ""
    if path == "python/sglang/test/test_utils.py":
        return False
    return (
        (bool(parts) and parts[0] == "test")
        or "tests" in parts
        or fname.startswith("test_")
        or fname.endswith("_test.py")
    )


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


def subsystem_affinity(path: str, target_paths: set[str]) -> int:
    if not target_paths:
        return 0
    if path in target_paths:
        return 3
    t_dirs = {p.rsplit("/", 1)[0] for p in target_paths if "/" in p}
    p_dir = path.rsplit("/", 1)[0] if "/" in path else ""
    if p_dir and p_dir in t_dirs:
        return 2
    t_toks: set[str] = set()
    for tp in target_paths:
        t_toks.update(path_tokens(tp))
    overlap = len(t_toks & path_tokens(path))
    return min(2, overlap)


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


def is_runtime_gated(expr: str) -> bool:
    return bool(expr and _RUNTIME_GATED_RE.search(expr))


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
    if any(is_runtime_gated(fr.expr) for fr in frames):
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


def _site_triggers_optional_attention(
    item: EvidenceItem,
    opt_names: set[str],
    min_pos: int | None,
) -> str:
    """Return a non-empty reason if a construct site may interact with added optional params."""
    if item.has_star_kwargs:
        return "passes **kwargs"
    explicit = [kw for kw in item.passed_kwargs if kw in opt_names]
    if explicit:
        return f"explicit {', '.join(explicit[:3])}"
    for site in item.call_sites:
        stars = [a for a in site.args if a.startswith("*")]
        if stars:
            return f"passes {stars[0]}"
        if any(k is None for k, _ in site.keywords):
            return "passes **kwargs"
        kw_hits = [k for k, _ in site.keywords if k in opt_names]
        if kw_hits:
            return f"explicit {', '.join(kw_hits[:3])}"
        n_pos = len(site.args) - len(stars)
        if min_pos is not None and n_pos > min_pos:
            return f"{n_pos} pos args (reaches pos {min_pos})"
    return ""


@dataclass(frozen=True)
class OptionalFoldSummary:
    target: TargetInfo
    prod_folded: int
    aux_folded: int
    attention_items: tuple[tuple[EvidenceItem, str], ...]
    opt_names: tuple[str, ...]
    min_pos: int | None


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
    gtxt = format_guards(it.guards, verbose=verbose)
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
    high_sig_unres = [u for u in report.unresolved if u.kind != "multi_writer_attr"]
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

        rows = _emit_grouped_constructors_and_items(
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
                    _format_evidence_line(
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
                    rows.append(_format_evidence_line(it, base_prefix, verbose=verbose, single_target=(len(report.targets) == 1)))
            else:
                lim = 7
                members = ", ".join(f"`{x.symbol}` (`{rel_path(x.path, base_prefix)}:{x.line}`)" for x in grp_s[:lim])
                extra = f", +{len(grp_s) - lim} more" if len(grp_s) > lim else ""
                rows.append(f"  - Subclasses ({len(grp_s)}, {det}): {members}{extra}")

        rows.extend(repeated_same)
        rows.extend(
            _emit_grouped_constructors_and_items(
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
        _format_evidence_line(it, base_prefix, verbose=verbose, single_target=(len(report.targets) == 1))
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
    )
    if guard_lines:
        sections.append(("guard", f"\n[Guard Chains & Reflected Checks] ({len(report.guard_chains)})", guard_lines, 0.18))
        totals["guard"] = len(guard_lines)

    if report.inferred:
        inf_lines = [_format_evidence_line(it, base_prefix, verbose=verbose, single_target=True) for it in report.inferred]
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

    # Compute per-target added params (for `[omits ...]`) and optional-only constructor folding
    opt_only_targets: dict[str, OptionalFoldSummary] = {}
    added_kws_by_target: dict[str, list[str]] = {}
    for t in report.targets:
        if t.sig_diff is not None:
            all_added = [p.name for p in (*t.sig_diff.added_required, *t.sig_diff.added_optional)]
            if all_added:
                added_kws_by_target[t.symbol] = all_added
            if t.sig_diff.is_optional_only and not show_all:
                opt_names = {p.name for p in t.sig_diff.added_optional}
                min_pos = min((p.pos_index for p in t.sig_diff.added_optional if p.pos_index is not None), default=None)
                t_items = facts_by_target.get(t.symbol, [])
                # Fold homogeneous optional-param constructors (`constructs`) when there are many (>=4) or aux/test constructs.
                ctor_items = [x for x in t_items if x.relation == "constructs" and x.hops == 1]
                other_rels = [x for x in t_items if not (x.relation == "constructs" and x.hops == 1)]
                if ctor_items and not other_rels:
                    prod_f = 0
                    aux_f = 0
                    attn: list[tuple[EvidenceItem, str]] = []
                    for it in ctor_items:
                        reason = _site_triggers_optional_attention(it, opt_names, min_pos)
                        if reason:
                            attn.append((it, reason))
                        elif is_aux_path(it.path):
                            aux_f += 1
                        else:
                            prod_f += 1
                    if prod_f + aux_f >= 4 or (aux_f >= 2 and prod_f == 0):
                        opt_only_targets[t.symbol] = OptionalFoldSummary(
                            target=t,
                            prod_folded=prod_f,
                            aux_folded=aux_f,
                            attention_items=tuple(attn),
                            opt_names=tuple(sorted(opt_names)),
                            min_pos=min_pos,
                        )
        elif t.sig_change:
            for seg in t.sig_change.split(";"):
                seg = seg.strip()
                if seg.startswith("added param: "):
                    kws = [p.strip().split("=", 1)[0].strip() for p in seg[len("added param: ") :].split(",") if p.strip()]
                    if kws:
                        added_kws_by_target[t.symbol] = kws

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
                    reason = _site_triggers_optional_attention(it, opt_names, min_pos)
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
                _format_evidence_line(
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
                    _format_evidence_line(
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
            _emit_grouped_constructors_and_items(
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
                l1_lines.append(_format_evidence_line(ex, base_prefix, verbose=verbose))
            if len(t_excl) > ex_lim:
                l1_lines.append(f"  - +{len(t_excl) - ex_lim} more excluded overrides")

        if in_diff:
            if show_all or len(in_diff) <= 2:
                for it in in_diff:
                    l1_lines.append(
                        _format_evidence_line(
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
    )

    high_sig_unres = [u for u in report.unresolved if u.kind != "multi_writer_attr"]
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
                _format_evidence_line(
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
                l2_lines.append(_format_evidence_line(it, base_prefix, verbose=verbose, max_groups=call_groups_cap))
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
            nav_lines.append(_format_evidence_line(it, base_prefix, verbose=verbose, max_groups=call_groups_cap))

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
        prod_mig_cnt = sum(1 for m in report.migrations if not is_test_path_simple(m.caller_path))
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
    prod_migs = [m for m in migrations if not is_test_path_simple(m.caller_path)]
    test_migs = [m for m in migrations if is_test_path_simple(m.caller_path)]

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
        rt = " [runtime-gated]" if is_runtime_gated(expr_norm) else ""
        expr_out = expr_norm if verbose else clip_boundary(expr_norm, 100)
        lines.append(
            f"  - [{g.category}/{g.kind}]{inh}{cs}{rt} `{rel_path(g.path, base_prefix)}:{g.line}` :: `{g.symbol}`: `{expr_out}`"
        )
    return lines


# ---------------------------------------------------------------------------
# Focus compact tree renderer
# ---------------------------------------------------------------------------


def _build_focus_tree_lines(
    entries: list[FocusEntry],
    base_prefix: str,
    *,
    verbose: bool,
) -> list[str]:
    """Render FocusEntry list as a shared-ancestor indented tree without repeating full chains."""
    if not entries:
        return []

    def fmt_leaf(it: FocusEntry) -> str:
        rp = rel_path(it.path, base_prefix)
        tags = [it.relation]
        if it.confidence == "unconfirmed":
            tags.append("unconfirmed")
        elif it.confidence == "input_inferred" and it.relation not in ("registry_entry",):
            tags.append("input")
        if it.desired_match:
            tags.append("desired-rank")
        cond = ""
        if it.condition:
            cnorm = normalize_guard_expr(it.condition)
            rt = "[runtime-gated] " if is_runtime_gated(cnorm) else ""
            cond = f" | when: {rt}{cnorm if verbose else clip_boundary(cnorm, 88)}"
        via_s = ""
        if it.via and not it.chain:
            via_s = f" | via {it.via}"
        elif it.detail and verbose:
            via_s = f" | {it.detail}"
        return f"`{it.symbol}`  `{rp}:{it.line}`  [{', '.join(tags)}]{cond}{via_s}"

    if verbose:
        out: list[str] = []
        for it in entries:
            out.append(f"  - {fmt_leaf(it)}")
            if it.chain:
                out.append(f"      chain: {' -> '.join(it.chain)}")
        return out

    def clean_step(step: str) -> str:
        if base_prefix and base_prefix in step:
            step = step.replace(base_prefix, "")
        return step

    class _Node:
        __slots__ = ("label", "entries", "children")

        def __init__(self, label: str) -> None:
            self.label = label
            self.entries: list[FocusEntry] = []
            self.children: dict[str, _Node] = {}

    root = _Node("")
    no_chain: list[FocusEntry] = []
    for it in entries:
        if not it.chain:
            no_chain.append(it)
            continue
        cur = root
        steps = [clean_step(s) for s in it.chain]
        anc = steps[:-1] if len(steps) > 1 else steps
        for st in anc:
            nxt = cur.children.get(st)
            if nxt is None:
                nxt = _Node(st)
                cur.children[st] = nxt
            cur = nxt
        cur.entries.append(it)

    lines: list[str] = []

    def walk(node: _Node, depth: int) -> None:
        indent = "  " * depth
        if node.label:
            if len(node.entries) == 1 and not node.children and node.entries[0].symbol in node.label:
                lines.append(f"{indent}- {fmt_leaf(node.entries[0])}")
                return
            lines.append(f"{indent}{node.label}")
            child_indent = "  " * (depth + 1)
        else:
            child_indent = "  "
        for it in node.entries:
            lines.append(f"{child_indent}- {fmt_leaf(it)}")
        for child in node.children.values():
            walk(child, depth + 1 if node.label else depth)

    for it in no_chain:
        lines.append(f"  - {fmt_leaf(it)}")
    walk(root, 1)
    return lines


def render_focus(
    report: FocusReport,
    *,
    max_bytes: int | None = None,
    show_folded: bool = False,
    verbose: bool = False,
) -> str:
    """Compact tree-structured Focus renderer shared by `summary` and `agent`."""
    if max_bytes is not None and max_bytes <= 0:
        max_bytes = report.adaptive_budget()

    all_paths: list[str] = []
    for g in report.groups.values():
        for lst in (g.selected, g.candidates, g.shared_dependencies, g.aliases, g.excluded_overrides):
            all_paths.extend(e.path for e in lst)
        all_paths.extend(uc.path for uc in g.unconfirmed_conditions if uc.path)
        all_paths.extend(fb.path for fb in g.folded_branches if fb.path)
    base_prefix = common_path_prefix(all_paths)

    rev = str(report.repo.get("rev", ""))[:12]
    dirty = " (dirty)" if report.repo.get("dirty") else ""
    adapter = report.repo.get("adapter", "")
    base_s = f" | base: {base_prefix}" if base_prefix else ""
    cap = f" (<={max_bytes}B)" if max_bytes is not None else ""

    header_lines = [
        f"Hamlets Focus {report.schema_version}{cap} | rev={rev}{dirty} | adapter={adapter}{base_s}",
        *report._input_lines(),
    ]
    if report.deployment.get("model_config_path"):
        header_lines.append(f"Model config: {report.deployment['model_config_path']}")
    header = "\n".join(header_lines) + "\n"

    group_blocks: list[tuple[str, str, list[tuple[int, int, str]], int]] = []
    for g in report.groups.values():
        items: list[tuple[int, int, str]] = []
        idx = 0
        for note in g.notes:
            items.append((0, idx, f"  * {note}"))
            idx += 1

        if g.selected:
            items.append((0, idx, f"[Confirmed] ({len(g.selected)})"))
            idx += 1
            for ln in _build_focus_tree_lines(g.selected, base_prefix, verbose=verbose):
                items.append((0, idx, ln))
                idx += 1

        if g.candidates:
            cond_groups: dict[str, list[FocusEntry]] = defaultdict(list)
            rt_groups: dict[str, list[FocusEntry]] = defaultdict(list)
            for c in g.candidates:
                cn = normalize_guard_expr(c.condition) if c.condition else "<unconditional>"
                if is_runtime_gated(cn):
                    rt_groups[cn].append(c)
                else:
                    cond_groups[cn].append(c)

            if cond_groups:
                n_c = sum(len(v) for v in cond_groups.values())
                items.append((0, idx, f"[Conditional Branches] ({n_c})"))
                idx += 1
                for cond_key, entries in cond_groups.items():
                    if cond_key != "<unconditional>":
                        items.append((0, idx, f"  when `{cond_key if verbose else clip_boundary(cond_key, 92)}`:"))
                        idx += 1
                    for it in entries:
                        rp = rel_path(it.path, base_prefix)
                        dm = " [desired-rank]" if it.desired_match else ""
                        items.append((0, idx, f"    - `{it.symbol}`  `{rp}:{it.line}`  [{it.relation}]{dm}"))
                        idx += 1
                        if verbose and it.chain:
                            items.append((0, idx, f"        chain: {' -> '.join(it.chain)}"))
                            idx += 1

            if rt_groups:
                n_rt = sum(len(v) for v in rt_groups.values())
                items.append((1, idx, f"[Runtime-Gated Candidates] ({n_rt})"))
                idx += 1
                for cond_key, entries in rt_groups.items():
                    items.append((1, idx, f"  [runtime-gated] `{cond_key if verbose else clip_boundary(cond_key, 92)}`:"))
                    idx += 1
                    for it in entries:
                        rp = rel_path(it.path, base_prefix)
                        dm = " [desired-rank]" if it.desired_match else ""
                        items.append((1, idx, f"    - `{it.symbol}`  `{rp}:{it.line}`  [{it.relation}]{dm}"))
                        idx += 1

        if g.unconfirmed_conditions:
            cond_locs: dict[tuple[str, str, str, str | None], list[int]] = {}
            for uc in g.unconfirmed_conditions:
                ck = (normalize_guard_expr(uc.expr), uc.path, uc.symbol, uc.desired_value)
                cond_locs.setdefault(ck, []).append(uc.line)
            items.append((0, idx, f"[Unconfirmed Conditions] ({len(cond_locs)})"))
            idx += 1
            for (expr_n, upath, usym, dval), locs in cond_locs.items():
                dv = f" [desired={dval}, no-prune]" if dval is not None else ""
                rt = "[runtime-gated] " if is_runtime_gated(expr_n) else ""
                coords = ",".join(map(str, locs[:4])) + (f",+{len(locs) - 4}" if len(locs) > 4 else "")
                loc_s = f" @ `{rel_path(upath, base_prefix)}:{coords}` ({usym})" if upath else f" ({usym})"
                items.append((0, idx, f"  - {rt}`{expr_n if verbose else clip_boundary(expr_n, 92)}`{loc_s}{dv}"))
                idx += 1

        if g.aliases:
            items.append((0, idx, f"[Aliases] ({len(g.aliases)})"))
            idx += 1
            for it in g.aliases:
                items.append((0, idx, f"  - `{it.symbol}`  `{rel_path(it.path, base_prefix)}:{it.line}`"))
                idx += 1

        if g.excluded_overrides:
            items.append((0, idx, f"[Overridden / Not Reused From Base] ({len(g.excluded_overrides)})"))
            idx += 1
            for it in g.excluded_overrides:
                items.append((0, idx, f"  - `{it.symbol}`  `{rel_path(it.path, base_prefix)}:{it.line}`  [{it.relation}]"))
                idx += 1

        if g.shared_dependencies:
            items.append((1, idx, f"[Shared Dependencies] ({len(g.shared_dependencies)})"))
            idx += 1
            for ln in _build_focus_tree_lines(g.shared_dependencies, base_prefix, verbose=verbose):
                items.append((1, idx, ln))
                idx += 1

        if g.folded_branches:
            if show_folded:
                items.append((2, idx, f"[Folded Branches (expanded)] ({len(g.folded_branches)})"))
                idx += 1
                for fb in g.folded_branches:
                    items.append(
                        (2, idx, f"  - `{fb.symbol}`  `{rel_path(fb.path, base_prefix)}:{fb.line}`  [folded: {fb.excluded_by}]")
                    )
                    idx += 1
            else:
                items.append(
                    (2, idx, f"[Folded Branches] {len(g.folded_branches)} excluded by confirmed inputs (`--show-folded` to expand)")
                )
                idx += 1

        if items:
            group_blocks.append((g.title, f"\n=== {g.title} ===\n", items, len(items)))

    if report.unresolved:
        u_items = [
            (0, i, f"  - `{rel_path(u.path, base_prefix)}:{u.line}` [{u.kind}]: {u.reason}")
            for i, u in enumerate(report.unresolved)
        ]
        group_blocks.append(("Unresolved Boundaries", "\n=== Unresolved Boundaries ===\n", u_items, len(u_items)))

    if max_bytes is None:
        return header + "".join(
            title + "\n".join(ln for _, _, ln in items) + "\n"
            for _, title, items, _ in group_blocks
        )

    worst_omitted = ", ".join(f"{name} 0/{tot}" for name, _, _, tot in group_blocks)
    worst_footer = f"\n> Truncated ({worst_omitted}): run `hamlets focus --format json` for full graph.\n"
    footer_reserve = min(max_bytes // 3, len(worst_footer.encode("utf-8")) + 8)
    used = len(header.encode("utf-8")) + sum(len(title.encode("utf-8")) for _, title, _, _ in group_blocks)
    budget_limit = max(0, max_bytes - footer_reserve)

    selected_by_group: list[list[tuple[int, str]]] = [[] for _ in group_blocks]
    total_by_group = [tot for _, _, _, tot in group_blocks]
    for target_tier in (0, 1, 2):
        queues = [
            [(ord_i, ln) for tier, ord_i, ln in items if tier == target_tier]
            for _, _, items, _ in group_blocks
        ]
        cursors = [0] * len(group_blocks)
        while True:
            progressed = False
            for gi, q in enumerate(queues):
                if cursors[gi] >= len(q):
                    continue
                ord_i, ln = q[cursors[gi]]
                cost = len(ln.encode("utf-8")) + 1
                if used + cost <= budget_limit:
                    selected_by_group[gi].append((ord_i, ln))
                    used += cost
                    cursors[gi] += 1
                    progressed = True
                else:
                    cursors[gi] = len(q)
            if not progressed:
                break

    out_parts = [header]
    omitted: list[str] = []
    for gi, (name, title, _, _) in enumerate(group_blocks):
        kept = [ln for _, ln in sorted(selected_by_group[gi], key=lambda x: x[0])]
        if kept:
            out_parts.append(title + "\n".join(kept) + "\n")
        if len(kept) < total_by_group[gi]:
            omitted.append(f"{name} {len(kept)}/{total_by_group[gi]}")

    text = "".join(out_parts)
    if omitted:
        footer = f"\n> Truncated ({', '.join(omitted)}): run `hamlets focus --format json` for full graph.\n"
        if len((text + footer).encode("utf-8")) <= max_bytes:
            text += footer
        else:
            short_footer = f"\n> Truncated ({len(omitted)} groups): use `--format json`.\n"
            if len((text + short_footer).encode("utf-8")) <= max_bytes:
                text += short_footer
    return _truncate_utf8(text, max_bytes)
