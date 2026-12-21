"""Optional-parameter safety triage for Impact reports."""

from __future__ import annotations

from dataclasses import dataclass

from hamlets.schema import EvidenceItem, TargetInfo


@dataclass(frozen=True)
class OptionalFoldSummary:
    """Semantic classification of homogeneous optional-parameter constructor sites."""

    target: TargetInfo
    prod_folded: int
    aux_folded: int
    attention_items: tuple[tuple[EvidenceItem, str], ...]
    opt_names: tuple[str, ...]
    min_pos: int | None


def _is_aux_path(path: str) -> bool:
    parts = path.lower().split("/")[:-1]
    return any(p in {"benchmark", "benchmarks", "test", "tests"} for p in parts)


def site_triggers_optional_attention(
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


def triage_optional_param_folds(
    targets: list[TargetInfo],
    facts_by_target: dict[str, list[EvidenceItem]],
    *,
    show_all: bool = False,
) -> tuple[dict[str, OptionalFoldSummary], dict[str, list[str]]]:
    """Compute per-target added parameter names and safe optional-only construct folds."""
    opt_only_targets: dict[str, OptionalFoldSummary] = {}
    added_kws_by_target: dict[str, list[str]] = {}
    for t in targets:
        if t.sig_diff is not None:
            all_added = [
                p.name for p in (*t.sig_diff.added_required, *t.sig_diff.added_optional)
            ]
            if all_added:
                added_kws_by_target[t.symbol] = all_added
            if t.sig_diff.is_optional_only and not show_all:
                opt_names = {p.name for p in t.sig_diff.added_optional}
                min_pos = min(
                    (
                        p.pos_index
                        for p in t.sig_diff.added_optional
                        if p.pos_index is not None
                    ),
                    default=None,
                )
                t_items = facts_by_target.get(t.symbol, [])
                ctor_items = [
                    x for x in t_items if x.relation == "constructs" and x.hops == 1
                ]
                other_rels = [
                    x
                    for x in t_items
                    if not (x.relation == "constructs" and x.hops == 1)
                ]
                if ctor_items and not other_rels:
                    prod_f = 0
                    aux_f = 0
                    attn: list[tuple[EvidenceItem, str]] = []
                    for it in ctor_items:
                        reason = site_triggers_optional_attention(
                            it, opt_names, min_pos
                        )
                        if reason:
                            attn.append((it, reason))
                        elif _is_aux_path(it.path):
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
                    kws = [
                        p.strip().split("=", 1)[0].strip()
                        for p in seg[len("added param: ") :].split(",")
                        if p.strip()
                    ]
                    if kws:
                        added_kws_by_target[t.symbol] = kws
    return opt_only_targets, added_kws_by_target
