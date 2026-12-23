"""Summary, tree-folding, and compact agent-brief renderers for `FocusReport`."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from hamlets.render.budget import _truncate_utf8
from hamlets.render.common import (
    clip_boundary,
    common_path_prefix,
    compile_runtime_gate_pattern,
    is_runtime_gated,
    normalize_guard_expr,
    rel_path,
)

if TYPE_CHECKING:
    from hamlets.schema import (
        FocusEntry,
        FocusReport,
    )


# ---------------------------------------------------------------------------
# Focus compact tree renderer
# ---------------------------------------------------------------------------


def _build_focus_tree_lines(
    entries: list[FocusEntry],
    base_prefix: str,
    *,
    verbose: bool,
    gate_pattern: Any = None,
) -> list[str]:
    """Render FocusEntry list as a shared-ancestor indented tree without repeating full chains."""
    if not entries:
        return []

    def fmt_leaf(it: FocusEntry) -> str:
        rp = rel_path(it.path, base_prefix)
        tags = [it.relation]
        if it.confidence == "unconfirmed":
            tags.append("unconfirmed")
        elif it.confidence == "input_inferred" and it.relation not in (
            "registry_entry",
        ):
            tags.append("input")
        if it.desired_match:
            tags.append("desired-rank")
        cond = ""
        if it.condition:
            cnorm = normalize_guard_expr(it.condition)
            rt = "[runtime-gated] " if is_runtime_gated(cnorm, gate_pattern) else ""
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
        __slots__ = ("children", "entries", "label")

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
            if (
                len(node.entries) == 1
                and not node.children
                and node.entries[0].symbol in node.label
            ):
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
        for lst in (
            g.selected,
            g.candidates,
            g.shared_dependencies,
            g.aliases,
            g.excluded_overrides,
        ):
            all_paths.extend(e.path for e in lst)
        all_paths.extend(uc.path for uc in g.unconfirmed_conditions if uc.path)
        all_paths.extend(fb.path for fb in g.folded_branches if fb.path)
    base_prefix = common_path_prefix(all_paths)

    rev = str(report.repo.get("rev", ""))[:12]
    dirty = " (dirty)" if report.repo.get("dirty") else ""
    adapter = report.repo.get("adapter", "")
    gate_pattern = compile_runtime_gate_pattern(report.repo)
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
            items.append((0, idx, f"[Confirmed (Static)] ({len(g.selected)})"))
            idx += 1
            for ln in _build_focus_tree_lines(
                g.selected, base_prefix, verbose=verbose, gate_pattern=gate_pattern
            ):
                items.append((0, idx, ln))
                idx += 1

        if g.candidates:
            cond_groups: dict[str, list[FocusEntry]] = defaultdict(list)
            rt_groups: dict[str, list[FocusEntry]] = defaultdict(list)
            for c in g.candidates:
                cn = (
                    normalize_guard_expr(c.condition)
                    if c.condition
                    else "<unconditional>"
                )
                if is_runtime_gated(cn, gate_pattern):
                    rt_groups[cn].append(c)
                else:
                    cond_groups[cn].append(c)

            if cond_groups:
                n_c = sum(len(v) for v in cond_groups.values())
                items.append((0, idx, f"[Conditional Branches] ({n_c})"))
                idx += 1
                for cond_key, entries in cond_groups.items():
                    if cond_key != "<unconditional>":
                        items.append(
                            (
                                0,
                                idx,
                                f"  when `{cond_key if verbose else clip_boundary(cond_key, 92)}`:",
                            )
                        )
                        idx += 1
                    for it in entries:
                        rp = rel_path(it.path, base_prefix)
                        dm = " [desired-rank]" if it.desired_match else ""
                        items.append(
                            (
                                0,
                                idx,
                                f"    - `{it.symbol}`  `{rp}:{it.line}`  [{it.relation}]{dm}",
                            )
                        )
                        idx += 1
                        if verbose and it.chain:
                            items.append(
                                (0, idx, f"        chain: {' -> '.join(it.chain)}")
                            )
                            idx += 1

            if rt_groups:
                n_rt = sum(len(v) for v in rt_groups.values())
                items.append((1, idx, f"[Runtime-Gated Candidates] ({n_rt})"))
                idx += 1
                for cond_key, entries in rt_groups.items():
                    items.append(
                        (
                            1,
                            idx,
                            f"  [runtime-gated] `{cond_key if verbose else clip_boundary(cond_key, 92)}`:",
                        )
                    )
                    idx += 1
                    for it in entries:
                        rp = rel_path(it.path, base_prefix)
                        dm = " [desired-rank]" if it.desired_match else ""
                        items.append(
                            (
                                1,
                                idx,
                                f"    - `{it.symbol}`  `{rp}:{it.line}`  [{it.relation}]{dm}",
                            )
                        )
                        idx += 1

        if g.unconfirmed_conditions:
            cond_locs: dict[tuple[str, str, str, str | None], list[int]] = {}
            for uc in g.unconfirmed_conditions:
                ck = (
                    normalize_guard_expr(uc.expr),
                    uc.path,
                    uc.symbol,
                    uc.desired_value,
                )
                cond_locs.setdefault(ck, []).append(uc.line)
            items.append((0, idx, f"[Unconfirmed Conditions] ({len(cond_locs)})"))
            idx += 1
            for (expr_n, upath, usym, dval), locs in cond_locs.items():
                dv = f" [desired={dval}, no-prune]" if dval is not None else ""
                rt = (
                    "[runtime-gated] " if is_runtime_gated(expr_n, gate_pattern) else ""
                )
                coords = ",".join(map(str, locs[:4])) + (
                    f",+{len(locs) - 4}" if len(locs) > 4 else ""
                )
                loc_s = (
                    f" @ `{rel_path(upath, base_prefix)}:{coords}` ({usym})"
                    if upath
                    else f" ({usym})"
                )
                items.append(
                    (
                        0,
                        idx,
                        f"  - {rt}`{expr_n if verbose else clip_boundary(expr_n, 92)}`{loc_s}{dv}",
                    )
                )
                idx += 1

        if g.aliases:
            items.append((0, idx, f"[Aliases] ({len(g.aliases)})"))
            idx += 1
            for it in g.aliases:
                items.append(
                    (
                        0,
                        idx,
                        f"  - `{it.symbol}`  `{rel_path(it.path, base_prefix)}:{it.line}`",
                    )
                )
                idx += 1

        if g.excluded_overrides:
            items.append(
                (
                    0,
                    idx,
                    f"[Overridden (No Static Base Call)] ({len(g.excluded_overrides)})",
                )
            )
            idx += 1
            for it in g.excluded_overrides:
                items.append(
                    (
                        0,
                        idx,
                        f"  - `{it.symbol}`  `{rel_path(it.path, base_prefix)}:{it.line}`  [{it.relation}]",
                    )
                )
                idx += 1

        if g.shared_dependencies:
            items.append(
                (1, idx, f"[Shared Dependencies] ({len(g.shared_dependencies)})")
            )
            idx += 1
            for ln in _build_focus_tree_lines(
                g.shared_dependencies, base_prefix, verbose=verbose
            ):
                items.append((1, idx, ln))
                idx += 1

        if g.folded_branches:
            if show_folded:
                items.append(
                    (2, idx, f"[Folded Branches (expanded)] ({len(g.folded_branches)})")
                )
                idx += 1
                for fb in g.folded_branches:
                    items.append(
                        (
                            2,
                            idx,
                            f"  - `{fb.symbol}`  `{rel_path(fb.path, base_prefix)}:{fb.line}`  [folded: {fb.excluded_by}]",
                        )
                    )
                    idx += 1
            else:
                items.append(
                    (
                        2,
                        idx,
                        f"[Folded Branches] {len(g.folded_branches)} excluded by confirmed inputs (`--show-folded` to expand)",
                    )
                )
                idx += 1

        if items:
            group_blocks.append((g.title, f"\n=== {g.title} ===\n", items, len(items)))

    if report.unresolved:
        u_items = [
            (
                0,
                i,
                (
                    f"  - `{rel_path(u.path, base_prefix)}:{u.line}` [{u.kind}]: {u.reason}"
                    if u.path
                    else f"  - [{u.kind}]: {u.reason}"
                ),
            )
            for i, u in enumerate(report.unresolved)
        ]
        group_blocks.append(
            (
                "Unresolved Boundaries",
                "\n=== Unresolved Boundaries ===\n",
                u_items,
                len(u_items),
            )
        )

    if max_bytes is None:
        return header + "".join(
            title + "\n".join(ln for _, _, ln in items) + "\n"
            for _, title, items, _ in group_blocks
        )

    worst_omitted = ", ".join(f"{name} 0/{tot}" for name, _, _, tot in group_blocks)
    worst_footer = f"\n> Truncated ({worst_omitted}): narrow selectors, raise `--max-bytes`, or run `--format json`.\n"
    footer_reserve = min(max_bytes // 3, len(worst_footer.encode("utf-8")) + 8)
    used = len(header.encode("utf-8")) + sum(
        len(title.encode("utf-8")) for _, title, _, _ in group_blocks
    )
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
        footer = f"\n> Truncated ({', '.join(omitted)}): narrow selectors, raise `--max-bytes`, or run `--format json`.\n"
        if len((text + footer).encode("utf-8")) <= max_bytes:
            text += footer
        else:
            short_footer = f"\n> Truncated ({len(omitted)} groups): raise `--max-bytes` or use `--format json`.\n"
            if len((text + short_footer).encode("utf-8")) <= max_bytes:
                text += short_footer
            else:
                # Guarantee a visible truncation marker even under very small budgets.
                text = text + "\n... [truncated]\n"
    return _truncate_utf8(text, max_bytes)
