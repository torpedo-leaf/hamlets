"""UTF-8 truncation and fair section packing for renderers."""

from __future__ import annotations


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
    deleted_rev_hint: str = "HEAD",
) -> str:
    def make_footer(omitted: list[str]) -> str:
        ledger = ", ".join(omitted)
        if include_cli_hint:
            rev_note = (
                f" (use `--rev {deleted_rev_hint}` for deleted symbols)"
                if has_deleted_targets
                else ""
            )
            return f"\n> Truncated ({ledger}): run `hamlets impact --symbol <path>::<QualName>`{rev_note} to drill down.\n"
        return (
            f"\n> Truncated view ({ledger}): expand with `--all` or `--format json`.\n"
        )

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
