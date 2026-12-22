"""Summary and agent-brief renderer for `LocateReport`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from hamlets.render.budget import _truncate_utf8

if TYPE_CHECKING:
    from hamlets.schema import LocateReport


_ADAPTIVE_LOCATE_BUDGET = 4096


def render_locate(
    report: LocateReport,
    *,
    max_bytes: int | None = None,
) -> str:
    if max_bytes is not None:
        if max_bytes < 0:
            raise ValueError(f"`max_bytes` must be non-negative, got: {max_bytes}")
        if max_bytes == 0:
            max_bytes = _ADAPTIVE_LOCATE_BUDGET

    rev = str(report.repo.get("rev", ""))[:12]
    dirty = " (dirty)" if report.repo.get("dirty") else ""
    adapter = report.repo.get("adapter", "")
    cap = f" (<={max_bytes}B)" if max_bytes is not None else ""
    qkind = report.query.get("kind", "")
    qval = report.query.get(qkind, "")
    header = (
        f"Hamlets Locate {report.schema_version}{cap} | rev={rev}{dirty} | adapter={adapter}\n"
        f"Query: {qkind}={qval} | matches={report.total_matches}"
        + (f" (showing {len(report.items)})" if report.truncated else "")
        + "\n"
    )
    if not report.items:
        text = header + "\nNo matching queryable declarations found.\n"
        return _truncate_utf8(text, max_bytes) if max_bytes is not None else text

    lines: list[str] = [""]
    for it in report.items:
        span = f"L{it.line}-{it.end_line}" if it.end_line > it.line else f"L{it.line}"
        sig = f" {it.signature}" if it.signature else ""
        mro = f" | MRO: {' -> '.join(it.mro)}" if it.mro and len(it.mro) > 1 else ""
        note = f" | note: {it.note}" if it.note else ""
        lines.append(f"  - `{it.symbol}` ({it.granularity}, {span}){sig}{mro}{note}")
    if report.truncated:
        lines.append(
            f"\n> Truncated ({len(report.items)}/{report.total_matches}): narrow with `--path <prefix>` or raise `--limit`."
        )
    text = header + "\n".join(lines) + "\n"
    if max_bytes is not None:
        return _truncate_utf8(text, max_bytes)
    return text
