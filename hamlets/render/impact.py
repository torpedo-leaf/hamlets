"""Summary and compact agent-brief renderers for `ImpactReport` (symbol & diff modes)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from hamlets.render.impact_diff import _render_impact_diff
from hamlets.render.impact_symbol import _render_impact_symbol

if TYPE_CHECKING:
    from hamlets.schema import ImpactReport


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
        n_files = int(
            report.query.get("changed_py_files")
            or len({t.path for t in report.targets})
            or 1
        )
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
