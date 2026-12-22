"""Pure presentation renderers for ImpactReport, FocusReport, and LocateReport."""

from hamlets.render.common import clip_boundary, format_guards, normalize_guard_expr
from hamlets.render.focus import render_focus
from hamlets.render.impact import render_impact
from hamlets.render.locate import render_locate

__all__ = [
    "clip_boundary",
    "format_guards",
    "normalize_guard_expr",
    "render_focus",
    "render_impact",
    "render_locate",
]
