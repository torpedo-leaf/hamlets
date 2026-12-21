"""Guard-chain extraction for Impact analysis."""

from __future__ import annotations

from hamlets.core.impact_state import ImpactRun
from hamlets.schema import GuardChainItem


def _collect_target_guard_chains(run: ImpactRun) -> None:
    """Extract categorized guard predicates from the target symbol's own body."""
    target = run.target
    if (
        target.granularity not in ("function", "method")
        or target.path not in run.bodies
    ):
        return
    t_cls = run.target_cls_id.split("::", 1)[1] if run.target_cls_id else None
    t_fn = (
        run.target_method_name
        if target.granularity == "method"
        else target.symbol.split("::", 1)[1]
    )
    if t_fn is None:
        return
    t_scope = run.graph._find_scope(run.bodies.get(target.path), t_cls, t_fn)
    if not t_scope:
        return
    sym_lbl = target.symbol.split("::", 1)[1]
    seen_g: set[tuple[str, int, str, str]] = set()
    for g in t_scope.guards:
        cat = run.graph.adapter.classify_guard_category(g.expr, g.kind)
        if cat == "other_runtime" and g.kind != "with_lock":
            continue
        cs = run.graph.adapter.evaluate_guard_context(g.expr, cat, run.ctx)
        gk = (target.path, g.lineno, g.kind, g.expr)
        if gk not in seen_g:
            seen_g.add(gk)
            run.guard_chains.append(
                GuardChainItem(
                    path=target.path,
                    line=g.lineno,
                    symbol=sym_lbl,
                    kind=g.kind,
                    expr=g.expr,
                    category=cat,
                    inheriting=None,
                    context_status=cs,
                )
            )
