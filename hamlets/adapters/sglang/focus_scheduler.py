"""SGLang scheduler event-loop dispatch Focus group analyzer (PD role, PP, overlap, role switch)."""

from __future__ import annotations

import ast
from collections import ChainMap
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from hamlets.core.ast_support import find_function_ast, parse_module_ast
from hamlets.core.eval import BranchEvent, join_conds
from hamlets.core.graph import SnapshotGraph
from hamlets.schema import (
    FocusEntry,
    FocusGroup,
    FoldedBranch,
    UnconfirmedCondition,
    UnresolvedItem,
)

if TYPE_CHECKING:
    from hamlets.adapters.sglang.adapter import SGLangAdapter


def _resolve_scheduler_method(
    graph: SnapshotGraph,
    scheduler_class_id: str,
    method_name: str,
) -> tuple[str, int, str] | None:
    """Resolve `scheduler.<method_name>()` through Scheduler's C3 MRO to its concrete Mixin definition."""
    for mro_cid in graph.get_mro(scheduler_class_id):
        mdecl = graph.class_defines_method(mro_cid, method_name)
        if mdecl is not None:
            cnode = graph.classes[mro_cid]
            return (cnode.path, mdecl.lineno, f"{cnode.decl.name}.{mdecl.name}")
    return None


def _analyze_scheduler_group(
    graph: SnapshotGraph,
    adapter: SGLangAdapter | None,
    confirmed_exprs: dict[str, Any],
    desired_exprs: dict[str, Any],
    ast_cache: dict[str, ast.Module],
    rev: str,
) -> tuple[FocusGroup, list[UnresolvedItem]]:
    group = FocusGroup(name="scheduler", title="Scheduler Event Loop Dispatch")
    unresolved: list[UnresolvedItem] = []

    if adapter is None:
        return group, unresolved
    sched_path = adapter.scheduler_path
    if sched_path not in graph.snapshot.path_to_sha:
        unresolved.append(
            UnresolvedItem(
                kind="adapter_drift",
                path=sched_path,
                line=1,
                reason=f"Expected SGLang scheduler module `{sched_path}` not found in snapshot.",
            )
        )
        return group, unresolved

    tree = parse_module_ast(graph, sched_path, ast_cache)
    if tree is None:
        unresolved.append(
            UnresolvedItem(
                kind="parse_error",
                path=sched_path,
                line=1,
                reason="Failed to parse scheduler module.",
            )
        )
        return group, unresolved

    sched_cid = f"{sched_path}::{adapter.scheduler_class}"
    sched_cnode = graph.classes.get(sched_cid)
    sched_mro_coord = (
        f"{sched_path}:{sched_cnode.decl.lineno}::{adapter.scheduler_class}"
        if sched_cnode
        else sched_cid
    )
    dispatch_fn = find_function_ast(tree, adapter.scheduler_dispatch_func)
    if dispatch_fn is None:
        unresolved.append(
            UnresolvedItem(
                kind="adapter_drift",
                path=sched_path,
                line=1,
                reason=f"Expected scheduler dispatch hook `{adapter.scheduler_dispatch_func}` not found in `{sched_path}`.",
            )
        )
        return group, unresolved

    evaluator = adapter.make_evaluator(
        graph, sched_path, confirmed_exprs, desired_exprs
    )
    disp_events, disp_unconf = evaluator.analyze_function(
        dispatch_fn, adapter.scheduler_dispatch_func
    )
    group.unconfirmed_conditions.extend(disp_unconf)

    # Explicit expression overrides (even None) must agree with dispatch evaluation.
    rs_expr_key = "scheduler.server_args.enable_pd_role_switch"
    rs_val = confirmed_exprs[rs_expr_key] if rs_expr_key in confirmed_exprs else None
    rs_unknown = rs_val is None
    rs_enabled = bool(rs_val)

    role_expr_key = "scheduler.disaggregation_mode"
    raw_role = (
        confirmed_exprs[role_expr_key] if role_expr_key in confirmed_exprs else None
    )
    cur_role = str(raw_role or "").strip().lower()
    role_may_switch = rs_enabled or (rs_unknown and cur_role in ("prefill", "decode"))

    inner_dispatch_name: str | None = None
    for ev in disp_events:
        if ev.kind not in ("call", "return_call") or not isinstance(ev.node, ast.Call):
            continue
        callee_str = ast.unparse(ev.node.func)
        if "run_event_loop_supervisor" in callee_str:
            resolved = graph.resolve_name_in_module(
                sched_path, callee_str, extra_imports=ev.local_imports
            )
            sup_path, sup_line, sup_sym = sched_path, ev.lineno, callee_str
            if resolved:
                fid = resolved[0]
                fnode = graph.functions.get(fid)
                if fnode:
                    sup_path, sup_line, sup_sym = (
                        fnode.path,
                        fnode.decl.lineno,
                        fnode.decl.name,
                    )
            if ev.state == "folded":
                group.folded_branches.append(
                    FoldedBranch(
                        path=sup_path,
                        line=sup_line,
                        symbol=sup_sym,
                        condition=join_conds(ev.path_conds),
                        excluded_by=ev.excluded_by,
                        detail=f"Called at {sched_path}:{ev.lineno}",
                        rev=rev,
                    )
                )
            else:
                bucket = group.selected if ev.state == "selected" else group.candidates
                bucket.append(
                    FocusEntry(
                        path=sup_path,
                        line=sup_line,
                        symbol=sup_sym,
                        relation="role_switch_supervisor",
                        status=ev.state,
                        confidence="input_inferred"
                        if ev.state == "selected"
                        else "unconfirmed",
                        condition=join_conds(ev.path_conds),
                        detail=(
                            "Supervises runtime PD role switching (catches PdRoleSwitchRestart and re-dispatches); "
                            "current role is mutable at runtime."
                        ),
                        via=f"`{sched_path}:{ev.lineno}`",
                        tier=0,
                        chain=(
                            f"{sched_path}:{dispatch_fn.lineno}::{dispatch_fn.name}",
                            f"{sup_path}:{sup_line}::{sup_sym}",
                        ),
                        rev=rev,
                        desired_match=ev.desired_match,
                    )
                )
                if sup_path in graph.snapshot.path_to_sha:
                    handler_fid = f"{sup_path}::handle_pd_role_switch"
                    hnode = graph.functions.get(handler_fid)
                    if hnode:
                        bucket.append(
                            FocusEntry(
                                path=hnode.path,
                                line=hnode.decl.lineno,
                                symbol=hnode.decl.name,
                                relation="role_switch_handler",
                                status=ev.state,
                                confidence="fact"
                                if ev.state == "selected"
                                else "unconfirmed",
                                condition=join_conds(ev.path_conds),
                                detail="Runtime PD role-flip handler (mutates scheduler.disaggregation_mode).",
                                via=f"`{sup_path}:{sup_line}::{sup_sym}`",
                                tier=0,
                                chain=(
                                    f"{sup_path}:{sup_line}::{sup_sym}",
                                    f"{hnode.path}:{hnode.decl.lineno}::{hnode.decl.name}",
                                ),
                                rev=rev,
                                desired_match=ev.desired_match,
                            )
                        )
            for arg in ev.node.args:
                if (
                    isinstance(arg, ast.Name)
                    and find_function_ast(tree, arg.id) is not None
                ):
                    inner_dispatch_name = arg.id
        elif (
            isinstance(ev.node.func, ast.Name)
            and find_function_ast(tree, ev.node.func.id) is not None
        ):
            inner_dispatch_name = ev.node.func.id

    if rs_enabled:
        group.notes.append(
            "Role switch enabled (`enable_pd_role_switch=True`): current disaggregation role is mutable at runtime "
            "(NOT permanent); both current role loop and switchable PD role loop(s) are reachable."
        )
    elif rs_unknown and cur_role in ("prefill", "decode"):
        group.notes.append(
            "Role switch is unconfirmed (`enable_pd_role_switch` unknown): current role loop is initial entry only; "
            "alternate PD role loop(s) remain reachable candidates if role switch is enabled."
        )

    if inner_dispatch_name is None:
        return group, unresolved
    inner_fn = find_function_ast(tree, inner_dispatch_name)
    if inner_fn is None:
        return group, unresolved

    def _collect_loops(
        c_env: Mapping[str, Any],
        d_env: Mapping[str, Any],
        *,
        base_state: str = "selected",
    ) -> tuple[list[tuple[BranchEvent, str, int, str]], list[UnconfirmedCondition]]:
        ev_eval = adapter.make_evaluator(graph, sched_path, c_env, d_env)
        evs, ucs = ev_eval.analyze_function(
            inner_fn, inner_dispatch_name, base_state=base_state
        )
        loops: list[tuple[BranchEvent, str, int, str]] = []
        for ev in evs:
            if ev.kind not in ("call", "return_call") or not isinstance(
                ev.node, ast.Call
            ):
                continue
            if (
                isinstance(ev.node.func, ast.Attribute)
                and isinstance(ev.node.func.value, ast.Name)
                and ev.node.func.value.id == "scheduler"
            ):
                mname = ev.node.func.attr
                resolved = _resolve_scheduler_method(graph, sched_cid, mname)
                if resolved:
                    mpath, mline, msym = resolved
                else:
                    mpath, mline, msym = sched_path, ev.lineno, f"Scheduler.{mname}"
                loops.append((ev, mpath, mline, msym))
        return loops, ucs

    loops, inner_unconf = _collect_loops(
        confirmed_exprs, desired_exprs, base_state="selected"
    )
    group.unconfirmed_conditions.extend(inner_unconf)

    seen_entries: set[tuple[str, str, str]] = set()
    for ev, mpath, mline, msym in loops:
        cond_text = join_conds(ev.path_conds)
        chain = (
            f"{sched_path}:{dispatch_fn.lineno}::{dispatch_fn.name}",
            f"{sched_path}:{inner_fn.lineno}::{inner_fn.name}",
            f"{sched_path}:{ev.lineno} -> {mpath}:{mline}::{msym}",
        )
        if ev.state == "folded":
            if (
                role_may_switch
                and "disaggregation_mode" in ev.excluded_by
                and "DisaggregationMode.NULL" not in ev.excluded_by
            ):
                continue
            group.folded_branches.append(
                FoldedBranch(
                    path=mpath,
                    line=mline,
                    symbol=msym,
                    condition=cond_text,
                    excluded_by=ev.excluded_by,
                    detail=f"Dispatched at {sched_path}:{ev.lineno}",
                    rev=rev,
                )
            )
            continue

        # When role_switch is True OR Unknown on a PD role, the current loop is mutable/not permanently locked
        effective_state = "candidate" if role_may_switch else ev.state
        detail = (
            f"Current role loop (mutable via PD role switch); dispatched at {sched_path}:{ev.lineno}"
            if rs_enabled
            else (
                f"Current role initial loop (role_switch unconfirmed); dispatched at {sched_path}:{ev.lineno}"
                if role_may_switch
                else f"Dispatched at {sched_path}:{ev.lineno}"
            )
        )
        key = (mpath, msym, effective_state)
        if key in seen_entries:
            continue
        seen_entries.add(key)
        entry = FocusEntry(
            path=mpath,
            line=mline,
            symbol=msym,
            relation="dispatches_loop",
            status=effective_state,
            confidence=(
                "input_inferred" if effective_state == "selected" else "unconfirmed"
            ),
            condition=cond_text,
            detail=detail,
            via=f"`{sched_path}:{ev.lineno}` (MRO `{sched_mro_coord}`)",
            tier=0,
            chain=chain,
            rev=rev,
            desired_match=ev.desired_match,
        )
        if effective_state == "selected":
            group.selected.append(entry)
        else:
            group.candidates.append(entry)

    # Surface alternate switchable PD role loop(s) when role_switch is True OR Unknown
    if role_may_switch:
        alt_roles = [r for r in ("prefill", "decode") if r != cur_role]
        alt_rel = (
            "reachable_after_role_switch"
            if rs_enabled
            else "reachable_if_role_switch_enabled"
        )
        for alt in alt_roles:
            alt_env = ChainMap({"scheduler.disaggregation_mode": alt}, confirmed_exprs)
            alt_loops, _ = _collect_loops(
                alt_env, desired_exprs, base_state="candidate"
            )
            for ev, mpath, mline, msym in alt_loops:
                if ev.state == "folded":
                    continue
                key = (mpath, msym, "candidate")
                if key in seen_entries:
                    continue
                seen_entries.add(key)
                prefix_cond = (
                    f"after role_switch -> {alt}"
                    if rs_enabled
                    else f"if enable_pd_role_switch -> {alt}"
                )
                group.candidates.append(
                    FocusEntry(
                        path=mpath,
                        line=mline,
                        symbol=msym,
                        relation=alt_rel,
                        status="candidate",
                        confidence="input_inferred" if rs_enabled else "unconfirmed",
                        condition=f"{prefix_cond}; {join_conds(ev.path_conds)}",
                        detail=f"Reachable if PD role switches to `{alt}` at runtime (dispatched at {sched_path}:{ev.lineno})",
                        via=f"`{sched_path}:{ev.lineno}` via role_switch",
                        tier=0,
                        chain=(
                            f"{sched_path}:{dispatch_fn.lineno}::{dispatch_fn.name}",
                            "role_switch.run_event_loop_supervisor",
                            f"{sched_path}:{ev.lineno} -> {mpath}:{mline}::{msym}",
                        ),
                        rev=rev,
                        desired_match=False,
                    )
                )

    group.candidates.sort(
        key=lambda e: (
            0 if e.desired_match else 1,
            0 if e.relation == "dispatches_loop" else 1,
            e.path,
            e.line,
        )
    )
    return group, unresolved
