"""SGLang speculative decoding worker Focus group analyzer."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Any

from hamlets.core.ast_support import find_function_ast, parse_module_ast
from hamlets.core.eval import join_conds, negate_cond_str
from hamlets.core.eval_values import TriState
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


def _analyze_speculative_group(
    graph: SnapshotGraph,
    adapter: SGLangAdapter | None,
    confirmed: dict[str, Any],
    desired: dict[str, Any],
    confirmed_exprs: dict[str, Any],
    desired_exprs: dict[str, Any],
    ast_cache: dict[str, ast.Module],
    rev: str,
) -> tuple[FocusGroup | None, list[UnresolvedItem]]:
    """Analyze speculative decoding worker dispatch via `Scheduler.maybe_init_draft_worker`
    -> `SpeculativeAlgorithm.create_worker` (with PP>1 gate propagation and alias/plugin handling)."""
    spec_conf = confirmed.get("spec")
    spec_des = desired.get("spec")
    if spec_conf is None and spec_des is None:
        return None, []
    group = FocusGroup(name="speculative", title="Speculative Decoding Worker")
    if adapter is None:
        group.notes.append(
            "Speculative worker analysis is unavailable for this adapter."
        )
        return group, []
    if adapter.spec_info_path not in graph.snapshot.path_to_sha:
        group.notes.append(
            "Speculative worker analysis is unavailable for this snapshot."
        )
        return group, [
            UnresolvedItem(
                kind="adapter_drift",
                path=adapter.spec_info_path,
                line=1,
                reason=f"Expected SGLang speculative module `{adapter.spec_info_path}` not found in snapshot.",
            )
        ]

    unresolved: list[UnresolvedItem] = []

    is_conf = spec_conf is not None
    raw_spec = str(spec_conf if is_conf else spec_des).strip()
    canon_spec, spec_kind = adapter.resolve_spec_algorithm(raw_spec)
    if not is_conf:
        group.unconfirmed_conditions.append(
            UnconfirmedCondition(
                expr="spec",
                path=adapter.spec_info_path,
                line=1,
                symbol=f"{adapter.spec_algo_class}.create_worker",
                category="speculative",
                reason="Speculative algorithm was provided as desired (unconfirmed) only.",
                desired_value=repr(raw_spec.upper()),
            )
        )

    if canon_spec == "NONE":
        group.notes.append(
            "Speculative decoding disabled (`spec=NONE`); Scheduler uses plain `tp_worker`."
        )
        return group, unresolved

    if spec_kind == "alias":
        group.notes.append(
            f"Speculative algorithm `{raw_spec.upper()}` is a reserved alias for builtin `{canon_spec}` "
            f"(`{adapter.spec_registry_path}` `_RESERVED_ALIASES`)."
        )
    elif spec_kind == "plugin_or_unknown":
        unresolved.append(
            UnresolvedItem(
                kind="dynamic_registry",
                path=adapter.spec_registry_path,
                line=1,
                reason=(
                    f"Speculative algorithm `{raw_spec.upper()}` is not a builtin `SpeculativeAlgorithm` member; "
                    "it may be registered dynamically via `@SpeculativeAlgorithm.register(...)`."
                ),
                raw_expr=raw_spec,
            )
        )
        group.notes.append(
            f"`{raw_spec.upper()}` is not a builtin enum member; builtin `create_worker` predicates are left unknown."
        )
        return group, unresolved

    spec_path = adapter.spec_info_path
    tree = parse_module_ast(graph, spec_path, ast_cache)
    if tree is None:
        unresolved.append(
            UnresolvedItem(
                kind="parse_error",
                path=spec_path,
                line=1,
                reason="Cannot parse spec_info module.",
            )
        )
        return group, unresolved

    create_fn = find_function_ast(
        tree, "create_worker", class_name=adapter.spec_algo_class
    )
    if create_fn is None:
        unresolved.append(
            UnresolvedItem(
                kind="adapter_drift",
                path=spec_path,
                line=1,
                reason=f"Expected `{adapter.spec_algo_class}.create_worker` hook not found in `{spec_path}`.",
            )
        )
        return group, unresolved

    sched_cid = f"{adapter.scheduler_path}::{adapter.scheduler_class}"
    draft_init = graph.class_defines_method(sched_cid, "maybe_init_draft_worker")
    entry_chain_prefix = (
        (
            f"{adapter.scheduler_path}:{draft_init.lineno}::Scheduler.maybe_init_draft_worker",
        )
        if draft_init
        else ()
    )

    # Propagate Scheduler.maybe_init_draft_worker PP>1 early-return gate
    base_state = "selected" if is_conf else "candidate"
    gate_conds: tuple[str, ...] = ()
    gate_excl = ""
    if draft_init is not None:
        sched_tree = parse_module_ast(graph, adapter.scheduler_path, ast_cache)
        draft_fn = (
            find_function_ast(
                sched_tree,
                "maybe_init_draft_worker",
                class_name=adapter.scheduler_class,
            )
            if sched_tree
            else None
        )
        if draft_fn is not None:
            gate_eval = adapter.make_evaluator(
                graph, adapter.scheduler_path, confirmed_exprs, desired_exprs
            )
            for stmt in draft_fn.body:
                if isinstance(stmt, ast.If) and "SGLANG_ENABLE_PP_SPEC" in ast.unparse(
                    stmt.test
                ):
                    g_cond = ast.unparse(stmt.test)
                    gtv = gate_eval.eval_expr(stmt.test, {}, gate_eval.confirmed_env)
                    gtri = gtv.to_tristate()
                    if gtri == TriState.TRUE:
                        base_state = "folded"
                        gate_excl = (
                            f"{g_cond} == True (PP non-last rank skips draft_worker)"
                        )
                        group.notes.append(
                            f"PP draft_worker skipped at `{adapter.scheduler_path}:{stmt.lineno}`: "
                            f"`{g_cond}` is confirmed True (`self.draft_worker = None`)."
                        )
                    elif gtri == TriState.UNKNOWN:
                        base_state = "candidate"
                        gate_conds = (negate_cond_str(g_cond),)
                        for m_expr in gtv.missing or (g_cond,):
                            group.unconfirmed_conditions.append(
                                UnconfirmedCondition(
                                    expr=m_expr,
                                    path=adapter.scheduler_path,
                                    line=stmt.lineno,
                                    symbol="Scheduler.maybe_init_draft_worker",
                                    category="speculative_pp_gate",
                                    reason=f"PP+spec draft skip gate `{g_cond}` is unconfirmed.",
                                    desired_value=(
                                        repr(desired_exprs.get(m_expr))
                                        if m_expr in desired_exprs
                                        else None
                                    ),
                                )
                            )
                        group.notes.append(
                            f"PP+spec gate at `{adapter.scheduler_path}:{stmt.lineno}` (`{g_cond}`) is unconfirmed: "
                            "non-last PP stages skip `draft_worker` when `SGLANG_ENABLE_PP_SPEC` is enabled."
                        )
                    break

    if base_state == "folded":
        draft_loc = f":{draft_init.lineno}" if draft_init is not None else ""
        group.folded_branches.append(
            FoldedBranch(
                path=spec_path,
                line=create_fn.lineno,
                symbol=f"{adapter.spec_algo_class}.create_worker",
                condition=f"spec == {raw_spec.upper()!r}",
                excluded_by=gate_excl,
                detail=f"Skipped by {adapter.scheduler_path}{draft_loc}::maybe_init_draft_worker",
                rev=rev,
            )
        )
        return group, unresolved

    factory_entry = FocusEntry(
        path=spec_path,
        line=create_fn.lineno,
        symbol=f"{adapter.spec_algo_class}.create_worker",
        relation="speculative_factory",
        status=base_state,
        confidence=("input_inferred" if base_state == "selected" else "unconfirmed"),
        condition=join_conds((f"spec == {raw_spec.upper()!r}", *gate_conds)),
        detail=(
            f"Dispatched from {adapter.scheduler_path}:{draft_init.lineno}::Scheduler.maybe_init_draft_worker"
            if draft_init
            else f"Worker factory for speculative algorithm `{raw_spec.upper()}`"
        ),
        via=(
            f"`{adapter.scheduler_path}:{draft_init.lineno}::Scheduler.maybe_init_draft_worker`"
            if draft_init
            else ""
        ),
        tier=0,
        chain=(
            *entry_chain_prefix,
            f"{spec_path}:{create_fn.lineno}::{adapter.spec_algo_class}.create_worker",
        ),
        rev=rev,
        desired_match=(not is_conf),
    )
    if base_state == "selected":
        group.selected.append(factory_entry)
    else:
        group.candidates.append(factory_entry)

    evaluator = adapter.make_evaluator(graph, spec_path, confirmed_exprs, desired_exprs)
    events, ucs = evaluator.analyze_function(
        create_fn,
        f"{adapter.spec_algo_class}.create_worker",
        base_state=base_state,
        initial_conds=gate_conds,
    )
    group.unconfirmed_conditions.extend(ucs)

    seen_workers: set[tuple[str, str, str]] = set()
    for ev in events:
        if ev.kind not in ("return_ref", "return_call"):
            continue
        cond_text = join_conds(ev.path_conds)
        targets = [
            tc
            for tc in graph.resolve_name_in_module(
                spec_path, ev.expr, extra_imports=ev.local_imports
            )
            if tc in graph.classes
        ]
        if not targets:
            if ev.state != "folded":
                unresolved.append(
                    UnresolvedItem(
                        kind="dynamic_dispatch",
                        path=spec_path,
                        line=ev.lineno,
                        reason=f"Returned speculative worker `{ev.expr}` depends on runtime platform/plugin hook.",
                        raw_expr=ev.expr,
                    )
                )
            continue

        for cid in targets:
            cnode = graph.classes[cid]
            if ev.state == "folded":
                group.folded_branches.append(
                    FoldedBranch(
                        path=cnode.path,
                        line=cnode.decl.lineno,
                        symbol=cnode.decl.name,
                        condition=cond_text,
                        excluded_by=ev.excluded_by,
                        detail=f"Returned at {spec_path}:{ev.lineno}",
                        rev=rev,
                    )
                )
                continue
            wkey = (cnode.path, cnode.decl.name, ev.state)
            if wkey in seen_workers:
                continue
            seen_workers.add(wkey)
            w_entry = FocusEntry(
                path=cnode.path,
                line=cnode.decl.lineno,
                symbol=cnode.decl.name,
                relation="speculative_worker",
                status=ev.state,
                confidence=(
                    "input_inferred" if ev.state == "selected" else "unconfirmed"
                ),
                condition=cond_text,
                detail=f"Returned at {spec_path}:{ev.lineno} for `spec={raw_spec.upper()}`",
                via=f"`{spec_path}:{ev.lineno}`",
                tier=0,
                chain=(
                    *entry_chain_prefix,
                    f"{spec_path}:{create_fn.lineno}::{adapter.spec_algo_class}.create_worker",
                    f"{spec_path}:{ev.lineno} -> {cnode.path}:{cnode.decl.lineno}::{cnode.decl.name}",
                ),
                rev=rev,
                desired_match=ev.desired_match,
            )
            if ev.state == "selected":
                group.selected.append(w_entry)
            else:
                group.candidates.append(w_entry)

    group.candidates.sort(key=lambda e: (0 if e.desired_match else 1, e.path, e.line))
    return group, unresolved
