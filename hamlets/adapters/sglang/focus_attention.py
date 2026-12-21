"""SGLang attention backend factory Focus group analyzer (@register_attention_backend)."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Any

from hamlets.core.ast_support import find_function_ast, parse_module_ast
from hamlets.core.eval import join_conds
from hamlets.core.facts import ImportFact
from hamlets.core.graph import SnapshotGraph
from hamlets.schema import (
    FocusEntry,
    FocusGroup,
    FoldedBranch,
    UnconfirmedCondition,
    UnresolvedItem,
)

if TYPE_CHECKING:
    from hamlets.adapters.sglang.adapter import AttentionFactoryEntry, SGLangAdapter


def _eval_helper_factory_returns(
    graph: SnapshotGraph,
    adapter: SGLangAdapter,
    func_id: str,
    arg_bindings: dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]],
    confirmed_exprs: dict[str, Any],
    desired_exprs: dict[str, Any],
    ast_cache: dict[str, ast.Module],
    outer_state: str,
    outer_conds: tuple[str, ...],
    outer_excl: str,
    caller_path: str,
    caller_line: int,
    wrapper_label: str,
) -> tuple[
    list[tuple[str, str, str, str, str, str, bool]],
    list[UnconfirmedCondition],
    list[UnresolvedItem],
]:
    """1-hop TriState evaluation of a wrapper/helper factory function (e.g. `flashinfer_backend_cls`,
    `create_deepseek_v4_attn_backend`).

    Returns `hits = [(class_id, state, cond_text, excl_by, expr_name, via_coord, desired_match)]`,
    plus any `unconfirmed_conditions` and `unresolved` items discovered inside the helper.
    """
    fnode = graph.functions.get(func_id)
    if not fnode:
        return [], [], []
    tree = parse_module_ast(graph, fnode.path, ast_cache)
    if tree is None:
        return [], [], []
    fn_ast = find_function_ast(tree, fnode.decl.name)
    if fn_ast is None:
        return [], [], []

    ev_eval = adapter.make_evaluator(graph, fnode.path, confirmed_exprs, desired_exprs)
    sub_events, sub_ucs = ev_eval.analyze_function(
        fn_ast,
        fnode.decl.name,
        base_state=outer_state,
        initial_conds=outer_conds,
        initial_assign_ast=arg_bindings,
    )
    hits: list[tuple[str, str, str, str, str, str, bool]] = []
    unres: list[UnresolvedItem] = []

    for sev in sub_events:
        if sev.kind not in ("return_call", "return_ref"):
            continue
        eff_state = "folded" if outer_state == "folded" else sev.state
        eff_excl = outer_excl or sev.excluded_by
        cond_text = join_conds(sev.path_conds)

        # Resolve returned expression (including parameter bound to caller's class arg!)
        candidate_node = (
            sev.resolved_assign_node
            if (sev.kind == "return_ref" and sev.resolved_assign_node is not None)
            else sev.node
        )
        candidate_imps = (
            sev.resolved_assign_imports
            if (sev.kind == "return_ref" and sev.resolved_assign_node is not None)
            else sev.local_imports
        )
        resolve_path = (
            caller_path
            if (
                sev.kind == "return_ref"
                and sev.resolved_assign_node is not None
                and sev.expr in arg_bindings
            )
            else fnode.path
        )

        target_expr = ""
        if isinstance(candidate_node, ast.Call) and isinstance(
            candidate_node.func, (ast.Name, ast.Attribute)
        ):
            target_expr = ast.unparse(candidate_node.func)
        elif isinstance(candidate_node, (ast.Name, ast.Attribute)):
            target_expr = ast.unparse(candidate_node)

        resolved_cids = (
            [
                tc
                for tc in graph.resolve_name_in_module(
                    resolve_path, target_expr, extra_imports=candidate_imps
                )
                if tc in graph.classes
            ]
            if target_expr
            else []
        )

        if resolved_cids:
            for cid in resolved_cids:
                via = f"`{caller_path}:{caller_line}`, wrap=`{wrapper_label}` (`{fnode.path}:{sev.lineno}`)"
                hits.append(
                    (
                        cid,
                        eff_state,
                        cond_text,
                        eff_excl,
                        target_expr,
                        via,
                        sev.desired_match,
                    )
                )
        elif eff_state != "folded":
            unres.append(
                UnresolvedItem(
                    kind="dynamic_dispatch",
                    path=fnode.path,
                    line=sev.lineno,
                    reason=(
                        f"Helper factory `{fnode.decl.name}` returned `{sev.expr}` "
                        "which could not be resolved to a static backend class."
                    ),
                    raw_expr=sev.expr,
                )
            )
    return hits, sub_ucs, unres


def _backend_name_hints(
    graph: SnapshotGraph,
    factories: dict[str, list[AttentionFactoryEntry]],
    name: str,
    ast_cache: dict[str, ast.Module],
) -> list[str]:
    """A direct return spelling is a navigation clue, not proof of class identity."""
    if not name.isidentifier():
        return []
    hints = []
    for key, entries in factories.items():
        for entry in entries:
            tree = parse_module_ast(graph, entry.path, ast_cache)
            fn = find_function_ast(tree, entry.func_name) if tree else None
            if not fn or fn.lineno != entry.line:
                continue
            pending: list[ast.AST] = list(reversed(fn.body))
            while pending:
                node = pending.pop()
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    continue
                if isinstance(node, ast.Return) and isinstance(node.value, ast.Call):
                    callee = node.value.func
                    if isinstance(callee, ast.Name) and callee.id == name:
                        hints.append(f"`{key}` at `{entry.path}:{node.lineno}`")
                        break
                pending.extend(reversed(list(ast.iter_child_nodes(node))))
    return hints


def _analyze_attention_group(
    graph: SnapshotGraph,
    adapter: SGLangAdapter | None,
    confirmed: dict[str, Any],
    desired: dict[str, Any],
    confirmed_exprs: dict[str, Any],
    desired_exprs: dict[str, Any],
    ast_cache: dict[str, ast.Module],
    rev: str,
) -> tuple[FocusGroup, list[UnresolvedItem]]:
    group = FocusGroup(name="attention_backend", title="Attention Backend Factory")
    unresolved: list[UnresolvedItem] = []

    if adapter is None:
        return group, unresolved

    existing_attn_paths = [
        p for p in adapter.attention_registry_paths if p in graph.snapshot.path_to_sha
    ]
    if not existing_attn_paths:
        unresolved.append(
            UnresolvedItem(
                kind="adapter_drift",
                path=adapter.attention_registry_paths[0],
                line=1,
                reason=f"Expected SGLang attention registry `{adapter.attention_registry_paths[0]}` not found in snapshot.",
            )
        )
        return group, unresolved

    backends, reg_unres = adapter.discover_attention_backends(graph)
    unresolved.extend(reg_unres)

    backend_conf = confirmed.get("attn_backend")
    backend_des = desired.get("attn_backend")
    if not backend_conf and not backend_des:
        group.unconfirmed_conditions.append(
            UnconfirmedCondition(
                expr="attn_backend",
                path=adapter.attention_registry_paths[0],
                line=1,
                symbol="ATTENTION_BACKENDS",
                category="attention_backend",
                reason=f"No `--attn-backend` provided ({len(backends)} static backend factories registered).",
            )
        )
        return group, unresolved

    is_conf = backend_conf is not None
    bname = str(backend_conf if is_conf else backend_des).strip()
    if not is_conf:
        group.unconfirmed_conditions.append(
            UnconfirmedCondition(
                expr="attn_backend",
                path=adapter.attention_registry_paths[0],
                line=1,
                symbol="ATTENTION_BACKENDS",
                category="attention_backend",
                reason="Attention backend was provided as desired (unconfirmed) only.",
                desired_value=repr(bname),
            )
        )

    matches = backends.get(bname)
    if not matches:
        low = bname.lower()
        for k, v in backends.items():
            if k.lower() == low:
                matches = v
                bname = k
                break

    if not matches:
        hints = _backend_name_hints(graph, backends, bname, ast_cache)
        if hints:
            group.notes.append(
                f"Registered --attn-backend names whose factories contain `return {bname}(...)`: "
                + ", ".join(hints)
            )
        unresolved.append(
            UnresolvedItem(
                kind="dynamic_registry",
                path=adapter.attention_registry_paths[0],
                line=1,
                reason=(
                    f"Attention backend `{bname}` not found in static `@register_attention_backend` registry "
                    f"(found {len(backends)} registered backends)."
                ),
            )
        )
        return group, unresolved

    base_state = "selected" if is_conf else "candidate"
    for entry in matches:
        factory_entry = FocusEntry(
            path=entry.path,
            line=entry.line,
            symbol=entry.func_name,
            relation="attention_factory",
            status=base_state,
            confidence=("input_inferred" if is_conf else "unconfirmed"),
            condition=f"attn_backend == {bname!r}",
            detail=f"Registered via @register_attention_backend({bname!r})",
            via=f"@register_attention_backend({bname!r})",
            tier=0,
            chain=(
                f"@register_attention_backend({bname!r})",
                f"{entry.path}:{entry.line}::{entry.func_name}",
            ),
            rev=rev,
            desired_match=(not is_conf),
        )
        if is_conf:
            group.selected.append(factory_entry)
        else:
            group.candidates.append(factory_entry)

        tree = parse_module_ast(graph, entry.path, ast_cache)
        if tree is None:
            continue
        fn = find_function_ast(tree, entry.func_name)
        if fn is None:
            continue

        evaluator = adapter.make_evaluator(
            graph, entry.path, confirmed_exprs, desired_exprs
        )
        events, ucs = evaluator.analyze_function(
            fn, entry.func_name, base_state=base_state
        )
        group.unconfirmed_conditions.extend(ucs)

        seen_backends: set[tuple[str, str, str]] = set()

        def _emit_backend(
            cid: str,
            st: str,
            cond_text: str,
            excl_by: str,
            expr_name: str,
            via_str: str,
            ret_line: int,
            des_match: bool,
        ) -> None:
            cnode = graph.classes[cid]
            if st == "folded":
                group.folded_branches.append(
                    FoldedBranch(
                        path=cnode.path,
                        line=cnode.decl.lineno,
                        symbol=cnode.decl.name,
                        condition=cond_text,
                        excluded_by=excl_by,
                        detail=f"Returned at {entry.path}:{ret_line} ({via_str})",
                        rev=rev,
                    )
                )
                return
            bkey = (cnode.path, cnode.decl.name, st)
            if bkey in seen_backends:
                return
            seen_backends.add(bkey)
            b_entry = FocusEntry(
                path=cnode.path,
                line=cnode.decl.lineno,
                symbol=cnode.decl.name,
                relation="attention_backend",
                status=st,
                confidence=("input_inferred" if st == "selected" else "unconfirmed"),
                condition=cond_text,
                detail=f"Constructed at {entry.path}:{ret_line} via `{expr_name}`",
                via=via_str,
                tier=0,
                chain=(
                    f"@register_attention_backend({bname!r})",
                    f"{entry.path}:{entry.line}::{entry.func_name}",
                    f"{entry.path}:{ret_line} -> {cnode.path}:{cnode.decl.lineno}::{cnode.decl.name}",
                ),
                rev=rev,
                desired_match=des_match,
            )
            if st == "selected":
                group.selected.append(b_entry)
            else:
                group.candidates.append(b_entry)

        for ev in events:
            if ev.kind == "assert_failed":
                cond_prefix = (
                    f"Under branch `{join_conds(ev.path_conds)}`: "
                    if ev.path_conds
                    else ""
                )
                scope_msg = (
                    "that branch is unreachable."
                    if ev.path_conds
                    else "subsequent backend construction is unreachable."
                )
                group.notes.append(
                    f"{cond_prefix}Precondition failed at `{entry.path}:{ev.lineno}` (`assert {ev.expr}` is False); {scope_msg}"
                )
                continue
            if ev.kind not in ("return_call", "return_ref"):
                continue

            cond_text = join_conds(ev.path_conds)
            # Trace simple local assignment `backend = ...; return backend`
            eff_node = (
                ev.resolved_assign_node
                if (ev.kind == "return_ref" and ev.resolved_assign_node is not None)
                else ev.node
            )
            eff_imps = (
                ev.resolved_assign_imports
                if (ev.kind == "return_ref" and ev.resolved_assign_node is not None)
                else ev.local_imports
            )
            eff_line = (
                ev.resolved_assign_line
                if (ev.kind == "return_ref" and ev.resolved_assign_node is not None)
                else ev.lineno
            )

            if isinstance(eff_node, ast.Call):
                # Case 1: Direct constructor or helper factory call `Callee(...)`
                if isinstance(eff_node.func, (ast.Name, ast.Attribute)):
                    callee_expr = ast.unparse(eff_node.func)
                    syms = graph.resolve_name_in_module(
                        entry.path, callee_expr, extra_imports=eff_imps
                    )
                    cls_syms = [s for s in syms if s in graph.classes]
                    fn_syms = [s for s in syms if s in graph.functions]
                    if cls_syms:
                        for cid in cls_syms:
                            _emit_backend(
                                cid,
                                ev.state,
                                cond_text,
                                ev.excluded_by,
                                callee_expr,
                                f"`{entry.path}:{eff_line}`",
                                eff_line,
                                ev.desired_match,
                            )
                        continue
                    if fn_syms:
                        # 1-hop evaluation of helper factory function (e.g. create_deepseek_v4_attn_backend)
                        any_hit = False
                        for fid in fn_syms:
                            sub_hits, sub_ucs, sub_unres = _eval_helper_factory_returns(
                                graph,
                                adapter,
                                fid,
                                {},
                                confirmed_exprs,
                                desired_exprs,
                                ast_cache,
                                ev.state,
                                ev.path_conds,
                                ev.excluded_by,
                                entry.path,
                                eff_line,
                                callee_expr,
                            )
                            group.unconfirmed_conditions.extend(sub_ucs)
                            unresolved.extend(sub_unres)
                            for cid, sst, scond, sexcl, sexpr, svia, sdes in sub_hits:
                                any_hit = True
                                _emit_backend(
                                    cid, sst, scond, sexcl, sexpr, svia, eff_line, sdes
                                )
                        if any_hit:
                            continue
                # Case 2: Higher-order wrapper call `wrapper(ArgCls)(...)` (e.g. flashinfer_backend_cls)
                elif isinstance(eff_node.func, ast.Call):
                    wrapper_expr = ast.unparse(eff_node.func.func)
                    wrapper_syms = [
                        s
                        for s in graph.resolve_name_in_module(
                            entry.path, wrapper_expr, extra_imports=eff_imps
                        )
                        if s in graph.functions
                    ]
                    resolved_via_wrapper = False
                    if wrapper_syms:
                        for wfid in wrapper_syms:
                            wfnode = graph.functions[wfid]
                            wtree = parse_module_ast(graph, wfnode.path, ast_cache)
                            wfn = (
                                find_function_ast(wtree, wfnode.decl.name)
                                if wtree
                                else None
                            )
                            arg_map: dict[
                                str, tuple[ast.AST, tuple[ImportFact, ...], int]
                            ] = {}
                            if wfn is not None:
                                params = [a.arg for a in wfn.args.args]
                                for pname, aval in zip(params, eff_node.func.args):
                                    arg_map[pname] = (aval, eff_imps, eff_line)
                                for kw in eff_node.func.keywords:
                                    if kw.arg:
                                        arg_map[kw.arg] = (kw.value, eff_imps, eff_line)
                            sub_hits, sub_ucs, sub_unres = _eval_helper_factory_returns(
                                graph,
                                adapter,
                                wfid,
                                arg_map,
                                confirmed_exprs,
                                desired_exprs,
                                ast_cache,
                                ev.state,
                                ev.path_conds,
                                ev.excluded_by,
                                entry.path,
                                eff_line,
                                wrapper_expr,
                            )
                            group.unconfirmed_conditions.extend(sub_ucs)
                            unresolved.extend(sub_unres)
                            for cid, sst, scond, sexcl, sexpr, svia, sdes in sub_hits:
                                resolved_via_wrapper = True
                                _emit_backend(
                                    cid, sst, scond, sexcl, sexpr, svia, eff_line, sdes
                                )
                    if resolved_via_wrapper:
                        continue
                    # Opaque wrapper: CANNOT prove identity -> conservatively mark wrapped class candidate + unresolved
                    for arg in eff_node.func.args:
                        if isinstance(arg, (ast.Name, ast.Attribute)):
                            aexpr = ast.unparse(arg)
                            for cid in graph.resolve_name_in_module(
                                entry.path, aexpr, extra_imports=eff_imps
                            ):
                                if cid in graph.classes:
                                    cand_state = (
                                        "folded"
                                        if ev.state == "folded"
                                        else "candidate"
                                    )
                                    _emit_backend(
                                        cid,
                                        cand_state,
                                        cond_text,
                                        ev.excluded_by,
                                        aexpr,
                                        f"`{entry.path}:{eff_line}`, opaque wrap=`{wrapper_expr}`",
                                        eff_line,
                                        ev.desired_match,
                                    )
                    if ev.state != "folded":
                        unresolved.append(
                            UnresolvedItem(
                                kind="dynamic_dispatch",
                                path=entry.path,
                                line=eff_line,
                                reason=(
                                    f"Wrapper `{wrapper_expr}` cannot be statically proven to be the identity function; "
                                    "wrapped backend class remains a candidate."
                                ),
                                raw_expr=ev.expr,
                            )
                        )
                    continue

            # Direct returned class reference or unresolvable return (never silently drop non-folded return!)
            if isinstance(eff_node, (ast.Name, ast.Attribute)):
                rexpr = ast.unparse(eff_node)
                cls_syms = [
                    s
                    for s in graph.resolve_name_in_module(
                        entry.path, rexpr, extra_imports=eff_imps
                    )
                    if s in graph.classes
                ]
                if cls_syms:
                    for cid in cls_syms:
                        _emit_backend(
                            cid,
                            ev.state,
                            cond_text,
                            ev.excluded_by,
                            rexpr,
                            f"`{entry.path}:{eff_line}`",
                            eff_line,
                            ev.desired_match,
                        )
                    continue

            if ev.state != "folded":
                unresolved.append(
                    UnresolvedItem(
                        kind="dynamic_dispatch",
                        path=entry.path,
                        line=ev.lineno,
                        reason=f"Returned attention backend expression `{ev.expr}` could not be resolved to a static class.",
                        raw_expr=ev.expr,
                    )
                )

    group.candidates.sort(key=lambda e: (0 if e.desired_match else 1, e.path, e.line))
    return group, unresolved
