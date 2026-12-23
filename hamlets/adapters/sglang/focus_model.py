"""SGLang model architecture Focus group analyzer (EntryClass -> MRO -> __init__ tree)."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Any

from hamlets.core.ast_support import (
    extract_super_init_kwarg_classes,
    find_function_ast,
    parse_module_ast,
    resolve_alias_in_module,
    resolve_class_attr_on_mro,
)
from hamlets.core.eval import TriStateEvaluator, join_conds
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


def _analyze_model_group(
    graph: SnapshotGraph,
    adapter: SGLangAdapter | None,
    confirmed: dict[str, Any],
    desired: dict[str, Any],
    confirmed_exprs: dict[str, Any],
    desired_exprs: dict[str, Any],
    model_config_arch_candidates: list[str],
    ast_cache: dict[str, ast.Module],
    rev: str,
) -> tuple[FocusGroup, list[UnresolvedItem]]:
    group = FocusGroup(name="model", title="Model Entry & Shared Reuse")
    unresolved: list[UnresolvedItem] = []

    arch_confirmed = confirmed.get("arch")
    arch_desired = desired.get("arch")

    if not arch_confirmed and not arch_desired and not model_config_arch_candidates:
        group.unconfirmed_conditions.append(
            UnconfirmedCondition(
                expr="arch",
                path="",
                line=0,
                symbol="ModelRegistry",
                category="model_arch",
                reason="No `--arch` or `--model-config` provided; model entry remains unconfirmed.",
            )
        )
        return group, unresolved

    query_archs: list[tuple[str, bool]] = []
    if arch_confirmed:
        query_archs.append((str(arch_confirmed), True))
    elif model_config_arch_candidates:
        for a in model_config_arch_candidates:
            query_archs.append((a, False))
    elif arch_desired:
        query_archs.append((str(arch_desired), False))
        group.unconfirmed_conditions.append(
            UnconfirmedCondition(
                expr="arch",
                path="",
                line=0,
                symbol="ModelRegistry",
                category="model_arch",
                reason="Architecture was provided as desired (unconfirmed) only.",
                desired_value=repr(arch_desired),
            )
        )

    seen_selected: set[tuple[str, str, str]] = set()
    seen_shared: set[tuple[str, str, str]] = set()
    seen_alias: set[tuple[str, str]] = set()
    seen_excl: set[tuple[str, str]] = set()
    seen_unconf_model: set[tuple[str, str, int]] = set()
    expanded_classes: set[tuple[str, str, str, tuple[str, ...]]] = set()

    def _is_model_path(rel_path: str) -> bool:
        if adapter is None:
            return True
        return (
            any(rel_path.startswith(d.rstrip("/") + "/") for d in adapter.model_dirs)
            or "/models/" in rel_path
        )

    def _expand_class(
        cid: str,
        entry_status: str,
        chain: tuple[str, ...],
        depth: int,
        *,
        concrete_cid: str | None = None,
        parent_conds: tuple[str, ...] = (),
    ) -> None:
        eff_concrete = concrete_cid or cid
        if depth > 5:
            cnode_lim = graph.classes.get(cid)
            if cnode_lim:
                unresolved.append(
                    UnresolvedItem(
                        kind="depth_limit",
                        path=cnode_lim.path,
                        line=cnode_lim.decl.lineno,
                        reason=f"Stopped model expansion at depth {depth} for `{cnode_lim.decl.name}`.",
                    )
                )
            return
        visit_key = (cid, eff_concrete, entry_status, parent_conds)
        if visit_key in expanded_classes:
            return
        cnode = graph.classes.get(cid)
        if not cnode:
            return
        expanded_classes.add(visit_key)

        bases = graph.get_direct_bases(cid)
        bodies = graph.snapshot.get_bodies({cnode.path})
        bf = bodies.get(cnode.path)
        scope_map = (
            {(sc.owner_class, sc.owner_func): sc for sc in bf.scopes} if bf else {}
        )
        init_method = graph.class_defines_method(cid, "__init__")
        init_scope = scope_map.get((cnode.decl.name, "__init__"))
        mod_tree = parse_module_ast(graph, cnode.path, ast_cache)

        # Concrete receiver C3 MRO for accurate diamond super() resolution
        receiver_mro = graph.get_mro(eff_concrete)
        cid_pos = receiver_mro.index(cid) if cid in receiver_mro else 0

        if bases:
            if init_method is None:
                for anc_cid in receiver_mro[cid_pos + 1 :]:
                    anc_m = graph.class_defines_method(anc_cid, "__init__")
                    if anc_m is not None:
                        anc_node = graph.classes[anc_cid]
                        skey = (
                            anc_node.path,
                            f"{anc_node.decl.name}.__init__",
                            "inherits_unmodified_init",
                        )
                        if skey not in seen_shared:
                            seen_shared.add(skey)
                            group.shared_dependencies.append(
                                FocusEntry(
                                    path=anc_node.path,
                                    line=anc_m.lineno,
                                    symbol=f"{anc_node.decl.name}.__init__",
                                    relation="inherits_unmodified_init",
                                    status="shared_dependency",
                                    confidence="fact",
                                    condition=join_conds(parent_conds),
                                    detail=(
                                        f"{cnode.decl.name} does not define __init__; inherits "
                                        f"{anc_node.path}:{anc_m.lineno}::{anc_node.decl.name}.__init__ unmodified"
                                    ),
                                    via=f"`{cnode.path}:{cnode.decl.lineno}::{cnode.decl.name}`",
                                    tier=1,
                                    chain=(
                                        *chain,
                                        f"{cnode.decl.name} inherits __init__ -> {anc_node.decl.name}.__init__",
                                    ),
                                    rev=rev,
                                )
                            )
                        _expand_class(
                            anc_cid,
                            entry_status,
                            (*chain, f"inherits {anc_node.decl.name}"),
                            depth + 1,
                            concrete_cid=eff_concrete,
                            parent_conds=parent_conds,
                        )
                        break

            raw_kwarg_classes = extract_super_init_kwarg_classes(
                mod_tree, cnode.decl.name
            )
            default_param_map = (
                dict(init_method.default_class_args) if init_method else {}
            )
            resolved_kwarg_classes: list[tuple[str, str, int, tuple[str, ...]]] = []
            for kname, kexpr, kline in raw_kwarg_classes:
                t_cids = tuple(
                    tc
                    for tc in graph.resolve_name_in_module(cnode.path, kexpr)
                    if tc in graph.classes
                )
                eff_expr = kexpr
                if not t_cids and kexpr in default_param_map:
                    eff_expr = default_param_map[kexpr]
                    t_cids = tuple(
                        tc
                        for tc in graph.resolve_name_in_module(cnode.path, eff_expr)
                        if tc in graph.classes
                    )
                if t_cids:
                    resolved_kwarg_classes.append((kname, eff_expr, kline, t_cids))
            kwarg_summary = ", ".join(
                f"{k}={v}" for k, v, _, _ in resolved_kwarg_classes
            )

            # Resolve super().__init__() along concrete receiver MRO strictly after anchor/cid
            if init_scope:
                for sc in init_scope.super_calls:
                    if sc.method_name != "__init__":
                        continue
                    start_idx = cid_pos + 1
                    if sc.anchor_expr:
                        anchors = graph.resolve_name_in_module(
                            cnode.path, sc.anchor_expr
                        )
                        for a in anchors:
                            if a in receiver_mro:
                                start_idx = receiver_mro.index(a) + 1
                                break
                    for anc_cid in receiver_mro[start_idx:]:
                        anc_m = graph.class_defines_method(anc_cid, "__init__")
                        if anc_m is not None:
                            anc_node = graph.classes[anc_cid]
                            skey = (
                                anc_node.path,
                                f"{anc_node.decl.name}.__init__",
                                "inherits_super_init",
                            )
                            if skey not in seen_shared:
                                seen_shared.add(skey)
                                ov_note = (
                                    f"; overrides: {kwarg_summary}"
                                    if kwarg_summary
                                    else ""
                                )
                                group.shared_dependencies.append(
                                    FocusEntry(
                                        path=anc_node.path,
                                        line=anc_m.lineno,
                                        symbol=f"{anc_node.decl.name}.__init__",
                                        relation="inherits_super_init",
                                        status="shared_dependency",
                                        confidence="fact",
                                        condition=join_conds(parent_conds),
                                        detail=(
                                            f"Reused via super().__init__() from "
                                            f"{cnode.path}:{sc.lineno}::{cnode.decl.name}.__init__{ov_note}"
                                        ),
                                        via=f"`{cnode.path}:{sc.lineno}` (`super().__init__`{ov_note})",
                                        tier=1,
                                        chain=(
                                            *chain,
                                            f"{cnode.decl.name}.__init__ -> super().__init__() -> {anc_node.decl.name}.__init__",
                                        ),
                                        rev=rev,
                                    )
                                )
                            break

            # Expand class-valued kwargs passed into super().__init__
            for kname, kexpr, kline, targets in resolved_kwarg_classes:
                for tc in targets:
                    tnode = graph.classes.get(tc)
                    if not tnode:
                        continue
                    tkey = (tnode.path, tnode.decl.name, "kwarg_layer_override")
                    if tkey not in seen_selected:
                        seen_selected.add(tkey)
                        bucket = (
                            group.selected
                            if entry_status == "selected"
                            else group.candidates
                        )
                        bucket.append(
                            FocusEntry(
                                path=tnode.path,
                                line=tnode.decl.lineno,
                                symbol=tnode.decl.name,
                                relation="kwarg_layer_override",
                                status=entry_status,
                                confidence="fact"
                                if entry_status == "selected"
                                else "unconfirmed",
                                condition=join_conds(parent_conds),
                                detail=f"Passed as `{kname}={kexpr}` at {cnode.path}:{kline} in {cnode.decl.name}.__init__",
                                via=f"`{cnode.path}:{kline}` (`{kname}={kexpr}`)",
                                tier=1,
                                chain=(
                                    *chain,
                                    f"{cnode.decl.name}.__init__({kname}={tnode.decl.name})",
                                ),
                                rev=rev,
                            )
                        )
                    _expand_class(
                        tc,
                        entry_status,
                        (*chain, f"{kname}={tnode.decl.name}"),
                        depth + 1,
                        parent_conds=parent_conds,
                    )

            # Check method overrides: distinguish super(), explicit Base.m(self, ...), and no static delegation
            defined_names = {m.name for m in cnode.decl.methods}
            for mdecl in cnode.decl.methods:
                if mdecl.name == "__init__":
                    continue
                mscope = scope_map.get(
                    (cnode.decl.name, mdecl.symbol_key)
                ) or scope_map.get((cnode.decl.name, mdecl.name))
                calls_super_same = bool(
                    mscope
                    and any(sc.method_name == mdecl.name for sc in mscope.super_calls)
                )
                for anc_cid in receiver_mro[cid_pos + 1 :]:
                    anc_m = graph.class_defines_method(anc_cid, mdecl.name)
                    if anc_m is None:
                        continue
                    anc_node = graph.classes[anc_cid]
                    # Check explicit delegation `Base.method(self, ...)`
                    direct_base_call = False
                    if mscope and not calls_super_same:
                        for cl in mscope.calls:
                            if (
                                cl.callee_kind == "attr"
                                and cl.attr_name == mdecl.name
                                and cl.receiver_expr
                            ):
                                if anc_cid in graph.resolve_name_in_module(
                                    cnode.path, cl.receiver_expr
                                ):
                                    direct_base_call = True
                                    break
                    if calls_super_same or direct_base_call:
                        rel_name = (
                            "inherits_super_method"
                            if calls_super_same
                            else "delegates_to_base"
                        )
                        skey = (
                            anc_node.path,
                            f"{anc_node.decl.name}.{mdecl.name}",
                            rel_name,
                        )
                        if skey not in seen_shared:
                            seen_shared.add(skey)
                            how = (
                                f"super().{mdecl.name}()"
                                if calls_super_same
                                else f"{anc_node.decl.name}.{mdecl.name}(self, ...)"
                            )
                            group.shared_dependencies.append(
                                FocusEntry(
                                    path=anc_node.path,
                                    line=anc_m.lineno,
                                    symbol=f"{anc_node.decl.name}.{mdecl.name}",
                                    relation=rel_name,
                                    status="shared_dependency",
                                    confidence="fact",
                                    condition=join_conds(parent_conds),
                                    detail=f"Reused via `{how}` from {cnode.path}:{mdecl.lineno}::{cnode.decl.name}.{mdecl.name}",
                                    via=f"`{cnode.path}:{mdecl.lineno}` (`{how}`)",
                                    tier=1,
                                    chain=(
                                        *chain,
                                        f"{cnode.decl.name}.{mdecl.name} -> {how}",
                                    ),
                                    rev=rev,
                                )
                            )
                    else:
                        ekey = (anc_node.path, f"{anc_node.decl.name}.{mdecl.name}")
                        if ekey not in seen_excl:
                            seen_excl.add(ekey)
                            group.excluded_overrides.append(
                                FocusEntry(
                                    path=anc_node.path,
                                    line=anc_m.lineno,
                                    symbol=f"{anc_node.decl.name}.{mdecl.name}",
                                    relation="overrides_without_super",
                                    status="excluded_override",
                                    confidence="static_only",
                                    condition=join_conds(parent_conds),
                                    detail=(
                                        f"Overridden by {cnode.path}:{mdecl.lineno}::{cnode.decl.name}.{mdecl.name} "
                                        "(no static super() or direct base delegation found)."
                                    ),
                                    via=f"`{cnode.path}:{mdecl.lineno}::{cnode.decl.name}.{mdecl.name}`",
                                    tier=0,
                                    chain=(
                                        *chain,
                                        f"{cnode.decl.name}.{mdecl.name} overrides {anc_node.decl.name}.{mdecl.name}",
                                    ),
                                    rev=rev,
                                )
                            )
                    break

            for key_method in ("forward", "load_weights"):
                if key_method in defined_names:
                    continue
                for anc_cid in receiver_mro[cid_pos + 1 :]:
                    anc_m = graph.class_defines_method(anc_cid, key_method)
                    if anc_m is None:
                        continue
                    anc_node = graph.classes[anc_cid]
                    skey = (
                        anc_node.path,
                        f"{anc_node.decl.name}.{key_method}",
                        "inherits_unmodified",
                    )
                    if skey not in seen_shared:
                        seen_shared.add(skey)
                        group.shared_dependencies.append(
                            FocusEntry(
                                path=anc_node.path,
                                line=anc_m.lineno,
                                symbol=f"{anc_node.decl.name}.{key_method}",
                                relation="inherits_unmodified",
                                status="shared_dependency",
                                confidence="fact",
                                condition=join_conds(parent_conds),
                                detail=(
                                    f"{cnode.decl.name} does not override `{key_method}`; "
                                    f"inherits {anc_node.path}:{anc_m.lineno}::{anc_node.decl.name}.{key_method} unmodified"
                                ),
                                via=f"`{cnode.path}:{cnode.decl.lineno}::{cnode.decl.name}`",
                                tier=1,
                                chain=(
                                    *chain,
                                    f"{cnode.decl.name}.{key_method} -> inherits {anc_node.decl.name}.{key_method}",
                                ),
                                rev=rev,
                            )
                        )
                    break

        # 2. Lossless AST TriState evaluation of `__init__` submodule & class-attr constructions
        pending_children: list[tuple[str, str, tuple[str, ...], tuple[str, ...]]] = []

        def _record_constructed_class(
            tc: str,
            owner_path: str,
            rhs_expr: str,
            use_line: int,
            attr_label: str,
            alias_info: tuple[str, int, str] | None,
            is_backbone: bool,
            ev_state: str,
            ev_conds: tuple[str, ...],
            ev_excl: str,
            ev_des: bool,
        ) -> None:
            tnode = graph.classes.get(tc)
            if not tnode:
                return
            if alias_info is not None:
                al_rel, al_line, _orig_name = alias_info
                akey = (owner_path, f"{rhs_expr}->{tc}")
                if akey not in seen_alias:
                    seen_alias.add(akey)
                    group.aliases.append(
                        FocusEntry(
                            path=owner_path,
                            line=al_line,
                            symbol=f"{rhs_expr} -> {tnode.decl.name}",
                            relation=al_rel,
                            status="alias",
                            confidence="fact",
                            detail=(
                                f"`{rhs_expr}` is an alias of `{tnode.path}:{tnode.decl.lineno}::{tnode.decl.name}` "
                                f"(used by {cnode.decl.name}.__init__ at {cnode.path}:{use_line})"
                            ),
                            via=f"`{cnode.path}:{use_line}` (`{attr_label}`)",
                            tier=0,
                            chain=(
                                *chain,
                                f"alias {rhs_expr} -> {tnode.path}::{tnode.decl.name}",
                            ),
                            rev=rev,
                        )
                    )

            if not _is_model_path(tnode.path):
                return

            cond_text = join_conds(ev_conds)
            if ev_state == "folded":
                group.folded_branches.append(
                    FoldedBranch(
                        path=tnode.path,
                        line=tnode.decl.lineno,
                        symbol=tnode.decl.name,
                        condition=cond_text,
                        excluded_by=ev_excl,
                        detail=f"Guarded construction `{attr_label}` at {cnode.path}:{use_line}",
                        rev=rev,
                    )
                )
                return

            eff_status = (
                "candidate"
                if (ev_state == "candidate" or entry_status == "candidate")
                else "selected"
            )
            eff_conf = "unconfirmed" if eff_status == "candidate" else "fact"
            eff_tier = (
                0
                if eff_status == "candidate"
                else (1 if (is_backbone or depth <= 1) else 2)
            )
            via_coord = f"`{cnode.path}:{use_line}` (`{attr_label}`)" + (
                f", alias `{rhs_expr}`" if alias_info else ""
            )

            def _fmt_init_step(
                owner_name: str, label: str, rhs: str, tgt_name: str
            ) -> str:
                base_lbl = label.strip()
                if base_lbl == tgt_name or base_lbl.startswith(f"{tgt_name}("):
                    return f"{owner_name}.__init__ -> {base_lbl}"
                if rhs and rhs != tgt_name and rhs not in base_lbl:
                    return f"{owner_name}.__init__ -> {base_lbl} ({rhs} -> {tgt_name})"
                return f"{owner_name}.__init__ -> {base_lbl} ({tgt_name})"

            def _is_cross_model_shared(
                target_path: str, current_path: str
            ) -> tuple[bool, int]:
                if target_path == current_path:
                    return False, 0
                tmod = graph.path_to_mod.get(target_path, "")
                importers = {
                    p
                    for p in (
                        graph.reverse_module_importers.get(tmod, set())
                        if tmod
                        else set()
                    )
                    if p != target_path and _is_model_path(p)
                }
                # Cross-model shared if target file defines its own EntryClass, belongs to another
                # model's MRO base file (e.g. base_m.py), or is imported by >= 2 distinct model files.
                tdecl = graph.snapshot.get_decl(target_path)
                defines_own_entry = any(
                    tb.name == "EntryClass" for tb in tdecl.top_bindings
                )
                is_inherited_base_file = any(
                    anc.split("::", 1)[0] == target_path
                    for cid_seen, _, _, _ in expanded_classes
                    for anc in graph.get_mro(cid_seen)[1:]
                )
                if defines_own_entry or is_inherited_base_file:
                    return True, max(2, len(importers) + 1)
                return len(importers) >= 2, len(importers)

            if tnode.path == cnode.path or is_backbone:
                tkey = (
                    tnode.path,
                    tnode.decl.name,
                    f"constructs_submodule:{eff_status}",
                )
                if tkey not in seen_selected:
                    seen_selected.add(tkey)
                    bucket = (
                        group.selected if eff_status == "selected" else group.candidates
                    )
                    via_alias = f" via alias `{rhs_expr}`" if alias_info else ""
                    bucket.append(
                        FocusEntry(
                            path=tnode.path,
                            line=tnode.decl.lineno,
                            symbol=tnode.decl.name,
                            relation="constructs_submodule",
                            status=eff_status,
                            confidence=eff_conf,
                            condition=cond_text,
                            detail=f"Constructed via `{attr_label}` at {cnode.path}:{use_line}{via_alias}",
                            via=via_coord,
                            tier=eff_tier,
                            chain=(
                                *chain,
                                *(
                                    (
                                        f"alias {rhs_expr} -> {tnode.path}::{tnode.decl.name}",
                                    )
                                    if alias_info
                                    else ()
                                ),
                                _fmt_init_step(
                                    cnode.decl.name,
                                    attr_label,
                                    rhs_expr,
                                    tnode.decl.name,
                                ),
                            ),
                            rev=rev,
                            desired_match=ev_des,
                        )
                    )
                pending_children.append(
                    (
                        tc,
                        eff_status,
                        (*chain, f"{attr_label}:{tnode.decl.name}"),
                        ev_conds,
                    )
                )
            else:
                is_shared_mod, n_model_importers = _is_cross_model_shared(
                    tnode.path, cnode.path
                )
                rel_name = (
                    "shared_submodule" if is_shared_mod else "constructs_submodule"
                )
                skey = (tnode.path, tnode.decl.name, f"{rel_name}:{eff_status}")
                if skey not in seen_shared:
                    seen_shared.add(skey)
                    via_alias = f" via alias `{rhs_expr}`" if alias_info else ""
                    shared_note = (
                        f" (shared across {n_model_importers} model modules)"
                        if is_shared_mod
                        else ""
                    )
                    if eff_status == "candidate":
                        target_bucket = group.candidates
                        st_val = "candidate"
                    elif is_shared_mod:
                        target_bucket = group.shared_dependencies
                        st_val = "shared_dependency"
                    else:
                        target_bucket = group.selected
                        st_val = "selected"
                    target_bucket.append(
                        FocusEntry(
                            path=tnode.path,
                            line=tnode.decl.lineno,
                            symbol=tnode.decl.name,
                            relation=rel_name,
                            status=st_val,
                            confidence=eff_conf,
                            condition=cond_text,
                            detail=f"Constructed via `{attr_label}` at {cnode.path}:{use_line}{via_alias}{shared_note}",
                            via=via_coord,
                            tier=(
                                0
                                if eff_status == "candidate"
                                else (1 if depth <= 1 else 2)
                            ),
                            chain=(
                                *chain,
                                _fmt_init_step(
                                    cnode.decl.name,
                                    attr_label,
                                    rhs_expr,
                                    tnode.decl.name,
                                ),
                            ),
                            rev=rev,
                            desired_match=ev_des,
                        )
                    )

        init_fn_ast = (
            find_function_ast(mod_tree, "__init__", class_name=cnode.decl.name)
            if mod_tree
            else None
        )
        if init_fn_ast is not None:
            init_eval = (
                adapter.make_evaluator(
                    graph, cnode.path, confirmed_exprs, desired_exprs
                )
                if adapter is not None
                else TriStateEvaluator(
                    graph, cnode.path, confirmed_exprs, desired_exprs
                )
            )
            init_events, init_ucs = init_eval.analyze_function(
                init_fn_ast,
                f"{cnode.decl.name}.__init__",
                base_state=entry_status,
                initial_conds=parent_conds,
                collect_init_sites=True,
            )
            # Only surface model unconfirmed conditions that actually govern a discovered model submodule/layer
            relevant_cond_tokens: set[str] = set()
            for ev in init_events:
                if ev.kind == "self_attr_assign" and isinstance(ev.node, ast.Call):
                    attr_name = ev.target_attr
                    is_backbone_attr = attr_name in (
                        "model",
                        "language_model",
                        "backbone",
                        "transformer",
                        "self_attn",
                        "layers",
                    )
                    callee_expr = ast.unparse(ev.node.func)
                    if callee_expr.startswith("self.") and "." not in callee_expr[5:]:
                        cls_attr = callee_expr[5:]
                        for (
                            tc,
                            owner_path,
                            raw_val,
                            _decl_ln,
                        ) in resolve_class_attr_on_mro(graph, eff_concrete, cls_attr):
                            if _is_model_path(graph.classes[tc].path):
                                relevant_cond_tokens.update(ev.path_conds)
                            al = resolve_alias_in_module(graph, owner_path, raw_val)
                            _record_constructed_class(
                                tc,
                                owner_path,
                                raw_val,
                                ev.lineno,
                                f"self.{attr_name} = self.{cls_attr}(...)",
                                al,
                                is_backbone_attr,
                                ev.state,
                                ev.path_conds,
                                ev.excluded_by,
                                ev.desired_match,
                            )
                    else:
                        al = resolve_alias_in_module(graph, cnode.path, callee_expr)
                        for tc in graph.resolve_name_in_module(
                            cnode.path, callee_expr, extra_imports=ev.local_imports
                        ):
                            if tc in graph.classes:
                                if _is_model_path(graph.classes[tc].path):
                                    relevant_cond_tokens.update(ev.path_conds)
                                _record_constructed_class(
                                    tc,
                                    cnode.path,
                                    callee_expr,
                                    ev.lineno,
                                    f"self.{attr_name} = {callee_expr}(...)",
                                    al,
                                    is_backbone_attr,
                                    ev.state,
                                    ev.path_conds,
                                    ev.excluded_by,
                                    ev.desired_match,
                                )
                elif ev.kind == "self_attr_call":
                    cls_attr = ev.target_attr
                    if cls_attr in ("__init__", "forward", "load_weights"):
                        continue
                    for tc, owner_path, raw_val, _decl_ln in resolve_class_attr_on_mro(
                        graph, eff_concrete, cls_attr
                    ):
                        if _is_model_path(graph.classes[tc].path):
                            relevant_cond_tokens.update(ev.path_conds)
                        al = resolve_alias_in_module(graph, owner_path, raw_val)
                        _record_constructed_class(
                            tc,
                            owner_path,
                            raw_val,
                            ev.lineno,
                            f"self.{cls_attr}(...)",
                            al,
                            True,
                            ev.state,
                            ev.path_conds,
                            ev.excluded_by,
                            ev.desired_match,
                        )
            cond_blob = " ".join(relevant_cond_tokens)
            for uc in init_ucs:
                if uc.expr in cond_blob:
                    ukey = (uc.path, uc.expr, uc.line)
                    if ukey not in seen_unconf_model:
                        seen_unconf_model.add(ukey)
                        group.unconfirmed_conditions.append(uc)

        # Expand child classes breadth-first with inherited parent path conditions
        for child_tc, child_status, child_chain, child_conds in pending_children:
            _expand_class(
                child_tc, child_status, child_chain, depth + 1, parent_conds=child_conds
            )

    has_model_dir_files = bool(
        adapter is not None
        and any(adapter._is_direct_model_module(p) for p in graph.snapshot.path_to_sha)
    )
    if adapter is not None and not has_model_dir_files and query_archs:
        unresolved.append(
            UnresolvedItem(
                kind="adapter_drift",
                path=adapter.model_dirs[0],
                line=1,
                reason=f"Expected SGLang model directory `{adapter.model_dirs[0]}` has no modules in snapshot.",
            )
        )
        return group, unresolved

    for arch_name, is_conf in query_archs:
        entries = graph.arch_to_entries.get(arch_name, [])
        if not entries:
            if graph.registry_unresolved:
                for u in graph.registry_unresolved:
                    unresolved.append(u)
            else:
                unresolved.append(
                    UnresolvedItem(
                        kind="dynamic_registry",
                        path="",
                        line=0,
                        reason=f"Architecture `{arch_name}` was not found in static EntryClass model registrations.",
                    )
                )
            graph.ensure_all_indexed()
            non_reg = graph.class_by_short_name.get(arch_name, [])
            if non_reg:
                group.notes.append(
                    f"Unregistered class(es) named `{arch_name}` exist at {', '.join(non_reg[:3])}, "
                    "but none is registered via static EntryClass."
                )
            continue

        matched_reg_paths = {reg.reg_path for reg in entries}
        # Surface dynamic EntryClass rebindings in the same module even when a static EntryClass also exists
        for u in graph.registry_unresolved:
            if u.path in matched_reg_paths:
                unresolved.append(u)

        for reg in entries:
            cnode = graph.classes.get(reg.class_id)
            if not cnode:
                continue
            reg_is_conf = is_conf and not reg.is_conditional
            reg_status = "selected" if reg_is_conf else "candidate"
            reg_conf = "input_inferred" if reg_is_conf else "unconfirmed"
            ekey = (cnode.path, cnode.decl.name, "registry_entry")
            if ekey not in seen_selected:
                seen_selected.add(ekey)
                bucket = group.selected if reg_is_conf else group.candidates
                reexp = (
                    f" (registered in {reg.reg_path}:{reg.reg_line})"
                    if reg.reexported
                    else ""
                )
                cond_note = " (conditional EntryClass)" if reg.is_conditional else ""
                bucket.append(
                    FocusEntry(
                        path=cnode.path,
                        line=cnode.decl.lineno,
                        symbol=cnode.decl.name,
                        relation="registry_entry",
                        status=reg_status,
                        confidence=reg_conf,
                        condition=f"arch == {arch_name!r}",
                        detail=f"Matched static EntryClass at {reg.reg_path}:{reg.reg_line}{reexp}{cond_note}",
                        via=f"EntryClass @ `{reg.reg_path}:{reg.reg_line}`",
                        tier=0,
                        chain=(
                            f"EntryClass[{arch_name}] @ {reg.reg_path}:{reg.reg_line}",
                            f"{cnode.path}::{cnode.decl.name}",
                        ),
                        rev=rev,
                        desired_match=(not is_conf and arch_desired == arch_name),
                    )
                )
            _expand_class(
                reg.class_id,
                reg_status,
                (f"EntryClass[{arch_name}]", f"{cnode.path}::{cnode.decl.name}"),
                0,
            )

    return group, unresolved
