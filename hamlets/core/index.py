"""Single-file pure-AST extractor producing path-independent DeclSkeleton & BodyFacts.

Never imports or executes any target code.
"""

from __future__ import annotations

import ast
import re
from collections import deque

from hamlets.core.facts import (
    AliasFact,
    BaseRef,
    BodyFacts,
    CallFact,
    CallSite,
    ClassAttrDecl,
    ClassDecl,
    DeclSkeleton,
    DispatchBinding,
    DynamicFact,
    FuncDecl,
    GuardFact,
    GuardFrame,
    ImportFact,
    LocalTypeHint,
    MethodDecl,
    MethodRebind,
    ParamSpec,
    ScopeBodyFacts,
    SelfAttrWriteFact,
    SubmoduleBind,
    SuperCallFact,
    TopBindingFact,
    ValueRefFact,
)
from hamlets.core.graph_primitives import annotation_exprs, dotted_name

_IDENT_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")


def _clip(txt: str, max_len: int | None) -> str:
    return txt if max_len is None or len(txt) <= max_len else txt[: max_len - 3] + "..."


def safe_unparse(node: ast.AST, max_len: int | None = 120) -> str:
    nt = type(node)
    if nt is ast.Name:
        return _clip(node.id, max_len)
    if nt is ast.Constant:
        val = node.value
        if type(val) in (int, bool, str, type(None)):
            return _clip(repr(val), max_len)
    try:
        txt = ast.unparse(node)
    except (AttributeError, RecursionError, TypeError, ValueError):
        if max_len is None:
            return "*…" if isinstance(node, ast.Starred) else "…"
        txt = nt.__name__
    return _clip(txt, max_len)


def _decorator_start_lineno(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> int:
    lines = [node.lineno]
    for d in node.decorator_list:
        if hasattr(d, "lineno"):
            lines.append(d.lineno)
    return min(lines)


def _is_type_checking_test(test: ast.AST) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _extract_func_params_and_defaults(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    tuple[tuple[str, str], ...],
    tuple[ParamSpec, ...],
]:
    args = fn.args
    posonly = list(args.posonlyargs)
    regular = list(args.args)
    all_pos = posonly + regular
    anns = _extract_param_anns_only(fn)

    def_cls: list[tuple[str, str]] = []
    pdefs: list[tuple[str, str]] = []
    pspecs: list[ParamSpec] = []
    pos_def_map: dict[str, str] = {}
    if args.defaults:
        offset = len(all_pos) - len(args.defaults)
        for idx, dv in enumerate(args.defaults):
            pname = all_pos[offset + idx].arg
            pos_def_map[pname] = safe_unparse(dv, 40)
            dn = dotted_name(dv)
            if dn and dn.split(".")[-1][:1].isupper():
                def_cls.append((pname, dn))
    n_posonly = len(posonly)
    for idx, a in enumerate(all_pos):
        has_def = a.arg in pos_def_map
        drepr = pos_def_map.get(a.arg, "")
        pdefs.append((a.arg, drepr))
        pspecs.append(
            ParamSpec(
                name=a.arg,
                kind="posonly" if idx < n_posonly else "pos_or_kw",
                pos_index=idx,
                has_default=has_def,
                default_repr=drepr,
            )
        )
    if args.vararg:
        pspecs.append(ParamSpec(name=args.vararg.arg, kind="vararg"))
    for ka, dv in zip(args.kwonlyargs, args.kw_defaults):
        has_def = dv is not None
        drepr = safe_unparse(dv, 40) if dv is not None else ""
        pdefs.append((ka.arg, drepr))
        pspecs.append(
            ParamSpec(
                name=ka.arg,
                kind="kwonly",
                pos_index=None,
                has_default=has_def,
                default_repr=drepr,
            )
        )
        if dv is not None:
            dn = dotted_name(dv)
            if dn and dn.split(".")[-1][:1].isupper():
                def_cls.append((ka.arg, dn))
    if args.kwarg:
        pspecs.append(ParamSpec(name=args.kwarg.arg, kind="kwarg"))
    return anns, tuple(def_cls), tuple(pdefs), tuple(pspecs)


def _method_role_key(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, decs: tuple[str, ...]
) -> tuple[str, bool, bool, bool]:
    is_static = any(d == "staticmethod" or d.endswith(".staticmethod") for d in decs)
    is_cls = any(d == "classmethod" or d.endswith(".classmethod") for d in decs)
    is_prop = False
    for d in decs:
        if d == "property" or d.endswith(".property") or d.endswith("cached_property"):
            return f"{fn.name}#fget", is_static, is_cls, True
        if d == f"{fn.name}.setter":
            return f"{fn.name}#fset", is_static, is_cls, True
        if d == f"{fn.name}.deleter":
            return f"{fn.name}#fdel", is_static, is_cls, True
    return fn.name, is_static, is_cls, is_prop


def _assignment_end(st: ast.Assign | ast.AnnAssign, tgt: ast.expr) -> tuple[int, int]:
    return (
        st.end_lineno or st.lineno,
        st.end_col_offset if st.end_col_offset is not None else tgt.col_offset,
    )


def _extract_init_bindings(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    annotations: tuple[tuple[str, str], ...],
    default_cls_args: dict[str, str],
) -> tuple[list[SubmoduleBind], list[MethodRebind]]:
    submods: list[SubmoduleBind] = []
    rebinds: list[MethodRebind] = []
    param_anns: dict[str, list[tuple[str, bool, str]]] = {}
    receiver = (
        "cls"
        if fn.name == "setUpClass" and fn.args.args and fn.args.args[0].arg == "cls"
        else "self"
    )
    for name, expr in annotations:
        param_anns.setdefault(name, []).append((expr, False, ""))

    def _extract_elem_classes(expr_node: ast.AST) -> list[str]:
        found_list: list[str] = []
        if isinstance(expr_node, ast.Call):
            ed = dotted_name(expr_node.func)
            if ed:
                if ed in default_cls_args:
                    found_list.append(default_cls_args[ed])
                elif ed.split(".")[-1][:1].isupper():
                    found_list.append(ed)
        elif isinstance(expr_node, (ast.ListComp, ast.GeneratorExp)):
            found_list.extend(_extract_elem_classes(expr_node.elt))
        elif isinstance(expr_node, ast.DictComp):
            found_list.extend(_extract_elem_classes(expr_node.value))
        elif isinstance(expr_node, (ast.List, ast.Tuple)):
            for elt in expr_node.elts:
                found_list.extend(_extract_elem_classes(elt))
        elif isinstance(expr_node, ast.Dict):
            for v in expr_node.values:
                if v is not None:
                    found_list.extend(_extract_elem_classes(v))
        elif isinstance(expr_node, ast.Lambda):
            found_list.extend(_extract_elem_classes(expr_node.body))
        return list(dict.fromkeys(found_list))

    def _merge_local_cls(
        envs: list[dict[str, list[tuple[str, bool, str]]]],
    ) -> dict[str, list[tuple[str, bool, str]]]:
        merged: dict[str, list[tuple[str, bool, str]]] = {}
        for env in envs:
            for k, vals in env.items():
                if k not in merged:
                    merged[k] = list(vals)
                else:
                    merged[k] = list(dict.fromkeys(merged[k] + vals))
        return merged

    def _visit_init_stmts(
        stmts: list[ast.stmt],
        env: dict[str, list[tuple[str, bool, str]]],
    ) -> dict[str, list[tuple[str, bool, str]]]:
        cur = dict(env)

        def _extract_container_arg_classes(arg_node: ast.AST) -> list[str]:
            if isinstance(
                arg_node,
                (
                    ast.List,
                    ast.Tuple,
                    ast.ListComp,
                    ast.GeneratorExp,
                    ast.Dict,
                    ast.DictComp,
                ),
            ):
                return _extract_elem_classes(arg_node)
            if isinstance(arg_node, ast.Name) and arg_node.id in cur:
                return [c for c, ic, fc in cur[arg_node.id] if ic and not fc]
            return []

        for node in stmts:
            if isinstance(node, ast.Assign):
                val = node.value
                rhs_types: list[tuple[str, bool, str, str]] = []
                if isinstance(val, ast.Call):
                    dn = dotted_name(val.func)
                    if dn:
                        tail = dn.split(".")[-1]
                        # Cls.__new__(Cls) / object.__new__(Cls)
                        if dn.endswith(".__new__") and val.args:
                            a0 = dotted_name(val.args[0])
                            if a0:
                                rhs_types.append((a0, False, "new", ""))
                        elif dn in default_cls_args:
                            rhs_types.append((default_cls_args[dn], False, "ctor", ""))
                        elif tail[:1].isupper():
                            rhs_types.append((dn, False, "ctor", ""))
                            if tail in ("ModuleList", "Sequential", "ModuleDict"):
                                cont_clss: list[str] = []
                                for a in val.args:
                                    cont_clss.extend(_extract_container_arg_classes(a))
                                for kw in val.keywords:
                                    cont_clss.extend(
                                        _extract_container_arg_classes(kw.value)
                                    )
                                for cls_ex in dict.fromkeys(cont_clss):
                                    rhs_types.append((cls_ex, True, "container", ""))
                        else:
                            # Record adapter-gated factory candidates without hardcoding framework names.
                            found_clss: list[str] = []
                            for kw in val.keywords:
                                if not kw.arg:
                                    continue
                                klow = kw.arg.lower()
                                if klow == "layer_fn" and isinstance(
                                    kw.value, ast.Lambda
                                ):
                                    found_clss.extend(
                                        _extract_elem_classes(kw.value.body)
                                    )
                                elif any(
                                    tok in klow
                                    for tok in (
                                        "cls",
                                        "class",
                                        "type",
                                        "layer",
                                        "block",
                                        "module",
                                    )
                                ) and isinstance(kw.value, (ast.Name, ast.Attribute)):
                                    kd = dotted_name(kw.value)
                                    if kd:
                                        if kd in default_cls_args:
                                            found_clss.append(default_cls_args[kd])
                                        elif kd.split(".")[-1][:1].isupper():
                                            found_clss.append(kd)
                            for a in val.args:
                                if isinstance(a, ast.Lambda):
                                    found_clss.extend(_extract_elem_classes(a.body))
                                else:
                                    found_clss.extend(_extract_container_arg_classes(a))
                            for cls_ex in dict.fromkeys(found_clss):
                                rhs_types.append((cls_ex, True, "factory", tail))
                elif isinstance(
                    val, (ast.ListComp, ast.List, ast.Tuple, ast.Dict, ast.DictComp)
                ):
                    for cls_ex in _extract_elem_classes(val):
                        rhs_types.append((cls_ex, True, "ctor", ""))
                elif isinstance(val, ast.Name):
                    if val.id in cur:
                        for cls_ex, is_cont, fcallee in cur[val.id]:
                            rhs_types.append(
                                (
                                    cls_ex,
                                    is_cont,
                                    "factory"
                                    if fcallee
                                    else (
                                        "param_ann"
                                        if val.id in param_anns and not is_cont
                                        else "ctor"
                                    ),
                                    fcallee,
                                )
                            )
                    elif val.id in param_anns:
                        for expr, _, _ in param_anns[val.id]:
                            rhs_types.append((expr, False, "param_ann", ""))
                elif isinstance(val, ast.Attribute):
                    # Instance method rebinding: self.forward = self.thinker.forward
                    chain = dotted_name(val)
                    if chain and chain.startswith("self.") and chain.count(".") >= 2:
                        for tgt in node.targets:
                            if (
                                isinstance(tgt, ast.Attribute)
                                and isinstance(tgt.value, ast.Name)
                                and tgt.value.id == "self"
                            ):
                                rebinds.append(
                                    MethodRebind(tgt.attr, chain, node.lineno)
                                )

                if rhs_types:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            cur[tgt.id] = [(c, ic, fc) for c, ic, _, fc in rhs_types]
                        elif (
                            isinstance(tgt, ast.Attribute)
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == receiver
                        ):
                            for cls_expr, is_cont, origin, fcallee in rhs_types:
                                submods.append(
                                    SubmoduleBind(
                                        tgt.attr,
                                        cls_expr,
                                        node.lineno,
                                        is_cont,
                                        origin,
                                        fcallee,
                                        *_assignment_end(node, tgt),
                                    )
                                )
                else:
                    # Sequential rebinding to an empty/non-class expression invalidates stale local hints.
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name):
                            cur.pop(tgt.id, None)
            elif isinstance(node, ast.AnnAssign):
                if (
                    isinstance(node.target, ast.Attribute)
                    and isinstance(node.target.value, ast.Name)
                    and node.target.value.id == receiver
                ):
                    for ann_ex in annotation_exprs(node.annotation):
                        submods.append(
                            SubmoduleBind(
                                node.target.attr,
                                ann_ex,
                                node.lineno,
                                False,
                                "param_ann",
                                "",
                                *_assignment_end(node, node.target),
                            )
                        )
                elif isinstance(node.target, ast.Name) and node.value is not None:
                    cur.pop(node.target.id, None)
            elif isinstance(node, ast.If):
                b1 = _visit_init_stmts(node.body, cur)
                b2 = _visit_init_stmts(node.orelse, cur) if node.orelse else dict(cur)
                cur = _merge_local_cls([b1, b2])
            elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
                b1 = _visit_init_stmts(node.body, cur)
                b2 = _visit_init_stmts(node.orelse, cur) if node.orelse else dict(cur)
                cur = _merge_local_cls([cur, b1, b2])
            elif isinstance(node, (ast.With, ast.AsyncWith)):
                cur = _visit_init_stmts(node.body, cur)
            elif isinstance(node, (ast.Try, ast.TryStar)):
                try_exit = _visit_init_stmts(node.body, cur)
                branches = [_visit_init_stmts(h.body, cur) for h in node.handlers]
                if node.orelse:
                    # Normal completion of `try` always flows through `else` before exiting.
                    branches.append(_visit_init_stmts(node.orelse, try_exit))
                else:
                    branches.append(try_exit)
                cur = _merge_local_cls(branches)
                if node.finalbody:
                    cur = _visit_init_stmts(node.finalbody, cur)
            elif isinstance(node, ast.Match):
                has_catchall = any(
                    case.guard is None
                    and isinstance(case.pattern, ast.MatchAs)
                    and case.pattern.pattern is None
                    for case in node.cases
                )
                branches = [_visit_init_stmts(case.body, cur) for case in node.cases]
                if not has_catchall:
                    branches.append(dict(cur))
                cur = _merge_local_cls(branches) if branches else cur
        return cur

    _visit_init_stmts(fn.body, param_anns)

    return submods, rebinds


def _extract_class_decl(cls_node: ast.ClassDef, is_conditional: bool) -> ClassDecl:
    bases: list[BaseRef] = []
    for b in cls_node.bases:
        dn = dotted_name(b)
        if dn:
            bases.append(BaseRef(dn, True))
        else:
            bases.append(BaseRef(safe_unparse(b), False))

    methods: list[MethodDecl] = []
    class_attrs: list[ClassAttrDecl] = []
    submods: list[SubmoduleBind] = []
    rebinds: list[MethodRebind] = []

    def visit_class_stmts(stmts: list[ast.stmt], cond: bool) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decs = tuple(
                    dotted_name(d) or safe_unparse(d, 40) for d in st.decorator_list
                )
                sym_key, is_static, is_cls, is_prop = _method_role_key(st, decs)
                anns, def_cls, pdefs, pspecs = _extract_func_params_and_defaults(st)
                methods.append(
                    MethodDecl(
                        name=st.name,
                        symbol_key=sym_key,
                        start_lineno=_decorator_start_lineno(st),
                        lineno=st.lineno,
                        end_lineno=st.end_lineno or st.lineno,
                        decorators=decs,
                        params_annotations=anns,
                        default_class_args=def_cls,
                        is_static=is_static,
                        is_classmethod=is_cls,
                        is_property=is_prop,
                        is_conditional=cond,
                        param_defaults=pdefs,
                        params=pspecs,
                    )
                )
                if st.name in ("__init__", "setUp", "setUpClass"):
                    sm, rb = _extract_init_bindings(st, anns, dict(def_cls))
                    submods.extend(sm)
                    rebinds.extend(rb)
            elif isinstance(st, ast.Assign):
                val_repr = safe_unparse(st.value, 80)
                end_ln = st.end_lineno or st.lineno
                for tgt in st.targets:
                    if isinstance(tgt, ast.Name):
                        class_attrs.append(
                            ClassAttrDecl(tgt.id, st.lineno, end_ln, val_repr)
                        )
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                val_repr = safe_unparse(st.value, 80) if st.value is not None else ""
                end_ln = st.end_lineno or st.lineno
                class_attrs.append(
                    ClassAttrDecl(
                        st.target.id,
                        st.lineno,
                        end_ln,
                        val_repr,
                        is_annotated=True,
                        annotation_repr=safe_unparse(st.annotation, None),
                    )
                )
            elif isinstance(st, ast.If):
                visit_class_stmts(st.body, True)
                visit_class_stmts(st.orelse, True)
            elif isinstance(st, ast.Try):
                visit_class_stmts(st.body, True)
                for h in st.handlers:
                    visit_class_stmts(h.body, True)
                visit_class_stmts(st.orelse, True)
                visit_class_stmts(st.finalbody, True)

    visit_class_stmts(cls_node.body, False)
    cls_decs = tuple(
        dotted_name(d.func)
        if isinstance(d, ast.Call) and dotted_name(d.func)
        else (dotted_name(d) or safe_unparse(d, 40))
        for d in cls_node.decorator_list
    )
    cls_kws = tuple(
        (kw.arg or "**", safe_unparse(kw.value, 40)) for kw in cls_node.keywords
    )
    return ClassDecl(
        name=cls_node.name,
        start_lineno=_decorator_start_lineno(cls_node),
        lineno=cls_node.lineno,
        end_lineno=cls_node.end_lineno or cls_node.lineno,
        bases=tuple(bases),
        methods=tuple(methods),
        class_attrs=tuple(class_attrs),
        init_submodules=tuple(submods),
        init_rebinds=tuple(rebinds),
        is_conditional=is_conditional,
        decorators=cls_decs,
        keywords=cls_kws,
    )


def _extract_binding_value(val: ast.AST) -> tuple[str, tuple[str, ...]]:
    dn = dotted_name(val)
    if dn:
        return ("attr" if "." in dn else "name"), (dn,)
    if isinstance(val, (ast.List, ast.Tuple)):
        items: list[str] = []
        for elt in val.elts:
            edn = dotted_name(elt)
            if not edn:
                return "dynamic", ()
            items.append(edn)
        return "list", tuple(items)
    return "dynamic", ()


def _collect_expr_signals(
    node: ast.AST,
    param_set: frozenset[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Extract (helper_calls, self_attr_reads, arg_attr_reads) from a guard or boolean expr."""
    helpers: list[str] = []
    self_attrs: list[str] = []
    arg_attrs: list[str] = []
    _Call = ast.Call
    _Attribute = ast.Attribute
    _Name = ast.Name
    _Constant = ast.Constant
    _AST = ast.AST
    queue: deque[ast.AST] = deque((node,))
    popleft = queue.popleft
    append = queue.append
    while queue:
        sub = popleft()
        nt = type(sub)
        if nt is _Name or nt is _Constant:
            continue
        if nt is _Call:
            fn_dn = dotted_name(sub.func)
            if fn_dn and fn_dn not in helpers:
                helpers.append(fn_dn)
        elif nt is _Attribute:
            dn = dotted_name(sub)
            if dn:
                if dn.startswith("self."):
                    tail = dn[5:]
                    if "." not in tail and tail not in self_attrs:
                        self_attrs.append(tail)
                else:
                    head = dn.split(".", 1)[0]
                    if head in param_set and dn not in arg_attrs:
                        arg_attrs.append(dn)
        for val in sub.__dict__.values():
            vt = type(val)
            if vt is list:
                for item in val:
                    if isinstance(item, _AST):
                        append(item)
            elif isinstance(val, _AST):
                append(val)
    return tuple(helpers), tuple(self_attrs), tuple(arg_attrs)


def _is_early_return_block(stmts: list[ast.stmt]) -> bool:
    """True when an `if` body unconditionally terminates via return/raise/continue/break."""
    if not stmts:
        return False
    return isinstance(stmts[-1], (ast.Return, ast.Raise, ast.Continue, ast.Break))


def _is_bool_like_expr(expr: ast.AST) -> bool:
    if isinstance(expr, (ast.BoolOp, ast.Compare)):
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        return True
    if isinstance(expr, ast.Call):
        fn_dn = dotted_name(expr.func) or ""
        if fn_dn in ("bool", "all", "any", "isinstance", "hasattr") or fn_dn.split(".")[
            -1
        ].startswith(
            (
                "is_",
                "can_",
                "has_",
                "supports_",
                "_can_",
                "_is_",
                "_resolve_",
                "should_",
            )
        ):
            return True
    if isinstance(expr, ast.Attribute):
        dn = dotted_name(expr) or ""
        if dn.startswith("self."):
            return True
    return False


def _split_bool_clauses(expr: ast.expr) -> list[ast.expr]:
    """Flatten top-level `and`/`or` BoolOp into individual guard clauses so long conditions never truncate."""
    if isinstance(expr, ast.BoolOp):
        out: list[ast.expr] = []
        for v in expr.values:
            out.extend(_split_bool_clauses(v))
        return out
    return [expr]


def _extract_scope_body(
    stmts: list[ast.stmt],
    owner_class: str | None,
    owner_func: str | None,
    param_anns: tuple[tuple[str, str], ...] = (),
    param_names: tuple[str, ...] = (),
    start_lineno: int = 0,
    end_lineno: int = 0,
    inherited_imports: tuple[ImportFact, ...] = (),
    inherited_types: tuple[LocalTypeHint, ...] = (),
    inherited_shadowed: tuple[str, ...] = (),
) -> ScopeBodyFacts:
    local_imports: list[ImportFact] = list(inherited_imports)
    own_param_set = set(param_names)
    local_types: list[LocalTypeHint] = [
        lt
        for lt in inherited_types
        if lt.var_name.partition(".")[0] not in own_param_set
    ]
    local_types.extend(
        LocalTypeHint(p, expr, "annotation", 0) for p, expr in param_anns
    )
    # Mark inner nested function parameters that shadow `cls` so implicit @classmethod binding never leaks in.
    if (
        owner_func
        and "." in owner_func
        and "cls" in own_param_set
        and not any(p == "cls" for p, _ in param_anns)
    ):
        local_types.append(LocalTypeHint("cls", "", "shadowed", start_lineno))
    super_calls: list[SuperCallFact] = []
    calls: list[CallFact] = []
    value_refs: list[ValueRefFact] = []
    dynamic_events: list[DynamicFact] = []
    guards: list[GuardFact] = []
    self_attr_writes: list[SelfAttrWriteFact] = []
    self_attr_reads: list[tuple[str, int]] = []
    param_set = frozenset(p for p in param_names if p not in ("self", "cls"))
    shadowed_names = set(param_names) | set(inherited_shadowed)
    guard_stack: list[str] = []
    guard_frame_stack: list[GuardFrame] = []
    cond_depth = 0

    def cur_guards() -> tuple[str, ...]:
        return tuple(guard_stack[-4:]) if guard_stack else ()

    def cur_guard_frames() -> tuple[GuardFrame, ...]:
        return tuple(guard_frame_stack) if guard_frame_stack else ()

    def push_guard(kind: str, expr_full: str, lineno: int, legacy_str: str) -> None:
        guard_stack.append(legacy_str)
        guard_frame_stack.append(GuardFrame(kind, expr_full, lineno))

    def pop_guard() -> None:
        guard_stack.pop()
        guard_frame_stack.pop()

    _Name = ast.Name
    _Constant = ast.Constant
    _Call = ast.Call
    _Attribute = ast.Attribute
    _BoolOp = ast.BoolOp
    _And = ast.And
    _IfExp = ast.IfExp
    _Dict = ast.Dict
    _Lambda = ast.Lambda
    _AST = ast.AST
    _seq_types = (ast.List, ast.Tuple, ast.Set)
    _comp_types = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
    containers: dict[str, tuple[str, ...]] = {}

    def container_members(expr: ast.expr) -> tuple[str, ...]:
        if isinstance(expr, ast.Name):
            return containers.get(expr.id, ())
        if isinstance(expr, ast.Dict):
            elements = expr.values
        elif isinstance(expr, _seq_types):
            elements = expr.elts
        else:
            return ()
        return tuple(name for elt in elements if (name := dotted_name(elt)))

    def record_ref(expr: ast.expr, context: str) -> None:
        name = dotted_name(expr)
        if name:
            receiver, sep, tail = name.rpartition(".")
            value_refs.append(
                ValueRefFact(
                    "attr" if sep else "name",
                    receiver,
                    tail,
                    expr.lineno,
                    context,
                    expr.col_offset,
                )
            )

    def record_subscript(arg: ast.Subscript, call: ast.Call) -> None:
        for member in container_members(arg.value):
            local_types.append(
                LocalTypeHint(
                    safe_unparse(arg, None),
                    member,
                    "subscript",
                    call.lineno,
                    call.col_offset,
                )
            )

    def walk_expr(node: ast.AST, ctx: str = "expr") -> None:
        nt = type(node)
        if nt is _Name or nt is _Constant:
            return

        if nt is _BoolOp and type(node.op) is _And:
            # In Python `A and B and C`, operands 0..k-1 are deterministic positive short-circuit
            # guards for any call/walrus expression inside operand k.
            pushed = 0
            last_idx = len(node.values) - 1
            for idx, val in enumerate(node.values):
                walk_expr(val, ctx)
                if idx < last_idx:
                    v_full = safe_unparse(val, None)
                    push_guard(
                        "positive",
                        v_full,
                        getattr(val, "lineno", 0),
                        _clip(v_full, 100),
                    )
                    pushed += 1
            for _ in range(pushed):
                pop_guard()
            return

        if nt is _IfExp:
            hc, sa, aa = _collect_expr_signals(node.test, param_set)
            test_full = safe_unparse(node.test, None)
            guards.append(
                GuardFact(
                    kind="ifexp",
                    expr=_clip(test_full, 160),
                    lineno=node.lineno,
                    end_lineno=node.end_lineno or node.lineno,
                    helper_calls=hc,
                    self_attr_reads=sa,
                    arg_attr_reads=aa,
                )
            )
            walk_expr(node.test, "guard")
            push_guard("positive", test_full, node.lineno, _clip(test_full, 100))
            walk_expr(node.body, ctx)
            pop_guard()
            push_guard(
                "prior_branch_neg",
                test_full,
                node.lineno,
                f"not ({_clip(test_full, 90)})",
            )
            walk_expr(node.orelse, ctx)
            pop_guard()
            return

        if nt in _comp_types:
            pushed = 0
            for gen in node.generators:
                walk_expr(gen.iter, "expr")
                for if_clause in gen.ifs:
                    hc, sa, aa = _collect_expr_signals(if_clause, param_set)
                    c_full = safe_unparse(if_clause, None)
                    guards.append(
                        GuardFact(
                            kind="comp_if",
                            expr=_clip(c_full, 160),
                            lineno=if_clause.lineno,
                            end_lineno=if_clause.end_lineno or if_clause.lineno,
                            helper_calls=hc,
                            self_attr_reads=sa,
                            arg_attr_reads=aa,
                        )
                    )
                    walk_expr(if_clause, "guard")
                    push_guard("positive", c_full, if_clause.lineno, _clip(c_full, 100))
                    pushed += 1
            if nt is ast.DictComp:
                walk_expr(node.key, "expr")
                walk_expr(node.value, "expr")
            else:
                walk_expr(node.elt, "expr")
            for _ in range(pushed):
                pop_guard()
            return

        if nt is _Call:
            # Check dynamic patterns first
            fn_dn = dotted_name(node.func)
            if fn_dn == "getattr" and len(node.args) >= 2:
                lit = (
                    node.args[1].value
                    if isinstance(node.args[1], ast.Constant)
                    and isinstance(node.args[1].value, str)
                    else ""
                )
                tgt_ex = dotted_name(node.args[0]) or safe_unparse(node.args[0], 40)
                dynamic_events.append(
                    DynamicFact("getattr", lit, safe_unparse(node), node.lineno, tgt_ex)
                )
            elif (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and isinstance(node.func.value, ast.Call)
                and dotted_name(node.func.value.func) == "vars"
                and node.args
            ):
                lit = (
                    node.args[0].value
                    if isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    else ""
                )
                tgt_ex = (
                    (
                        dotted_name(node.func.value.args[0])
                        or safe_unparse(node.func.value.args[0], 40)
                    )
                    if node.func.value.args
                    else ""
                )
                dynamic_events.append(
                    DynamicFact(
                        "vars_get", lit, safe_unparse(node), node.lineno, tgt_ex
                    )
                )
            elif fn_dn and fn_dn.endswith("import_module"):
                dynamic_events.append(
                    DynamicFact("import_module", "", safe_unparse(node), node.lineno)
                )

            kwargs_passed = tuple(kw.arg for kw in node.keywords if kw.arg)
            has_star_kwargs = any(kw.arg is None for kw in node.keywords)
            cg = cur_guards()
            cgf = cur_guard_frames()
            arg_names: list[str] = []
            for a in node.args:
                adn = dotted_name(a)
                if adn:
                    arg_names.append(adn)
                    record_ref(a, "arg")
                elif isinstance(a, ast.Subscript):
                    record_subscript(a, node)
            for kw in node.keywords:
                adn = dotted_name(kw.value)
                if adn:
                    arg_names.append(adn)
                    record_ref(kw.value, "arg")
                elif isinstance(kw.value, ast.Subscript):
                    record_subscript(kw.value, node)

            # Check super().method(...) or super(Anchor, self).method(...)
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Call)
                and isinstance(node.func.value.func, ast.Name)
                and node.func.value.func.id == "super"
            ):
                anchor: str | None = None
                if node.func.value.args:
                    anchor = dotted_name(node.func.value.args[0]) or safe_unparse(
                        node.func.value.args[0], 60
                    )
                super_calls.append(
                    SuperCallFact(anchor, node.func.attr, kwargs_passed, node.lineno)
                )
            elif isinstance(node.func, (ast.Name, ast.Attribute, ast.Subscript)):
                if isinstance(node.func, ast.Name):
                    kind, recv, attr, target = "name", "", "", node.func.id
                elif isinstance(node.func, ast.Attribute):
                    base = dotted_name(node.func.value)
                    kind = "self_attr" if base == "self" else "attr"
                    recv = base or safe_unparse(node.func.value, 40)
                    attr = node.func.attr
                    target = f"{base}.{attr}" if base else attr
                else:
                    kind, attr = "subscript_call", ""
                    recv = dotted_name(node.func.value) or safe_unparse(
                        node.func.value, 40
                    )
                    target = safe_unparse(node.func, 100)
                site = CallSite(
                    node.lineno,
                    node.col_offset,
                    fn_dn or safe_unparse(node.func, None),
                    tuple(
                        dotted_name(arg) or safe_unparse(arg, None) for arg in node.args
                    ),
                    tuple(
                        (kw.arg, dotted_name(kw.value) or safe_unparse(kw.value, None))
                        for kw in node.keywords
                    ),
                )
                calls.append(
                    CallFact(
                        kind,
                        recv,
                        attr,
                        target,
                        kwargs_passed,
                        tuple(arg_names),
                        node.lineno,
                        site,
                        cg,
                        has_star_kwargs,
                        cgf,
                    )
                )

            # Recurse into children (excluding skipping nested defs)
            walk_expr(node.func, "callee")
            for a in node.args:
                walk_expr(a, "arg")
            for kw in node.keywords:
                walk_expr(kw.value, "arg")
            return

        if nt is _Attribute:
            if (
                type(node.value) is _Name
                and node.value.id == "self"
                and ctx != "callee"
            ):
                self_attr_reads.append((node.attr, node.lineno))
            elif type(node.value) is _Name and ctx != "callee":
                record_ref(node, "attr_read")
            walk_expr(node.value, "expr")
            return

        if nt in _seq_types:
            for elt in node.elts:
                record_ref(elt, "container")
                walk_expr(elt, "container")
            return

        if nt is _Dict:
            for k, v in zip(node.keys, node.values):
                if k is not None:
                    walk_expr(k, "container")
                if v is not None:
                    record_ref(v, "container")
                    walk_expr(v, "container")
            return

        if nt is _Lambda:
            walk_expr(node.body, "expr")
            return

        for val in node.__dict__.values():
            vt = type(val)
            if vt is list:
                for item in val:
                    if isinstance(item, _AST):
                        walk_expr(item, ctx)
            elif isinstance(val, _AST):
                walk_expr(val, ctx)

    def record_assign_type(
        st: ast.Assign | ast.AnnAssign, targets: list[ast.expr], val: ast.expr
    ) -> None:
        if owner_class or owner_func:
            shadowed_names.update(t.id for t in targets if isinstance(t, ast.Name))
        hint_expr: str | None = None
        origin = "ctor"
        if isinstance(val, ast.Call):
            fn_dn = dotted_name(val.func)
            if fn_dn:
                tail = fn_dn.split(".")[-1]
                if tail in (
                    "Mock",
                    "MagicMock",
                    "AsyncMock",
                    "NonCallableMock",
                    "create_autospec",
                ):
                    for kw in val.keywords:
                        if kw.arg in ("spec", "spec_set"):
                            sd = dotted_name(kw.value)
                            if sd:
                                hint_expr, origin = sd, "mock_spec"
                                break
                    if not hint_expr and tail == "create_autospec" and val.args:
                        sd = dotted_name(val.args[0])
                        if sd:
                            hint_expr, origin = sd, "mock_spec"
                elif fn_dn.endswith(".__new__") and val.args:
                    a0 = dotted_name(val.args[0])
                    if a0:
                        hint_expr, origin = a0, "new"
                elif tail[:1].isupper():
                    hint_expr, origin = fn_dn, "ctor"
        elif isinstance(val, (ast.Attribute, ast.Name)):
            record_ref(val, "assign")

        if len(targets) == 1 and isinstance(targets[0], ast.Name):
            target = targets[0]
            members = container_members(val)
            if members:
                containers[target.id] = members
            else:
                containers.pop(target.id, None)
            if isinstance(val, ast.Subscript):
                for member in container_members(val.value):
                    local_types.append(
                        LocalTypeHint(
                            target.id,
                            member,
                            "container_iter",
                            *_assignment_end(st, target),
                        )
                    )
            elif owner_func and target.id != "cls" and (rhs := dotted_name(val)):
                local_types.append(
                    LocalTypeHint(target.id, rhs, "alias", *_assignment_end(st, target))
                )

        # Record same-class `self.<attr> = <rhs>` writes for cross-method attribute-flow guard chains
        if owner_class:
            for tgt in targets:
                if (
                    isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "self"
                ):
                    rhs_calls, _, _ = _collect_expr_signals(val, param_set)
                    self_attr_writes.append(
                        SelfAttrWriteFact(
                            attr_name=tgt.attr,
                            rhs_expr=safe_unparse(val, 120),
                            rhs_calls=rhs_calls,
                            lineno=st.lineno,
                            end_lineno=st.end_lineno or st.lineno,
                            enclosing_guards=cur_guards(),
                            guard_frames=cur_guard_frames(),
                        )
                    )

        if hint_expr:
            eff_origin = (
                f"cond_{origin}"
                if origin in ("ctor", "new") and cond_depth > 0
                else origin
            )
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    local_types.append(
                        LocalTypeHint(
                            tgt.id, hint_expr, eff_origin, *_assignment_end(st, tgt)
                        )
                    )
                elif isinstance(tgt, ast.Attribute):
                    tdn = dotted_name(tgt)
                    if tdn and tdn.startswith("self."):
                        local_types.append(
                            LocalTypeHint(
                                tdn, hint_expr, eff_origin, *_assignment_end(st, tgt)
                            )
                        )
        else:
            # Track bare local rebinding of `cls` (e.g. `cls = Other`) so implicit @classmethod binding yields.
            for tgt in targets:
                if isinstance(tgt, ast.Name) and tgt.id == "cls":
                    rhs_dn = dotted_name(val) or ""
                    local_types.append(
                        LocalTypeHint(
                            "cls", rhs_dn, "rebind", *_assignment_end(st, tgt)
                        )
                    )

    def walk_stmts(body: list[ast.stmt]) -> None:
        nonlocal cond_depth
        early_negs_pushed = 0
        for st in body:
            # Evaluate decorators, base expressions, and default values in the enclosing scope
            # without descending into the nested definition's own body (handled as a child scope).
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in st.decorator_list:
                    walk_expr(dec, "expr")
                for dflt in st.args.defaults:
                    walk_expr(dflt, "arg")
                for dflt in st.args.kw_defaults:
                    if dflt is not None:
                        walk_expr(dflt, "arg")
                continue
            if isinstance(st, ast.ClassDef):
                for dec in st.decorator_list:
                    walk_expr(dec, "expr")
                for base in st.bases:
                    walk_expr(base, "expr")
                for kw in st.keywords:
                    walk_expr(kw.value, "arg")
                continue
            if isinstance(st, ast.Import):
                for al in st.names:
                    local_imports.append(
                        ImportFact(
                            "import",
                            al.name,
                            0,
                            al.name,
                            al.asname or al.name.split(".")[0],
                            st.lineno,
                            is_local=True,
                        )
                    )
            elif isinstance(st, ast.ImportFrom):
                mod = st.module or ""
                for al in st.names:
                    if al.name == "*":
                        local_imports.append(
                            ImportFact(
                                "star", mod, st.level, "*", "", st.lineno, is_local=True
                            )
                        )
                    else:
                        local_imports.append(
                            ImportFact(
                                "from",
                                mod,
                                st.level,
                                al.name,
                                al.asname or al.name,
                                st.lineno,
                                is_local=True,
                            )
                        )
            elif isinstance(st, ast.Assign):
                # Tuple unpacking aliases inside functions: _TM, _MI = mod.A, mod.B
                if (
                    len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Tuple)
                    and isinstance(st.value, ast.Tuple)
                    and len(st.targets[0].elts) == len(st.value.elts)
                ):
                    for te, ve in zip(st.targets[0].elts, st.value.elts):
                        if isinstance(te, ast.Name):
                            vdn = dotted_name(ve)
                            if vdn:
                                local_types.append(
                                    LocalTypeHint(
                                        te.id, vdn, "alias", *_assignment_end(st, te)
                                    )
                                )
                record_assign_type(st, st.targets, st.value)
                walk_expr(st.value)
            elif isinstance(st, ast.AnnAssign):
                tdn = dotted_name(st.target)
                if tdn:
                    for ann_ex in annotation_exprs(st.annotation):
                        local_types.append(
                            LocalTypeHint(
                                tdn,
                                ann_ex,
                                "annotation",
                                *_assignment_end(st, st.target),
                            )
                        )
                if st.value is not None:
                    record_assign_type(st, [st.target], st.value)
                    walk_expr(st.value)
            elif isinstance(st, ast.Return) and st.value is not None:
                record_ref(st.value, "return")
                if _is_bool_like_expr(st.value):
                    for clause in _split_bool_clauses(st.value):
                        if isinstance(clause, ast.Constant):
                            continue
                        hc, sa, aa = _collect_expr_signals(clause, param_set)
                        guards.append(
                            GuardFact(
                                kind="return_bool",
                                expr=safe_unparse(clause, 160),
                                lineno=getattr(clause, "lineno", st.lineno),
                                end_lineno=getattr(clause, "end_lineno", None)
                                or st.lineno,
                                helper_calls=hc,
                                self_attr_reads=sa,
                                arg_attr_reads=aa,
                            )
                        )
                walk_expr(st.value)
            elif isinstance(st, ast.If):
                # Capture isinstance(x, Cls) local narrowing
                if (
                    isinstance(st.test, ast.Call)
                    and isinstance(st.test.func, ast.Name)
                    and st.test.func.id == "isinstance"
                    and len(st.test.args) == 2
                ):
                    vdn = dotted_name(st.test.args[0])
                    tdn = dotted_name(st.test.args[1])
                    if vdn and tdn:
                        local_types.append(
                            LocalTypeHint(vdn, tdn, "isinstance", st.lineno)
                        )
                is_early = _is_early_return_block(st.body) and not st.orelse
                gkind = "early_return_neg" if is_early else "if"
                test_full = safe_unparse(st.test, None)
                if isinstance(st.test, ast.BoolOp):
                    for clause in _split_bool_clauses(st.test):
                        if isinstance(clause, ast.Constant):
                            continue
                        hc, sa, aa = _collect_expr_signals(clause, param_set)
                        guards.append(
                            GuardFact(
                                kind=gkind,
                                expr=safe_unparse(clause, 160),
                                lineno=getattr(clause, "lineno", st.lineno),
                                end_lineno=getattr(clause, "end_lineno", None)
                                or st.lineno,
                                helper_calls=hc,
                                self_attr_reads=sa,
                                arg_attr_reads=aa,
                            )
                        )
                elif not isinstance(st.test, ast.Constant):
                    hc, sa, aa = _collect_expr_signals(st.test, param_set)
                    guards.append(
                        GuardFact(
                            kind=gkind,
                            expr=_clip(test_full, 160),
                            lineno=getattr(st.test, "lineno", st.lineno),
                            end_lineno=getattr(st.test, "end_lineno", None)
                            or st.lineno,
                            helper_calls=hc,
                            self_attr_reads=sa,
                            arg_attr_reads=aa,
                        )
                    )
                walk_expr(st.test, "guard")
                push_guard("positive", test_full, st.lineno, _clip(test_full, 100))
                cond_depth += 1
                walk_stmts(st.body)
                cond_depth -= 1
                pop_guard()
                if st.orelse:
                    push_guard(
                        "prior_branch_neg",
                        test_full,
                        st.lineno,
                        f"not ({_clip(test_full, 90)})",
                    )
                    cond_depth += 1
                    walk_stmts(st.orelse)
                    cond_depth -= 1
                    pop_guard()
                elif is_early:
                    # Subsequent statements in the same block execute only when `not (st.test)`
                    push_guard(
                        "early_return_neg",
                        test_full,
                        st.lineno,
                        f"not ({_clip(test_full, 90)})",
                    )
                    early_negs_pushed += 1
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                if isinstance(st, (ast.For, ast.AsyncFor)):
                    if isinstance(st.target, ast.Name):
                        for member in container_members(st.iter):
                            local_types.append(
                                LocalTypeHint(
                                    st.target.id,
                                    member,
                                    "container_iter",
                                    st.lineno,
                                    st.col_offset,
                                )
                            )
                    iter_attr = dotted_name(st.iter)
                    target_var: str | None = None
                    if iter_attr and iter_attr.startswith("self."):
                        if isinstance(st.target, ast.Name):
                            target_var = st.target.id
                    elif (
                        isinstance(st.iter, ast.Call)
                        and dotted_name(st.iter.func) == "enumerate"
                        and st.iter.args
                    ):
                        inner_attr = dotted_name(st.iter.args[0])
                        if inner_attr and inner_attr.startswith("self."):
                            iter_attr = inner_attr
                            if (
                                isinstance(st.target, (ast.Tuple, ast.List))
                                and len(st.target.elts) >= 2
                                and isinstance(st.target.elts[1], ast.Name)
                            ):
                                target_var = st.target.elts[1].id
                    if target_var and iter_attr:
                        local_types.append(
                            LocalTypeHint(
                                target_var, iter_attr, "container_iter", st.lineno
                            )
                        )
                        if owner_class or owner_func:
                            shadowed_names.add(target_var)
                for ch in ast.iter_child_nodes(st):
                    if isinstance(ch, ast.expr):
                        walk_expr(ch)
                cond_depth += 1
                walk_stmts(st.body)
                walk_stmts(st.orelse)
                cond_depth -= 1
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                locks_pushed = 0
                for item in st.items:
                    ctx_full = safe_unparse(item.context_expr, None)
                    ctx_low = ctx_full.lower()
                    if "lock" in ctx_low or "guard" in ctx_low:
                        ctx_str = _clip(ctx_full, 120)
                        hc, sa, aa = _collect_expr_signals(item.context_expr, param_set)
                        guards.append(
                            GuardFact(
                                kind="with_lock",
                                expr=ctx_str,
                                lineno=st.lineno,
                                end_lineno=st.end_lineno or st.lineno,
                                helper_calls=hc,
                                self_attr_reads=sa,
                                arg_attr_reads=aa,
                            )
                        )
                        push_guard("with_lock", ctx_full, st.lineno, f"with {ctx_str}")
                        locks_pushed += 1
                    walk_expr(item.context_expr)
                walk_stmts(st.body)
                for _ in range(locks_pushed):
                    pop_guard()
            elif isinstance(st, (ast.Try, ast.TryStar)):
                cond_depth += 1
                walk_stmts(st.body)
                for h in st.handlers:
                    walk_stmts(h.body)
                walk_stmts(st.orelse)
                cond_depth -= 1
                walk_stmts(st.finalbody)
            elif isinstance(st, ast.Match):
                walk_expr(st.subject)
                cond_depth += 1
                for case in st.cases:
                    if case.guard is not None:
                        walk_expr(case.guard, "guard")
                    walk_stmts(case.body)
                cond_depth -= 1
            else:
                for ch in ast.iter_child_nodes(st):
                    if isinstance(ch, ast.expr):
                        walk_expr(ch)
        for _ in range(early_negs_pushed):
            pop_guard()

    walk_stmts(stmts)
    fixture_params = tuple(p for p in param_names if p not in ("self", "cls"))
    return ScopeBodyFacts(
        owner_class=owner_class,
        owner_func=owner_func,
        start_lineno=start_lineno,
        end_lineno=end_lineno,
        local_imports=tuple(local_imports),
        local_types=tuple(local_types),
        super_calls=tuple(super_calls),
        calls=tuple(calls),
        value_refs=tuple(value_refs),
        fixture_params=fixture_params
        if (owner_func and owner_func.startswith("test_"))
        else (),
        dynamic_events=tuple(dynamic_events),
        guards=tuple(guards),
        self_attr_writes=tuple(self_attr_writes),
        self_attr_reads=tuple(self_attr_reads),
        shadowed_names=tuple(sorted(shadowed_names)),
    )


def _extract_tokens(tree: ast.AST) -> frozenset[str]:
    """Collect lightweight identifier & short-literal token set without ast.walk/iter_fields overhead."""
    tokens: set[str] = set()
    add = tokens.add
    ident_match = _IDENT_RE.match
    _Name = ast.Name
    _Attribute = ast.Attribute
    _Constant = ast.Constant
    _alias = ast.alias
    _AST = ast.AST
    _def_types = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    stack: list[ast.AST] = [tree]
    pop = stack.pop
    append = stack.append
    while stack:
        node = pop()
        nt = type(node)
        if nt is _Name:
            add(node.id)
            continue
        if nt is _Constant:
            val = node.value
            if type(val) is str and len(val) <= 64 and ident_match(val):
                add(val)
            continue
        if nt is _Attribute:
            add(node.attr)
            append(node.value)
            continue
        if nt is _alias:
            nm = node.name
            add(nm.rsplit(".", 1)[-1] if "." in nm else nm)
            if node.asname:
                add(node.asname)
            continue
        if nt in _def_types:
            add(node.name)
        for val in node.__dict__.values():
            vt = type(val)
            if vt is list:
                for item in val:
                    if isinstance(item, _AST):
                        append(item)
            elif isinstance(val, _AST):
                append(val)
    return frozenset(tokens)


def _extract_decl_and_tables(
    tree: ast.Module,
    *,
    collect_tables: bool,
) -> tuple[DeclSkeleton, list[DispatchBinding]]:
    imports: list[ImportFact] = []
    top_aliases: list[AliasFact] = []
    top_bindings: list[TopBindingFact] = []
    seen_binding_names: set[str] = set()
    dispatch_bindings: list[DispatchBinding] = []
    functions: list[FuncDecl] = []
    classes: list[ClassDecl] = []
    static_all: list[str] | None = None
    has_dynamic_all = False

    def record_table(target: ast.expr, value: ast.expr) -> None:
        if not collect_tables:
            return
        if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            table = target.value.id
            choices = [value]
        elif isinstance(target, ast.Name) and isinstance(value, ast.Dict):
            table = target.id
            choices = value.values
        elif (
            isinstance(target, ast.Name)
            and isinstance(value, ast.Call)
            and dotted_name(value.func) in ("defaultdict", "collections.defaultdict")
            and value.args
            and isinstance(value.args[0], ast.Lambda)
        ):
            table = target.id
            choices = [value.args[0].body]
        else:
            return
        for choice in choices:
            if factory := dotted_name(choice):
                dispatch_bindings.append(DispatchBinding(table, factory, choice.lineno))

    def _is_registry_like_dynamic(val: ast.AST) -> bool:
        return isinstance(
            val,
            (
                ast.Call,
                ast.List,
                ast.Tuple,
                ast.Dict,
                ast.Set,
                ast.ListComp,
                ast.DictComp,
                ast.IfExp,
                ast.Subscript,
            ),
        ) or (isinstance(val, ast.BinOp) and isinstance(val.op, (ast.Add, ast.BitOr)))

    def _record_top_binding(tname: str, val: ast.expr, lineno: int, cond: bool) -> None:
        nonlocal static_all, has_dynamic_all
        if tname == "__all__":
            if isinstance(val, (ast.List, ast.Tuple)) and all(
                isinstance(e, ast.Constant) and isinstance(e.value, str)
                for e in val.elts
            ):
                static_all = [e.value for e in val.elts]  # type: ignore[misc]
            else:
                has_dynamic_all = True
            return
        kind, items = _extract_binding_value(val)
        if kind in ("name", "attr"):
            top_aliases.append(AliasFact(tname, items[0], lineno, cond))
        if kind in ("name", "attr", "list"):
            seen_binding_names.add(tname)
            top_bindings.append(
                TopBindingFact(
                    tname,
                    kind,
                    items,
                    safe_unparse(val, 120),
                    lineno,
                    cond,
                )
            )
        elif tname in seen_binding_names or _is_registry_like_dynamic(val):
            # Always record rebinding overwrites (e.g. `X = Cls; X = None`) so prior static entries are invalidated.
            seen_binding_names.add(tname)
            top_bindings.append(
                TopBindingFact(
                    tname,
                    "dynamic",
                    (),
                    safe_unparse(val, 120),
                    lineno,
                    cond,
                )
            )

    def visit_top(stmts: list[ast.stmt], in_tc: bool, cond: bool) -> None:
        nonlocal static_all, has_dynamic_all
        for st in stmts:
            if isinstance(st, ast.Import):
                end_ln = st.end_lineno or st.lineno
                for al in st.names:
                    seen_binding_names.add(al.asname or al.name.split(".")[0])
                    imports.append(
                        ImportFact(
                            "import",
                            al.name,
                            0,
                            al.name,
                            al.asname or al.name.split(".")[0],
                            st.lineno,
                            end_lineno=end_ln,
                            in_type_checking=in_tc,
                            is_conditional=cond,
                        )
                    )
            elif isinstance(st, ast.ImportFrom):
                mod = st.module or ""
                end_ln = st.end_lineno or st.lineno
                for al in st.names:
                    if al.name == "*":
                        imports.append(
                            ImportFact(
                                "star",
                                mod,
                                st.level,
                                "*",
                                "",
                                st.lineno,
                                end_lineno=end_ln,
                                in_type_checking=in_tc,
                                is_conditional=cond,
                            )
                        )
                    else:
                        imports.append(
                            ImportFact(
                                "from",
                                mod,
                                st.level,
                                al.name,
                                al.asname or al.name,
                                st.lineno,
                                end_lineno=end_ln,
                                in_type_checking=in_tc,
                                is_conditional=cond,
                            )
                        )
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decs = tuple(
                    dotted_name(d) or safe_unparse(d, 40) for d in st.decorator_list
                )
                is_fix = any("fixture" in d for d in decs)
                anns, def_cls, pdefs, pspecs = _extract_func_params_and_defaults(st)
                functions.append(
                    FuncDecl(
                        name=st.name,
                        start_lineno=_decorator_start_lineno(st),
                        lineno=st.lineno,
                        end_lineno=st.end_lineno or st.lineno,
                        decorators=decs,
                        params_annotations=anns,
                        default_class_args=def_cls,
                        is_fixture=is_fix,
                        is_conditional=cond,
                        param_defaults=pdefs,
                        params=pspecs,
                    )
                )
            elif isinstance(st, ast.ClassDef):
                classes.append(_extract_class_decl(st, cond))
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                record_table(st.target, st.value)
                if isinstance(st.target, ast.Name):
                    _record_top_binding(st.target.id, st.value, st.lineno, cond)
            elif isinstance(st, ast.Assign):
                for target in st.targets:
                    record_table(target, st.value)
                # Tuple unpacking top-level aliases: A, B = mod.X, mod.Y
                if (
                    len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Tuple)
                    and isinstance(st.value, ast.Tuple)
                    and len(st.targets[0].elts) == len(st.value.elts)
                ):
                    for te, ve in zip(st.targets[0].elts, st.value.elts):
                        if isinstance(te, ast.Name):
                            vdn = dotted_name(ve)
                            if vdn:
                                top_aliases.append(
                                    AliasFact(te.id, vdn, st.lineno, cond)
                                )
                    continue

                for tgt in st.targets:
                    if not isinstance(tgt, ast.Name):
                        continue
                    _record_top_binding(tgt.id, st.value, st.lineno, cond)
            elif isinstance(st, ast.AugAssign):
                if isinstance(st.target, ast.Name):
                    tname = st.target.id
                    if tname == "__all__":
                        has_dynamic_all = True
                    elif tname in seen_binding_names or isinstance(
                        st.op, (ast.Add, ast.BitOr)
                    ):
                        seen_binding_names.add(tname)
                        top_bindings.append(
                            TopBindingFact(
                                tname,
                                "dynamic",
                                (),
                                safe_unparse(st, 120),
                                st.lineno,
                                cond,
                            )
                        )
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                # __all__.append(...) / __all__.extend(...)
                if (
                    isinstance(st.value.func, ast.Attribute)
                    and isinstance(st.value.func.value, ast.Name)
                    and st.value.func.value.id == "__all__"
                ):
                    has_dynamic_all = True
            elif isinstance(st, ast.If):
                tc = in_tc or _is_type_checking_test(st.test)
                visit_top(st.body, tc, True)
                visit_top(st.orelse, in_tc, True)
            elif isinstance(st, (ast.Try, ast.TryStar)):
                visit_top(st.body, in_tc, True)
                for h in st.handlers:
                    visit_top(h.body, in_tc, True)
                visit_top(st.orelse, in_tc, True)
                visit_top(st.finalbody, in_tc, True)
            elif isinstance(st, ast.Match):
                for case in st.cases:
                    visit_top(case.body, in_tc, True)

    visit_top(tree.body, False, False)
    decl = DeclSkeleton(
        parse_error=None,
        imports=tuple(imports),
        has_dynamic_all=has_dynamic_all,
        static_all=tuple(static_all) if static_all is not None else None,
        top_aliases=tuple(top_aliases),
        top_bindings=tuple(top_bindings),
        functions=tuple(functions),
        classes=tuple(classes),
    )
    return decl, dispatch_bindings


def _extract_param_anns_only(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[tuple[str, str], ...]:
    args = fn.args
    return tuple(
        (arg.arg, expr)
        for arg in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            args.vararg,
            args.kwarg,
        )
        if arg is not None and arg.annotation is not None
        for expr in annotation_exprs(arg.annotation)
    )


def _extract_body_from_tree(
    tree: ast.Module,
    dispatch_bindings: list[DispatchBinding],
) -> BodyFacts:
    scopes: list[ScopeBodyFacts] = []
    mod_scope = _extract_scope_body(tree.body, None, None)
    scopes.append(mod_scope)

    def collect_func_bodies(
        stmts: list[ast.stmt],
        owner_cls: str | None,
        parent_func: str | None = None,
        inherited_imports: tuple[ImportFact, ...] = (),
        inherited_types: tuple[LocalTypeHint, ...] = (),
        inherited_shadowed: tuple[str, ...] = (),
    ) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if parent_func:
                    sym_key = f"{parent_func}.{st.name}"
                elif owner_cls:
                    decs = tuple(
                        dotted_name(d) or safe_unparse(d, 40) for d in st.decorator_list
                    )
                    sym_key, _, _, _ = _method_role_key(st, decs)
                else:
                    sym_key = st.name
                anns = _extract_param_anns_only(st)
                pnames = tuple(
                    a.arg
                    for a in (*st.args.posonlyargs, *st.args.args, *st.args.kwonlyargs)
                )
                scope = _extract_scope_body(
                    st.body,
                    owner_cls,
                    sym_key,
                    anns,
                    pnames,
                    start_lineno=_decorator_start_lineno(st),
                    end_lineno=st.end_lineno or st.lineno,
                    inherited_imports=inherited_imports,
                    inherited_types=inherited_types,
                    inherited_shadowed=inherited_shadowed,
                )
                scopes.append(scope)
                # Recurse into nested functions/classes so closures and local helpers are never dropped.
                collect_func_bodies(
                    st.body,
                    owner_cls,
                    parent_func=sym_key,
                    inherited_imports=scope.local_imports,
                    inherited_types=scope.local_types,
                    inherited_shadowed=scope.shadowed_names,
                )
            elif isinstance(st, ast.ClassDef):
                nested_cls = (
                    f"{owner_cls}.{st.name}"
                    if (owner_cls and parent_func is None)
                    else st.name
                )
                body = _extract_scope_body(
                    st.body,
                    nested_cls,
                    None,
                    start_lineno=st.lineno,
                    end_lineno=st.end_lineno or st.lineno,
                    inherited_imports=inherited_imports,
                    inherited_types=inherited_types,
                    inherited_shadowed=inherited_shadowed,
                )
                if body.calls or body.value_refs or body.dynamic_events:
                    scopes.append(body)
                collect_func_bodies(
                    st.body,
                    nested_cls,
                    parent_func=None,
                    inherited_imports=inherited_imports,
                    inherited_types=inherited_types,
                    inherited_shadowed=inherited_shadowed,
                )
            elif isinstance(st, ast.If):
                collect_func_bodies(
                    st.body,
                    owner_cls,
                    parent_func,
                    inherited_imports,
                    inherited_types,
                    inherited_shadowed,
                )
                collect_func_bodies(
                    st.orelse,
                    owner_cls,
                    parent_func,
                    inherited_imports,
                    inherited_types,
                    inherited_shadowed,
                )
            elif isinstance(st, (ast.Try, ast.TryStar)):
                collect_func_bodies(
                    st.body,
                    owner_cls,
                    parent_func,
                    inherited_imports,
                    inherited_types,
                    inherited_shadowed,
                )
                for h in st.handlers:
                    collect_func_bodies(
                        h.body,
                        owner_cls,
                        parent_func,
                        inherited_imports,
                        inherited_types,
                        inherited_shadowed,
                    )
                collect_func_bodies(
                    st.orelse,
                    owner_cls,
                    parent_func,
                    inherited_imports,
                    inherited_types,
                    inherited_shadowed,
                )
                collect_func_bodies(
                    st.finalbody,
                    owner_cls,
                    parent_func,
                    inherited_imports,
                    inherited_types,
                    inherited_shadowed,
                )
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                collect_func_bodies(
                    st.body,
                    owner_cls,
                    parent_func,
                    inherited_imports,
                    inherited_types,
                    inherited_shadowed,
                )
                collect_func_bodies(
                    st.orelse,
                    owner_cls,
                    parent_func,
                    inherited_imports,
                    inherited_types,
                    inherited_shadowed,
                )
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                collect_func_bodies(
                    st.body,
                    owner_cls,
                    parent_func,
                    inherited_imports,
                    inherited_types,
                    inherited_shadowed,
                )
            elif isinstance(st, ast.Match):
                for case in st.cases:
                    collect_func_bodies(
                        case.body,
                        owner_cls,
                        parent_func,
                        inherited_imports,
                        inherited_types,
                        inherited_shadowed,
                    )

    collect_func_bodies(tree.body, None)
    return BodyFacts(scopes=tuple(scopes), dispatch_bindings=tuple(dispatch_bindings))


def extract_decl_and_tokens(source_bytes: bytes) -> tuple[DeclSkeleton, frozenset[str]]:
    """Phase 1 pure AST extraction returning (DeclSkeleton, tokens) without extracting BodyFacts."""
    try:
        tree = ast.parse(source_bytes)
    except SyntaxError as exc:
        err = f"SyntaxError: {exc.msg} (line {exc.lineno})"
        return DeclSkeleton(parse_error=err), frozenset()
    except ValueError as exc:
        err = f"ValueError: {exc}"
        return DeclSkeleton(parse_error=err), frozenset()

    decl, _ = _extract_decl_and_tables(tree, collect_tables=False)
    return decl, _extract_tokens(tree)


def extract_file_facts(
    source_bytes: bytes,
) -> tuple[DeclSkeleton, BodyFacts, frozenset[str]]:
    """Single-pass pure AST extraction returning (DeclSkeleton, BodyFacts, tokens)."""
    try:
        tree = ast.parse(source_bytes)
    except SyntaxError as exc:
        err = f"SyntaxError: {exc.msg} (line {exc.lineno})"
        return DeclSkeleton(parse_error=err), BodyFacts(parse_error=err), frozenset()
    except ValueError as exc:
        err = f"ValueError: {exc}"
        return DeclSkeleton(parse_error=err), BodyFacts(parse_error=err), frozenset()

    decl, dispatch_bindings = _extract_decl_and_tables(tree, collect_tables=True)
    body = _extract_body_from_tree(tree, dispatch_bindings)
    tokens = _extract_tokens(tree)
    return decl, body, tokens
