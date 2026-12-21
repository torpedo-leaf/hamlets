"""Statement-level conservative three-valued AST walker for `TriStateEvaluator`."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from hamlets.core.eval_values import TriState, TriVal
from hamlets.core.facts import ImportFact
from hamlets.schema import UnconfirmedCondition

if TYPE_CHECKING:
    from hamlets.core.eval import TriStateEvaluator


@dataclass(frozen=True)
class BranchEvent:
    kind: str  # "call" | "return_call" | "return_ref" | "assert" | "assert_failed" | "self_attr_assign" | "self_attr_call"
    state: str  # "selected" | "candidate" | "folded" | "failed_precondition"
    lineno: int
    expr: str
    node: ast.AST
    path_conds: tuple[str, ...]
    excluded_by: str
    local_imports: tuple[ImportFact, ...]
    desired_match: bool = False
    target_attr: str = ""
    resolved_assign_node: ast.AST | None = None
    resolved_assign_imports: tuple[ImportFact, ...] = ()
    resolved_assign_line: int = 0


def _negate_cond_node(node: ast.AST) -> str:
    """AST-level negation: only strips `not` when root AST node is UnaryOp(Not)."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return ast.unparse(node.operand)
    return f"not ({ast.unparse(node)})"


def _needs_parens_in_and(cond: str) -> bool:
    """Return True when `cond` has a top-level `or` (or lower-precedence) operator."""
    try:
        node = ast.parse(cond, mode="eval").body
        return isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)
    except SyntaxError:
        return " or " in cond


def join_conds(conds: tuple[str, ...]) -> str:
    """Join path conditions conservatively, parenthesizing any top-level disjunction."""
    parts = [f"({c})" if _needs_parens_in_and(c) else c for c in conds if c]
    return " and ".join(parts)


def _extract_target_names(target: ast.AST) -> list[str]:
    """Extract all variable names bound by a comprehension/assignment target."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for elt in target.elts:
            names.extend(_extract_target_names(elt))
        return names
    if isinstance(target, ast.Starred):
        return _extract_target_names(target.value)
    return []


def _extract_pattern_names(pattern: ast.pattern) -> list[str]:
    """Extract all variable names bound by a structural `match` pattern."""
    names: list[str] = []
    for node in ast.walk(pattern):
        if (
            isinstance(node, ast.MatchAs)
            and node.name
            or isinstance(node, ast.MatchStar)
            and node.name
        ):
            names.append(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            names.append(node.rest)
    return names


def _collect_assigned_names(stmts: list[ast.stmt]) -> set[str]:
    """Conservatively collect all local variable names bound anywhere within `stmts`."""
    names: set[str] = set()

    def visit(body: list[ast.stmt]) -> None:
        for st in body:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(st.name)
                continue
            if isinstance(st, ast.Assign):
                for t in st.targets:
                    names.update(_extract_target_names(t))
            elif isinstance(st, (ast.AnnAssign, ast.AugAssign)):
                names.update(_extract_target_names(st.target))
            elif isinstance(st, (ast.Import, ast.ImportFrom)):
                for al in st.names:
                    if al.name != "*":
                        names.add(al.asname or al.name.split(".")[0])
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                names.update(_extract_target_names(st.target))
                visit(st.body)
                visit(st.orelse)
            elif isinstance(st, ast.While) or isinstance(st, ast.If):
                visit(st.body)
                visit(st.orelse)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                for item in st.items:
                    if item.optional_vars is not None:
                        names.update(_extract_target_names(item.optional_vars))
                visit(st.body)
            elif isinstance(st, (ast.Try, ast.TryStar)):
                visit(st.body)
                for h in st.handlers:
                    if h.name:
                        names.add(h.name)
                    visit(h.body)
                visit(st.orelse)
                visit(st.finalbody)
            elif isinstance(st, ast.Match):
                for case in st.cases:
                    names.update(_extract_pattern_names(case.pattern))
                    visit(case.body)
            # Also catch walrus (`NamedExpr`) targets inside expressions
            for sub in ast.walk(st):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    names.add(sub.target.id)

    visit(stmts)
    return names


def _join_branch_states(
    base_env: dict[str, TriVal],
    base_ast: dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]],
    base_imports: tuple[ImportFact, ...],
    branches: list[
        tuple[
            dict[str, TriVal],
            dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]],
            tuple[ImportFact, ...],
        ]
    ],
) -> tuple[
    dict[str, TriVal],
    dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]],
    tuple[ImportFact, ...],
]:
    """Conservatively merge environments across non-terminating control-flow branches."""
    if not branches:
        return dict(base_env), dict(base_ast), base_imports
    if len(branches) == 1:
        b_env, b_ast, b_imp = branches[0]
        return dict(b_env), dict(b_ast), b_imp
    merged_env: dict[str, TriVal] = {}
    all_env_keys: set[str] = set()
    for b_env, _, _ in branches:
        all_env_keys.update(b_env.keys())
    for k in all_env_keys:
        if all(k in b_env for b_env, _, _ in branches):
            first = branches[0][0][k]
            if all(b_env[k] == first for b_env, _, _ in branches[1:]):
                merged_env[k] = first
            else:
                merged_env[k] = TriVal.unknown((k,), symbolic_expr=k)
        else:
            merged_env[k] = TriVal.unknown((k,), symbolic_expr=k)

    merged_ast: dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]] = {}
    all_ast_keys: set[str] = set()
    for _, b_ast, _ in branches:
        all_ast_keys.update(b_ast.keys())
    for k in all_ast_keys:
        if all(k in b_ast for _, b_ast, _ in branches):
            first_ast = branches[0][1][k]
            if all(b_ast[k] == first_ast for _, b_ast, _ in branches[1:]):
                merged_ast[k] = first_ast

    merged_imports: list[ImportFact] = list(base_imports)
    seen_imp = set(merged_imports)
    for _, _, b_imp in branches:
        for imp in b_imp:
            if imp not in seen_imp:
                seen_imp.add(imp)
                merged_imports.append(imp)
    return merged_env, merged_ast, tuple(merged_imports)


def negate_cond_str(cond: str) -> str:
    """Parse-and-negate helper for string conditions."""
    try:
        return _negate_cond_node(ast.parse(cond, mode="eval").body)
    except SyntaxError:
        return f"not ({cond.strip()})"


AssignAstMap = dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]]


@dataclass
class _WalkFrame:
    env: dict[str, TriVal]
    assign_ast: AssignAstMap
    imports: list[ImportFact]
    conds: tuple[str, ...]
    des_ok: bool
    saw_des: bool
    state: str
    excl: str
    terminated: bool = False
    had_exit: bool = False


@dataclass
class _FunctionEvaluator:
    evaluator: TriStateEvaluator
    symbol_name: str
    collect_init_sites: bool = False
    events: list[BranchEvent] = field(default_factory=list)
    unconfirmed: list[UnconfirmedCondition] = field(default_factory=list)
    seen_unconf: set[tuple[str, int]] = field(default_factory=set)

    def record_unconfirmed(
        self,
        missing: tuple[str, ...],
        lineno: int,
        category: str = "runtime_config",
        reason: str = "",
    ) -> None:
        for expr in missing:
            key = (expr, lineno)
            if key in self.seen_unconf:
                continue
            self.seen_unconf.add(key)
            dv = self.evaluator.desired_env.get(expr)
            self.unconfirmed.append(
                UnconfirmedCondition(
                    expr=expr,
                    path=self.evaluator.rel_path,
                    line=lineno,
                    symbol=self.symbol_name,
                    category=category,
                    reason=reason,
                    desired_value=(repr(dv) if dv is not None else None),
                )
            )

    def emit_init_assign(
        self,
        attr_name: str,
        val_node: ast.AST,
        lineno: int,
        cur_env: dict[str, TriVal],
        cur_state: str,
        cur_conds: tuple[str, ...],
        cur_excl: str,
        cur_imports: tuple[ImportFact, ...],
        cur_des_ok: bool,
        cur_saw_des: bool,
        *,
        allow_lambda_body: bool = False,
    ) -> None:
        """Branch-aware recursive extractor for `self.<attr> = ...`.

        - Only unwraps `ast.Lambda` inside configured `layer_factory_names` calls,
          never treating uninvoked `self.factory = lambda: Cls()` as constructed.
        - List comprehensions fold on provably empty iterables (`[]`, `()`, `range(0)`) and
          conservatively downgrade non-provably-nonempty comprehensions to `candidate`.
        """
        if isinstance(val_node, ast.IfExp):
            cond_str = ast.unparse(val_node.test)
            neg_str = _negate_cond_node(val_node.test)
            tv = self.evaluator.eval_expr(
                val_node.test, cur_env, self.evaluator.confirmed_env
            )
            tri = tv.to_tristate()
            if cur_state == "folded":
                self.emit_init_assign(
                    attr_name,
                    val_node.body,
                    lineno,
                    cur_env,
                    "folded",
                    (*cur_conds, cond_str),
                    cur_excl,
                    cur_imports,
                    False,
                    False,
                    allow_lambda_body=allow_lambda_body,
                )
                self.emit_init_assign(
                    attr_name,
                    val_node.orelse,
                    lineno,
                    cur_env,
                    "folded",
                    (*cur_conds, neg_str),
                    cur_excl,
                    cur_imports,
                    False,
                    False,
                    allow_lambda_body=allow_lambda_body,
                )
                return
            if tri == TriState.TRUE:
                self.emit_init_assign(
                    attr_name,
                    val_node.body,
                    lineno,
                    cur_env,
                    cur_state,
                    (*cur_conds, cond_str),
                    "",
                    cur_imports,
                    cur_des_ok,
                    cur_saw_des,
                    allow_lambda_body=allow_lambda_body,
                )
                self.emit_init_assign(
                    attr_name,
                    val_node.orelse,
                    lineno,
                    cur_env,
                    "folded",
                    (*cur_conds, neg_str),
                    f"{cond_str} == True",
                    cur_imports,
                    False,
                    False,
                    allow_lambda_body=allow_lambda_body,
                )
            elif tri == TriState.FALSE:
                self.emit_init_assign(
                    attr_name,
                    val_node.body,
                    lineno,
                    cur_env,
                    "folded",
                    (*cur_conds, cond_str),
                    f"{cond_str} == False",
                    cur_imports,
                    False,
                    False,
                    allow_lambda_body=allow_lambda_body,
                )
                self.emit_init_assign(
                    attr_name,
                    val_node.orelse,
                    lineno,
                    cur_env,
                    cur_state,
                    (*cur_conds, neg_str),
                    "",
                    cur_imports,
                    cur_des_ok,
                    cur_saw_des,
                    allow_lambda_body=allow_lambda_body,
                )
            else:
                self.record_unconfirmed(
                    tv.missing or (cond_str,),
                    val_node.lineno,
                    reason=f"Ternary `{cond_str}` is unconfirmed.",
                )
                self.emit_init_assign(
                    attr_name,
                    val_node.body,
                    lineno,
                    cur_env,
                    "candidate",
                    (*cur_conds, cond_str),
                    "",
                    cur_imports,
                    cur_des_ok,
                    cur_saw_des,
                    allow_lambda_body=allow_lambda_body,
                )
                self.emit_init_assign(
                    attr_name,
                    val_node.orelse,
                    lineno,
                    cur_env,
                    "candidate",
                    (*cur_conds, neg_str),
                    "",
                    cur_imports,
                    cur_des_ok,
                    cur_saw_des,
                    allow_lambda_body=allow_lambda_body,
                )
            return

        if isinstance(val_node, ast.Lambda):
            if allow_lambda_body:
                self.emit_init_assign(
                    attr_name,
                    val_node.body,
                    val_node.lineno,
                    cur_env,
                    cur_state,
                    cur_conds,
                    cur_excl,
                    cur_imports,
                    cur_des_ok,
                    cur_saw_des,
                )
            return

        if isinstance(val_node, (ast.List, ast.Tuple)):
            for elt in val_node.elts:
                self.emit_init_assign(
                    attr_name,
                    elt,
                    elt.lineno,
                    cur_env,
                    cur_state,
                    cur_conds,
                    cur_excl,
                    cur_imports,
                    cur_des_ok,
                    cur_saw_des,
                )
            return

        if isinstance(val_node, ast.ListComp):
            # Check for provably empty iterable or filter guards with proper comprehension-local shadowing
            comp_conds = list(cur_conds)
            comp_env = dict(cur_env)
            for gen in val_node.generators:
                iter_tv = self.evaluator.eval_expr(
                    gen.iter, comp_env, self.evaluator.confirmed_env
                )
                if (
                    iter_tv.known
                    and isinstance(iter_tv.value, (list, tuple, set, str))
                    and len(iter_tv.value) == 0
                ):
                    self.emit_init_assign(
                        attr_name,
                        val_node.elt,
                        val_node.elt.lineno,
                        comp_env,
                        "folded",
                        tuple(comp_conds),
                        f"empty comprehension iterable `{ast.unparse(gen.iter)}`",
                        cur_imports,
                        False,
                        False,
                    )
                    return
                if (
                    isinstance(gen.iter, ast.Call)
                    and isinstance(gen.iter.func, ast.Name)
                    and gen.iter.func.id == "range"
                    and len(gen.iter.args) == 1
                ):
                    r_tv = self.evaluator.eval_expr(
                        gen.iter.args[0], comp_env, self.evaluator.confirmed_env
                    )
                    if r_tv.known and isinstance(r_tv.value, int) and r_tv.value <= 0:
                        self.emit_init_assign(
                            attr_name,
                            val_node.elt,
                            val_node.elt.lineno,
                            comp_env,
                            "folded",
                            tuple(comp_conds),
                            f"empty comprehension `{ast.unparse(gen.iter)}`",
                            cur_imports,
                            False,
                            False,
                        )
                        return
                for bound_name in _extract_target_names(gen.target):
                    comp_env[bound_name] = TriVal.unknown(
                        (bound_name,), symbolic_expr=""
                    )
                comp_conds.append(f"non-empty({ast.unparse(gen.iter)})")
                for filt in gen.ifs:
                    comp_conds.append(ast.unparse(filt))
            eff_st = "folded" if cur_state == "folded" else "candidate"
            self.emit_init_assign(
                attr_name,
                val_node.elt,
                val_node.elt.lineno,
                comp_env,
                eff_st,
                tuple(comp_conds),
                cur_excl,
                cur_imports,
                cur_des_ok,
                cur_saw_des,
            )
            return

        if isinstance(val_node, ast.Call):
            self.events.append(
                BranchEvent(
                    kind="self_attr_assign",
                    state=cur_state,
                    lineno=val_node.lineno,
                    expr=ast.unparse(val_node),
                    node=val_node,
                    path_conds=cur_conds,
                    excluded_by=cur_excl,
                    local_imports=cur_imports,
                    desired_match=(
                        cur_state == "candidate" and cur_des_ok and cur_saw_des
                    ),
                    target_attr=attr_name,
                )
            )
            fn_tail = ""
            if isinstance(val_node.func, ast.Name):
                fn_tail = val_node.func.id
            elif isinstance(val_node.func, ast.Attribute):
                fn_tail = val_node.func.attr
            if fn_tail in self.evaluator.layer_factory_names:
                # Only expand the `layer_fn` constructor parameter (arg[1] or keyword `layer_fn`),
                # never auxiliary callbacks like `stage_facts` (only called when pp_size > 1).
                layer_fn_nodes: list[ast.AST] = []
                if len(val_node.args) >= 2:
                    layer_fn_nodes.append(val_node.args[1])
                for kw in val_node.keywords:
                    if kw.arg == "layer_fn":
                        layer_fn_nodes.append(kw.value)
                for lf_node in layer_fn_nodes:
                    if isinstance(
                        lf_node,
                        (ast.Lambda, ast.ListComp, ast.List, ast.Tuple, ast.IfExp),
                    ):
                        self.emit_init_assign(
                            attr_name,
                            lf_node,
                            lf_node.lineno,
                            cur_env,
                            cur_state,
                            cur_conds,
                            cur_excl,
                            cur_imports,
                            cur_des_ok,
                            cur_saw_des,
                            allow_lambda_body=True,
                        )
            elif fn_tail in ("ModuleList", "Sequential", "ModuleDict"):
                for arg in val_node.args:
                    if isinstance(arg, (ast.ListComp, ast.List, ast.Tuple, ast.IfExp)):
                        self.emit_init_assign(
                            attr_name,
                            arg,
                            arg.lineno,
                            cur_env,
                            cur_state,
                            cur_conds,
                            cur_excl,
                            cur_imports,
                            cur_des_ok,
                            cur_saw_des,
                            allow_lambda_body=False,
                        )

    def run(
        self,
        func_node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        base_state: str = "selected",
        initial_conds: tuple[str, ...] = (),
        initial_assign_ast: AssignAstMap | None = None,
    ) -> tuple[list[BranchEvent], list[UnconfirmedCondition]]:
        self._walk(
            list(func_node.body),
            {},
            dict(initial_assign_ast or {}),
            (),
            initial_conds,
            True,
            False,
            base_state,
            "",
        )
        return self.events, self.unconfirmed

    def _walk(
        self,
        stmts: list[ast.stmt],
        local_env: dict[str, TriVal],
        local_assign_ast: AssignAstMap,
        local_imports: tuple[ImportFact, ...],
        path_conds: tuple[str, ...],
        desired_ok: bool,
        saw_desired: bool,
        state: str,
        excluded_by: str,
    ) -> tuple[
        dict[str, TriVal],
        AssignAstMap,
        tuple[ImportFact, ...],
        tuple[str, ...],
        bool,
        bool,
        str,
        str,
        bool,
        bool,
    ]:
        frame = _WalkFrame(
            env=dict(local_env),
            assign_ast=dict(local_assign_ast),
            imports=list(local_imports),
            conds=path_conds,
            des_ok=desired_ok,
            saw_des=saw_desired,
            state=state,
            excl=excluded_by,
        )
        for stmt in stmts:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                frame.imports.extend(self.evaluator._extract_import_facts(stmt))
            elif isinstance(stmt, ast.Assign):
                self._walk_assign(stmt, frame)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                self._walk_ann_assign(stmt, frame)
            elif isinstance(stmt, ast.Assert):
                self._walk_assert(stmt, frame)
            elif isinstance(stmt, ast.Return):
                self._walk_return(stmt, frame)
            elif isinstance(stmt, ast.Raise):
                frame.terminated = True
                frame.had_exit = True
                frame.state = "folded"
                if not frame.excl:
                    frame.excl = f"unreachable after raise at line {stmt.lineno}"
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                self.events.append(
                    BranchEvent(
                        kind="call",
                        state=frame.state,
                        lineno=stmt.lineno,
                        expr=ast.unparse(stmt.value),
                        node=stmt.value,
                        path_conds=frame.conds,
                        excluded_by=frame.excl,
                        local_imports=tuple(frame.imports),
                        desired_match=(
                            frame.state == "candidate"
                            and frame.des_ok
                            and frame.saw_des
                        ),
                    )
                )
            elif isinstance(stmt, ast.If):
                self._walk_if(stmt, frame)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                self._walk_with(stmt, frame)
            elif isinstance(stmt, (ast.Try, ast.TryStar)):
                self._walk_try(stmt, frame)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                self._walk_loop(stmt, frame)
            elif isinstance(stmt, ast.Match):
                self._walk_match(stmt, frame)
        return (
            frame.env,
            frame.assign_ast,
            tuple(frame.imports),
            frame.conds,
            frame.des_ok,
            frame.saw_des,
            frame.state,
            frame.excl,
            frame.terminated,
            frame.had_exit,
        )

    def _walk_assign(self, stmt: ast.Assign, frame: _WalkFrame) -> None:
        tv = self.evaluator.eval_expr(
            stmt.value, frame.env, self.evaluator.confirmed_env
        )
        rhs_str = ast.unparse(stmt.value)
        for tgt in stmt.targets:
            if isinstance(tgt, ast.Name):
                frame.env[tgt.id] = tv
                frame.assign_ast[tgt.id] = (
                    stmt.value,
                    tuple(frame.imports),
                    stmt.lineno,
                )
            elif isinstance(tgt, (ast.Tuple, ast.List)):
                for idx, elt in enumerate(tgt.elts):
                    if isinstance(elt, ast.Name):
                        if (
                            tv.known
                            and isinstance(tv.value, (tuple, list))
                            and idx < len(tv.value)
                        ):
                            frame.env[elt.id] = TriVal.from_known(tv.value[idx])
                        else:
                            idx_expr = f"{rhs_str}[{idx}]"
                            frame.env[elt.id] = TriVal.unknown(
                                (idx_expr,), symbolic_expr=idx_expr
                            )
                    elif (
                        self.collect_init_sites
                        and isinstance(elt, ast.Attribute)
                        and isinstance(elt.value, ast.Name)
                        and elt.value.id == "self"
                        and idx == 0
                    ):
                        # Handles tuple-unpacking layer factories such as `self.layers, ... = factory(...)`
                        self.emit_init_assign(
                            elt.attr,
                            stmt.value,
                            stmt.lineno,
                            frame.env,
                            frame.state,
                            frame.conds,
                            frame.excl,
                            tuple(frame.imports),
                            frame.des_ok,
                            frame.saw_des,
                        )
            elif (
                self.collect_init_sites
                and isinstance(tgt, ast.Attribute)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == "self"
            ):
                self.emit_init_assign(
                    tgt.attr,
                    stmt.value,
                    stmt.lineno,
                    frame.env,
                    frame.state,
                    frame.conds,
                    frame.excl,
                    tuple(frame.imports),
                    frame.des_ok,
                    frame.saw_des,
                )
        if isinstance(stmt.value, ast.Call):
            self.events.append(
                BranchEvent(
                    kind="call",
                    state=frame.state,
                    lineno=stmt.lineno,
                    expr=rhs_str,
                    node=stmt.value,
                    path_conds=frame.conds,
                    excluded_by=frame.excl,
                    local_imports=tuple(frame.imports),
                    desired_match=(
                        frame.state == "candidate" and frame.des_ok and frame.saw_des
                    ),
                )
            )

    def _walk_ann_assign(self, stmt: ast.AnnAssign, frame: _WalkFrame) -> None:
        assert stmt.value is not None
        tv = self.evaluator.eval_expr(
            stmt.value, frame.env, self.evaluator.confirmed_env
        )
        if isinstance(stmt.target, ast.Name):
            frame.env[stmt.target.id] = tv
            frame.assign_ast[stmt.target.id] = (
                stmt.value,
                tuple(frame.imports),
                stmt.lineno,
            )
        elif (
            self.collect_init_sites
            and isinstance(stmt.target, ast.Attribute)
            and isinstance(stmt.target.value, ast.Name)
            and stmt.target.value.id == "self"
        ):
            self.emit_init_assign(
                stmt.target.attr,
                stmt.value,
                stmt.lineno,
                frame.env,
                frame.state,
                frame.conds,
                frame.excl,
                tuple(frame.imports),
                frame.des_ok,
                frame.saw_des,
            )

    def _walk_assert(self, stmt: ast.Assert, frame: _WalkFrame) -> None:
        cond_str = ast.unparse(stmt.test)
        tv = self.evaluator.eval_expr(
            stmt.test, frame.env, self.evaluator.confirmed_env
        )
        tri = tv.to_tristate()
        if frame.state != "folded" and tri == TriState.FALSE:
            # Confirmed failed precondition halts reachable construction and folds tail
            self.events.append(
                BranchEvent(
                    kind="assert_failed",
                    state="failed_precondition",
                    lineno=stmt.lineno,
                    expr=cond_str,
                    node=stmt,
                    path_conds=frame.conds,
                    excluded_by=f"assert {cond_str} == False",
                    local_imports=tuple(frame.imports),
                )
            )
            frame.state = "folded"
            frame.excl = f"assert {cond_str} == False"
            frame.terminated = True
            frame.had_exit = True
            return
        if frame.state != "folded" and tri == TriState.UNKNOWN:
            self.record_unconfirmed(
                tv.missing or (cond_str,),
                stmt.lineno,
                category="assert_precondition",
                reason=f"Precondition `assert {cond_str}` is unconfirmed.",
            )
        self.events.append(
            BranchEvent(
                kind="assert",
                state=frame.state,
                lineno=stmt.lineno,
                expr=cond_str,
                node=stmt,
                path_conds=frame.conds,
                excluded_by=frame.excl,
                local_imports=tuple(frame.imports),
            )
        )

    def _walk_return(self, stmt: ast.Return, frame: _WalkFrame) -> None:
        if isinstance(stmt.value, ast.Call):
            self.events.append(
                BranchEvent(
                    kind="return_call",
                    state=frame.state,
                    lineno=stmt.lineno,
                    expr=ast.unparse(stmt.value),
                    node=stmt.value,
                    path_conds=frame.conds,
                    excluded_by=frame.excl,
                    local_imports=tuple(frame.imports),
                    desired_match=(
                        frame.state == "candidate" and frame.des_ok and frame.saw_des
                    ),
                )
            )
        elif stmt.value is not None:
            res_node = None
            res_imps: tuple[ImportFact, ...] = ()
            res_line = 0
            if isinstance(stmt.value, ast.Name) and stmt.value.id in frame.assign_ast:
                res_node, res_imps, res_line = frame.assign_ast[stmt.value.id]
            self.events.append(
                BranchEvent(
                    kind="return_ref",
                    state=frame.state,
                    lineno=stmt.lineno,
                    expr=ast.unparse(stmt.value),
                    node=stmt.value,
                    path_conds=frame.conds,
                    excluded_by=frame.excl,
                    local_imports=tuple(frame.imports),
                    desired_match=(
                        frame.state == "candidate" and frame.des_ok and frame.saw_des
                    ),
                    resolved_assign_node=res_node,
                    resolved_assign_imports=res_imps,
                    resolved_assign_line=res_line,
                )
            )
        frame.terminated = True
        frame.had_exit = True
        # Walk remaining dead tail statements as folded rather than silently dropping
        frame.state = "folded"
        if not frame.excl:
            frame.excl = f"unreachable after return at line {stmt.lineno}"

    def _walk_if(self, stmt: ast.If, frame: _WalkFrame) -> None:
        cond_str = ast.unparse(stmt.test)
        neg_str = _negate_cond_node(stmt.test)
        tv = self.evaluator.eval_expr(
            stmt.test, frame.env, self.evaluator.confirmed_env
        )
        tri = tv.to_tristate()
        if frame.state == "folded":
            self._walk(
                stmt.body,
                frame.env,
                frame.assign_ast,
                tuple(frame.imports),
                (*frame.conds, cond_str),
                False,
                False,
                "folded",
                frame.excl,
            )
            if stmt.orelse:
                self._walk(
                    stmt.orelse,
                    frame.env,
                    frame.assign_ast,
                    tuple(frame.imports),
                    (*frame.conds, neg_str),
                    False,
                    False,
                    "folded",
                    frame.excl,
                )
            return

        if tri == TriState.TRUE:
            (
                env_t,
                ast_t,
                imp_t,
                conds_t,
                dok_t,
                sdes_t,
                st_t,
                excl_t,
                term_t,
                exit_t,
            ) = self._walk(
                stmt.body,
                frame.env,
                frame.assign_ast,
                tuple(frame.imports),
                (*frame.conds, cond_str),
                frame.des_ok,
                frame.saw_des,
                frame.state,
                "",
            )
            if stmt.orelse:
                self._walk(
                    stmt.orelse,
                    frame.env,
                    frame.assign_ast,
                    tuple(frame.imports),
                    (*frame.conds, neg_str),
                    False,
                    False,
                    "folded",
                    f"{cond_str} == True",
                )
            frame.env = env_t
            frame.assign_ast = ast_t
            frame.imports = list(imp_t)
            frame.had_exit = frame.had_exit or exit_t
            if term_t:
                frame.terminated = True
                frame.state = "folded"
                frame.excl = excl_t or f"{cond_str} == True (early return)"
            else:
                frame.conds = conds_t
                frame.des_ok = dok_t
                frame.saw_des = sdes_t
                frame.state = st_t
                frame.excl = excl_t
        elif tri == TriState.FALSE:
            self._walk(
                stmt.body,
                frame.env,
                frame.assign_ast,
                tuple(frame.imports),
                (*frame.conds, cond_str),
                False,
                False,
                "folded",
                f"{cond_str} == False",
            )
            if stmt.orelse:
                is_elif = len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If)
                next_conds = frame.conds if is_elif else (*frame.conds, neg_str)
                (
                    env_f,
                    ast_f,
                    imp_f,
                    conds_f,
                    dok_f,
                    sdes_f,
                    st_f,
                    excl_f,
                    term_f,
                    exit_f,
                ) = self._walk(
                    stmt.orelse,
                    frame.env,
                    frame.assign_ast,
                    tuple(frame.imports),
                    next_conds,
                    frame.des_ok,
                    frame.saw_des,
                    frame.state,
                    "",
                )
                frame.env = env_f
                frame.assign_ast = ast_f
                frame.imports = list(imp_f)
                frame.had_exit = frame.had_exit or exit_f
                if term_f:
                    frame.terminated = True
                    frame.state = "folded"
                    frame.excl = excl_f or f"{cond_str} == False (else returned)"
                else:
                    frame.conds = conds_f
                    frame.des_ok = dok_f
                    frame.saw_des = sdes_f
                    frame.state = st_f
                    frame.excl = excl_f
        else:
            if not self.collect_init_sites or any(
                isinstance(n, (ast.Assign, ast.AnnAssign, ast.Return))
                for n in ast.walk(stmt)
            ):
                self.record_unconfirmed(
                    tv.missing or (cond_str,),
                    stmt.lineno,
                    reason=f"Branch `{cond_str}` could not be evaluated from confirmed inputs.",
                )
            comb_tri = (
                self.evaluator.eval_expr(
                    stmt.test, frame.env, self.evaluator.combined_env
                ).to_tristate()
                if self.evaluator.desired_env
                else TriState.UNKNOWN
            )
            t_des_ok = frame.des_ok and (comb_tri == TriState.TRUE)
            t_saw = frame.saw_des or (comb_tri == TriState.TRUE)
            f_des_ok = frame.des_ok and (comb_tri == TriState.FALSE)
            f_saw = frame.saw_des or (comb_tri == TriState.FALSE)

            (
                env_t,
                ast_t,
                imp_t,
                conds_t,
                dok_t,
                sdes_t,
                st_t,
                _ex_t,
                term_t,
                exit_t,
            ) = self._walk(
                stmt.body,
                frame.env,
                frame.assign_ast,
                tuple(frame.imports),
                (*frame.conds, cond_str),
                t_des_ok,
                t_saw,
                "candidate",
                "",
            )
            env_f = dict(frame.env)
            ast_f = dict(frame.assign_ast)
            imp_f = tuple(frame.imports)
            conds_f = (*frame.conds, neg_str)
            dok_f = f_des_ok
            sdes_f = f_saw
            st_f = "candidate"
            term_f = False
            exit_f = False
            if stmt.orelse:
                (
                    env_f,
                    ast_f,
                    imp_f,
                    conds_f,
                    dok_f,
                    sdes_f,
                    st_f,
                    _ex_f,
                    term_f,
                    exit_f,
                ) = self._walk(
                    stmt.orelse,
                    frame.env,
                    frame.assign_ast,
                    tuple(frame.imports),
                    (*frame.conds, neg_str),
                    f_des_ok,
                    f_saw,
                    "candidate",
                    "",
                )
            frame.had_exit = frame.had_exit or exit_t or exit_f
            if term_t and term_f:
                frame.terminated = True
                frame.state = "folded"
                frame.excl = f"both branches of `{cond_str}` terminated"
            elif term_t and not term_f:
                frame.env = env_f
                frame.assign_ast = ast_f
                frame.imports = list(imp_f)
                frame.conds = conds_f
                frame.des_ok = dok_f
                frame.saw_des = sdes_f
                frame.state = st_f
            elif term_f and not term_t:
                frame.env = env_t
                frame.assign_ast = ast_t
                frame.imports = list(imp_t)
                frame.conds = conds_t
                frame.des_ok = dok_t
                frame.saw_des = sdes_t
                frame.state = st_t
            else:
                for k in set(env_t) | set(env_f):
                    if env_t.get(k) == env_f.get(k) and k in env_t:
                        frame.env[k] = env_t[k]
                    elif k in env_t or k in env_f:
                        frame.env[k] = TriVal.unknown((k,), symbolic_expr=k)
                for k in set(ast_t) | set(ast_f):
                    if ast_t.get(k) == ast_f.get(k) and k in ast_t:
                        frame.assign_ast[k] = ast_t[k]
                    else:
                        frame.assign_ast.pop(k, None)
                if exit_t or exit_f:
                    # Double-unknown nested early exit: fallthrough is only conditionally reachable
                    frame.state = "candidate"
                    extra_t = conds_t[len(frame.conds) :]
                    extra_f = conds_f[len(frame.conds) :]
                    disj_parts = []
                    if extra_t:
                        disj_parts.append(f"({join_conds(extra_t)})")
                    if extra_f:
                        disj_parts.append(f"({join_conds(extra_f)})")
                    if disj_parts:
                        frame.conds = (*frame.conds, " or ".join(disj_parts))

    def _walk_with(self, stmt: ast.With | ast.AsyncWith, frame: _WalkFrame) -> None:
        with_env = dict(frame.env)
        with_assign_ast = dict(frame.assign_ast)
        for item in stmt.items:
            if isinstance(item.context_expr, ast.Call):
                self.events.append(
                    BranchEvent(
                        kind="call",
                        state=frame.state,
                        lineno=stmt.lineno,
                        expr=ast.unparse(item.context_expr),
                        node=item.context_expr,
                        path_conds=frame.conds,
                        excluded_by=frame.excl,
                        local_imports=tuple(frame.imports),
                        desired_match=(
                            frame.state == "candidate"
                            and frame.des_ok
                            and frame.saw_des
                        ),
                    )
                )
            if item.optional_vars is not None:
                for bname in _extract_target_names(item.optional_vars):
                    with_env[bname] = TriVal.unknown((bname,), symbolic_expr=bname)
                    with_assign_ast.pop(bname, None)
        (
            env_w,
            ast_w,
            imp_w,
            conds_w,
            dok_w,
            sdes_w,
            st_w,
            excl_w,
            term_w,
            exit_w,
        ) = self._walk(
            stmt.body,
            with_env,
            with_assign_ast,
            tuple(frame.imports),
            frame.conds,
            frame.des_ok,
            frame.saw_des,
            frame.state,
            frame.excl,
        )
        frame.env = env_w
        frame.assign_ast = ast_w
        frame.imports = list(imp_w)
        frame.conds = conds_w
        frame.des_ok = dok_w
        frame.saw_des = sdes_w
        frame.state = st_w
        frame.excl = excl_w
        frame.had_exit = frame.had_exit or exit_w
        if term_w:
            frame.terminated = True

    def _walk_try(self, stmt: ast.Try | ast.TryStar, frame: _WalkFrame) -> None:
        entry_state = frame.state
        entry_excl = frame.excl
        has_non_raise_handler = any(
            not (len(h.body) == 1 and isinstance(h.body[0], ast.Raise))
            for h in stmt.handlers
        )
        if frame.state != "folded" and stmt.handlers:
            self.record_unconfirmed(
                (f"try@{stmt.lineno}",),
                stmt.lineno,
                category="control_flow",
                reason="Exception control flow (`try/except`) cannot be statically decided; walking both try and handler blocks conservatively.",
            )
        body_state = (
            "folded"
            if frame.state == "folded"
            else ("candidate" if has_non_raise_handler else frame.state)
        )
        (
            env_b,
            ast_b,
            imp_b,
            conds_b,
            dok_b,
            sdes_b,
            st_b,
            excl_b,
            term_b,
            exit_b,
        ) = self._walk(
            stmt.body,
            frame.env,
            frame.assign_ast,
            tuple(frame.imports),
            frame.conds,
            frame.des_ok,
            frame.saw_des,
            body_state,
            frame.excl,
        )
        # An exception may fire at any point inside `try`, including between a write
        # and a later restore, so unconditionally invalidate every `try_written` name.
        try_written = _collect_assigned_names(stmt.body)
        handler_base_env = dict(frame.env)
        handler_base_ast = dict(frame.assign_ast)
        for nm in try_written:
            handler_base_env[nm] = TriVal.unknown((nm,), symbolic_expr=nm)
            handler_base_ast.pop(nm, None)

        live_branches: list[
            tuple[
                dict[str, TriVal],
                dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]],
                tuple[ImportFact, ...],
            ]
        ] = []
        exit_o = False
        if not term_b:
            if stmt.orelse:
                env_o, ast_o, imp_o, _, _, _, _, _, term_o, exit_o = self._walk(
                    stmt.orelse,
                    env_b,
                    ast_b,
                    imp_b,
                    (*frame.conds, "try:else"),
                    dok_b,
                    sdes_b,
                    "folded" if frame.state == "folded" else "candidate",
                    frame.excl,
                )
                frame.had_exit = frame.had_exit or exit_o
                if not term_o:
                    live_branches.append((env_o, ast_o, imp_o))
            else:
                live_branches.append((env_b, ast_b, imp_b))
        elif stmt.orelse:
            self._walk(
                stmt.orelse,
                env_b,
                ast_b,
                imp_b,
                (*frame.conds, "try:else"),
                False,
                False,
                "folded",
                excl_b or f"try body at line {stmt.lineno} terminated",
            )

        handler_terms: list[bool] = []
        any_handler_exit = False
        for h in stmt.handlers:
            exc_lbl = ast.unparse(h.type) if h.type is not None else "Exception"
            h_in_env = dict(handler_base_env)
            h_in_ast = dict(handler_base_ast)
            if h.name:
                h_in_env[h.name] = TriVal.unknown((h.name,), symbolic_expr=h.name)
                h_in_ast.pop(h.name, None)
            env_h, ast_h, imp_h, _, _, _, _, _, term_h, exit_h = self._walk(
                h.body,
                h_in_env,
                h_in_ast,
                tuple(frame.imports),
                (*frame.conds, f"except {exc_lbl}"),
                False,
                False,
                "folded" if frame.state == "folded" else "candidate",
                frame.excl,
            )
            handler_terms.append(term_h)
            any_handler_exit = any_handler_exit or exit_h
            frame.had_exit = frame.had_exit or exit_h
            if not term_h:
                live_branches.append((env_h, ast_h, imp_h))

        frame.had_exit = frame.had_exit or exit_b
        all_terminated = (
            (not live_branches)
            and (term_b or bool(stmt.orelse))
            and (not stmt.handlers or all(handler_terms))
        )

        if live_branches:
            merged_env, merged_ast, merged_imp = _join_branch_states(
                frame.env, frame.assign_ast, tuple(frame.imports), live_branches
            )
            frame.env = merged_env
            frame.assign_ast = merged_ast
            frame.imports = list(merged_imp)
            if (
                has_non_raise_handler or term_b or exit_b or exit_o or any_handler_exit
            ) and frame.state != "folded":
                frame.state = "candidate"
        elif all_terminated:
            frame.terminated = True
            frame.state = "folded"
            frame.excl = (
                excl_b or f"all try/except branches at line {stmt.lineno} terminated"
            )

        if stmt.finalbody:
            # `finally` runs on both normal and abrupt exits; invalidate all names written
            # in `try`/handlers/`orelse` when abrupt paths exist so stale pre-try values never fold.
            fin_in_env = dict(frame.env)
            fin_in_ast = dict(frame.assign_ast)
            if all_terminated or stmt.handlers or exit_b or exit_o:
                all_try_written = set(try_written) | _collect_assigned_names(
                    stmt.orelse
                )
                for h in stmt.handlers:
                    all_try_written |= _collect_assigned_names(h.body)
                for nm in all_try_written:
                    fin_in_env[nm] = TriVal.unknown((nm,), symbolic_expr=nm)
                    fin_in_ast.pop(nm, None)
            fin_state = (
                "folded"
                if entry_state == "folded"
                else ("candidate" if all_terminated else frame.state)
            )
            fin_excl = (
                entry_excl
                if entry_state == "folded"
                else ("" if all_terminated else frame.excl)
            )
            (
                env_f,
                ast_f,
                imp_f,
                conds_f,
                dok_f,
                sdes_f,
                st_f,
                excl_f,
                term_f,
                exit_f,
            ) = self._walk(
                stmt.finalbody,
                fin_in_env,
                fin_in_ast,
                tuple(frame.imports),
                frame.conds,
                frame.des_ok,
                frame.saw_des,
                fin_state,
                fin_excl,
            )
            frame.had_exit = frame.had_exit or exit_f
            if not all_terminated and entry_state != "folded":
                frame.env = env_f
                frame.assign_ast = ast_f
                frame.imports = list(imp_f)
                if term_f:
                    frame.terminated = True
                    frame.state = "folded"
                    frame.excl = (
                        excl_f or f"finally block at line {stmt.lineno} terminated"
                    )

    def _walk_loop(
        self, stmt: ast.For | ast.AsyncFor | ast.While, frame: _WalkFrame
    ) -> None:
        loop_hdr = (
            f"for {ast.unparse(stmt.target)} in {ast.unparse(stmt.iter)}"
            if isinstance(stmt, (ast.For, ast.AsyncFor))
            else f"while {ast.unparse(stmt.test)}"
        )
        if frame.state != "folded":
            self.record_unconfirmed(
                (loop_hdr,),
                stmt.lineno,
                category="control_flow",
                reason=f"Loop `{loop_hdr}` iteration count cannot be statically decided; walking body conservatively as candidate.",
            )
        loop_state = "folded" if frame.state == "folded" else "candidate"
        mutated = _collect_assigned_names(stmt.body) | _collect_assigned_names(
            stmt.orelse
        )
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            mutated |= set(_extract_target_names(stmt.target))
        loop_in_env = dict(frame.env)
        loop_in_ast = dict(frame.assign_ast)
        for nm in mutated:
            loop_in_env[nm] = TriVal.unknown((nm,), symbolic_expr=nm)
            loop_in_ast.pop(nm, None)
        _, _, _, _, _, _, _, _, _, exit_l = self._walk(
            stmt.body,
            loop_in_env,
            loop_in_ast,
            tuple(frame.imports),
            (*frame.conds, loop_hdr),
            False,
            False,
            loop_state,
            frame.excl,
        )
        frame.had_exit = frame.had_exit or exit_l
        exit_o = False
        if stmt.orelse:
            _, _, _, _, _, _, _, _, _, exit_o = self._walk(
                stmt.orelse,
                loop_in_env,
                loop_in_ast,
                tuple(frame.imports),
                (*frame.conds, f"{loop_hdr}:else"),
                False,
                False,
                loop_state,
                frame.excl,
            )
            frame.had_exit = frame.had_exit or exit_o
        # After loop, any variable bound/mutated in loop target, body, or orelse is unknown,
        # and any potential early exit inside the loop makes fallthrough conditional.
        for nm in mutated:
            frame.env[nm] = TriVal.unknown((nm,), symbolic_expr=nm)
            frame.assign_ast.pop(nm, None)
        if (exit_l or exit_o) and frame.state != "folded":
            frame.state = "candidate"

    def _walk_match(self, stmt: ast.Match, frame: _WalkFrame) -> None:
        subj_str = ast.unparse(stmt.subject)
        if frame.state != "folded":
            self.record_unconfirmed(
                (f"match {subj_str}",),
                stmt.lineno,
                category="control_flow",
                reason=f"Pattern match `match {subj_str}` is walked conservatively across all cases.",
            )
        case_state = "folded" if frame.state == "folded" else "candidate"
        case_terms: list[bool] = []
        any_case_exit = False
        has_wildcard = False
        live_cases: list[
            tuple[
                dict[str, TriVal],
                dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]],
                tuple[ImportFact, ...],
            ]
        ] = []
        for case in stmt.cases:
            pat_str = ast.unparse(case.pattern)
            if (
                isinstance(case.pattern, ast.MatchAs)
                and case.pattern.pattern is None
                and case.guard is None
            ):
                has_wildcard = True
            cond_lbl = f"match {subj_str} case {pat_str}"
            if case.guard is not None:
                cond_lbl += f" if {ast.unparse(case.guard)}"
            c_in_env = dict(frame.env)
            c_in_ast = dict(frame.assign_ast)
            for bname in _extract_pattern_names(case.pattern):
                c_in_env[bname] = TriVal.unknown((bname,), symbolic_expr=bname)
                c_in_ast.pop(bname, None)
            env_c, ast_c, imp_c, _, _, _, _, _, term_c, exit_c = self._walk(
                case.body,
                c_in_env,
                c_in_ast,
                tuple(frame.imports),
                (*frame.conds, cond_lbl),
                False,
                False,
                case_state,
                frame.excl,
            )
            case_terms.append(term_c)
            any_case_exit = any_case_exit or exit_c
            frame.had_exit = frame.had_exit or exit_c
            if not term_c:
                live_cases.append((env_c, ast_c, imp_c))
        if not has_wildcard:
            # Fallthrough without matching any case retains pre-match state
            live_cases.append(
                (dict(frame.env), dict(frame.assign_ast), tuple(frame.imports))
            )
        if has_wildcard and case_terms and all(case_terms):
            frame.terminated = True
            frame.state = "folded"
            frame.excl = f"all match cases of `{subj_str}` terminated"
        elif live_cases:
            frame.env, frame.assign_ast, merged_imp = _join_branch_states(
                frame.env, frame.assign_ast, tuple(frame.imports), live_cases
            )
            frame.imports = list(merged_imp)
            if (any(case_terms) or any_case_exit) and frame.state != "folded":
                frame.state = "candidate"
