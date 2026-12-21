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

AssignAstMap = dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]]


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
            for sub in ast.walk(st):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    names.add(sub.target.id)

    visit(stmts)
    return names


def negate_cond_str(cond: str) -> str:
    """Parse-and-negate helper for string conditions."""
    try:
        return _negate_cond_node(ast.parse(cond, mode="eval").body)
    except SyntaxError:
        return f"not ({cond.strip()})"


@dataclass
class _WalkFrame:
    """Structured control-flow state threaded through statement and expression evaluation."""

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

    @property
    def is_desired_match(self) -> bool:
        return self.state == "candidate" and self.des_ok and self.saw_des

    def fork(
        self,
        *,
        env: dict[str, TriVal] | None = None,
        assign_ast: AssignAstMap | None = None,
        imports: list[ImportFact] | None = None,
        conds: tuple[str, ...] | None = None,
        des_ok: bool | None = None,
        saw_des: bool | None = None,
        state: str | None = None,
        excl: str | None = None,
    ) -> _WalkFrame:
        return _WalkFrame(
            env=dict(self.env if env is None else env),
            assign_ast=dict(self.assign_ast if assign_ast is None else assign_ast),
            imports=list(self.imports if imports is None else imports),
            conds=self.conds if conds is None else conds,
            des_ok=self.des_ok if des_ok is None else des_ok,
            saw_des=self.saw_des if saw_des is None else saw_des,
            state=self.state if state is None else state,
            excl=self.excl if excl is None else excl,
        )

    def fork_folded(
        self,
        *,
        conds: tuple[str, ...] | None = None,
        excl: str | None = None,
        env: dict[str, TriVal] | None = None,
        assign_ast: AssignAstMap | None = None,
    ) -> _WalkFrame:
        return self.fork(
            env=env,
            assign_ast=assign_ast,
            conds=conds,
            des_ok=False,
            saw_des=False,
            state="folded",
            excl=self.excl if excl is None else excl,
        )

    def adopt(self, other: _WalkFrame, *, include_control: bool = True) -> None:
        self.env = other.env
        self.assign_ast = other.assign_ast
        self.imports = other.imports
        if include_control:
            self.conds = other.conds
            self.des_ok = other.des_ok
            self.saw_des = other.saw_des
            self.state = other.state
            self.excl = other.excl

    def invalidate_names(self, names: set[str] | list[str]) -> None:
        for nm in names:
            self.env[nm] = TriVal.unknown((nm,), symbolic_expr=nm)
            self.assign_ast.pop(nm, None)


def _join_branch_frames(target: _WalkFrame, branches: list[_WalkFrame]) -> None:
    """Conservatively merge environments, assign ASTs, and imports across live branches."""
    if not branches:
        return
    if len(branches) == 1:
        target.env = dict(branches[0].env)
        target.assign_ast = dict(branches[0].assign_ast)
        target.imports = list(branches[0].imports)
        return

    merged_env: dict[str, TriVal] = {}
    all_env_keys: set[str] = set()
    for b in branches:
        all_env_keys.update(b.env.keys())
    for k in all_env_keys:
        if all(k in b.env for b in branches):
            first = branches[0].env[k]
            if all(b.env[k] == first for b in branches[1:]):
                merged_env[k] = first
            else:
                merged_env[k] = TriVal.unknown((k,), symbolic_expr=k)
        else:
            merged_env[k] = TriVal.unknown((k,), symbolic_expr=k)

    merged_ast: AssignAstMap = {}
    all_ast_keys: set[str] = set()
    for b in branches:
        all_ast_keys.update(b.assign_ast.keys())
    for k in all_ast_keys:
        if all(k in b.assign_ast for b in branches):
            first_ast = branches[0].assign_ast[k]
            if all(b.assign_ast[k] == first_ast for b in branches[1:]):
                merged_ast[k] = first_ast

    merged_imports = list(target.imports)
    seen_imp = set(merged_imports)
    for b in branches:
        for imp in b.imports:
            if imp not in seen_imp:
                seen_imp.add(imp)
                merged_imports.append(imp)

    target.env = merged_env
    target.assign_ast = merged_ast
    target.imports = merged_imports


@dataclass
class _FunctionEvaluator:
    evaluator: TriStateEvaluator
    symbol_name: str
    collect_init_sites: bool = False
    events: list[BranchEvent] = field(default_factory=list)
    unconfirmed: list[UnconfirmedCondition] = field(default_factory=list)
    seen_unconf: set[tuple[str, int]] = field(default_factory=set)

    def emit_event(
        self,
        kind: str,
        frame: _WalkFrame,
        lineno: int,
        expr: str,
        node: ast.AST,
        *,
        state: str | None = None,
        excl: str | None = None,
        track_desired: bool = True,
        target_attr: str = "",
        resolved_assign_node: ast.AST | None = None,
        resolved_assign_imports: tuple[ImportFact, ...] = (),
        resolved_assign_line: int = 0,
    ) -> None:
        self.events.append(
            BranchEvent(
                kind=kind,
                state=frame.state if state is None else state,
                lineno=lineno,
                expr=expr,
                node=node,
                path_conds=frame.conds,
                excluded_by=frame.excl if excl is None else excl,
                local_imports=tuple(frame.imports),
                desired_match=frame.is_desired_match if track_desired else False,
                target_attr=target_attr,
                resolved_assign_node=resolved_assign_node,
                resolved_assign_imports=resolved_assign_imports,
                resolved_assign_line=resolved_assign_line,
            )
        )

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
        frame: _WalkFrame,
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
                val_node.test, frame.env, self.evaluator.confirmed_env
            )
            tri = tv.to_tristate()
            true_conds = (*frame.conds, cond_str)
            false_conds = (*frame.conds, neg_str)
            if frame.state == "folded":
                self.emit_init_assign(
                    attr_name,
                    val_node.body,
                    lineno,
                    frame.fork_folded(conds=true_conds),
                    allow_lambda_body=allow_lambda_body,
                )
                self.emit_init_assign(
                    attr_name,
                    val_node.orelse,
                    lineno,
                    frame.fork_folded(conds=false_conds),
                    allow_lambda_body=allow_lambda_body,
                )
                return
            if tri == TriState.TRUE:
                self.emit_init_assign(
                    attr_name,
                    val_node.body,
                    lineno,
                    frame.fork(conds=true_conds, excl=""),
                    allow_lambda_body=allow_lambda_body,
                )
                self.emit_init_assign(
                    attr_name,
                    val_node.orelse,
                    lineno,
                    frame.fork_folded(conds=false_conds, excl=f"{cond_str} == True"),
                    allow_lambda_body=allow_lambda_body,
                )
            elif tri == TriState.FALSE:
                self.emit_init_assign(
                    attr_name,
                    val_node.body,
                    lineno,
                    frame.fork_folded(conds=true_conds, excl=f"{cond_str} == False"),
                    allow_lambda_body=allow_lambda_body,
                )
                self.emit_init_assign(
                    attr_name,
                    val_node.orelse,
                    lineno,
                    frame.fork(conds=false_conds, excl=""),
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
                    frame.fork(conds=true_conds, state="candidate", excl=""),
                    allow_lambda_body=allow_lambda_body,
                )
                self.emit_init_assign(
                    attr_name,
                    val_node.orelse,
                    lineno,
                    frame.fork(conds=false_conds, state="candidate", excl=""),
                    allow_lambda_body=allow_lambda_body,
                )
            return

        if isinstance(val_node, ast.Lambda):
            if allow_lambda_body:
                self.emit_init_assign(attr_name, val_node.body, val_node.lineno, frame)
            return

        if isinstance(val_node, (ast.List, ast.Tuple)):
            for elt in val_node.elts:
                self.emit_init_assign(attr_name, elt, elt.lineno, frame)
            return

        if isinstance(val_node, ast.ListComp):
            comp_conds = list(frame.conds)
            comp_env = dict(frame.env)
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
                        frame.fork_folded(
                            env=comp_env,
                            conds=tuple(comp_conds),
                            excl=f"empty comprehension iterable `{ast.unparse(gen.iter)}`",
                        ),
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
                            frame.fork_folded(
                                env=comp_env,
                                conds=tuple(comp_conds),
                                excl=f"empty comprehension `{ast.unparse(gen.iter)}`",
                            ),
                        )
                        return
                for bound_name in _extract_target_names(gen.target):
                    comp_env[bound_name] = TriVal.unknown(
                        (bound_name,), symbolic_expr=""
                    )
                comp_conds.append(f"non-empty({ast.unparse(gen.iter)})")
                for filt in gen.ifs:
                    comp_conds.append(ast.unparse(filt))
            eff_st = "folded" if frame.state == "folded" else "candidate"
            self.emit_init_assign(
                attr_name,
                val_node.elt,
                val_node.elt.lineno,
                frame.fork(env=comp_env, conds=tuple(comp_conds), state=eff_st),
            )
            return

        if isinstance(val_node, ast.Call):
            self.emit_event(
                "self_attr_assign",
                frame,
                val_node.lineno,
                ast.unparse(val_node),
                val_node,
                target_attr=attr_name,
            )
            fn_tail = ""
            if isinstance(val_node.func, ast.Name):
                fn_tail = val_node.func.id
            elif isinstance(val_node.func, ast.Attribute):
                fn_tail = val_node.func.attr
            if fn_tail in self.evaluator.layer_factory_names:
                # Expand only `layer_fn` (arg[1] or keyword), not auxiliary callbacks.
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
                            frame,
                            allow_lambda_body=True,
                        )
            elif fn_tail in ("ModuleList", "Sequential", "ModuleDict"):
                for arg in val_node.args:
                    if isinstance(arg, (ast.ListComp, ast.List, ast.Tuple, ast.IfExp)):
                        self.emit_init_assign(
                            attr_name,
                            arg,
                            arg.lineno,
                            frame,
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
        entry = _WalkFrame(
            env={},
            assign_ast=dict(initial_assign_ast or {}),
            imports=[],
            conds=initial_conds,
            des_ok=True,
            saw_des=False,
            state=base_state,
            excl="",
        )
        self._walk(list(func_node.body), entry)
        return self.events, self.unconfirmed

    def _walk(self, stmts: list[ast.stmt], frame: _WalkFrame) -> _WalkFrame:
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
                self.emit_event(
                    "call", frame, stmt.lineno, ast.unparse(stmt.value), stmt.value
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
        return frame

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
                        self.emit_init_assign(elt.attr, stmt.value, stmt.lineno, frame)
            elif (
                self.collect_init_sites
                and isinstance(tgt, ast.Attribute)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == "self"
            ):
                self.emit_init_assign(tgt.attr, stmt.value, stmt.lineno, frame)
        if isinstance(stmt.value, ast.Call):
            self.emit_event("call", frame, stmt.lineno, rhs_str, stmt.value)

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
            self.emit_init_assign(stmt.target.attr, stmt.value, stmt.lineno, frame)

    def _walk_assert(self, stmt: ast.Assert, frame: _WalkFrame) -> None:
        cond_str = ast.unparse(stmt.test)
        tv = self.evaluator.eval_expr(
            stmt.test, frame.env, self.evaluator.confirmed_env
        )
        tri = tv.to_tristate()
        if frame.state != "folded" and tri == TriState.FALSE:
            # Confirmed failed precondition halts reachable construction and folds tail.
            fail_excl = f"assert {cond_str} == False"
            self.emit_event(
                "assert_failed",
                frame,
                stmt.lineno,
                cond_str,
                stmt,
                state="failed_precondition",
                excl=fail_excl,
                track_desired=False,
            )
            frame.state = "folded"
            frame.excl = fail_excl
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
        self.emit_event(
            "assert", frame, stmt.lineno, cond_str, stmt, track_desired=False
        )

    def _walk_return(self, stmt: ast.Return, frame: _WalkFrame) -> None:
        if isinstance(stmt.value, ast.Call):
            self.emit_event(
                "return_call", frame, stmt.lineno, ast.unparse(stmt.value), stmt.value
            )
        elif stmt.value is not None:
            res_node = None
            res_imps: tuple[ImportFact, ...] = ()
            res_line = 0
            if isinstance(stmt.value, ast.Name) and stmt.value.id in frame.assign_ast:
                res_node, res_imps, res_line = frame.assign_ast[stmt.value.id]
            self.emit_event(
                "return_ref",
                frame,
                stmt.lineno,
                ast.unparse(stmt.value),
                stmt.value,
                resolved_assign_node=res_node,
                resolved_assign_imports=res_imps,
                resolved_assign_line=res_line,
            )
        frame.terminated = True
        frame.had_exit = True
        # Walk remaining dead tail statements as folded rather than silently dropping.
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
        true_conds = (*frame.conds, cond_str)
        false_conds = (*frame.conds, neg_str)

        if frame.state == "folded":
            self._walk(stmt.body, frame.fork_folded(conds=true_conds))
            if stmt.orelse:
                self._walk(stmt.orelse, frame.fork_folded(conds=false_conds))
            return

        if tri == TriState.TRUE:
            res_t = self._walk(stmt.body, frame.fork(conds=true_conds, excl=""))
            if stmt.orelse:
                self._walk(
                    stmt.orelse,
                    frame.fork_folded(conds=false_conds, excl=f"{cond_str} == True"),
                )
            frame.had_exit = frame.had_exit or res_t.had_exit
            if res_t.terminated:
                frame.adopt(res_t, include_control=False)
                frame.terminated = True
                frame.state = "folded"
                frame.excl = res_t.excl or f"{cond_str} == True (early return)"
            else:
                frame.adopt(res_t)
            return

        if tri == TriState.FALSE:
            self._walk(
                stmt.body,
                frame.fork_folded(conds=true_conds, excl=f"{cond_str} == False"),
            )
            if stmt.orelse:
                is_elif = len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If)
                next_conds = frame.conds if is_elif else false_conds
                res_f = self._walk(stmt.orelse, frame.fork(conds=next_conds, excl=""))
                frame.had_exit = frame.had_exit or res_f.had_exit
                if res_f.terminated:
                    frame.adopt(res_f, include_control=False)
                    frame.terminated = True
                    frame.state = "folded"
                    frame.excl = res_f.excl or f"{cond_str} == False (else returned)"
                else:
                    frame.adopt(res_f)
            return

        # Unknown condition: walk both branches as candidate and conservatively join.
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
        res_t = self._walk(
            stmt.body,
            frame.fork(
                conds=true_conds,
                des_ok=frame.des_ok and (comb_tri == TriState.TRUE),
                saw_des=frame.saw_des or (comb_tri == TriState.TRUE),
                state="candidate",
                excl="",
            ),
        )
        else_frame = frame.fork(
            conds=false_conds,
            des_ok=frame.des_ok and (comb_tri == TriState.FALSE),
            saw_des=frame.saw_des or (comb_tri == TriState.FALSE),
            state="candidate",
            excl="",
        )
        res_f = self._walk(stmt.orelse, else_frame) if stmt.orelse else else_frame

        frame.had_exit = frame.had_exit or res_t.had_exit or res_f.had_exit
        if res_t.terminated and res_f.terminated:
            frame.terminated = True
            frame.state = "folded"
            frame.excl = f"both branches of `{cond_str}` terminated"
        elif res_t.terminated:
            frame.adopt(res_f)
        elif res_f.terminated:
            frame.adopt(res_t)
        else:
            for k in set(res_t.env) | set(res_f.env):
                if res_t.env.get(k) == res_f.env.get(k) and k in res_t.env:
                    frame.env[k] = res_t.env[k]
                elif k in res_t.env or k in res_f.env:
                    frame.env[k] = TriVal.unknown((k,), symbolic_expr=k)
            for k in set(res_t.assign_ast) | set(res_f.assign_ast):
                if (
                    res_t.assign_ast.get(k) == res_f.assign_ast.get(k)
                    and k in res_t.assign_ast
                ):
                    frame.assign_ast[k] = res_t.assign_ast[k]
                else:
                    frame.assign_ast.pop(k, None)
            if res_t.had_exit or res_f.had_exit:
                # Double-unknown nested early exit: fallthrough is only conditionally reachable.
                frame.state = "candidate"
                extra_t = res_t.conds[len(frame.conds) :]
                extra_f = res_f.conds[len(frame.conds) :]
                disj_parts = []
                if extra_t:
                    disj_parts.append(f"({join_conds(extra_t)})")
                if extra_f:
                    disj_parts.append(f"({join_conds(extra_f)})")
                if disj_parts:
                    frame.conds = (*frame.conds, " or ".join(disj_parts))

    def _walk_with(self, stmt: ast.With | ast.AsyncWith, frame: _WalkFrame) -> None:
        inner = frame.fork()
        for item in stmt.items:
            if isinstance(item.context_expr, ast.Call):
                self.emit_event(
                    "call",
                    frame,
                    stmt.lineno,
                    ast.unparse(item.context_expr),
                    item.context_expr,
                )
            if item.optional_vars is not None:
                inner.invalidate_names(_extract_target_names(item.optional_vars))
        res = self._walk(stmt.body, inner)
        frame.adopt(res)
        frame.had_exit = frame.had_exit or res.had_exit
        if res.terminated:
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
        res_b = self._walk(stmt.body, frame.fork(state=body_state))

        # An exception may fire at any point inside `try`, including between a write
        # and a later restore, so unconditionally invalidate every `try_written` name.
        try_written = _collect_assigned_names(stmt.body)
        handler_base = frame.fork()
        handler_base.invalidate_names(try_written)

        live_branches: list[_WalkFrame] = []
        exit_o = False
        if not res_b.terminated:
            if stmt.orelse:
                res_o = self._walk(
                    stmt.orelse,
                    res_b.fork(
                        conds=(*frame.conds, "try:else"),
                        state="folded" if frame.state == "folded" else "candidate",
                        excl=frame.excl,
                    ),
                )
                exit_o = res_o.had_exit
                frame.had_exit = frame.had_exit or exit_o
                if not res_o.terminated:
                    live_branches.append(res_o)
            else:
                live_branches.append(res_b)
        elif stmt.orelse:
            self._walk(
                stmt.orelse,
                res_b.fork_folded(
                    conds=(*frame.conds, "try:else"),
                    excl=res_b.excl or f"try body at line {stmt.lineno} terminated",
                ),
            )

        handler_terms: list[bool] = []
        any_handler_exit = False
        for h in stmt.handlers:
            exc_lbl = ast.unparse(h.type) if h.type is not None else "Exception"
            h_frame = handler_base.fork(
                conds=(*frame.conds, f"except {exc_lbl}"),
                des_ok=False,
                saw_des=False,
                state="folded" if frame.state == "folded" else "candidate",
                excl=frame.excl,
            )
            if h.name:
                h_frame.invalidate_names([h.name])
            res_h = self._walk(h.body, h_frame)
            handler_terms.append(res_h.terminated)
            any_handler_exit = any_handler_exit or res_h.had_exit
            frame.had_exit = frame.had_exit or res_h.had_exit
            if not res_h.terminated:
                live_branches.append(res_h)

        frame.had_exit = frame.had_exit or res_b.had_exit
        all_terminated = (
            (not live_branches)
            and (res_b.terminated or bool(stmt.orelse))
            and (not stmt.handlers or all(handler_terms))
        )

        if live_branches:
            _join_branch_frames(frame, live_branches)
            if (
                has_non_raise_handler
                or res_b.terminated
                or res_b.had_exit
                or exit_o
                or any_handler_exit
            ) and frame.state != "folded":
                frame.state = "candidate"
        elif all_terminated:
            frame.terminated = True
            frame.state = "folded"
            frame.excl = (
                res_b.excl
                or f"all try/except branches at line {stmt.lineno} terminated"
            )

        if stmt.finalbody:
            # `finally` runs on both normal and abrupt exits; invalidate all names written
            # in `try`/handlers/`orelse` when abrupt paths exist so stale pre-try values never fold.
            fin_frame = frame.fork(
                state=(
                    "folded"
                    if entry_state == "folded"
                    else ("candidate" if all_terminated else frame.state)
                ),
                excl=(
                    entry_excl
                    if entry_state == "folded"
                    else ("" if all_terminated else frame.excl)
                ),
            )
            if all_terminated or stmt.handlers or res_b.had_exit or exit_o:
                all_try_written = set(try_written) | _collect_assigned_names(
                    stmt.orelse
                )
                for h in stmt.handlers:
                    all_try_written |= _collect_assigned_names(h.body)
                fin_frame.invalidate_names(all_try_written)
            res_f = self._walk(stmt.finalbody, fin_frame)
            frame.had_exit = frame.had_exit or res_f.had_exit
            if not all_terminated and entry_state != "folded":
                frame.adopt(res_f, include_control=False)
                if res_f.terminated:
                    frame.terminated = True
                    frame.state = "folded"
                    frame.excl = (
                        res_f.excl or f"finally block at line {stmt.lineno} terminated"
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
        loop_base = frame.fork(des_ok=False, saw_des=False, state=loop_state)
        loop_base.invalidate_names(mutated)

        res_l = self._walk(stmt.body, loop_base.fork(conds=(*frame.conds, loop_hdr)))
        frame.had_exit = frame.had_exit or res_l.had_exit
        exit_o = False
        if stmt.orelse:
            res_o = self._walk(
                stmt.orelse, loop_base.fork(conds=(*frame.conds, f"{loop_hdr}:else"))
            )
            exit_o = res_o.had_exit
            frame.had_exit = frame.had_exit or exit_o

        frame.invalidate_names(mutated)
        if (res_l.had_exit or exit_o) and frame.state != "folded":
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
        live_cases: list[_WalkFrame] = []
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
            c_frame = frame.fork(
                conds=(*frame.conds, cond_lbl),
                des_ok=False,
                saw_des=False,
                state=case_state,
            )
            c_frame.invalidate_names(_extract_pattern_names(case.pattern))
            res_c = self._walk(case.body, c_frame)
            case_terms.append(res_c.terminated)
            any_case_exit = any_case_exit or res_c.had_exit
            frame.had_exit = frame.had_exit or res_c.had_exit
            if not res_c.terminated:
                live_cases.append(res_c)
        if not has_wildcard:
            live_cases.append(frame.fork())
        if has_wildcard and case_terms and all(case_terms):
            frame.terminated = True
            frame.state = "folded"
            frame.excl = f"all match cases of `{subj_str}` terminated"
        elif live_cases:
            _join_branch_frames(frame, live_cases)
            if (any(case_terms) or any_case_exit) and frame.state != "folded":
                frame.state = "candidate"
