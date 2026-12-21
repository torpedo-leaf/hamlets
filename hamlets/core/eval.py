"""Pure-AST conservative Kleene three-valued static partial evaluation engine.

Framework-agnostic core module:
- Zero import or execution of target repository code.
- Never fabricates defaults for missing deployment inputs (missing => UNKNOWN).
- Strictly separates `confirmed` inputs (may fold provably False branches) from
  `desired` inputs (ranking only, never prunes any branch).
"""

from __future__ import annotations

import ast
import json
from collections import ChainMap
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from hamlets.core.index import ImportFact
from hamlets.core.graph import SnapshotGraph
from hamlets.schema import UnconfirmedCondition


class TriState(Enum):
    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class EnumSymbol:
    cls_name: str
    member: str
    normalized: str
    is_str_backed: bool = False
    is_int_enum: bool = False
    int_value: int | None = None
    str_value: str | None = None
    allow_name_str_match: bool = False


@dataclass(frozen=True)
class TriVal:
    known: bool
    value: Any = None
    missing: tuple[str, ...] = ()
    symbolic_expr: str = ""
    known_truth: bool | None = None  # Separates known truthiness (e.g. `unk or 2`) from known concrete value

    @classmethod
    def from_known(cls, value: Any) -> TriVal:
        if isinstance(value, EnumSymbol):
            if value.is_int_enum and value.int_value is not None:
                truth: bool | None = bool(value.int_value)
            elif value.is_str_backed and value.str_value is not None:
                truth = bool(value.str_value)
            else:
                truth = None
            return cls(known=True, value=value, missing=(), symbolic_expr="", known_truth=truth)
        return cls(known=True, value=value, missing=(), symbolic_expr="", known_truth=bool(value))

    @classmethod
    def unknown(cls, missing: tuple[str, ...], symbolic_expr: str = "", *, known_truth: bool | None = None) -> TriVal:
        dedup = tuple(dict.fromkeys(m for m in missing if m))
        return cls(known=False, value=None, missing=dedup, symbolic_expr=symbolic_expr, known_truth=known_truth)

    def to_tristate(self) -> TriState:
        if self.known_truth is not None:
            return TriState.TRUE if self.known_truth else TriState.FALSE
        if self.known and not isinstance(self.value, EnumSymbol):
            return TriState.TRUE if bool(self.value) else TriState.FALSE
        return TriState.UNKNOWN


def parse_typed_value(raw: str) -> Any:
    """Parse CLI string values into bool/None/int/float/str deterministically."""
    s = raw.strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "none":
        return None
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        pass
    return s


def _compare_values(op: ast.cmpop, lhs: Any, rhs: Any) -> bool | None:
    """Compare two statically known Python/Enum values conservatively; return None if incomparable."""
    # Membership checks delegate element-wise to equality so IntEnum/Enum members in tuples/lists/sets
    # preserve Python semantics and conservatively return None when any element is incomparable.
    if isinstance(op, (ast.In, ast.NotIn)):
        if not isinstance(rhs, (tuple, list, set, frozenset, str, dict)):
            return None
        if isinstance(lhs, EnumSymbol) or (
            isinstance(rhs, (tuple, list, set, frozenset)) and any(isinstance(x, EnumSymbol) for x in rhs)
        ):
            if isinstance(rhs, str):
                if isinstance(lhs, EnumSymbol) and lhs.is_str_backed:
                    if lhs.str_value is None:
                        return None
                    hit = lhs.str_value in rhs
                    return hit if isinstance(op, ast.In) else (not hit)
                return None
            saw_unknown = False
            for elem in rhs:
                eq = _compare_values(ast.Eq(), lhs, elem)
                if eq is True:
                    return True if isinstance(op, ast.In) else False
                if eq is None:
                    saw_unknown = True
            if saw_unknown:
                return None
            return False if isinstance(op, ast.In) else True
        try:
            return (lhs in rhs) if isinstance(op, ast.In) else (lhs not in rhs)
        except TypeError:
            return None

    if isinstance(lhs, EnumSymbol) or isinstance(rhs, EnumSymbol):
        # Identity comparisons against None are always False for valid Enum members
        if isinstance(op, (ast.Is, ast.IsNot)):
            if lhs is None or rhs is None:
                return False if isinstance(op, ast.Is) else True
            if isinstance(lhs, EnumSymbol) and isinstance(rhs, EnumSymbol):
                if lhs.cls_name != rhs.cls_name:
                    return False if isinstance(op, ast.Is) else True
                if lhs.member == rhs.member:
                    return True if isinstance(op, ast.Is) else False
                if lhs.is_int_enum and rhs.is_int_enum and lhs.int_value is not None and rhs.int_value is not None:
                    same = lhs.int_value == rhs.int_value
                    return same if isinstance(op, ast.Is) else (not same)
                if lhs.is_str_backed and rhs.is_str_backed and lhs.str_value is not None and rhs.str_value is not None:
                    same = lhs.str_value == rhs.str_value
                    return same if isinstance(op, ast.Is) else (not same)
                # Different member names without statically proven values may still be aliases -> UNKNOWN
                return None
            # An Enum member is never identical (`is`) to a plain int/bool/str
            return False if isinstance(op, ast.Is) else True

        # Unwrap IntEnum to its underlying int for equality/ordering (handles int, bool, cross-IntEnum)
        if isinstance(lhs, EnumSymbol) and lhs.is_int_enum:
            if lhs.int_value is None:
                return None
            lhs = lhs.int_value
        if isinstance(rhs, EnumSymbol) and rhs.is_int_enum:
            if rhs.int_value is None:
                return None
            rhs = rhs.int_value

        # Handle remaining non-IntEnum EnumSymbol pairs
        if isinstance(lhs, EnumSymbol) and isinstance(rhs, EnumSymbol):
            if lhs.cls_name != rhs.cls_name:
                if lhs.is_str_backed and rhs.is_str_backed and lhs.str_value is not None and rhs.str_value is not None:
                    eq: bool | None = lhs.str_value == rhs.str_value
                else:
                    return None
            elif lhs.member == rhs.member:
                eq = True
            elif lhs.is_str_backed and rhs.is_str_backed and lhs.str_value is not None and rhs.str_value is not None:
                eq = lhs.str_value == rhs.str_value
            else:
                eq = None
            if eq is None:
                return None
            if isinstance(op, ast.Eq):
                return eq
            if isinstance(op, ast.NotEq):
                return not eq
            return None
        if isinstance(lhs, EnumSymbol) and isinstance(rhs, str):
            if not lhs.is_str_backed:
                return None
            if lhs.allow_name_str_match:
                eq = lhs.normalized == rhs.strip().lower() or lhs.member == rhs
            elif lhs.str_value is not None:
                eq = lhs.str_value == rhs
            else:
                return None
            if isinstance(op, ast.Eq):
                return eq
            if isinstance(op, ast.NotEq):
                return not eq
            return None
        if isinstance(rhs, EnumSymbol) and isinstance(lhs, str):
            if not rhs.is_str_backed:
                return None
            if rhs.allow_name_str_match:
                eq = rhs.normalized == lhs.strip().lower() or rhs.member == lhs
            elif rhs.str_value is not None:
                eq = rhs.str_value == lhs
            else:
                return None
            if isinstance(op, ast.Eq):
                return eq
            if isinstance(op, ast.NotEq):
                return not eq
            return None
        # Any other remaining EnumSymbol comparison cannot be proven statically -> UNKNOWN
        if isinstance(lhs, EnumSymbol) or isinstance(rhs, EnumSymbol):
            return None

    try:
        if isinstance(op, ast.Eq):
            return bool(lhs == rhs)
        if isinstance(op, ast.NotEq):
            return bool(lhs != rhs)
        if isinstance(op, ast.Lt):
            return bool(lhs < rhs)
        if isinstance(op, ast.LtE):
            return bool(lhs <= rhs)
        if isinstance(op, ast.Gt):
            return bool(lhs > rhs)
        if isinstance(op, ast.GtE):
            return bool(lhs >= rhs)
        if isinstance(op, ast.Is):
            return lhs is rhs
        if isinstance(op, ast.IsNot):
            return lhs is not rhs
    except TypeError:
        return None
    return None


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
        if isinstance(node, ast.MatchAs) and node.name:
            names.append(node.name)
        elif isinstance(node, ast.MatchStar) and node.name:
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
            elif isinstance(st, ast.While):
                visit(st.body)
                visit(st.orelse)
            elif isinstance(st, ast.If):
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
        tuple[dict[str, TriVal], dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]], tuple[ImportFact, ...]]
    ],
) -> tuple[dict[str, TriVal], dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]], tuple[ImportFact, ...]]:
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


class TriStateEvaluator:
    """Conservative intra-function Kleene three-valued AST partial evaluator.

    - Local assignments strictly shadow global bindings.
    - Only `confirmed_env` may prune (fold) branches; `desired_env` only marks `desired_match`.
    - `assert` evaluating to FALSE halts reachable execution and folds subsequent statements.
    - Tracks simple local variable AST bindings so `backend = factory(...); return backend`
      and parameter substitution in 1-hop helper factories resolve cleanly.
    """

    def __init__(
        self,
        graph: SnapshotGraph,
        rel_path: str,
        confirmed_env: Mapping[str, Any],
        desired_env: Mapping[str, Any] | None = None,
        *,
        str_comparable_enums: frozenset[str] = frozenset(),
        layer_factory_names: frozenset[str] = frozenset(),
    ) -> None:
        self.graph = graph
        self.rel_path = rel_path
        self.confirmed_env = confirmed_env
        self.desired_env = desired_env or {}
        self.combined_env = ChainMap(self.confirmed_env, self.desired_env)
        self.str_comparable_enums = str_comparable_enums
        self.layer_factory_names = layer_factory_names

    def _resolve_enum_attr(self, cls_name: str, member: str) -> TriVal | None:
        targets = self.graph.resolve_name_in_module(self.rel_path, cls_name)
        for cid in targets:
            cnode = self.graph.classes.get(cid)
            if not cnode:
                continue
            base_names = {b.expr.split(".")[-1] for b in cnode.decl.bases}
            is_enum_cls = any("Enum" in bn for bn in base_names)
            is_int_enum = ("IntEnum" in base_names) or ("int" in base_names and is_enum_cls)
            is_str_enum = (
                ("StrEnum" in base_names)
                or ("str" in base_names and is_enum_cls)
                or cls_name in self.str_comparable_enums
            )
            for ca in cnode.decl.class_attrs:
                if ca.name == member:
                    if not is_enum_cls:
                        if ca.value_repr:
                            try:
                                return TriVal.from_known(ast.literal_eval(ca.value_repr))
                            except (ValueError, SyntaxError):
                                pass
                        return None
                    norm = member.lower()
                    int_val: int | None = None
                    str_val: str | None = None
                    if ca.value_repr:
                        try:
                            lit = ast.literal_eval(ca.value_repr)
                            if isinstance(lit, str):
                                str_val = lit
                                norm = lit.lower()
                            elif isinstance(lit, int) and not isinstance(lit, bool):
                                int_val = lit
                        except (ValueError, SyntaxError):
                            pass
                    if is_int_enum and int_val is None:
                        # IntEnum without statically resolvable integer literal must remain UNKNOWN
                        return TriVal.unknown((f"{cls_name}.{member}",), symbolic_expr=f"{cls_name}.{member}")
                    if is_str_enum and str_val is None and cls_name not in self.str_comparable_enums:
                        # StrEnum without statically resolvable string literal must remain UNKNOWN
                        return TriVal.unknown((f"{cls_name}.{member}",), symbolic_expr=f"{cls_name}.{member}")
                    return TriVal.from_known(
                        EnumSymbol(
                            cls_name,
                            member,
                            norm,
                            is_str_backed=is_str_enum,
                            is_int_enum=is_int_enum,
                            int_value=int_val,
                            str_value=str_val,
                            allow_name_str_match=(cls_name in self.str_comparable_enums),
                        )
                    )
        return None

    def eval_expr(
        self,
        node: ast.AST,
        local_env: dict[str, TriVal],
        env: Mapping[str, Any],
    ) -> TriVal:
        # Local variables MUST take precedence over global deployment bindings
        if isinstance(node, ast.Name):
            if node.id in local_env:
                lv = local_env[node.id]
                if not lv.known and lv.symbolic_expr and lv.symbolic_expr != node.id and lv.symbolic_expr in env:
                    return TriVal.from_known(env[lv.symbolic_expr])
                return lv
            if node.id in env:
                return TriVal.from_known(env[node.id])
            return TriVal.unknown((node.id,), symbolic_expr=node.id)

        raw = ast.unparse(node)
        if raw in env:
            return TriVal.from_known(env[raw])

        if isinstance(node, ast.Constant):
            return TriVal.from_known(node.value)

        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                base_name = node.value.id
                if base_name in local_env:
                    lv = local_env[base_name]
                    if lv.symbolic_expr and lv.symbolic_expr != base_name:
                        rewritten = f"{lv.symbolic_expr}.{node.attr}"
                        if rewritten in env:
                            return TriVal.from_known(env[rewritten])
                        return TriVal.unknown((rewritten,), symbolic_expr=rewritten)
                    return TriVal.unknown((raw,), symbolic_expr="")
                enum_val = self._resolve_enum_attr(base_name, node.attr)
                if enum_val is not None:
                    return enum_val
            return TriVal.unknown((raw,), symbolic_expr=raw)

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = self.eval_expr(node.operand, local_env, env)
            tri = inner.to_tristate()
            if tri == TriState.TRUE:
                return TriVal.from_known(False)
            if tri == TriState.FALSE:
                return TriVal.from_known(True)
            return TriVal.unknown(inner.missing or (raw,), symbolic_expr=raw)

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            inner = self.eval_expr(node.operand, local_env, env)
            if inner.known and isinstance(inner.value, (int, float)) and not isinstance(inner.value, bool):
                return TriVal.from_known(-inner.value if isinstance(node.op, ast.USub) else +inner.value)
            return TriVal.unknown(inner.missing or (raw,), symbolic_expr=raw)

        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            lv = self.eval_expr(node.left, local_env, env)
            rv = self.eval_expr(node.right, local_env, env)
            if lv.known and rv.known and isinstance(lv.value, (int, float)) and isinstance(rv.value, (int, float)):
                if not isinstance(lv.value, bool) and not isinstance(rv.value, bool):
                    res = (lv.value + rv.value) if isinstance(node.op, ast.Add) else (lv.value - rv.value)
                    return TriVal.from_known(res)
            missing = tuple(m for x in (lv, rv) if not x.known for m in x.missing)
            return TriVal.unknown(missing or (raw,), symbolic_expr=raw)

        if isinstance(node, ast.BoolOp):
            # Separate known truthiness from known concrete value so `(unk or 2) == 2` stays UNKNOWN
            vals = [self.eval_expr(v, local_env, env) for v in node.values]
            if isinstance(node.op, ast.And):
                missing: list[str] = []
                saw_unknown = False
                for tv in vals:
                    tri = tv.to_tristate()
                    if tri == TriState.FALSE:
                        if not saw_unknown and tv.known:
                            return TriVal.from_known(tv.value)
                        return TriVal.unknown(tuple(missing) or (raw,), symbolic_expr=raw, known_truth=False)
                    if tri == TriState.UNKNOWN:
                        saw_unknown = True
                        missing.extend(tv.missing)
                if not saw_unknown and vals and all(v.known for v in vals):
                    return TriVal.from_known(vals[-1].value)
                if not saw_unknown and vals:
                    return TriVal.unknown((raw,), symbolic_expr=raw, known_truth=True)
                return TriVal.unknown(tuple(missing) or (raw,), symbolic_expr=raw)
            if isinstance(node.op, ast.Or):
                missing = []
                saw_unknown = False
                for tv in vals:
                    tri = tv.to_tristate()
                    if tri == TriState.TRUE:
                        if not saw_unknown and tv.known:
                            return TriVal.from_known(tv.value)
                        return TriVal.unknown(tuple(missing) or (raw,), symbolic_expr=raw, known_truth=True)
                    if tri == TriState.UNKNOWN:
                        saw_unknown = True
                        missing.extend(tv.missing)
                if not saw_unknown and vals and all(v.known for v in vals):
                    return TriVal.from_known(vals[-1].value)
                if not saw_unknown and vals:
                    return TriVal.unknown((raw,), symbolic_expr=raw, known_truth=False)
                return TriVal.unknown(tuple(missing) or (raw,), symbolic_expr=raw)

        if isinstance(node, ast.Compare):
            left_tv = self.eval_expr(node.left, local_env, env)
            all_true = True
            missing_acc: list[str] = []
            cur_left = left_tv
            for op, comp in zip(node.ops, node.comparators):
                right_tv = self.eval_expr(comp, local_env, env)
                if cur_left.known and right_tv.known:
                    res = _compare_values(op, cur_left.value, right_tv.value)
                    if res is False:
                        return TriVal.from_known(False)
                    if res is None:
                        all_true = False
                        missing_acc.append(raw)
                else:
                    all_true = False
                    if not cur_left.known:
                        missing_acc.extend(cur_left.missing)
                    if not right_tv.known:
                        missing_acc.extend(right_tv.missing)
                cur_left = right_tv
            if all_true:
                return TriVal.from_known(True)
            return TriVal.unknown(tuple(missing_acc) or (raw,), symbolic_expr=raw)

        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            elts = [self.eval_expr(e, local_env, env) for e in node.elts]
            if all(e.known for e in elts):
                vals = [e.value for e in elts]
                if isinstance(node, ast.Tuple):
                    return TriVal.from_known(tuple(vals))
                if isinstance(node, ast.Set):
                    return TriVal.from_known(set(vals))
                return TriVal.from_known(vals)
            missing = tuple(m for e in elts if not e.known for m in e.missing)
            return TriVal.unknown(missing or (raw,), symbolic_expr=raw)

        if isinstance(node, ast.IfExp):
            cond = self.eval_expr(node.test, local_env, env).to_tristate()
            if cond == TriState.TRUE:
                return self.eval_expr(node.body, local_env, env)
            if cond == TriState.FALSE:
                return self.eval_expr(node.orelse, local_env, env)
            return TriVal.unknown((raw,), symbolic_expr=raw)

        return TriVal.unknown((raw,), symbolic_expr=raw)

    @staticmethod
    def _extract_import_facts(stmt: ast.stmt) -> list[ImportFact]:
        out: list[ImportFact] = []
        if isinstance(stmt, ast.Import):
            for al in stmt.names:
                bound = al.asname or al.name.split(".")[0]
                out.append(
                    ImportFact(
                        kind="import",
                        module=al.name,
                        level=0,
                        name=al.name,
                        alias=bound,
                        lineno=stmt.lineno,
                        end_lineno=getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno,
                        is_local=True,
                    )
                )
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            for al in stmt.names:
                if al.name == "*":
                    out.append(
                        ImportFact(
                            kind="star",
                            module=mod,
                            level=stmt.level,
                            name="*",
                            alias="",
                            lineno=stmt.lineno,
                            end_lineno=getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno,
                            is_local=True,
                        )
                    )
                else:
                    out.append(
                        ImportFact(
                            kind="from",
                            module=mod,
                            level=stmt.level,
                            name=al.name,
                            alias=al.asname or al.name,
                            lineno=stmt.lineno,
                            end_lineno=getattr(stmt, "end_lineno", stmt.lineno) or stmt.lineno,
                            is_local=True,
                        )
                    )
        return out

    def analyze_function(
        self,
        func_node: ast.FunctionDef | ast.AsyncFunctionDef,
        symbol_name: str,
        *,
        base_state: str = "selected",
        initial_conds: tuple[str, ...] = (),
        initial_assign_ast: dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]] | None = None,
        collect_init_sites: bool = False,
    ) -> tuple[list[BranchEvent], list[UnconfirmedCondition]]:
        events: list[BranchEvent] = []
        unconfirmed: list[UnconfirmedCondition] = []
        seen_unconf: set[tuple[str, int]] = set()

        def _record_unconfirmed(
            missing: tuple[str, ...],
            lineno: int,
            category: str = "runtime_config",
            reason: str = "",
        ) -> None:
            for expr in missing:
                key = (expr, lineno)
                if key in seen_unconf:
                    continue
                seen_unconf.add(key)
                dv = self.desired_env.get(expr)
                unconfirmed.append(
                    UnconfirmedCondition(
                        expr=expr,
                        path=self.rel_path,
                        line=lineno,
                        symbol=symbol_name,
                        category=category,
                        reason=reason,
                        desired_value=(repr(dv) if dv is not None else None),
                    )
                )

        def _emit_init_assign(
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
                tv = self.eval_expr(val_node.test, cur_env, self.confirmed_env)
                tri = tv.to_tristate()
                if cur_state == "folded":
                    _emit_init_assign(attr_name, val_node.body, lineno, cur_env, "folded", (*cur_conds, cond_str), cur_excl, cur_imports, False, False, allow_lambda_body=allow_lambda_body)
                    _emit_init_assign(attr_name, val_node.orelse, lineno, cur_env, "folded", (*cur_conds, neg_str), cur_excl, cur_imports, False, False, allow_lambda_body=allow_lambda_body)
                    return
                if tri == TriState.TRUE:
                    _emit_init_assign(attr_name, val_node.body, lineno, cur_env, cur_state, (*cur_conds, cond_str), "", cur_imports, cur_des_ok, cur_saw_des, allow_lambda_body=allow_lambda_body)
                    _emit_init_assign(attr_name, val_node.orelse, lineno, cur_env, "folded", (*cur_conds, neg_str), f"{cond_str} == True", cur_imports, False, False, allow_lambda_body=allow_lambda_body)
                elif tri == TriState.FALSE:
                    _emit_init_assign(attr_name, val_node.body, lineno, cur_env, "folded", (*cur_conds, cond_str), f"{cond_str} == False", cur_imports, False, False, allow_lambda_body=allow_lambda_body)
                    _emit_init_assign(attr_name, val_node.orelse, lineno, cur_env, cur_state, (*cur_conds, neg_str), "", cur_imports, cur_des_ok, cur_saw_des, allow_lambda_body=allow_lambda_body)
                else:
                    _record_unconfirmed(tv.missing or (cond_str,), val_node.lineno, reason=f"Ternary `{cond_str}` is unconfirmed.")
                    _emit_init_assign(attr_name, val_node.body, lineno, cur_env, "candidate", (*cur_conds, cond_str), "", cur_imports, cur_des_ok, cur_saw_des, allow_lambda_body=allow_lambda_body)
                    _emit_init_assign(attr_name, val_node.orelse, lineno, cur_env, "candidate", (*cur_conds, neg_str), "", cur_imports, cur_des_ok, cur_saw_des, allow_lambda_body=allow_lambda_body)
                return

            if isinstance(val_node, ast.Lambda):
                if allow_lambda_body:
                    _emit_init_assign(attr_name, val_node.body, val_node.lineno, cur_env, cur_state, cur_conds, cur_excl, cur_imports, cur_des_ok, cur_saw_des)
                return

            if isinstance(val_node, (ast.List, ast.Tuple)):
                for elt in val_node.elts:
                    _emit_init_assign(attr_name, elt, elt.lineno, cur_env, cur_state, cur_conds, cur_excl, cur_imports, cur_des_ok, cur_saw_des)
                return

            if isinstance(val_node, ast.ListComp):
                # Check for provably empty iterable or filter guards with proper comprehension-local shadowing
                comp_conds = list(cur_conds)
                comp_env = dict(cur_env)
                for gen in val_node.generators:
                    iter_tv = self.eval_expr(gen.iter, comp_env, self.confirmed_env)
                    if iter_tv.known and isinstance(iter_tv.value, (list, tuple, set, str)) and len(iter_tv.value) == 0:
                        _emit_init_assign(
                            attr_name, val_node.elt, val_node.elt.lineno, comp_env,
                            "folded", tuple(comp_conds), f"empty comprehension iterable `{ast.unparse(gen.iter)}`",
                            cur_imports, False, False,
                        )
                        return
                    if (
                        isinstance(gen.iter, ast.Call)
                        and isinstance(gen.iter.func, ast.Name)
                        and gen.iter.func.id == "range"
                        and len(gen.iter.args) == 1
                    ):
                        r_tv = self.eval_expr(gen.iter.args[0], comp_env, self.confirmed_env)
                        if r_tv.known and isinstance(r_tv.value, int) and r_tv.value <= 0:
                            _emit_init_assign(
                                attr_name, val_node.elt, val_node.elt.lineno, comp_env,
                                "folded", tuple(comp_conds), f"empty comprehension `{ast.unparse(gen.iter)}`",
                                cur_imports, False, False,
                            )
                            return
                    for bound_name in _extract_target_names(gen.target):
                        comp_env[bound_name] = TriVal.unknown((bound_name,), symbolic_expr="")
                    comp_conds.append(f"non-empty({ast.unparse(gen.iter)})")
                    for filt in gen.ifs:
                        comp_conds.append(ast.unparse(filt))
                eff_st = "folded" if cur_state == "folded" else "candidate"
                _emit_init_assign(
                    attr_name, val_node.elt, val_node.elt.lineno, comp_env,
                    eff_st, tuple(comp_conds), cur_excl, cur_imports, cur_des_ok, cur_saw_des,
                )
                return

            if isinstance(val_node, ast.Call):
                events.append(
                    BranchEvent(
                        kind="self_attr_assign",
                        state=cur_state,
                        lineno=val_node.lineno,
                        expr=ast.unparse(val_node),
                        node=val_node,
                        path_conds=cur_conds,
                        excluded_by=cur_excl,
                        local_imports=cur_imports,
                        desired_match=(cur_state == "candidate" and cur_des_ok and cur_saw_des),
                        target_attr=attr_name,
                    )
                )
                fn_tail = ""
                if isinstance(val_node.func, ast.Name):
                    fn_tail = val_node.func.id
                elif isinstance(val_node.func, ast.Attribute):
                    fn_tail = val_node.func.attr
                if fn_tail in self.layer_factory_names:
                    # Only expand the `layer_fn` constructor parameter (arg[1] or keyword `layer_fn`),
                    # never auxiliary callbacks like `stage_facts` (only called when pp_size > 1).
                    layer_fn_nodes: list[ast.AST] = []
                    if len(val_node.args) >= 2:
                        layer_fn_nodes.append(val_node.args[1])
                    for kw in val_node.keywords:
                        if kw.arg == "layer_fn":
                            layer_fn_nodes.append(kw.value)
                    for lf_node in layer_fn_nodes:
                        if isinstance(lf_node, (ast.Lambda, ast.ListComp, ast.List, ast.Tuple, ast.IfExp)):
                            _emit_init_assign(attr_name, lf_node, lf_node.lineno, cur_env, cur_state, cur_conds, cur_excl, cur_imports, cur_des_ok, cur_saw_des, allow_lambda_body=True)
                elif fn_tail in ("ModuleList", "Sequential", "ModuleDict"):
                    for arg in val_node.args:
                        if isinstance(arg, (ast.ListComp, ast.List, ast.Tuple, ast.IfExp)):
                            _emit_init_assign(attr_name, arg, arg.lineno, cur_env, cur_state, cur_conds, cur_excl, cur_imports, cur_des_ok, cur_saw_des, allow_lambda_body=False)

        def _walk(
            stmts: list[ast.stmt],
            local_env: dict[str, TriVal],
            local_assign_ast: dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]],
            local_imports: tuple[ImportFact, ...],
            path_conds: tuple[str, ...],
            desired_ok: bool,
            saw_desired: bool,
            state: str,
            excluded_by: str,
        ) -> tuple[
            dict[str, TriVal],
            dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]],
            tuple[ImportFact, ...],
            tuple[str, ...],
            bool,
            bool,
            str,
            str,
            bool,
            bool,
        ]:
            cur_env = dict(local_env)
            cur_assign_ast = dict(local_assign_ast)
            cur_imports = list(local_imports)
            cur_conds = path_conds
            cur_des_ok = desired_ok
            cur_saw_des = saw_desired
            cur_state = state
            cur_excl = excluded_by
            terminated = False
            had_exit = False

            for stmt in stmts:
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    cur_imports.extend(self._extract_import_facts(stmt))
                    continue

                if isinstance(stmt, ast.Assign):
                    tv = self.eval_expr(stmt.value, cur_env, self.confirmed_env)
                    rhs_str = ast.unparse(stmt.value)
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            cur_env[tgt.id] = tv
                            cur_assign_ast[tgt.id] = (stmt.value, tuple(cur_imports), stmt.lineno)
                        elif isinstance(tgt, (ast.Tuple, ast.List)):
                            for idx, elt in enumerate(tgt.elts):
                                if isinstance(elt, ast.Name):
                                    if tv.known and isinstance(tv.value, (tuple, list)) and idx < len(tv.value):
                                        cur_env[elt.id] = TriVal.from_known(tv.value[idx])
                                    else:
                                        idx_expr = f"{rhs_str}[{idx}]"
                                        cur_env[elt.id] = TriVal.unknown((idx_expr,), symbolic_expr=idx_expr)
                                elif (
                                    collect_init_sites
                                    and isinstance(elt, ast.Attribute)
                                    and isinstance(elt.value, ast.Name)
                                    and elt.value.id == "self"
                                    and idx == 0
                                ):
                                    # Handles tuple-unpacking layer factories such as `self.layers, ... = factory(...)`
                                    _emit_init_assign(
                                        elt.attr,
                                        stmt.value,
                                        stmt.lineno,
                                        cur_env,
                                        cur_state,
                                        cur_conds,
                                        cur_excl,
                                        tuple(cur_imports),
                                        cur_des_ok,
                                        cur_saw_des,
                                    )
                        elif (
                            collect_init_sites
                            and isinstance(tgt, ast.Attribute)
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == "self"
                        ):
                            _emit_init_assign(
                                tgt.attr,
                                stmt.value,
                                stmt.lineno,
                                cur_env,
                                cur_state,
                                cur_conds,
                                cur_excl,
                                tuple(cur_imports),
                                cur_des_ok,
                                cur_saw_des,
                            )
                    if isinstance(stmt.value, ast.Call):
                        events.append(
                            BranchEvent(
                                kind="call",
                                state=cur_state,
                                lineno=stmt.lineno,
                                expr=rhs_str,
                                node=stmt.value,
                                path_conds=cur_conds,
                                excluded_by=cur_excl,
                                local_imports=tuple(cur_imports),
                                desired_match=(cur_state == "candidate" and cur_des_ok and cur_saw_des),
                            )
                        )
                    continue

                if isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                    tv = self.eval_expr(stmt.value, cur_env, self.confirmed_env)
                    if isinstance(stmt.target, ast.Name):
                        cur_env[stmt.target.id] = tv
                        cur_assign_ast[stmt.target.id] = (stmt.value, tuple(cur_imports), stmt.lineno)
                    elif (
                        collect_init_sites
                        and isinstance(stmt.target, ast.Attribute)
                        and isinstance(stmt.target.value, ast.Name)
                        and stmt.target.value.id == "self"
                    ):
                        _emit_init_assign(
                            stmt.target.attr,
                            stmt.value,
                            stmt.lineno,
                            cur_env,
                            cur_state,
                            cur_conds,
                            cur_excl,
                            tuple(cur_imports),
                            cur_des_ok,
                            cur_saw_des,
                        )
                    continue

                if isinstance(stmt, ast.Assert):
                    cond_str = ast.unparse(stmt.test)
                    tv = self.eval_expr(stmt.test, cur_env, self.confirmed_env)
                    tri = tv.to_tristate()
                    if cur_state != "folded" and tri == TriState.FALSE:
                        # Confirmed failed precondition halts reachable construction and folds tail
                        events.append(
                            BranchEvent(
                                kind="assert_failed",
                                state="failed_precondition",
                                lineno=stmt.lineno,
                                expr=cond_str,
                                node=stmt,
                                path_conds=cur_conds,
                                excluded_by=f"assert {cond_str} == False",
                                local_imports=tuple(cur_imports),
                            )
                        )
                        cur_state = "folded"
                        cur_excl = f"assert {cond_str} == False"
                        terminated = True
                        had_exit = True
                        continue
                    if cur_state != "folded" and tri == TriState.UNKNOWN:
                        _record_unconfirmed(
                            tv.missing or (cond_str,),
                            stmt.lineno,
                            category="assert_precondition",
                            reason=f"Precondition `assert {cond_str}` is unconfirmed.",
                        )
                    events.append(
                        BranchEvent(
                            kind="assert",
                            state=cur_state,
                            lineno=stmt.lineno,
                            expr=cond_str,
                            node=stmt,
                            path_conds=cur_conds,
                            excluded_by=cur_excl,
                            local_imports=tuple(cur_imports),
                        )
                    )
                    continue

                if isinstance(stmt, ast.Return):
                    if isinstance(stmt.value, ast.Call):
                        events.append(
                            BranchEvent(
                                kind="return_call",
                                state=cur_state,
                                lineno=stmt.lineno,
                                expr=ast.unparse(stmt.value),
                                node=stmt.value,
                                path_conds=cur_conds,
                                excluded_by=cur_excl,
                                local_imports=tuple(cur_imports),
                                desired_match=(cur_state == "candidate" and cur_des_ok and cur_saw_des),
                            )
                        )
                    elif stmt.value is not None:
                        res_node = None
                        res_imps: tuple[ImportFact, ...] = ()
                        res_line = 0
                        if isinstance(stmt.value, ast.Name) and stmt.value.id in cur_assign_ast:
                            res_node, res_imps, res_line = cur_assign_ast[stmt.value.id]
                        events.append(
                            BranchEvent(
                                kind="return_ref",
                                state=cur_state,
                                lineno=stmt.lineno,
                                expr=ast.unparse(stmt.value),
                                node=stmt.value,
                                path_conds=cur_conds,
                                excluded_by=cur_excl,
                                local_imports=tuple(cur_imports),
                                desired_match=(cur_state == "candidate" and cur_des_ok and cur_saw_des),
                                resolved_assign_node=res_node,
                                resolved_assign_imports=res_imps,
                                resolved_assign_line=res_line,
                            )
                        )
                    terminated = True
                    had_exit = True
                    # Walk remaining dead tail statements as folded rather than silently dropping
                    cur_state = "folded"
                    if not cur_excl:
                        cur_excl = f"unreachable after return at line {stmt.lineno}"
                    continue

                if isinstance(stmt, ast.Raise):
                    terminated = True
                    had_exit = True
                    cur_state = "folded"
                    if not cur_excl:
                        cur_excl = f"unreachable after raise at line {stmt.lineno}"
                    continue

                if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    events.append(
                        BranchEvent(
                            kind="call",
                            state=cur_state,
                            lineno=stmt.lineno,
                            expr=ast.unparse(stmt.value),
                            node=stmt.value,
                            path_conds=cur_conds,
                            excluded_by=cur_excl,
                            local_imports=tuple(cur_imports),
                            desired_match=(cur_state == "candidate" and cur_des_ok and cur_saw_des),
                        )
                    )
                    continue

                if isinstance(stmt, ast.If):
                    cond_str = ast.unparse(stmt.test)
                    neg_str = _negate_cond_node(stmt.test)
                    tv = self.eval_expr(stmt.test, cur_env, self.confirmed_env)
                    tri = tv.to_tristate()
                    if cur_state == "folded":
                        _walk(
                            stmt.body,
                            cur_env,
                            cur_assign_ast,
                            tuple(cur_imports),
                            (*cur_conds, cond_str),
                            False,
                            False,
                            "folded",
                            cur_excl,
                        )
                        if stmt.orelse:
                            _walk(
                                stmt.orelse,
                                cur_env,
                                cur_assign_ast,
                                tuple(cur_imports),
                                (*cur_conds, neg_str),
                                False,
                                False,
                                "folded",
                                cur_excl,
                            )
                        continue

                    if tri == TriState.TRUE:
                        env_t, ast_t, imp_t, conds_t, dok_t, sdes_t, st_t, excl_t, term_t, exit_t = _walk(
                            stmt.body,
                            cur_env,
                            cur_assign_ast,
                            tuple(cur_imports),
                            (*cur_conds, cond_str),
                            cur_des_ok,
                            cur_saw_des,
                            cur_state,
                            "",
                        )
                        if stmt.orelse:
                            _walk(
                                stmt.orelse,
                                cur_env,
                                cur_assign_ast,
                                tuple(cur_imports),
                                (*cur_conds, neg_str),
                                False,
                                False,
                                "folded",
                                f"{cond_str} == True",
                            )
                        cur_env = env_t
                        cur_assign_ast = ast_t
                        cur_imports = list(imp_t)
                        had_exit = had_exit or exit_t
                        if term_t:
                            terminated = True
                            cur_state = "folded"
                            cur_excl = excl_t or f"{cond_str} == True (early return)"
                        else:
                            cur_conds = conds_t
                            cur_des_ok = dok_t
                            cur_saw_des = sdes_t
                            cur_state = st_t
                            cur_excl = excl_t
                    elif tri == TriState.FALSE:
                        _walk(
                            stmt.body,
                            cur_env,
                            cur_assign_ast,
                            tuple(cur_imports),
                            (*cur_conds, cond_str),
                            False,
                            False,
                            "folded",
                            f"{cond_str} == False",
                        )
                        if stmt.orelse:
                            is_elif = len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If)
                            next_conds = cur_conds if is_elif else (*cur_conds, neg_str)
                            env_f, ast_f, imp_f, conds_f, dok_f, sdes_f, st_f, excl_f, term_f, exit_f = _walk(
                                stmt.orelse,
                                cur_env,
                                cur_assign_ast,
                                tuple(cur_imports),
                                next_conds,
                                cur_des_ok,
                                cur_saw_des,
                                cur_state,
                                "",
                            )
                            cur_env = env_f
                            cur_assign_ast = ast_f
                            cur_imports = list(imp_f)
                            had_exit = had_exit or exit_f
                            if term_f:
                                terminated = True
                                cur_state = "folded"
                                cur_excl = excl_f or f"{cond_str} == False (else returned)"
                            else:
                                cur_conds = conds_f
                                cur_des_ok = dok_f
                                cur_saw_des = sdes_f
                                cur_state = st_f
                                cur_excl = excl_f
                    else:
                        if not collect_init_sites or any(
                            isinstance(n, (ast.Assign, ast.AnnAssign, ast.Return)) for n in ast.walk(stmt)
                        ):
                            _record_unconfirmed(
                                tv.missing or (cond_str,),
                                stmt.lineno,
                                reason=f"Branch `{cond_str}` could not be evaluated from confirmed inputs.",
                            )
                        comb_tri = (
                            self.eval_expr(stmt.test, cur_env, self.combined_env).to_tristate()
                            if self.desired_env
                            else TriState.UNKNOWN
                        )
                        t_des_ok = cur_des_ok and (comb_tri == TriState.TRUE)
                        t_saw = cur_saw_des or (comb_tri == TriState.TRUE)
                        f_des_ok = cur_des_ok and (comb_tri == TriState.FALSE)
                        f_saw = cur_saw_des or (comb_tri == TriState.FALSE)

                        env_t, ast_t, imp_t, conds_t, dok_t, sdes_t, st_t, _ex_t, term_t, exit_t = _walk(
                            stmt.body,
                            cur_env,
                            cur_assign_ast,
                            tuple(cur_imports),
                            (*cur_conds, cond_str),
                            t_des_ok,
                            t_saw,
                            "candidate",
                            "",
                        )
                        env_f = dict(cur_env)
                        ast_f = dict(cur_assign_ast)
                        imp_f = tuple(cur_imports)
                        conds_f = (*cur_conds, neg_str)
                        dok_f = f_des_ok
                        sdes_f = f_saw
                        st_f = "candidate"
                        term_f = False
                        exit_f = False
                        if stmt.orelse:
                            env_f, ast_f, imp_f, conds_f, dok_f, sdes_f, st_f, _ex_f, term_f, exit_f = _walk(
                                stmt.orelse,
                                cur_env,
                                cur_assign_ast,
                                tuple(cur_imports),
                                (*cur_conds, neg_str),
                                f_des_ok,
                                f_saw,
                                "candidate",
                                "",
                            )
                        had_exit = had_exit or exit_t or exit_f
                        if term_t and term_f:
                            terminated = True
                            cur_state = "folded"
                            cur_excl = f"both branches of `{cond_str}` terminated"
                        elif term_t and not term_f:
                            cur_env = env_f
                            cur_assign_ast = ast_f
                            cur_imports = list(imp_f)
                            cur_conds = conds_f
                            cur_des_ok = dok_f
                            cur_saw_des = sdes_f
                            cur_state = st_f
                        elif term_f and not term_t:
                            cur_env = env_t
                            cur_assign_ast = ast_t
                            cur_imports = list(imp_t)
                            cur_conds = conds_t
                            cur_des_ok = dok_t
                            cur_saw_des = sdes_t
                            cur_state = st_t
                        else:
                            for k in set(env_t) | set(env_f):
                                if env_t.get(k) == env_f.get(k) and k in env_t:
                                    cur_env[k] = env_t[k]
                                elif k in env_t or k in env_f:
                                    cur_env[k] = TriVal.unknown((k,), symbolic_expr=k)
                            for k in set(ast_t) | set(ast_f):
                                if ast_t.get(k) == ast_f.get(k) and k in ast_t:
                                    cur_assign_ast[k] = ast_t[k]
                                else:
                                    cur_assign_ast.pop(k, None)
                            if exit_t or exit_f:
                                # Double-unknown nested early exit: fallthrough is only conditionally reachable
                                cur_state = "candidate"
                                extra_t = conds_t[len(cur_conds) :]
                                extra_f = conds_f[len(cur_conds) :]
                                disj_parts = []
                                if extra_t:
                                    disj_parts.append(f"({join_conds(extra_t)})")
                                if extra_f:
                                    disj_parts.append(f"({join_conds(extra_f)})")
                                if disj_parts:
                                    cur_conds = (*cur_conds, " or ".join(disj_parts))
                    continue

                if isinstance(stmt, (ast.With, ast.AsyncWith)):
                    with_env = dict(cur_env)
                    with_assign_ast = dict(cur_assign_ast)
                    for item in stmt.items:
                        if isinstance(item.context_expr, ast.Call):
                            events.append(
                                BranchEvent(
                                    kind="call",
                                    state=cur_state,
                                    lineno=stmt.lineno,
                                    expr=ast.unparse(item.context_expr),
                                    node=item.context_expr,
                                    path_conds=cur_conds,
                                    excluded_by=cur_excl,
                                    local_imports=tuple(cur_imports),
                                    desired_match=(cur_state == "candidate" and cur_des_ok and cur_saw_des),
                                )
                            )
                        if item.optional_vars is not None:
                            for bname in _extract_target_names(item.optional_vars):
                                with_env[bname] = TriVal.unknown((bname,), symbolic_expr=bname)
                                with_assign_ast.pop(bname, None)
                    env_w, ast_w, imp_w, conds_w, dok_w, sdes_w, st_w, excl_w, term_w, exit_w = _walk(
                        stmt.body,
                        with_env,
                        with_assign_ast,
                        tuple(cur_imports),
                        cur_conds,
                        cur_des_ok,
                        cur_saw_des,
                        cur_state,
                        cur_excl,
                    )
                    cur_env = env_w
                    cur_assign_ast = ast_w
                    cur_imports = list(imp_w)
                    cur_conds = conds_w
                    cur_des_ok = dok_w
                    cur_saw_des = sdes_w
                    cur_state = st_w
                    cur_excl = excl_w
                    had_exit = had_exit or exit_w
                    if term_w:
                        terminated = True
                    continue

                if isinstance(stmt, (ast.Try, ast.TryStar)):
                    entry_state = cur_state
                    entry_excl = cur_excl
                    has_non_raise_handler = any(
                        not (len(h.body) == 1 and isinstance(h.body[0], ast.Raise))
                        for h in stmt.handlers
                    )
                    if cur_state != "folded" and stmt.handlers:
                        _record_unconfirmed(
                            (f"try@{stmt.lineno}",),
                            stmt.lineno,
                            category="control_flow",
                            reason="Exception control flow (`try/except`) cannot be statically decided; walking both try and handler blocks conservatively.",
                        )
                    body_state = (
                        "folded"
                        if cur_state == "folded"
                        else ("candidate" if has_non_raise_handler else cur_state)
                    )
                    env_b, ast_b, imp_b, conds_b, dok_b, sdes_b, st_b, excl_b, term_b, exit_b = _walk(
                        stmt.body,
                        cur_env,
                        cur_assign_ast,
                        tuple(cur_imports),
                        cur_conds,
                        cur_des_ok,
                        cur_saw_des,
                        body_state,
                        cur_excl,
                    )
                    # An exception may fire at any point inside `try`, including between a write
                    # and a later restore, so unconditionally invalidate every `try_written` name.
                    try_written = _collect_assigned_names(stmt.body)
                    handler_base_env = dict(cur_env)
                    handler_base_ast = dict(cur_assign_ast)
                    for nm in try_written:
                        handler_base_env[nm] = TriVal.unknown((nm,), symbolic_expr=nm)
                        handler_base_ast.pop(nm, None)

                    live_branches: list[tuple[dict[str, TriVal], dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]], tuple[ImportFact, ...]]] = []
                    exit_o = False
                    if not term_b:
                        if stmt.orelse:
                            env_o, ast_o, imp_o, _, _, _, _, _, term_o, exit_o = _walk(
                                stmt.orelse,
                                env_b,
                                ast_b,
                                imp_b,
                                (*cur_conds, "try:else"),
                                dok_b,
                                sdes_b,
                                "folded" if cur_state == "folded" else "candidate",
                                cur_excl,
                            )
                            had_exit = had_exit or exit_o
                            if not term_o:
                                live_branches.append((env_o, ast_o, imp_o))
                        else:
                            live_branches.append((env_b, ast_b, imp_b))
                    elif stmt.orelse:
                        _walk(
                            stmt.orelse,
                            env_b,
                            ast_b,
                            imp_b,
                            (*cur_conds, "try:else"),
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
                        env_h, ast_h, imp_h, _, _, _, _, _, term_h, exit_h = _walk(
                            h.body,
                            h_in_env,
                            h_in_ast,
                            tuple(cur_imports),
                            (*cur_conds, f"except {exc_lbl}"),
                            False,
                            False,
                            "folded" if cur_state == "folded" else "candidate",
                            cur_excl,
                        )
                        handler_terms.append(term_h)
                        any_handler_exit = any_handler_exit or exit_h
                        had_exit = had_exit or exit_h
                        if not term_h:
                            live_branches.append((env_h, ast_h, imp_h))

                    had_exit = had_exit or exit_b
                    all_terminated = (not live_branches) and (term_b or bool(stmt.orelse)) and (not stmt.handlers or all(handler_terms))

                    if live_branches:
                        merged_env, merged_ast, merged_imp = _join_branch_states(cur_env, cur_assign_ast, tuple(cur_imports), live_branches)
                        cur_env = merged_env
                        cur_assign_ast = merged_ast
                        cur_imports = list(merged_imp)
                        if (has_non_raise_handler or term_b or exit_b or exit_o or any_handler_exit) and cur_state != "folded":
                            cur_state = "candidate"
                    elif all_terminated:
                        terminated = True
                        cur_state = "folded"
                        cur_excl = excl_b or f"all try/except branches at line {stmt.lineno} terminated"

                    if stmt.finalbody:
                        # `finally` runs on both normal and abrupt exits; invalidate all names written
                        # in `try`/handlers/`orelse` when abrupt paths exist so stale pre-try values never fold.
                        fin_in_env = dict(cur_env)
                        fin_in_ast = dict(cur_assign_ast)
                        if all_terminated or stmt.handlers or exit_b or exit_o:
                            all_try_written = set(try_written) | _collect_assigned_names(stmt.orelse)
                            for h in stmt.handlers:
                                all_try_written |= _collect_assigned_names(h.body)
                            for nm in all_try_written:
                                fin_in_env[nm] = TriVal.unknown((nm,), symbolic_expr=nm)
                                fin_in_ast.pop(nm, None)
                        fin_state = (
                            "folded"
                            if entry_state == "folded"
                            else ("candidate" if all_terminated else cur_state)
                        )
                        fin_excl = entry_excl if entry_state == "folded" else ("" if all_terminated else cur_excl)
                        env_f, ast_f, imp_f, conds_f, dok_f, sdes_f, st_f, excl_f, term_f, exit_f = _walk(
                            stmt.finalbody,
                            fin_in_env,
                            fin_in_ast,
                            tuple(cur_imports),
                            cur_conds,
                            cur_des_ok,
                            cur_saw_des,
                            fin_state,
                            fin_excl,
                        )
                        had_exit = had_exit or exit_f
                        if not all_terminated and entry_state != "folded":
                            cur_env = env_f
                            cur_assign_ast = ast_f
                            cur_imports = list(imp_f)
                            if term_f:
                                terminated = True
                                cur_state = "folded"
                                cur_excl = excl_f or f"finally block at line {stmt.lineno} terminated"
                    continue

                if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                    loop_hdr = (
                        f"for {ast.unparse(stmt.target)} in {ast.unparse(stmt.iter)}"
                        if isinstance(stmt, (ast.For, ast.AsyncFor))
                        else f"while {ast.unparse(stmt.test)}"
                    )
                    if cur_state != "folded":
                        _record_unconfirmed(
                            (loop_hdr,),
                            stmt.lineno,
                            category="control_flow",
                            reason=f"Loop `{loop_hdr}` iteration count cannot be statically decided; walking body conservatively as candidate.",
                        )
                    loop_state = "folded" if cur_state == "folded" else "candidate"
                    mutated = _collect_assigned_names(stmt.body) | _collect_assigned_names(stmt.orelse)
                    if isinstance(stmt, (ast.For, ast.AsyncFor)):
                        mutated |= set(_extract_target_names(stmt.target))
                    loop_in_env = dict(cur_env)
                    loop_in_ast = dict(cur_assign_ast)
                    for nm in mutated:
                        loop_in_env[nm] = TriVal.unknown((nm,), symbolic_expr=nm)
                        loop_in_ast.pop(nm, None)
                    _, _, _, _, _, _, _, _, _, exit_l = _walk(
                        stmt.body,
                        loop_in_env,
                        loop_in_ast,
                        tuple(cur_imports),
                        (*cur_conds, loop_hdr),
                        False,
                        False,
                        loop_state,
                        cur_excl,
                    )
                    had_exit = had_exit or exit_l
                    exit_o = False
                    if stmt.orelse:
                        _, _, _, _, _, _, _, _, _, exit_o = _walk(
                            stmt.orelse,
                            loop_in_env,
                            loop_in_ast,
                            tuple(cur_imports),
                            (*cur_conds, f"{loop_hdr}:else"),
                            False,
                            False,
                            loop_state,
                            cur_excl,
                        )
                        had_exit = had_exit or exit_o
                    # After loop, any variable bound/mutated in loop target, body, or orelse is unknown,
                    # and any potential early exit inside the loop makes fallthrough conditional.
                    for nm in mutated:
                        cur_env[nm] = TriVal.unknown((nm,), symbolic_expr=nm)
                        cur_assign_ast.pop(nm, None)
                    if (exit_l or exit_o) and cur_state != "folded":
                        cur_state = "candidate"
                    continue

                if isinstance(stmt, ast.Match):
                    subj_str = ast.unparse(stmt.subject)
                    if cur_state != "folded":
                        _record_unconfirmed(
                            (f"match {subj_str}",),
                            stmt.lineno,
                            category="control_flow",
                            reason=f"Pattern match `match {subj_str}` is walked conservatively across all cases.",
                        )
                    case_state = "folded" if cur_state == "folded" else "candidate"
                    case_terms: list[bool] = []
                    any_case_exit = False
                    has_wildcard = False
                    live_cases: list[tuple[dict[str, TriVal], dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]], tuple[ImportFact, ...]]] = []
                    for case in stmt.cases:
                        pat_str = ast.unparse(case.pattern)
                        if isinstance(case.pattern, ast.MatchAs) and case.pattern.pattern is None and case.guard is None:
                            has_wildcard = True
                        cond_lbl = f"match {subj_str} case {pat_str}"
                        if case.guard is not None:
                            cond_lbl += f" if {ast.unparse(case.guard)}"
                        c_in_env = dict(cur_env)
                        c_in_ast = dict(cur_assign_ast)
                        for bname in _extract_pattern_names(case.pattern):
                            c_in_env[bname] = TriVal.unknown((bname,), symbolic_expr=bname)
                            c_in_ast.pop(bname, None)
                        env_c, ast_c, imp_c, _, _, _, _, _, term_c, exit_c = _walk(
                            case.body,
                            c_in_env,
                            c_in_ast,
                            tuple(cur_imports),
                            (*cur_conds, cond_lbl),
                            False,
                            False,
                            case_state,
                            cur_excl,
                        )
                        case_terms.append(term_c)
                        any_case_exit = any_case_exit or exit_c
                        had_exit = had_exit or exit_c
                        if not term_c:
                            live_cases.append((env_c, ast_c, imp_c))
                    if not has_wildcard:
                        # Fallthrough without matching any case retains pre-match state
                        live_cases.append((dict(cur_env), dict(cur_assign_ast), tuple(cur_imports)))
                    if has_wildcard and case_terms and all(case_terms):
                        terminated = True
                        cur_state = "folded"
                        cur_excl = f"all match cases of `{subj_str}` terminated"
                    elif live_cases:
                        cur_env, cur_assign_ast, merged_imp = _join_branch_states(
                            cur_env, cur_assign_ast, tuple(cur_imports), live_cases
                        )
                        cur_imports = list(merged_imp)
                        if (any(case_terms) or any_case_exit) and cur_state != "folded":
                            cur_state = "candidate"
                    continue

            return (
                cur_env,
                cur_assign_ast,
                tuple(cur_imports),
                cur_conds,
                cur_des_ok,
                cur_saw_des,
                cur_state,
                cur_excl,
                terminated,
                had_exit,
            )

        _walk(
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
        return events, unconfirmed


def find_function_ast(
    tree: ast.Module, func_name: str, class_name: str | None = None
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    if class_name is None:
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == func_name:
                return stmt
        return None
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name == class_name:
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == func_name:
                    return item
    return None


def parse_module_ast(graph: SnapshotGraph, rel_path: str, cache: dict[str, ast.Module]) -> ast.Module | None:
    if rel_path in cache:
        return cache[rel_path]
    if rel_path not in graph.snapshot.path_to_sha:
        return None
    try:
        src = graph.snapshot.get_source(rel_path)
        tree = ast.parse(src, filename=rel_path)
    except (KeyError, SyntaxError):
        return None
    cache[rel_path] = tree
    return tree


def resolve_alias_in_module(graph: SnapshotGraph, rel_path: str, local_name: str) -> tuple[str, int, str] | None:
    """If `local_name` is an import alias (`from m import X as Y`) or top-level alias (`Y = X`),
    return `(relation, lineno, original_name)`."""
    graph.ensure_path_indexed(rel_path)
    for imp in graph.imports_by_alias.get((rel_path, local_name), ()):
        if imp.kind == "from" and imp.alias and imp.name and imp.alias != imp.name:
            return ("import_alias", imp.lineno, imp.name)
    decl = graph.snapshot.get_decl(rel_path)
    for al in decl.top_aliases:
        if al.target_name == local_name and al.source_expr != local_name:
            return ("assign_alias", al.lineno, al.source_expr)
    return None


def resolve_class_attr_on_mro(
    graph: SnapshotGraph,
    concrete_cid: str,
    attr_name: str,
) -> list[tuple[str, str, str, int]]:
    """Resolve `self.<attr_name>` against class attributes along `concrete_cid`'s MRO."""
    for mro_cid in graph.get_mro(concrete_cid):
        mnode = graph.classes.get(mro_cid)
        if not mnode:
            continue
        for ca in mnode.decl.class_attrs:
            if ca.name == attr_name and ca.value_repr:
                expr = ca.value_repr.strip()
                cids = [tc for tc in graph.resolve_name_in_module(mnode.path, expr) if tc in graph.classes]
                if cids:
                    return [(tc, mnode.path, expr, ca.lineno) for tc in cids]
                return []
    return []


def extract_super_init_kwarg_classes(
    tree: ast.Module | None,
    class_name: str,
) -> list[tuple[str, str, int]]:
    """Return `[(kwarg_name, expr_str, lineno)]` for class-like kwargs passed to `super().__init__(...)`."""
    if tree is None:
        return []
    fn = find_function_ast(tree, "__init__", class_name=class_name)
    if fn is None:
        return []
    out: list[tuple[str, str, int]] = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "__init__"
            and isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Name)
            and node.func.value.func.id == "super"
        ):
            for kw in node.keywords:
                if kw.arg and isinstance(kw.value, (ast.Name, ast.Attribute)):
                    out.append((kw.arg, ast.unparse(kw.value), kw.value.lineno))
    return out


def load_model_config_architectures(config_path: Path) -> list[str]:
    """Read `architectures` from a local model config JSON (pure data, zero code execution)."""
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return []
    archs = data.get("architectures")
    if isinstance(archs, list):
        return [a for a in archs if isinstance(a, str) and a.strip()]
    if isinstance(archs, str) and archs.strip():
        return [archs.strip()]
    return []
