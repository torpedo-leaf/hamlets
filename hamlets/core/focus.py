"""Pure-AST Focus Mode engine with conservative Kleene three-valued static partial evaluation.

Design invariants:
- Zero import or execution of target repository code; zero GPU / model weights.
- Never fabricates defaults for missing deployment inputs (missing => UNKNOWN).
- Strictly separates `confirmed` inputs (may fold provably False branches) from
  `desired` inputs (ranking only, never prunes any branch).
- Conservative soundness: local bindings shadow globals; explicit `None` and `_`-prefixed
  user bindings are preserved; failed `assert` halts subsequent selection; higher-order
  factory wrappers are 1-hop evaluated (or marked candidate/unresolved if opaque);
  Model `__init__` submodule guards are evaluated directly from lossless AST.
- Every folded branch is preserved in `folded_branches` for full expansion.
"""

from __future__ import annotations

import ast
import json
import time
from collections import ChainMap
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hamlets.core.index import ImportFact
from hamlets.core.resolve import SnapshotGraph
from hamlets.core.snapshot import BlobAstCache, SourceSnapshot
from hamlets.schema import (
    FocusEntry,
    FocusGroup,
    FocusReport,
    FoldedBranch,
    UnconfirmedCondition,
    UnresolvedItem,
)

if TYPE_CHECKING:
    from hamlets.adapters.sglang import AttentionFactoryEntry, SGLangAdapter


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


@dataclass(frozen=True)
class TriVal:
    known: bool
    value: Any = None
    missing: tuple[str, ...] = ()
    symbolic_expr: str = ""
    known_truth: bool | None = None  # Separates known truthiness (e.g. `unk or 2`) from known concrete value (N4)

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
            if lhs.cls_name == "DisaggregationMode":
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
            if rhs.cls_name == "DisaggregationMode":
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
    """AST-level negation: only strips `not` when root AST node is UnaryOp(Not) (N2)."""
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


def _join_conds(conds: tuple[str, ...]) -> str:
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


def _negate_cond_str(cond: str) -> str:
    """Parse-and-negate helper for string conditions (N2)."""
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
    ) -> None:
        self.graph = graph
        self.rel_path = rel_path
        self.confirmed_env = confirmed_env
        self.desired_env = desired_env or {}
        self.combined_env = ChainMap(self.confirmed_env, self.desired_env)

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
                or cls_name == "DisaggregationMode"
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
                        # IntEnum without statically resolvable integer literal must remain UNKNOWN (P1-4)
                        return TriVal.unknown((f"{cls_name}.{member}",), symbolic_expr=f"{cls_name}.{member}")
                    if is_str_enum and str_val is None and cls_name != "DisaggregationMode":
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
                        )
                    )
        return None

    def eval_expr(
        self,
        node: ast.AST,
        local_env: dict[str, TriVal],
        env: Mapping[str, Any],
    ) -> TriVal:
        # Local variables MUST take precedence over global deployment bindings (A11)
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
            # Separate known truthiness from known concrete value so `(unk or 2) == 2` stays UNKNOWN (N4)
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
            """Branch-aware recursive extractor for `self.<attr> = ...` (N1, N3, P1-1).

            - Only unwraps `ast.Lambda` inside known layer-factory calls (`make_layers`, `make_pp_layers`),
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
                if fn_tail in ("make_layers", "make_pp_layers"):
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
                                    # Handles `self.layers, self.start_layer, self.end_layer = make_pp_layers(...)` (N1, N3)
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
                        # Confirmed failed precondition halts reachable construction and folds tail (A3)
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
                    # Walk remaining dead tail statements as folded rather than silently dropping (A8)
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
                                # Double-unknown nested early exit: fallthrough is only conditionally reachable (P1-2)
                                cur_state = "candidate"
                                extra_t = conds_t[len(cur_conds) :]
                                extra_f = conds_f[len(cur_conds) :]
                                disj_parts = []
                                if extra_t:
                                    disj_parts.append(f"({_join_conds(extra_t)})")
                                if extra_f:
                                    disj_parts.append(f"({_join_conds(extra_f)})")
                                if disj_parts:
                                    cur_conds = (*cur_conds, " or ".join(disj_parts))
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


def _find_function_ast(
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


def _parse_module_ast(graph: SnapshotGraph, rel_path: str, cache: dict[str, ast.Module]) -> ast.Module | None:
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


def _resolve_alias_in_module(graph: SnapshotGraph, rel_path: str, local_name: str) -> tuple[str, int, str] | None:
    """If `local_name` is an import alias (`from m import X as Y`) or top-level alias (`Y = X`),
    return `(relation, lineno, original_name)`."""
    for imp in graph.imports_by_alias.get((rel_path, local_name), ()):
        if imp.kind == "from" and imp.alias and imp.name and imp.alias != imp.name:
            return ("import_alias", imp.lineno, imp.name)
    decl = graph.snapshot.get_decl(rel_path)
    for al in decl.top_aliases:
        if al.target_name == local_name and al.source_expr != local_name:
            return ("assign_alias", al.lineno, al.source_expr)
    return None


def _resolve_class_attr_on_mro(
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


def _extract_super_init_kwarg_classes(
    tree: ast.Module | None,
    class_name: str,
) -> list[tuple[str, str, int]]:
    """Return `[(kwarg_name, expr_str, lineno)]` for class-like kwargs passed to `super().__init__(...)`."""
    if tree is None:
        return []
    fn = _find_function_ast(tree, "__init__", class_name=class_name)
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
        return any(rel_path.startswith(d.rstrip("/") + "/") for d in adapter.model_dirs) or "/models/" in rel_path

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

        bases = graph.direct_bases.get(cid, [])
        bodies = graph.snapshot.get_bodies({cnode.path})
        bf = bodies.get(cnode.path)
        scope_map = {(sc.owner_class, sc.owner_func): sc for sc in bf.scopes} if bf else {}
        init_method = graph.class_defines_method(cid, "__init__")
        init_scope = scope_map.get((cnode.decl.name, "__init__"))
        mod_tree = _parse_module_ast(graph, cnode.path, ast_cache)

        # Concrete receiver C3 MRO for accurate diamond super() resolution (A10)
        receiver_mro = graph.get_mro(eff_concrete)
        cid_pos = receiver_mro.index(cid) if cid in receiver_mro else 0

        if bases:
            if init_method is None:
                for anc_cid in receiver_mro[cid_pos + 1 :]:
                    anc_m = graph.class_defines_method(anc_cid, "__init__")
                    if anc_m is not None:
                        anc_node = graph.classes[anc_cid]
                        skey = (anc_node.path, f"{anc_node.decl.name}.__init__", "inherits_unmodified_init")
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
                                    condition=_join_conds(parent_conds),
                                    detail=(
                                        f"{cnode.decl.name} does not define __init__; inherits "
                                        f"{anc_node.path}:{anc_m.lineno}::{anc_node.decl.name}.__init__ unmodified"
                                    ),
                                    via=f"`{cnode.path}:{cnode.decl.lineno}::{cnode.decl.name}`",
                                    tier=1,
                                    chain=(*chain, f"{cnode.decl.name} inherits __init__ -> {anc_node.decl.name}.__init__"),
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

            raw_kwarg_classes = _extract_super_init_kwarg_classes(mod_tree, cnode.decl.name)
            default_param_map = dict(init_method.default_class_args) if init_method else {}
            resolved_kwarg_classes: list[tuple[str, str, int, tuple[str, ...]]] = []
            for kname, kexpr, kline in raw_kwarg_classes:
                t_cids = tuple(
                    tc for tc in graph.resolve_name_in_module(cnode.path, kexpr) if tc in graph.classes
                )
                eff_expr = kexpr
                if not t_cids and kexpr in default_param_map:
                    eff_expr = default_param_map[kexpr]
                    t_cids = tuple(
                        tc for tc in graph.resolve_name_in_module(cnode.path, eff_expr) if tc in graph.classes
                    )
                if t_cids:
                    resolved_kwarg_classes.append((kname, eff_expr, kline, t_cids))
            kwarg_summary = ", ".join(f"{k}={v}" for k, v, _, _ in resolved_kwarg_classes)

            # Resolve super().__init__() along concrete receiver MRO strictly after anchor/cid (A10)
            if init_scope:
                for sc in init_scope.super_calls:
                    if sc.method_name != "__init__":
                        continue
                    start_idx = cid_pos + 1
                    if sc.anchor_expr:
                        anchors = graph.resolve_name_in_module(cnode.path, sc.anchor_expr)
                        for a in anchors:
                            if a in receiver_mro:
                                start_idx = receiver_mro.index(a) + 1
                                break
                    for anc_cid in receiver_mro[start_idx:]:
                        anc_m = graph.class_defines_method(anc_cid, "__init__")
                        if anc_m is not None:
                            anc_node = graph.classes[anc_cid]
                            skey = (anc_node.path, f"{anc_node.decl.name}.__init__", "inherits_super_init")
                            if skey not in seen_shared:
                                seen_shared.add(skey)
                                ov_note = f"; overrides: {kwarg_summary}" if kwarg_summary else ""
                                group.shared_dependencies.append(
                                    FocusEntry(
                                        path=anc_node.path,
                                        line=anc_m.lineno,
                                        symbol=f"{anc_node.decl.name}.__init__",
                                        relation="inherits_super_init",
                                        status="shared_dependency",
                                        confidence="fact",
                                        condition=_join_conds(parent_conds),
                                        detail=(
                                            f"Reused via super().__init__() from "
                                            f"{cnode.path}:{sc.lineno}::{cnode.decl.name}.__init__{ov_note}"
                                        ),
                                        via=f"`{cnode.path}:{sc.lineno}` (`super().__init__`{ov_note})",
                                        tier=1,
                                        chain=(*chain, f"{cnode.decl.name}.__init__ -> super().__init__() -> {anc_node.decl.name}.__init__"),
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
                        bucket = group.selected if entry_status == "selected" else group.candidates
                        bucket.append(
                            FocusEntry(
                                path=tnode.path,
                                line=tnode.decl.lineno,
                                symbol=tnode.decl.name,
                                relation="kwarg_layer_override",
                                status=entry_status,
                                confidence="fact" if entry_status == "selected" else "unconfirmed",
                                condition=_join_conds(parent_conds),
                                detail=f"Passed as `{kname}={kexpr}` at {cnode.path}:{kline} in {cnode.decl.name}.__init__",
                                via=f"`{cnode.path}:{kline}` (`{kname}={kexpr}`)",
                                tier=1,
                                chain=(*chain, f"{cnode.decl.name}.__init__({kname}={tnode.decl.name})"),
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

            # Check method overrides: distinguish super(), explicit Base.m(self, ...), and no static delegation (A10)
            defined_names = {m.name for m in cnode.decl.methods}
            for mdecl in cnode.decl.methods:
                if mdecl.name == "__init__":
                    continue
                mscope = scope_map.get((cnode.decl.name, mdecl.symbol_key)) or scope_map.get((cnode.decl.name, mdecl.name))
                calls_super_same = bool(
                    mscope and any(sc.method_name == mdecl.name for sc in mscope.super_calls)
                )
                for anc_cid in receiver_mro[cid_pos + 1 :]:
                    anc_m = graph.class_defines_method(anc_cid, mdecl.name)
                    if anc_m is None:
                        continue
                    anc_node = graph.classes[anc_cid]
                    # Check explicit delegation `Base.method(self, ...)` (A10)
                    direct_base_call = False
                    if mscope and not calls_super_same:
                        for cl in mscope.calls:
                            if cl.callee_kind == "attr" and cl.attr_name == mdecl.name and cl.receiver_expr:
                                if anc_cid in graph.resolve_name_in_module(cnode.path, cl.receiver_expr):
                                    direct_base_call = True
                                    break
                    if calls_super_same or direct_base_call:
                        rel_name = "inherits_super_method" if calls_super_same else "delegates_to_base"
                        skey = (anc_node.path, f"{anc_node.decl.name}.{mdecl.name}", rel_name)
                        if skey not in seen_shared:
                            seen_shared.add(skey)
                            how = f"super().{mdecl.name}()" if calls_super_same else f"{anc_node.decl.name}.{mdecl.name}(self, ...)"
                            group.shared_dependencies.append(
                                FocusEntry(
                                    path=anc_node.path,
                                    line=anc_m.lineno,
                                    symbol=f"{anc_node.decl.name}.{mdecl.name}",
                                    relation=rel_name,
                                    status="shared_dependency",
                                    confidence="fact",
                                    condition=_join_conds(parent_conds),
                                    detail=f"Reused via `{how}` from {cnode.path}:{mdecl.lineno}::{cnode.decl.name}.{mdecl.name}",
                                    via=f"`{cnode.path}:{mdecl.lineno}` (`{how}`)",
                                    tier=1,
                                    chain=(*chain, f"{cnode.decl.name}.{mdecl.name} -> {how}"),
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
                                    confidence="fact",
                                    condition=_join_conds(parent_conds),
                                    detail=(
                                        f"Overridden by {cnode.path}:{mdecl.lineno}::{cnode.decl.name}.{mdecl.name} "
                                        "(no static super() or direct base delegation found)."
                                    ),
                                    via=f"`{cnode.path}:{mdecl.lineno}::{cnode.decl.name}.{mdecl.name}`",
                                    tier=0,
                                    chain=(*chain, f"{cnode.decl.name}.{mdecl.name} overrides {anc_node.decl.name}.{mdecl.name}"),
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
                    skey = (anc_node.path, f"{anc_node.decl.name}.{key_method}", "inherits_unmodified")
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
                                condition=_join_conds(parent_conds),
                                detail=(
                                    f"{cnode.decl.name} does not override `{key_method}`; "
                                    f"inherits {anc_node.path}:{anc_m.lineno}::{anc_node.decl.name}.{key_method} unmodified"
                                ),
                                via=f"`{cnode.path}:{cnode.decl.lineno}::{cnode.decl.name}`",
                                tier=1,
                                chain=(*chain, f"{cnode.decl.name}.{key_method} -> inherits {anc_node.decl.name}.{key_method}"),
                                rev=rev,
                            )
                        )
                    break

        # 2. Lossless AST TriState evaluation of `__init__` submodule & class-attr constructions (A9, A14)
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
                            chain=(*chain, f"alias {rhs_expr} -> {tnode.path}::{tnode.decl.name}"),
                            rev=rev,
                        )
                    )

            if not _is_model_path(tnode.path):
                return

            cond_text = _join_conds(ev_conds)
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

            eff_status = "candidate" if (ev_state == "candidate" or entry_status == "candidate") else "selected"
            eff_conf = "unconfirmed" if eff_status == "candidate" else "fact"
            eff_tier = 0 if eff_status == "candidate" else (1 if (is_backbone or depth <= 1) else 2)
            via_coord = f"`{cnode.path}:{use_line}` (`{attr_label}`)" + (f", alias `{rhs_expr}`" if alias_info else "")

            def _fmt_init_step(owner_name: str, label: str, rhs: str, tgt_name: str) -> str:
                base_lbl = label.strip()
                if base_lbl == tgt_name or base_lbl.startswith(f"{tgt_name}("):
                    return f"{owner_name}.__init__ -> {base_lbl}"
                if rhs and rhs != tgt_name and rhs not in base_lbl:
                    return f"{owner_name}.__init__ -> {base_lbl} ({rhs} -> {tgt_name})"
                return f"{owner_name}.__init__ -> {base_lbl} ({tgt_name})"

            def _is_cross_model_shared(target_path: str, current_path: str) -> tuple[bool, int]:
                if target_path == current_path:
                    return False, 0
                tmod = graph.path_to_mod.get(target_path, "")
                importers = {
                    p for p in (graph.reverse_module_importers.get(tmod, set()) if tmod else set())
                    if p != target_path and _is_model_path(p)
                }
                # Cross-model shared if target file defines its own EntryClass, belongs to another
                # model's MRO base file (e.g. base_m.py), or is imported by >= 2 distinct model files.
                tdecl = graph.snapshot.get_decl(target_path)
                defines_own_entry = any(tb.name == "EntryClass" for tb in tdecl.top_bindings)
                is_inherited_base_file = any(
                    anc.split("::", 1)[0] == target_path
                    for cid_seen, _, _, _ in expanded_classes
                    for anc in graph.get_mro(cid_seen)[1:]
                )
                if defines_own_entry or is_inherited_base_file:
                    return True, max(2, len(importers) + 1)
                return len(importers) >= 2, len(importers)

            if tnode.path == cnode.path or is_backbone:
                tkey = (tnode.path, tnode.decl.name, f"constructs_submodule:{eff_status}")
                if tkey not in seen_selected:
                    seen_selected.add(tkey)
                    bucket = group.selected if eff_status == "selected" else group.candidates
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
                                    (f"alias {rhs_expr} -> {tnode.path}::{tnode.decl.name}",)
                                    if alias_info
                                    else ()
                                ),
                                _fmt_init_step(cnode.decl.name, attr_label, rhs_expr, tnode.decl.name),
                            ),
                            rev=rev,
                            desired_match=ev_des,
                        )
                    )
                pending_children.append((tc, eff_status, (*chain, f"{attr_label}:{tnode.decl.name}"), ev_conds))
            else:
                is_shared_mod, n_model_importers = _is_cross_model_shared(tnode.path, cnode.path)
                rel_name = "shared_submodule" if is_shared_mod else "constructs_submodule"
                skey = (tnode.path, tnode.decl.name, f"{rel_name}:{eff_status}")
                if skey not in seen_shared:
                    seen_shared.add(skey)
                    via_alias = f" via alias `{rhs_expr}`" if alias_info else ""
                    shared_note = f" (shared across {n_model_importers} model modules)" if is_shared_mod else ""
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
                            tier=(0 if eff_status == "candidate" else (1 if depth <= 1 else 2)),
                            chain=(*chain, _fmt_init_step(cnode.decl.name, attr_label, rhs_expr, tnode.decl.name)),
                            rev=rev,
                            desired_match=ev_des,
                        )
                    )

        init_fn_ast = _find_function_ast(mod_tree, "__init__", class_name=cnode.decl.name) if mod_tree else None
        if init_fn_ast is not None:
            init_eval = TriStateEvaluator(graph, cnode.path, confirmed_exprs, desired_exprs)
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
                    is_backbone_attr = attr_name in ("model", "language_model", "backbone", "transformer", "self_attn", "layers")
                    callee_expr = ast.unparse(ev.node.func)
                    if callee_expr.startswith("self.") and "." not in callee_expr[5:]:
                        cls_attr = callee_expr[5:]
                        for tc, owner_path, raw_val, _decl_ln in _resolve_class_attr_on_mro(graph, eff_concrete, cls_attr):
                            if _is_model_path(graph.classes[tc].path):
                                relevant_cond_tokens.update(ev.path_conds)
                            al = _resolve_alias_in_module(graph, owner_path, raw_val)
                            _record_constructed_class(
                                tc, owner_path, raw_val, ev.lineno,
                                f"self.{attr_name} = self.{cls_attr}(...)", al,
                                is_backbone_attr, ev.state, ev.path_conds, ev.excluded_by, ev.desired_match,
                            )
                    else:
                        al = _resolve_alias_in_module(graph, cnode.path, callee_expr)
                        for tc in graph.resolve_name_in_module(cnode.path, callee_expr, extra_imports=ev.local_imports):
                            if tc in graph.classes:
                                if _is_model_path(graph.classes[tc].path):
                                    relevant_cond_tokens.update(ev.path_conds)
                                _record_constructed_class(
                                    tc, cnode.path, callee_expr, ev.lineno,
                                    f"self.{attr_name} = {callee_expr}(...)", al,
                                    is_backbone_attr, ev.state, ev.path_conds, ev.excluded_by, ev.desired_match,
                                )
                elif ev.kind == "self_attr_call":
                    cls_attr = ev.target_attr
                    if cls_attr in ("__init__", "forward", "load_weights"):
                        continue
                    for tc, owner_path, raw_val, _decl_ln in _resolve_class_attr_on_mro(graph, eff_concrete, cls_attr):
                        if _is_model_path(graph.classes[tc].path):
                            relevant_cond_tokens.update(ev.path_conds)
                        al = _resolve_alias_in_module(graph, owner_path, raw_val)
                        _record_constructed_class(
                            tc, owner_path, raw_val, ev.lineno,
                            f"self.{cls_attr}(...)", al,
                            True, ev.state, ev.path_conds, ev.excluded_by, ev.desired_match,
                        )
            cond_blob = " ".join(relevant_cond_tokens)
            for uc in init_ucs:
                if uc.expr in cond_blob:
                    ukey = (uc.path, uc.expr, uc.line)
                    if ukey not in seen_unconf_model:
                        seen_unconf_model.add(ukey)
                        group.unconfirmed_conditions.append(uc)

        # Expand child classes breadth-first with inherited parent path conditions (A14)
        for child_tc, child_status, child_chain, child_conds in pending_children:
            _expand_class(child_tc, child_status, child_chain, depth + 1, parent_conds=child_conds)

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
            non_reg = graph.class_by_short_name.get(arch_name, [])
            if non_reg:
                group.notes.append(
                    f"Unregistered class(es) named `{arch_name}` exist at {', '.join(non_reg[:3])}, "
                    "but none is registered via static EntryClass."
                )
            continue

        entry_status = "selected" if is_conf else "candidate"
        entry_conf = "input_inferred" if is_conf else "unconfirmed"
        matched_reg_paths = {reg.reg_path for reg in entries}
        # Surface dynamic EntryClass rebindings in the same module even when a static EntryClass also exists (A15)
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
                reexp = f" (registered in {reg.reg_path}:{reg.reg_line})" if reg.reexported else ""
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
                        chain=(f"EntryClass[{arch_name}] @ {reg.reg_path}:{reg.reg_line}", f"{cnode.path}::{cnode.decl.name}"),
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
        return group, unresolved

    tree = _parse_module_ast(graph, sched_path, ast_cache)
    if tree is None:
        unresolved.append(
            UnresolvedItem(kind="parse_error", path=sched_path, line=1, reason="Failed to parse scheduler module.")
        )
        return group, unresolved

    sched_cid = f"{sched_path}::{adapter.scheduler_class}"
    sched_cnode = graph.classes.get(sched_cid)
    sched_mro_coord = (
        f"{sched_path}:{sched_cnode.decl.lineno}::{adapter.scheduler_class}"
        if sched_cnode
        else sched_cid
    )
    dispatch_fn = _find_function_ast(tree, adapter.scheduler_dispatch_func)
    if dispatch_fn is None:
        return group, unresolved

    evaluator = TriStateEvaluator(graph, sched_path, confirmed_exprs, desired_exprs)
    disp_events, disp_unconf = evaluator.analyze_function(dispatch_fn, adapter.scheduler_dispatch_func)
    group.unconfirmed_conditions.extend(disp_unconf)

    # Explicit expression overrides (even None) must agree with dispatch evaluation.
    rs_expr_key = "scheduler.server_args.enable_pd_role_switch"
    rs_val = confirmed_exprs[rs_expr_key] if rs_expr_key in confirmed_exprs else None
    rs_unknown = rs_val is None
    rs_enabled = bool(rs_val)

    role_expr_key = "scheduler.disaggregation_mode"
    raw_role = confirmed_exprs[role_expr_key] if role_expr_key in confirmed_exprs else None
    cur_role = str(raw_role or "").strip().lower()
    role_may_switch = rs_enabled or (rs_unknown and cur_role in ("prefill", "decode"))

    inner_dispatch_name: str | None = None
    for ev in disp_events:
        if ev.kind not in ("call", "return_call") or not isinstance(ev.node, ast.Call):
            continue
        callee_str = ast.unparse(ev.node.func)
        if "run_event_loop_supervisor" in callee_str:
            resolved = graph.resolve_name_in_module(sched_path, callee_str, extra_imports=ev.local_imports)
            sup_path, sup_line, sup_sym = sched_path, ev.lineno, callee_str
            if resolved:
                fid = resolved[0]
                fnode = graph.functions.get(fid)
                if fnode:
                    sup_path, sup_line, sup_sym = fnode.path, fnode.decl.lineno, fnode.decl.name
            if ev.state == "folded":
                group.folded_branches.append(
                    FoldedBranch(
                        path=sup_path,
                        line=sup_line,
                        symbol=sup_sym,
                        condition=_join_conds(ev.path_conds),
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
                        confidence="input_inferred" if ev.state == "selected" else "unconfirmed",
                        condition=_join_conds(ev.path_conds),
                        detail=(
                            "Supervises runtime PD role switching (catches PdRoleSwitchRestart and re-dispatches); "
                            "current role is mutable at runtime."
                        ),
                        via=f"`{sched_path}:{ev.lineno}`",
                        tier=0,
                        chain=(f"{sched_path}:{dispatch_fn.lineno}::{dispatch_fn.name}", f"{sup_path}:{sup_line}::{sup_sym}"),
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
                                confidence="fact" if ev.state == "selected" else "unconfirmed",
                                condition=_join_conds(ev.path_conds),
                                detail="Runtime PD role-flip handler (mutates scheduler.disaggregation_mode).",
                                via=f"`{sup_path}:{sup_line}::{sup_sym}`",
                                tier=0,
                                chain=(f"{sup_path}:{sup_line}::{sup_sym}", f"{hnode.path}:{hnode.decl.lineno}::{hnode.decl.name}"),
                                rev=rev,
                                desired_match=ev.desired_match,
                            )
                        )
            for arg in ev.node.args:
                if isinstance(arg, ast.Name) and _find_function_ast(tree, arg.id) is not None:
                    inner_dispatch_name = arg.id
        elif isinstance(ev.node.func, ast.Name) and _find_function_ast(tree, ev.node.func.id) is not None:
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
    inner_fn = _find_function_ast(tree, inner_dispatch_name)
    if inner_fn is None:
        return group, unresolved

    def _collect_loops(
        c_env: Mapping[str, Any],
        d_env: Mapping[str, Any],
        *,
        base_state: str = "selected",
    ) -> tuple[list[tuple[BranchEvent, str, int, str]], list[UnconfirmedCondition]]:
        ev_eval = TriStateEvaluator(graph, sched_path, c_env, d_env)
        evs, ucs = ev_eval.analyze_function(inner_fn, inner_dispatch_name, base_state=base_state)
        loops: list[tuple[BranchEvent, str, int, str]] = []
        for ev in evs:
            if ev.kind not in ("call", "return_call") or not isinstance(ev.node, ast.Call):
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

    loops, inner_unconf = _collect_loops(confirmed_exprs, desired_exprs, base_state="selected")
    group.unconfirmed_conditions.extend(inner_unconf)

    seen_entries: set[tuple[str, str, str]] = set()
    for ev, mpath, mline, msym in loops:
        cond_text = _join_conds(ev.path_conds)
        chain = (
            f"{sched_path}:{dispatch_fn.lineno}::{dispatch_fn.name}",
            f"{sched_path}:{inner_fn.lineno}::{inner_fn.name}",
            f"{sched_path}:{ev.lineno} -> {mpath}:{mline}::{msym}",
        )
        if ev.state == "folded":
            if role_may_switch and "disaggregation_mode" in ev.excluded_by and "DisaggregationMode.NULL" not in ev.excluded_by:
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

        # When role_switch is True OR Unknown on a PD role, the current loop is mutable/not permanently locked (A2)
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
            confidence=("input_inferred" if effective_state == "selected" else "unconfirmed"),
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

    # Surface alternate switchable PD role loop(s) when role_switch is True OR Unknown (A2)
    if role_may_switch:
        alt_roles = [r for r in ("prefill", "decode") if r != cur_role]
        alt_rel = "reachable_after_role_switch" if rs_enabled else "reachable_if_role_switch_enabled"
        for alt in alt_roles:
            alt_env = ChainMap({"scheduler.disaggregation_mode": alt}, confirmed_exprs)
            alt_loops, _ = _collect_loops(alt_env, desired_exprs, base_state="candidate")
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
                        condition=f"{prefix_cond}; {_join_conds(ev.path_conds)}",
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


def _eval_helper_factory_returns(
    graph: SnapshotGraph,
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
) -> tuple[list[tuple[str, str, str, str, str, str, bool]], list[UnconfirmedCondition], list[UnresolvedItem]]:
    """1-hop TriState evaluation of a wrapper/helper factory function (e.g. `flashinfer_backend_cls`,
    `create_deepseek_v4_attn_backend`).

    Returns `hits = [(class_id, state, cond_text, excl_by, expr_name, via_coord, desired_match)]`,
    plus any `unconfirmed_conditions` and `unresolved` items discovered inside the helper.
    """
    fnode = graph.functions.get(func_id)
    if not fnode:
        return [], [], []
    tree = _parse_module_ast(graph, fnode.path, ast_cache)
    if tree is None:
        return [], [], []
    fn_ast = _find_function_ast(tree, fnode.decl.name)
    if fn_ast is None:
        return [], [], []

    ev_eval = TriStateEvaluator(graph, fnode.path, confirmed_exprs, desired_exprs)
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
        cond_text = _join_conds(sev.path_conds)

        # Resolve returned expression (including parameter bound to caller's class arg!)
        candidate_node = sev.resolved_assign_node if (sev.kind == "return_ref" and sev.resolved_assign_node is not None) else sev.node
        candidate_imps = sev.resolved_assign_imports if (sev.kind == "return_ref" and sev.resolved_assign_node is not None) else sev.local_imports
        resolve_path = caller_path if (sev.kind == "return_ref" and sev.resolved_assign_node is not None and sev.expr in arg_bindings) else fnode.path

        target_expr = ""
        if isinstance(candidate_node, ast.Call) and isinstance(candidate_node.func, (ast.Name, ast.Attribute)):
            target_expr = ast.unparse(candidate_node.func)
        elif isinstance(candidate_node, (ast.Name, ast.Attribute)):
            target_expr = ast.unparse(candidate_node)

        resolved_cids = [
            tc
            for tc in graph.resolve_name_in_module(resolve_path, target_expr, extra_imports=candidate_imps)
            if tc in graph.classes
        ] if target_expr else []

        if resolved_cids:
            for cid in resolved_cids:
                via = f"`{caller_path}:{caller_line}`, wrap=`{wrapper_label}` (`{fnode.path}:{sev.lineno}`)"
                hits.append((cid, eff_state, cond_text, eff_excl, target_expr, via, sev.desired_match))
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
            tree = _parse_module_ast(graph, entry.path, ast_cache)
            fn = _find_function_ast(tree, entry.func_name) if tree else None
            if not fn or fn.lineno != entry.line:
                continue
            pending = list(reversed(fn.body))
            while pending:
                node = pending.pop()
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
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
            chain=(f"@register_attention_backend({bname!r})", f"{entry.path}:{entry.line}::{entry.func_name}"),
            rev=rev,
            desired_match=(not is_conf),
        )
        if is_conf:
            group.selected.append(factory_entry)
        else:
            group.candidates.append(factory_entry)

        tree = _parse_module_ast(graph, entry.path, ast_cache)
        if tree is None:
            continue
        fn = _find_function_ast(tree, entry.func_name)
        if fn is None:
            continue

        evaluator = TriStateEvaluator(graph, entry.path, confirmed_exprs, desired_exprs)
        events, ucs = evaluator.analyze_function(fn, entry.func_name, base_state=base_state)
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
                cond_prefix = f"Under branch `{_join_conds(ev.path_conds)}`: " if ev.path_conds else ""
                scope_msg = "that branch is unreachable." if ev.path_conds else "subsequent backend construction is unreachable."
                group.notes.append(
                    f"{cond_prefix}Precondition failed at `{entry.path}:{ev.lineno}` (`assert {ev.expr}` is False); {scope_msg}"
                )
                continue
            if ev.kind not in ("return_call", "return_ref"):
                continue

            cond_text = _join_conds(ev.path_conds)
            # Trace simple local assignment `backend = ...; return backend` (A5)
            eff_node = ev.resolved_assign_node if (ev.kind == "return_ref" and ev.resolved_assign_node is not None) else ev.node
            eff_imps = ev.resolved_assign_imports if (ev.kind == "return_ref" and ev.resolved_assign_node is not None) else ev.local_imports
            eff_line = ev.resolved_assign_line if (ev.kind == "return_ref" and ev.resolved_assign_node is not None) else ev.lineno

            if isinstance(eff_node, ast.Call):
                # Case 1: Direct constructor or helper factory call `Callee(...)`
                if isinstance(eff_node.func, (ast.Name, ast.Attribute)):
                    callee_expr = ast.unparse(eff_node.func)
                    syms = graph.resolve_name_in_module(entry.path, callee_expr, extra_imports=eff_imps)
                    cls_syms = [s for s in syms if s in graph.classes]
                    fn_syms = [s for s in syms if s in graph.functions]
                    if cls_syms:
                        for cid in cls_syms:
                            _emit_backend(
                                cid, ev.state, cond_text, ev.excluded_by,
                                callee_expr, f"`{entry.path}:{eff_line}`", eff_line, ev.desired_match,
                            )
                        continue
                    if fn_syms:
                        # 1-hop evaluation of helper factory function (e.g. create_deepseek_v4_attn_backend) (A5)
                        any_hit = False
                        for fid in fn_syms:
                            sub_hits, sub_ucs, sub_unres = _eval_helper_factory_returns(
                                graph, fid, {}, confirmed_exprs, desired_exprs, ast_cache,
                                ev.state, ev.path_conds, ev.excluded_by, entry.path, eff_line, callee_expr,
                            )
                            group.unconfirmed_conditions.extend(sub_ucs)
                            unresolved.extend(sub_unres)
                            for cid, sst, scond, sexcl, sexpr, svia, sdes in sub_hits:
                                any_hit = True
                                _emit_backend(cid, sst, scond, sexcl, sexpr, svia, eff_line, sdes)
                        if any_hit:
                            continue
                # Case 2: Higher-order wrapper call `wrapper(ArgCls)(...)` (e.g. flashinfer_backend_cls) (A4)
                elif isinstance(eff_node.func, ast.Call):
                    wrapper_expr = ast.unparse(eff_node.func.func)
                    wrapper_syms = [
                        s for s in graph.resolve_name_in_module(entry.path, wrapper_expr, extra_imports=eff_imps)
                        if s in graph.functions
                    ]
                    resolved_via_wrapper = False
                    if wrapper_syms:
                        for wfid in wrapper_syms:
                            wfnode = graph.functions[wfid]
                            wtree = _parse_module_ast(graph, wfnode.path, ast_cache)
                            wfn = _find_function_ast(wtree, wfnode.decl.name) if wtree else None
                            arg_map: dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]] = {}
                            if wfn is not None:
                                params = [a.arg for a in wfn.args.args]
                                for pname, aval in zip(params, eff_node.func.args):
                                    arg_map[pname] = (aval, eff_imps, eff_line)
                                for kw in eff_node.func.keywords:
                                    if kw.arg:
                                        arg_map[kw.arg] = (kw.value, eff_imps, eff_line)
                            sub_hits, sub_ucs, sub_unres = _eval_helper_factory_returns(
                                graph, wfid, arg_map, confirmed_exprs, desired_exprs, ast_cache,
                                ev.state, ev.path_conds, ev.excluded_by, entry.path, eff_line, wrapper_expr,
                            )
                            group.unconfirmed_conditions.extend(sub_ucs)
                            unresolved.extend(sub_unres)
                            for cid, sst, scond, sexcl, sexpr, svia, sdes in sub_hits:
                                resolved_via_wrapper = True
                                _emit_backend(cid, sst, scond, sexcl, sexpr, svia, eff_line, sdes)
                    if resolved_via_wrapper:
                        continue
                    # Opaque wrapper: CANNOT prove identity -> conservatively mark wrapped class candidate + unresolved (A4)
                    for arg in eff_node.func.args:
                        if isinstance(arg, (ast.Name, ast.Attribute)):
                            aexpr = ast.unparse(arg)
                            for cid in graph.resolve_name_in_module(entry.path, aexpr, extra_imports=eff_imps):
                                if cid in graph.classes:
                                    cand_state = "folded" if ev.state == "folded" else "candidate"
                                    _emit_backend(
                                        cid, cand_state, cond_text, ev.excluded_by, aexpr,
                                        f"`{entry.path}:{eff_line}`, opaque wrap=`{wrapper_expr}`",
                                        eff_line, ev.desired_match,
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

            # Direct returned class reference or unresolvable return (A5: never silently drop non-folded return!)
            if isinstance(eff_node, (ast.Name, ast.Attribute)):
                rexpr = ast.unparse(eff_node)
                cls_syms = [
                    s for s in graph.resolve_name_in_module(entry.path, rexpr, extra_imports=eff_imps)
                    if s in graph.classes
                ]
                if cls_syms:
                    for cid in cls_syms:
                        _emit_backend(
                            cid, ev.state, cond_text, ev.excluded_by,
                            rexpr, f"`{entry.path}:{eff_line}`", eff_line, ev.desired_match,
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
    if adapter is None or adapter.spec_info_path not in graph.snapshot.path_to_sha:
        group.notes.append("Speculative worker analysis is unavailable for this adapter or snapshot.")
        return group, []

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
        group.notes.append("Speculative decoding disabled (`spec=NONE`); Scheduler uses plain `tp_worker`.")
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
    tree = _parse_module_ast(graph, spec_path, ast_cache)
    if tree is None:
        unresolved.append(
            UnresolvedItem(kind="parse_error", path=spec_path, line=1, reason="Cannot parse spec_info module.")
        )
        return group, unresolved

    create_fn = _find_function_ast(tree, "create_worker", class_name=adapter.spec_algo_class)
    if create_fn is None:
        return group, unresolved

    sched_cid = f"{adapter.scheduler_path}::{adapter.scheduler_class}"
    draft_init = graph.class_defines_method(sched_cid, "maybe_init_draft_worker")
    entry_chain_prefix = (
        (f"{adapter.scheduler_path}:{draft_init.lineno}::Scheduler.maybe_init_draft_worker",)
        if draft_init
        else ()
    )

    # Propagate Scheduler.maybe_init_draft_worker PP>1 early-return gate (A7)
    base_state = "selected" if is_conf else "candidate"
    gate_conds: tuple[str, ...] = ()
    gate_excl = ""
    if draft_init is not None:
        sched_tree = _parse_module_ast(graph, adapter.scheduler_path, ast_cache)
        draft_fn = _find_function_ast(sched_tree, "maybe_init_draft_worker", class_name=adapter.scheduler_class) if sched_tree else None
        if draft_fn is not None:
            gate_eval = TriStateEvaluator(graph, adapter.scheduler_path, confirmed_exprs, desired_exprs)
            for stmt in draft_fn.body:
                if isinstance(stmt, ast.If) and "SGLANG_ENABLE_PP_SPEC" in ast.unparse(stmt.test):
                    g_cond = ast.unparse(stmt.test)
                    gtv = gate_eval.eval_expr(stmt.test, {}, gate_eval.confirmed_env)
                    gtri = gtv.to_tristate()
                    if gtri == TriState.TRUE:
                        base_state = "folded"
                        gate_excl = f"{g_cond} == True (PP non-last rank skips draft_worker)"
                        group.notes.append(
                            f"PP draft_worker skipped at `{adapter.scheduler_path}:{stmt.lineno}`: "
                            f"`{g_cond}` is confirmed True (`self.draft_worker = None`)."
                        )
                    elif gtri == TriState.UNKNOWN:
                        base_state = "candidate"
                        gate_conds = (_negate_cond_str(g_cond),)
                        for m_expr in (gtv.missing or (g_cond,)):
                            group.unconfirmed_conditions.append(
                                UnconfirmedCondition(
                                    expr=m_expr,
                                    path=adapter.scheduler_path,
                                    line=stmt.lineno,
                                    symbol="Scheduler.maybe_init_draft_worker",
                                    category="speculative_pp_gate",
                                    reason=f"PP+spec draft skip gate `{g_cond}` is unconfirmed.",
                                    desired_value=(
                                        repr(desired_exprs.get(m_expr)) if m_expr in desired_exprs else None
                                    ),
                                )
                            )
                        group.notes.append(
                            f"PP+spec gate at `{adapter.scheduler_path}:{stmt.lineno}` (`{g_cond}`) is unconfirmed: "
                            "non-last PP stages skip `draft_worker` when `SGLANG_ENABLE_PP_SPEC` is enabled."
                        )
                    break

    if base_state == "folded":
        group.folded_branches.append(
            FoldedBranch(
                path=spec_path,
                line=create_fn.lineno,
                symbol=f"{adapter.spec_algo_class}.create_worker",
                condition=f"spec == {raw_spec.upper()!r}",
                excluded_by=gate_excl,
                detail=f"Skipped by {adapter.scheduler_path}:{draft_init.lineno}::maybe_init_draft_worker",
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
        condition=_join_conds((f"spec == {raw_spec.upper()!r}", *gate_conds)),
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
        chain=(*entry_chain_prefix, f"{spec_path}:{create_fn.lineno}::{adapter.spec_algo_class}.create_worker"),
        rev=rev,
        desired_match=(not is_conf),
    )
    if base_state == "selected":
        group.selected.append(factory_entry)
    else:
        group.candidates.append(factory_entry)

    evaluator = TriStateEvaluator(graph, spec_path, confirmed_exprs, desired_exprs)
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
        cond_text = _join_conds(ev.path_conds)
        targets = [
            tc
            for tc in graph.resolve_name_in_module(spec_path, ev.expr, extra_imports=ev.local_imports)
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
                confidence=("input_inferred" if ev.state == "selected" else "unconfirmed"),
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


class _ExpressionBindings(dict[str, Any]):
    """Only successful evaluation lookups count. Membership and display-only .get() do not."""

    def __init__(self, adapter: SGLangAdapter | None, inputs: dict[str, Any]) -> None:
        bindings = adapter.focus_bindings(inputs) if adapter else {k: (k, v) for k, v in inputs.items()}
        super().__init__((expr, value) for expr, (_, value) in bindings.items())
        self.sources = {expr: key for expr, (key, _) in bindings.items()}
        self.reads: set[str] = set()

    def __getitem__(self, expr: str) -> Any:
        value = super().__getitem__(expr)
        self.reads.add(expr)
        return value


def analyze_focus_graph(
    graph: SnapshotGraph,
    *,
    confirmed: dict[str, Any] | None = None,
    desired: dict[str, Any] | None = None,
    model_config_path: Path | None = None,
) -> FocusReport:
    """Run Focus analysis over an already-built `SnapshotGraph`.

    Preserves explicit `None` and `_`-prefixed user bindings in `confirmed` / `desired` (A12).
    """
    t0 = time.monotonic()
    # Preserve explicit None values in confirmed/desired (distinguish omitted vs explicit None) (A12)
    conf: dict[str, Any] = dict(confirmed or {})
    des: dict[str, Any] = dict(desired or {})
    unresolved: list[UnresolvedItem] = []
    model_config_arch_candidates: list[str] = []

    if model_config_path is not None and not conf.get("arch"):
        try:
            archs = load_model_config_architectures(model_config_path)
            if len(archs) == 1:
                conf["arch"] = archs[0]
            elif len(archs) > 1:
                model_config_arch_candidates = archs
            else:
                unresolved.append(
                    UnresolvedItem(
                        kind="missing_model_arch",
                        path=str(model_config_path),
                        line=1,
                        reason="Model config JSON does not declare any `architectures` entries.",
                    )
                )
        except (OSError, json.JSONDecodeError) as exc:
            unresolved.append(
                UnresolvedItem(
                    kind="parse_error",
                    path=str(model_config_path),
                    line=1,
                    reason=f"Cannot read model config JSON: {exc}",
                )
            )

    expected_keys = ("arch", "role", "pp_size", "overlap", "role_switch", "attn_backend", "spec")
    missing_keys = [
        k for k in expected_keys
        if (k not in conf or conf[k] is None) and (k not in des or des[k] is None)
    ]

    adapter = graph.adapter
    confirmed_exprs = _ExpressionBindings(adapter, conf)
    desired_exprs = _ExpressionBindings(adapter, des)
    usage: dict[str, dict[str, dict[str, Any]]] = {
        "confirmed": {k: {"reads": {}} for k in conf},
        "desired": {k: {"reads": {}} for k in des},
    }
    rev = graph.snapshot.resolved_sha
    ast_cache: dict[str, ast.Module] = {}
    groups: dict[str, FocusGroup] = {}

    def collect(group: FocusGroup | None, gaps: list[UnresolvedItem], selector: str = "") -> None:
        unresolved.extend(gaps)
        if group is None:
            return
        groups[group.name] = group
        if selector and not (selector == "arch" and model_config_arch_candidates):
            kind = "confirmed" if conf.get(selector) is not None else "desired"
            if selector in usage[kind]:
                usage[kind][selector]["selector"] = group.name
        for kind, bindings in (("confirmed", confirmed_exprs), ("desired", desired_exprs)):
            for expr in sorted(bindings.reads):
                reads = usage[kind][bindings.sources[expr]]["reads"]
                reads.setdefault(group.name, []).append(expr)
            bindings.reads.clear()

    supplied = {k for inputs in (conf, des) for k, value in inputs.items() if value is not None}
    model = "arch" in supplied or model_config_path is not None
    attention = "attn_backend" in supplied
    speculative = "spec" in supplied
    # Raw expressions can explicitly bind None, unlike omitted structured options.
    bindings = supplied | confirmed_exprs.keys() | desired_exprs.keys()
    scheduler_keys = {
        "role", "role_switch", "overlap", "scheduler.disaggregation_mode",
        "scheduler.server_args.enable_pd_role_switch", "get_schedule().launches_before_result",
        "scheduler.enable_overlap_mlx",
    }
    # PP constrains other queries too. Only a standalone PP query requests event loops.
    pp_only = bool(bindings & {"pp_size", "get_parallel().pp_size"}) and not (model or attention or speculative)

    if model:
        collect(*_analyze_model_group(
            graph, adapter, conf, des, confirmed_exprs, desired_exprs, model_config_arch_candidates, ast_cache, rev
        ), selector="arch")
    if bindings & scheduler_keys or pp_only:
        collect(*_analyze_scheduler_group(
            graph, adapter, confirmed_exprs, desired_exprs, ast_cache, rev
        ))
    if attention:
        collect(*_analyze_attention_group(
            graph, adapter, conf, des, confirmed_exprs, desired_exprs, ast_cache, rev
        ), selector="attn_backend")
    if speculative:
        collect(*_analyze_speculative_group(
            graph, adapter, conf, des, confirmed_exprs, desired_exprs, ast_cache, rev
        ), selector="spec")

    dedup_unres: list[UnresolvedItem] = []
    seen_u: set[tuple[str, str, int, str]] = set()
    for u in unresolved:
        k = (u.kind, u.path, u.line, u.reason)
        if k not in seen_u:
            seen_u.add(k)
            dedup_unres.append(u)

    return FocusReport(
        repo={
            "path": str(graph.snapshot.repo),
            "rev": rev,
            "dirty": graph.snapshot.dirty,
            "adapter": adapter.name if adapter else "generic",
        },
        deployment={
            "confirmed": dict(conf),
            "desired": dict(des),
            "input_usage": usage,
            "missing": missing_keys,
            "model_config_path": str(model_config_path) if model_config_path else None,
        },
        groups=groups,
        unresolved=dedup_unres,
        stats={
            "phase1_ms": graph.phase1_ms,
            "focus_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "ast_files_parsed": len(ast_cache),
            "total_py_files": graph.snapshot.stats.total_py_files,
            "cache_hits": graph.snapshot.stats.cache_hits,
            "cache_misses": graph.snapshot.stats.cache_misses,
        },
    )


def analyze_focus(
    repo: str | Path,
    *,
    rev: str | None = None,
    adapter: str = "sglang",
    extra_model_dirs: tuple[str, ...] = (),
    extra_attn_registries: tuple[str, ...] = (),
    arch: str | None = None,
    model_config: str | Path | None = None,
    role: str | None = None,
    pp_size: int | None = None,
    overlap: bool | None = None,
    role_switch: bool | None = None,
    attn_backend: str | None = None,
    spec: str | None = None,
    confirmed: dict[str, Any] | None = None,
    desired: dict[str, Any] | None = None,
    cache_path: Path | None = None,
) -> FocusReport:
    """Stateless offline Focus analysis entry point."""
    from hamlets.adapters.sglang import SGLangAdapter

    repo_path = Path(repo).resolve()
    cache = BlobAstCache(cache_path)
    try:
        snap = (
            SourceSnapshot.from_git_rev(repo_path, rev, cache)
            if rev
            else SourceSnapshot.from_worktree(repo_path, cache)
        )
        adp = (
            SGLangAdapter(
                extra_model_dirs=extra_model_dirs,
                extra_attn_registries=extra_attn_registries,
            )
            if adapter == "sglang"
            else None
        )
        graph = SnapshotGraph(snap, adapter=adp)

        merged_conf: dict[str, Any] = dict(confirmed or {})
        if arch is not None:
            merged_conf["arch"] = arch
        if role is not None:
            merged_conf["role"] = role.lower()
        if pp_size is not None:
            merged_conf["pp_size"] = int(pp_size)
        if overlap is not None:
            merged_conf["overlap"] = bool(overlap)
        if role_switch is not None:
            merged_conf["role_switch"] = bool(role_switch)
        if attn_backend is not None:
            merged_conf["attn_backend"] = attn_backend
        if spec is not None:
            merged_conf["spec"] = spec

        cfg_path = Path(model_config).expanduser().resolve() if model_config else None
        return analyze_focus_graph(
            graph,
            confirmed=merged_conf,
            desired=desired,
            model_config_path=cfg_path,
        )
    finally:
        cache.close()
