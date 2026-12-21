"""Pure-AST conservative Kleene three-valued static partial evaluation engine.

Framework-agnostic core module:
- Zero import or execution of target repository code.
- Never fabricates defaults for missing deployment inputs (missing => UNKNOWN).
- Strictly separates `confirmed` inputs (may fold provably False branches) from
  `desired` inputs (ranking only, never prunes any branch).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from typing import Any

from hamlets.core.ast_support import (
    extract_super_init_kwarg_classes as extract_super_init_kwarg_classes,
)
from hamlets.core.ast_support import find_function_ast as find_function_ast
from hamlets.core.ast_support import (
    load_model_config_architectures as load_model_config_architectures,
)
from hamlets.core.ast_support import parse_module_ast as parse_module_ast
from hamlets.core.ast_support import (
    resolve_alias_in_module as resolve_alias_in_module,
)
from hamlets.core.ast_support import (
    resolve_class_attr_on_mro as resolve_class_attr_on_mro,
)
from hamlets.core.eval_values import (
    EnumSymbol as EnumSymbol,
)
from hamlets.core.eval_values import (
    TriState as TriState,
)
from hamlets.core.eval_values import (
    TriVal as TriVal,
)
from hamlets.core.eval_values import (
    _compare_values as _compare_values,
)
from hamlets.core.eval_values import (
    parse_typed_value as parse_typed_value,
)
from hamlets.core.eval_walk import (
    BranchEvent as BranchEvent,
)
from hamlets.core.eval_walk import (
    _FunctionEvaluator,
)
from hamlets.core.eval_walk import (
    join_conds as join_conds,
)
from hamlets.core.eval_walk import (
    negate_cond_str as negate_cond_str,
)
from hamlets.core.facts import ImportFact
from hamlets.core.graph import SnapshotGraph
from hamlets.schema import UnconfirmedCondition

__all__ = [
    "BranchEvent",
    "EnumSymbol",
    "TriState",
    "TriStateEvaluator",
    "TriVal",
    "_compare_values",
    "extract_super_init_kwarg_classes",
    "find_function_ast",
    "join_conds",
    "load_model_config_architectures",
    "negate_cond_str",
    "parse_module_ast",
    "parse_typed_value",
    "resolve_alias_in_module",
    "resolve_class_attr_on_mro",
]


class _MergedMapping(Mapping[str, Any]):
    """Read-only layered mapping preserving custom `__getitem__` hooks on underlying dicts."""

    def __init__(self, primary: Mapping[str, Any], fallback: Mapping[str, Any]) -> None:
        self._primary = primary
        self._fallback = fallback

    def __getitem__(self, key: str) -> Any:
        if key in self._primary:
            return self._primary[key]
        return self._fallback[key]

    def __contains__(self, key: object) -> bool:
        return key in self._primary or key in self._fallback

    def __iter__(self) -> Iterator[str]:
        seen: set[str] = set()
        for k in self._primary:
            seen.add(k)
            yield k
        for k in self._fallback:
            if k not in seen:
                yield k

    def __len__(self) -> int:
        return len(set(self._primary) | set(self._fallback))


class TriStateEvaluator:
    """Framework-agnostic conservative Kleene 3-valued intra-function AST partial evaluator.

    Adapters may pass optional `str_comparable_enums` (enum classes whose members may compare
    equal to string literals) and `layer_factory_names` (higher-order layer-builder calls whose
    lambda arguments are unwrapped during `__init__` analysis). Core defaults to empty sets.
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
        self.desired_env: Mapping[str, Any] = desired_env or {}
        self.combined_env: Mapping[str, Any] = _MergedMapping(
            self.confirmed_env, self.desired_env
        )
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
            is_int_enum = ("IntEnum" in base_names) or (
                "int" in base_names and is_enum_cls
            )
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
                                return TriVal.from_known(
                                    ast.literal_eval(ca.value_repr)
                                )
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
                        return TriVal.unknown(
                            (f"{cls_name}.{member}",),
                            symbolic_expr=f"{cls_name}.{member}",
                        )
                    if (
                        is_str_enum
                        and str_val is None
                        and cls_name not in self.str_comparable_enums
                    ):
                        return TriVal.unknown(
                            (f"{cls_name}.{member}",),
                            symbolic_expr=f"{cls_name}.{member}",
                        )
                    return TriVal.from_known(
                        EnumSymbol(
                            cls_name,
                            member,
                            norm,
                            is_str_backed=is_str_enum,
                            is_int_enum=is_int_enum,
                            int_value=int_val,
                            str_value=str_val,
                            allow_name_str_match=(
                                cls_name in self.str_comparable_enums
                            ),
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
                if (
                    not lv.known
                    and lv.symbolic_expr
                    and lv.symbolic_expr != node.id
                    and lv.symbolic_expr in env
                ):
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
            if (
                inner.known
                and isinstance(inner.value, (int, float))
                and not isinstance(inner.value, bool)
            ):
                return TriVal.from_known(
                    -inner.value if isinstance(node.op, ast.USub) else +inner.value
                )
            return TriVal.unknown(inner.missing or (raw,), symbolic_expr=raw)

        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            lv = self.eval_expr(node.left, local_env, env)
            rv = self.eval_expr(node.right, local_env, env)
            if (
                lv.known
                and rv.known
                and isinstance(lv.value, (int, float))
                and isinstance(rv.value, (int, float))
            ):
                if not isinstance(lv.value, bool) and not isinstance(rv.value, bool):
                    arith_res = (
                        (lv.value + rv.value)
                        if isinstance(node.op, ast.Add)
                        else (lv.value - rv.value)
                    )
                    return TriVal.from_known(arith_res)
            bin_missing = tuple(m for x in (lv, rv) if not x.known for m in x.missing)
            return TriVal.unknown(bin_missing or (raw,), symbolic_expr=raw)

        if isinstance(node, ast.BoolOp):
            vals = [self.eval_expr(v, local_env, env) for v in node.values]
            if isinstance(node.op, ast.And):
                and_missing: list[str] = []
                saw_unknown = False
                for tv in vals:
                    tri = tv.to_tristate()
                    if tri == TriState.FALSE:
                        if not saw_unknown and tv.known:
                            return TriVal.from_known(tv.value)
                        return TriVal.unknown(
                            tuple(and_missing) or (raw,),
                            symbolic_expr=raw,
                            known_truth=False,
                        )
                    if tri == TriState.UNKNOWN:
                        saw_unknown = True
                        and_missing.extend(tv.missing)
                if not saw_unknown and vals and all(v.known for v in vals):
                    return TriVal.from_known(vals[-1].value)
                if not saw_unknown and vals:
                    return TriVal.unknown((raw,), symbolic_expr=raw, known_truth=True)
                return TriVal.unknown(tuple(and_missing) or (raw,), symbolic_expr=raw)
            if isinstance(node.op, ast.Or):
                or_missing: list[str] = []
                saw_unknown = False
                for tv in vals:
                    tri = tv.to_tristate()
                    if tri == TriState.TRUE:
                        if not saw_unknown and tv.known:
                            return TriVal.from_known(tv.value)
                        return TriVal.unknown(
                            tuple(or_missing) or (raw,),
                            symbolic_expr=raw,
                            known_truth=True,
                        )
                    if tri == TriState.UNKNOWN:
                        saw_unknown = True
                        or_missing.extend(tv.missing)
                if not saw_unknown and vals and all(v.known for v in vals):
                    return TriVal.from_known(vals[-1].value)
                if not saw_unknown and vals:
                    return TriVal.unknown((raw,), symbolic_expr=raw, known_truth=False)
                return TriVal.unknown(tuple(or_missing) or (raw,), symbolic_expr=raw)

        if isinstance(node, ast.Compare):
            left_tv = self.eval_expr(node.left, local_env, env)
            all_true = True
            missing_acc: list[str] = []
            cur_left = left_tv
            for op, comp in zip(node.ops, node.comparators):
                right_tv = self.eval_expr(comp, local_env, env)
                if cur_left.known and right_tv.known:
                    cmp_res = _compare_values(op, cur_left.value, right_tv.value)
                    if cmp_res is False:
                        return TriVal.from_known(False)
                    if cmp_res is None:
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
                elt_vals = [e.value for e in elts]
                if isinstance(node, ast.Tuple):
                    return TriVal.from_known(tuple(elt_vals))
                if isinstance(node, ast.Set):
                    return TriVal.from_known(set(elt_vals))
                return TriVal.from_known(elt_vals)
            elt_missing = tuple(m for e in elts if not e.known for m in e.missing)
            return TriVal.unknown(elt_missing or (raw,), symbolic_expr=raw)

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
                        end_lineno=getattr(stmt, "end_lineno", stmt.lineno)
                        or stmt.lineno,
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
                            end_lineno=getattr(stmt, "end_lineno", stmt.lineno)
                            or stmt.lineno,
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
                            end_lineno=getattr(stmt, "end_lineno", stmt.lineno)
                            or stmt.lineno,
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
        initial_assign_ast: dict[str, tuple[ast.AST, tuple[ImportFact, ...], int]]
        | None = None,
        collect_init_sites: bool = False,
    ) -> tuple[list[BranchEvent], list[UnconfirmedCondition]]:
        walker = _FunctionEvaluator(
            evaluator=self,
            symbol_name=symbol_name,
            collect_init_sites=collect_init_sites,
        )
        return walker.run(
            func_node,
            base_state=base_state,
            initial_conds=initial_conds,
            initial_assign_ast=initial_assign_ast,
        )
