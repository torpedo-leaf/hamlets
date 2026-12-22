"""AST-based SpeculativeAlgorithm member, alias, and predicate derivation for SGLang Focus.

Never imports or executes target code. Any member, alias, or predicate that cannot be
statically proven remains UNKNOWN (fail-open) and never fabricates False to prune branches.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from hamlets.core.ast_support import parse_module_ast
from hamlets.schema import UnresolvedItem

if TYPE_CHECKING:
    from hamlets.adapters.sglang.adapter import SGLangAdapter
    from hamlets.core.graph import SnapshotGraph


@dataclass(frozen=True)
class MemberValue:
    known: bool
    value: Any = None


def _dotted_expr(node: ast.AST) -> str:
    parts: list[str] = []
    cur: ast.AST | None = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _extract_static_literal(node: ast.AST) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, str, bool)):
            return True, node.value
        return False, None
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    ):
        val = node.operand.value
        return True, (-val if isinstance(node.op, ast.USub) else val)
    return False, None


def _is_auto_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call) or node.args or node.keywords:
        return False
    dn = _dotted_expr(node.func)
    return dn == "auto" or dn.endswith(".auto")


def _detect_enum_kind(cls_node: ast.ClassDef) -> str:
    base_tails = [_dotted_expr(b).rsplit(".", 1)[-1] for b in cls_node.bases]
    if not base_tails:
        return "unknown"
    if any(t == "IntEnum" for t in base_tails):
        return "int_enum"
    if any(t == "StrEnum" for t in base_tails):
        return "str_enum"
    if any(t == "Enum" for t in base_tails) and all(
        t in ("Enum", "object", "int", "str") for t in base_tails
    ):
        if "int" in base_tails:
            return "int_enum"
        if "str" in base_tails:
            return "str_enum"
        return "enum"
    return "unknown"


@dataclass(frozen=True)
class SpecProfile:
    class_name: str
    enum_kind: str  # "enum" | "int_enum" | "str_enum" | "unknown"
    members: dict[str, MemberValue]
    aliases: dict[str, str]
    predicates: dict[str, ast.FunctionDef]
    status: (
        str  # "ok" | "missing_file" | "parse_error" | "missing_class" | "no_members"
    )
    unresolved: tuple[UnresolvedItem, ...] = ()

    def resolve(self, spec_raw: str) -> tuple[str, str]:
        """Classify raw spec into `(canonical_upper, kind)` where kind is
        `builtin`, `alias`, `plugin_or_unknown`, or `drift`."""
        upper = spec_raw.strip().upper()
        if not upper:
            upper = "NONE"
        if self.status != "ok":
            return upper, "drift"
        if upper in self.members:
            return upper, "builtin"
        if upper in self.aliases:
            return self.aliases[upper], "alias"
        return upper, "plugin_or_unknown"

    def enum_eq(self, left_name: str, right_name: str) -> bool | None:
        """Conservative three-valued member equality respecting Enum/IntEnum/StrEnum aliases."""
        if left_name == right_name:
            return True
        lm = self.members.get(left_name)
        rm = self.members.get(right_name)
        if lm is None or rm is None:
            return None
        if not (lm.known and rm.known):
            return None
        lv, rv = lm.value, rm.value
        if self.enum_kind == "int_enum":
            if isinstance(lv, int) and isinstance(rv, int):
                return bool(lv == rv)
            if type(lv) is type(rv):
                return bool(lv == rv)
            return False
        if self.enum_kind == "str_enum":
            if isinstance(lv, str) and isinstance(rv, str):
                return lv == rv
            return False
        if type(lv) is type(rv):
            return bool(lv == rv)
        if isinstance(lv, int) and isinstance(rv, int):
            return bool(lv == rv)
        return False

    def eval_predicates(self, canon: str) -> dict[str, bool]:
        """Evaluate provable `is_*()` predicates on `SpeculativeAlgorithm` for `canon`.

        Only proven True/False results are returned; ambiguous or cyclic methods stay omitted
        so `TriStateEvaluator` treats them as UNKNOWN (fail-open).
        """
        if self.status != "ok" or canon not in self.members:
            return {}
        memo: dict[str, bool | None] = {}
        visiting: set[str] = set()

        def eval_method(method_name: str) -> bool | None:
            if method_name in memo:
                return memo[method_name]
            if method_name in visiting:
                return None
            fn = self.predicates.get(method_name)
            if fn is None:
                return None
            visiting.add(method_name)
            try:
                res = _eval_predicate_fn(fn)
            finally:
                visiting.discard(method_name)
            memo[method_name] = res
            return res

        def _self_param_names(fn: ast.FunctionDef) -> set[str]:
            args = fn.args.posonlyargs + fn.args.args
            if not args:
                return {"self", "cls"}
            return {args[0].arg, "self", "cls"}

        def _eval_predicate_fn(fn: ast.FunctionDef) -> bool | None:
            # Allow optional docstring, simple local assignments, and a single trailing return.
            self_names = _self_param_names(fn)
            locals_map: dict[str, ast.expr] = {}
            stmts = list(fn.body)
            if (
                stmts
                and isinstance(stmts[0], ast.Expr)
                and isinstance(stmts[0].value, ast.Constant)
                and isinstance(stmts[0].value.value, str)
            ):
                stmts = stmts[1:]
            if not stmts or not isinstance(stmts[-1], ast.Return):
                return None
            for st in stmts[:-1]:
                if (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                ):
                    locals_map[st.targets[0].id] = st.value
                else:
                    return None
            ret_val = stmts[-1].value
            if ret_val is None:
                return None
            return _eval_bool_expr(ret_val, self_names, locals_map, depth=0)

        def _resolve_operand(
            expr: ast.AST,
            self_names: set[str],
            locals_map: dict[str, ast.expr],
            depth: int,
        ) -> tuple[str, Any] | None:
            if depth > 8:
                return None
            if isinstance(expr, ast.Name):
                if expr.id in self_names:
                    return ("member", canon)
                if expr.id in locals_map:
                    return _resolve_operand(
                        locals_map[expr.id], self_names, locals_map, depth + 1
                    )
                if expr.id in self.members:
                    return ("member", expr.id)
                return None
            if isinstance(expr, ast.Attribute):
                if isinstance(expr.value, ast.Name) and expr.value.id in self_names:
                    if expr.attr == "name":
                        return ("literal", canon)
                    if expr.attr == "value":
                        mv = self.members.get(canon)
                        return ("literal", mv.value) if (mv and mv.known) else None
                dn = _dotted_expr(expr)
                if dn:
                    parts = dn.split(".")
                    if len(parts) >= 2 and parts[-2] in (
                        self.class_name,
                        *self_names,
                    ):
                        mname = parts[-1]
                        if mname in self.members:
                            return ("member", mname)
                        return ("unknown_member", mname)
                return None
            ok, lit = _extract_static_literal(expr)
            if ok:
                return ("literal", lit)
            return None

        def _compare_pair(
            left: tuple[str, Any], right: tuple[str, Any], op: ast.cmpop
        ) -> bool | None:
            lk, lv = left
            rk, rv = right
            if isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)):
                eq_res: bool | None
                if lk == "member" and rk == "member":
                    eq_res = self.enum_eq(lv, rv)
                elif lk == "literal" and rk == "literal":
                    if isinstance(op, (ast.Is, ast.IsNot)):
                        if type(lv) is type(rv) and isinstance(lv, (bool, int, str)):
                            eq_res = lv == rv
                        else:
                            eq_res = False
                    elif (
                        self.enum_kind == "int_enum"
                        and isinstance(lv, int)
                        and isinstance(rv, int)
                    ):
                        eq_res = bool(lv == rv)
                    elif type(lv) is type(rv):
                        eq_res = bool(lv == rv)
                    elif isinstance(lv, int) and isinstance(rv, int):
                        eq_res = bool(lv == rv)
                    else:
                        eq_res = False
                elif (lk == "member" and rk == "literal") or (
                    lk == "literal" and rk == "member"
                ):
                    mname, lit = (lv, rv) if lk == "member" else (rv, lv)
                    if isinstance(op, (ast.Is, ast.IsNot)):
                        eq_res = False
                    elif self.enum_kind == "int_enum" and isinstance(lit, int):
                        mv = self.members.get(mname)
                        eq_res = (
                            bool(mv.value == lit)
                            if (mv and mv.known and isinstance(mv.value, int))
                            else None
                        )
                    elif self.enum_kind == "str_enum" and isinstance(lit, str):
                        mv = self.members.get(mname)
                        eq_res = (
                            bool(mv.value == lit)
                            if (mv and mv.known and isinstance(mv.value, str))
                            else None
                        )
                    else:
                        eq_res = False
                else:
                    return None
                if eq_res is None:
                    return None
                return (
                    (not eq_res) if isinstance(op, (ast.NotEq, ast.IsNot)) else eq_res
                )
            return None

        def _eval_bool_expr(
            expr: ast.AST,
            self_names: set[str],
            locals_map: dict[str, ast.expr],
            depth: int,
        ) -> bool | None:
            if depth > 12:
                return None
            if isinstance(expr, ast.Constant) and isinstance(expr.value, bool):
                return expr.value
            if isinstance(expr, ast.Name) and expr.id in locals_map:
                return _eval_bool_expr(
                    locals_map[expr.id], self_names, locals_map, depth + 1
                )
            if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
                inner = _eval_bool_expr(expr.operand, self_names, locals_map, depth + 1)
                return None if inner is None else (not inner)
            if isinstance(expr, ast.BoolOp):
                if isinstance(expr.op, ast.And):
                    saw_unknown = False
                    for v in expr.values:
                        r = _eval_bool_expr(v, self_names, locals_map, depth + 1)
                        if r is False:
                            return False
                        if r is None:
                            saw_unknown = True
                    return None if saw_unknown else True
                if isinstance(expr.op, ast.Or):
                    saw_unknown = False
                    for v in expr.values:
                        r = _eval_bool_expr(v, self_names, locals_map, depth + 1)
                        if r is True:
                            return True
                        if r is None:
                            saw_unknown = True
                    return None if saw_unknown else False
            if isinstance(expr, ast.Call) and not expr.args and not expr.keywords:
                if (
                    isinstance(expr.func, ast.Attribute)
                    and isinstance(expr.func.value, ast.Name)
                    and expr.func.value.id in self_names
                ):
                    return eval_method(expr.func.attr)
                return None
            if isinstance(expr, ast.Compare) and len(expr.ops) == 1:
                op = expr.ops[0]
                rhs_node = expr.comparators[0]
                left_val = _resolve_operand(
                    expr.left, self_names, locals_map, depth + 1
                )
                if left_val is None:
                    return None
                if isinstance(op, (ast.In, ast.NotIn)):
                    if isinstance(rhs_node, ast.Name) and rhs_node.id in locals_map:
                        rhs_node = locals_map[rhs_node.id]
                    if not isinstance(rhs_node, (ast.Tuple, ast.List, ast.Set)):
                        return None
                    saw_unknown = False
                    for elt in rhs_node.elts:
                        ev = _resolve_operand(elt, self_names, locals_map, depth + 1)
                        if ev is None:
                            saw_unknown = True
                            continue
                        cmp_r = _compare_pair(left_val, ev, ast.Eq())
                        if cmp_r is True:
                            return False if isinstance(op, ast.NotIn) else True
                        if cmp_r is None:
                            saw_unknown = True
                    if saw_unknown:
                        return None
                    return True if isinstance(op, ast.NotIn) else False
                right_val = _resolve_operand(
                    rhs_node, self_names, locals_map, depth + 1
                )
                if right_val is None:
                    return None
                return _compare_pair(left_val, right_val, op)
            return None

        out: dict[str, bool] = {}
        for mname in sorted(self.predicates):
            val = eval_method(mname)
            if val is not None:
                out[f"self.{mname}()"] = val
        return out


def _extract_reserved_aliases(
    tree: ast.Module,
    rel_path: str,
    class_name: str,
) -> tuple[dict[str, str], list[UnresolvedItem], bool]:
    """Extract static `_RESERVED_ALIASES` dict literal from module top level."""
    aliases: dict[str, str] = {}
    unresolved: list[UnresolvedItem] = []
    found_binding = False

    for st in tree.body:
        val: ast.expr | None = None
        if isinstance(st, ast.Assign):
            if any(
                isinstance(t, ast.Name) and t.id == "_RESERVED_ALIASES"
                for t in st.targets
            ):
                val = st.value
        elif (
            isinstance(st, ast.AnnAssign)
            and isinstance(st.target, ast.Name)
            and st.target.id == "_RESERVED_ALIASES"
            and st.value is not None
        ):
            val = st.value
        if val is None:
            continue
        found_binding = True
        if not isinstance(val, ast.Dict):
            unresolved.append(
                UnresolvedItem(
                    kind="dynamic_registry",
                    path=rel_path,
                    line=st.lineno,
                    reason="`_RESERVED_ALIASES` is defined dynamically and cannot be resolved statically.",
                    raw_expr=ast.unparse(val)[:120],
                )
            )
            continue
        for k_node, v_node in zip(val.keys, val.values):
            if (
                k_node is None
                or not isinstance(k_node, ast.Constant)
                or not isinstance(k_node.value, str)
            ):
                unresolved.append(
                    UnresolvedItem(
                        kind="dynamic_registry",
                        path=rel_path,
                        line=st.lineno,
                        reason="`_RESERVED_ALIASES` contains a non-literal key.",
                        raw_expr=ast.unparse(val)[:120],
                    )
                )
                continue
            key_up = k_node.value.strip().upper()
            if isinstance(v_node, ast.Constant) and isinstance(v_node.value, str):
                aliases[key_up] = v_node.value.strip().upper()
            else:
                dn = _dotted_expr(v_node)
                parts = dn.split(".") if dn else []
                if len(parts) >= 2 and parts[-2] == class_name:
                    aliases[key_up] = parts[-1].strip().upper()
                else:
                    unresolved.append(
                        UnresolvedItem(
                            kind="dynamic_registry",
                            path=rel_path,
                            line=st.lineno,
                            reason=f"`_RESERVED_ALIASES[{k_node.value!r}]` cannot be resolved statically.",
                            raw_expr=ast.unparse(v_node)[:120],
                        )
                    )
    return aliases, unresolved, found_binding


def derive_spec_profile(
    graph: SnapshotGraph,
    adapter: SGLangAdapter,
    ast_cache: dict[str, ast.Module],
) -> SpecProfile:
    """Derive SpeculativeAlgorithm enum members, aliases, and predicates from snapshot AST."""
    spec_path = adapter.spec_info_path
    cls_name = adapter.spec_algo_class
    if spec_path not in graph.snapshot.path_to_sha:
        return SpecProfile(
            class_name=cls_name,
            enum_kind="unknown",
            members={},
            aliases={},
            predicates={},
            status="missing_file",
            unresolved=(
                UnresolvedItem(
                    kind="adapter_drift",
                    path=spec_path,
                    line=1,
                    reason=f"Expected SGLang speculative module `{spec_path}` not found in snapshot.",
                ),
            ),
        )

    tree = parse_module_ast(graph, spec_path, ast_cache)
    if tree is None:
        return SpecProfile(
            class_name=cls_name,
            enum_kind="unknown",
            members={},
            aliases={},
            predicates={},
            status="parse_error",
            unresolved=(
                UnresolvedItem(
                    kind="parse_error",
                    path=spec_path,
                    line=1,
                    reason="Cannot parse spec_info module.",
                ),
            ),
        )

    cls_node: ast.ClassDef | None = None
    for st in tree.body:
        if isinstance(st, ast.ClassDef) and st.name == cls_name:
            cls_node = st
            break
    if cls_node is None:
        return SpecProfile(
            class_name=cls_name,
            enum_kind="unknown",
            members={},
            aliases={},
            predicates={},
            status="missing_class",
            unresolved=(
                UnresolvedItem(
                    kind="adapter_drift",
                    path=spec_path,
                    line=1,
                    reason=f"Expected `{cls_name}` class definition not found in `{spec_path}`.",
                ),
            ),
        )

    enum_kind = _detect_enum_kind(cls_node)
    has_custom_gnv = any(
        isinstance(st, ast.FunctionDef) and st.name == "_generate_next_value_"
        for st in cls_node.body
    )

    members: dict[str, MemberValue] = {}
    predicates: dict[str, ast.FunctionDef] = {}
    unresolved: list[UnresolvedItem] = []

    prev_all_known_int = True
    seen_int = False
    max_prev_int = 0

    def record_member(raw_name: str, val_node: ast.expr) -> None:
        nonlocal prev_all_known_int, seen_int, max_prev_int
        if raw_name.startswith("_"):
            return
        mname = raw_name.upper()
        ok, lit = _extract_static_literal(val_node)
        if ok:
            members[mname] = MemberValue(True, lit)
            if isinstance(lit, int) and not isinstance(lit, bool):
                max_prev_int = max(max_prev_int, lit) if seen_int else lit
                seen_int = True
            else:
                prev_all_known_int = False
            return
        if _is_auto_call(val_node):
            if not has_custom_gnv and enum_kind == "str_enum":
                members[mname] = MemberValue(True, raw_name.lower())
                prev_all_known_int = False
                return
            if (
                not has_custom_gnv
                and enum_kind in ("enum", "int_enum")
                and prev_all_known_int
            ):
                next_val = (max_prev_int + 1) if seen_int else 1
                max_prev_int = next_val
                seen_int = True
                members[mname] = MemberValue(True, next_val)
                return
            members[mname] = MemberValue(False, None)
            prev_all_known_int = False
            return
        # Alias to another previously declared member in the same enum class
        dn = _dotted_expr(val_node)
        if dn:
            target_up = (
                dn.split(".")[-1].upper()
                if "." not in dn or dn.split(".")[-2] == cls_name
                else ""
            )
            if target_up and target_up in members:
                members[mname] = members[target_up]
                if not (
                    members[mname].known
                    and isinstance(members[mname].value, int)
                    and not isinstance(members[mname].value, bool)
                ):
                    prev_all_known_int = False
                return
        members[mname] = MemberValue(False, None)
        prev_all_known_int = False

    for st in cls_node.body:
        if isinstance(st, ast.FunctionDef):
            if st.name.startswith("is_"):
                pos_args = st.args.posonlyargs + st.args.args
                required_pos = len(pos_args) - len(st.args.defaults)
                required_kwonly = sum(1 for d in st.args.kw_defaults if d is None)
                if required_pos <= 1 and required_kwonly == 0:
                    predicates[st.name] = st
        elif isinstance(st, ast.Assign):
            for tgt in st.targets:
                if isinstance(tgt, ast.Name):
                    record_member(tgt.id, st.value)
        elif (
            isinstance(st, ast.AnnAssign)
            and isinstance(st.target, ast.Name)
            and st.value is not None
        ):
            record_member(st.target.id, st.value)

    aliases: dict[str, str] = {}
    found_aliases = False
    if adapter.spec_registry_path in graph.snapshot.path_to_sha:
        reg_tree = parse_module_ast(graph, adapter.spec_registry_path, ast_cache)
        if reg_tree is not None:
            reg_aliases, reg_unres, found_aliases = _extract_reserved_aliases(
                reg_tree, adapter.spec_registry_path, cls_name
            )
            aliases.update(reg_aliases)
            unresolved.extend(reg_unres)
    if not found_aliases:
        info_aliases, info_unres, _ = _extract_reserved_aliases(
            tree, spec_path, cls_name
        )
        aliases.update(info_aliases)
        unresolved.extend(info_unres)

    if not members:
        unresolved.append(
            UnresolvedItem(
                kind="adapter_drift",
                path=spec_path,
                line=cls_node.lineno,
                reason=(
                    f"`{cls_name}` in `{spec_path}` declares no static enum members; "
                    "speculative predicates remain unconfirmed (fail-open)."
                ),
            )
        )
        return SpecProfile(
            class_name=cls_name,
            enum_kind=enum_kind,
            members={},
            aliases=aliases,
            predicates=predicates,
            status="no_members",
            unresolved=tuple(unresolved),
        )

    return SpecProfile(
        class_name=cls_name,
        enum_kind=enum_kind,
        members=members,
        aliases=aliases,
        predicates=predicates,
        status="ok",
        unresolved=tuple(unresolved),
    )
