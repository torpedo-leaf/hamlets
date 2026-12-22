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
    raw_name: str = ""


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
    """Classify standard Enum base kinds conservatively.

    Only explicit `StrEnum` maps `auto()` to `name.lower()`; `(str, Enum)` is tagged
    `"str_mixin_enum"` so `auto()` stays UNKNOWN (Python evaluates `(str, Enum)` `auto()`
    as `"1"`, not `name.lower()`). Unknown/aliased bases return `"unknown"` (fail-open).
    """
    base_tails = [_dotted_expr(b).rsplit(".", 1)[-1] for b in cls_node.bases]
    if not base_tails:
        return "unknown"
    allowed = {"Enum", "IntEnum", "StrEnum", "int", "str", "object"}
    if not all(t in allowed for t in base_tails):
        return "unknown"
    if "IntEnum" in base_tails:
        return "int_enum"
    if "StrEnum" in base_tails:
        return "str_enum"
    if "Enum" in base_tails:
        if "int" in base_tails and "str" not in base_tails:
            return "int_enum"
        if "str" in base_tails and "int" not in base_tails:
            return "str_mixin_enum"
        if "int" not in base_tails and "str" not in base_tails:
            return "enum"
    return "unknown"


@dataclass(frozen=True)
class SpecProfile:
    class_name: str
    enum_kind: str  # "enum" | "int_enum" | "str_enum" | "str_mixin_enum" | "unknown"
    members: dict[str, MemberValue]
    member_order: tuple[str, ...]
    aliases: dict[str, str]
    predicates: dict[str, ast.FunctionDef]
    status: (
        str  # "ok" | "missing_file" | "parse_error" | "missing_class" | "no_members"
    )
    unresolved: tuple[UnresolvedItem, ...] = ()

    def resolve(self, spec_raw: str) -> tuple[str, str]:
        """Classify raw spec into `(canonical_member_key, kind)` where kind is
        `builtin`, `alias`, `plugin_or_unknown`, or `drift`.

        Preserves exact member casing so distinct members like `Fast` and `FAST` never collide.
        """
        raw = spec_raw.strip()
        upper = raw.upper() if raw else "NONE"
        if self.status != "ok":
            return upper, "drift"
        if raw in self.members:
            return raw, "builtin"
        ci_hits = [m for m in self.member_order if m.upper() == upper]
        if len(ci_hits) == 1:
            return ci_hits[0], "builtin"
        if len(ci_hits) > 1:
            return upper, "drift"
        if upper in self.aliases:
            target = self.aliases[upper]
            if target in self.members:
                return target, "alias"
            t_hits = [m for m in self.member_order if m.upper() == target.upper()]
            if len(t_hits) == 1:
                return t_hits[0], "alias"
            if len(t_hits) > 1:
                return upper, "drift"
            return target, "alias"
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
        if self.enum_kind in ("str_enum", "str_mixin_enum"):
            if isinstance(lv, str) and isinstance(rv, str):
                return lv == rv
            return False
        if self.enum_kind == "unknown":
            # Unknown/aliased Enum base (e.g. `IntEnum as Base`) may coerce values (`"01"` vs `"1"`):
            # only prove equality for identical type+value; otherwise stay UNKNOWN (fail-open).
            if type(lv) is type(rv) and lv == rv:
                return True
            return None
        if type(lv) is type(rv):
            return bool(lv == rv)
        if isinstance(lv, int) and isinstance(rv, int):
            return bool(lv == rv)
        return False

    def canonical_member_name(self, member_name: str) -> str | None:
        """Return the runtime `.name` (preserving original source casing) of `member_name`
        (the first member sharing its value), or `None` when an earlier member has an unknown
        value or `member_name` itself is unknown."""
        mv = self.members.get(member_name)
        if mv is None:
            return None
        for earlier in self.member_order:
            if earlier == member_name:
                return mv.raw_name or member_name
            if not mv.known:
                return None
            eq = self.enum_eq(earlier, member_name)
            if eq is True:
                em = self.members[earlier]
                return em.raw_name or earlier
            if eq is None:
                return None
        return None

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

        def _recv_param_name(fn: ast.FunctionDef) -> str | None:
            args = fn.args.posonlyargs + fn.args.args
            return args[0].arg if args else None

        def _eval_local_rhs(
            val_expr: ast.expr,
            recv_param: str | None,
            locals_val: dict[str, tuple[str, Any] | None],
        ) -> tuple[str, Any] | None:
            # Evaluate eagerly in statement execution order so later rebinding never mutates prior values.
            if isinstance(val_expr, (ast.Tuple, ast.List, ast.Set)):
                elts: list[tuple[str, Any] | None] = [
                    _resolve_operand(e, recv_param, locals_val, depth=0)
                    for e in val_expr.elts
                ]
                return ("container", tuple(elts))
            op_val = _resolve_operand(val_expr, recv_param, locals_val, depth=0)
            if op_val is not None:
                return op_val
            bval = _eval_bool_expr(val_expr, recv_param, locals_val, depth=0)
            if bval is not None:
                return ("bool", bval)
            return None

        def _eval_predicate_fn(fn: ast.FunctionDef) -> bool | None:
            # Allow optional docstring, sequential local assignments, and a single trailing return.
            recv_param = _recv_param_name(fn)
            locals_val: dict[str, tuple[str, Any] | None] = {}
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
                    locals_val[st.targets[0].id] = _eval_local_rhs(
                        st.value, recv_param, locals_val
                    )
                else:
                    return None
            ret_val = stmts[-1].value
            if ret_val is None:
                return None
            return _eval_bool_expr(ret_val, recv_param, locals_val, depth=0)

        def _resolve_operand(
            expr: ast.AST,
            recv_param: str | None,
            locals_val: dict[str, tuple[str, Any] | None],
            depth: int,
        ) -> tuple[str, Any] | None:
            if depth > 8:
                return None
            if isinstance(expr, ast.Name):
                if expr.id in locals_val:
                    bound = locals_val[expr.id]
                    if bound is None:
                        return None
                    if bound[0] == "bool":
                        return ("literal", bound[1])
                    return bound
                if recv_param is not None and expr.id == recv_param:
                    return ("member", canon)
                # Bare names inside method bodies resolve in module globals, NOT class scope.
                return None
            if isinstance(expr, ast.Attribute):
                if isinstance(expr.value, ast.Name):
                    base_name = expr.value.id
                    if base_name in locals_val:
                        # Respect local rebinding (e.g. `cls = SpeculativeAlgorithm.B; cls.name`).
                        bound = locals_val[base_name]
                        if bound is None or bound[0] != "member":
                            return None
                        m_target = bound[1]
                        if expr.attr == "name":
                            cname = self.canonical_member_name(m_target)
                            return ("literal", cname) if cname is not None else None
                        if expr.attr == "value":
                            if self.enum_kind == "unknown":
                                return None
                            mv = self.members.get(m_target)
                            return ("literal", mv.value) if (mv and mv.known) else None
                        if expr.attr in self.members:
                            return ("member", expr.attr)
                        return None
                    if recv_param is not None and base_name == recv_param:
                        if expr.attr == "name":
                            cname = self.canonical_member_name(canon)
                            return ("literal", cname) if cname is not None else None
                        if expr.attr == "value":
                            if self.enum_kind == "unknown":
                                return None
                            mv = self.members.get(canon)
                            return ("literal", mv.value) if (mv and mv.known) else None
                dn = _dotted_expr(expr)
                if dn:
                    parts = dn.split(".")
                    if (
                        len(parts) >= 2
                        and parts[0] not in locals_val
                        and (
                            parts[-2] == self.class_name
                            or (recv_param is not None and parts[-2] == recv_param)
                        )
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
                        # An Enum instance is never identical (`is`) to a plain primitive literal.
                        eq_res = False
                    elif self.enum_kind == "unknown":
                        # Aliased/custom Enum base (e.g. `IntEnum as Base`) may compare equal to literals.
                        return None
                    elif self.enum_kind == "int_enum" and isinstance(lit, int):
                        mv = self.members.get(mname)
                        eq_res = (
                            bool(mv.value == lit)
                            if (mv and mv.known and isinstance(mv.value, int))
                            else None
                        )
                    elif self.enum_kind in (
                        "str_enum",
                        "str_mixin_enum",
                    ) and isinstance(lit, str):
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
            recv_param: str | None,
            locals_val: dict[str, tuple[str, Any] | None],
            depth: int,
        ) -> bool | None:
            if depth > 12:
                return None
            if isinstance(expr, ast.Constant) and isinstance(expr.value, bool):
                return expr.value
            if isinstance(expr, ast.Name):
                if expr.id in locals_val:
                    bound = locals_val[expr.id]
                    if bound is not None and bound[0] == "bool":
                        return bool(bound[1])
                    if (
                        bound is not None
                        and bound[0] == "literal"
                        and isinstance(bound[1], bool)
                    ):
                        return bound[1]
                return None
            if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
                inner = _eval_bool_expr(expr.operand, recv_param, locals_val, depth + 1)
                return None if inner is None else (not inner)
            if isinstance(expr, ast.BoolOp):
                if isinstance(expr.op, ast.And):
                    saw_unknown = False
                    for v in expr.values:
                        r = _eval_bool_expr(v, recv_param, locals_val, depth + 1)
                        if r is False:
                            return False
                        if r is None:
                            saw_unknown = True
                    return None if saw_unknown else True
                if isinstance(expr.op, ast.Or):
                    saw_unknown = False
                    for v in expr.values:
                        r = _eval_bool_expr(v, recv_param, locals_val, depth + 1)
                        if r is True:
                            return True
                        if r is None:
                            saw_unknown = True
                    return None if saw_unknown else False
            if isinstance(expr, ast.Call) and not expr.args and not expr.keywords:
                if (
                    isinstance(expr.func, ast.Attribute)
                    and isinstance(expr.func.value, ast.Name)
                    and recv_param is not None
                    and expr.func.value.id == recv_param
                    and recv_param not in locals_val
                ):
                    return eval_method(expr.func.attr)
                return None
            if isinstance(expr, ast.Compare) and len(expr.ops) == 1:
                op = expr.ops[0]
                rhs_node = expr.comparators[0]
                left_val = _resolve_operand(
                    expr.left, recv_param, locals_val, depth + 1
                )
                if left_val is None:
                    return None
                if isinstance(op, (ast.In, ast.NotIn)):
                    elem_vals: tuple[tuple[str, Any] | None, ...] | None = None
                    if isinstance(rhs_node, ast.Name) and rhs_node.id in locals_val:
                        bound = locals_val[rhs_node.id]
                        if bound is not None and bound[0] == "container":
                            elem_vals = bound[1]
                    elif isinstance(rhs_node, (ast.Tuple, ast.List, ast.Set)):
                        elem_vals = tuple(
                            _resolve_operand(e, recv_param, locals_val, depth + 1)
                            for e in rhs_node.elts
                        )
                    if elem_vals is None:
                        return None
                    saw_unknown = False
                    for ev in elem_vals:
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
                    rhs_node, recv_param, locals_val, depth + 1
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
    """Extract static `_RESERVED_ALIASES` dict literal with overwrite and mutation invalidation.

    Unconditional reassignments replace prior mappings; dynamic dicts, `**` unpacking,
    conditional mutations, `|=`, or `.update(...)` invalidate stale static entries (fail-open).
    """
    aliases: dict[str, str] = {}
    unresolved: list[UnresolvedItem] = []
    found_binding = False

    def handle_assign(val: ast.expr, lineno: int, cond: bool) -> None:
        nonlocal found_binding
        found_binding = True
        if cond:
            # Conditional override can replace any prior alias at runtime -> invalidate conservatively.
            aliases.clear()
            unresolved.append(
                UnresolvedItem(
                    kind="dynamic_registry",
                    path=rel_path,
                    line=lineno,
                    reason="`_RESERVED_ALIASES` is conditionally assigned and cannot be resolved statically.",
                    raw_expr=ast.unparse(val)[:120],
                )
            )
            return
        # Unconditional assignment overwrites prior static bindings.
        aliases.clear()
        if not isinstance(val, ast.Dict):
            unresolved.append(
                UnresolvedItem(
                    kind="dynamic_registry",
                    path=rel_path,
                    line=lineno,
                    reason="`_RESERVED_ALIASES` is defined dynamically and cannot be resolved statically.",
                    raw_expr=ast.unparse(val)[:120],
                )
            )
            return
        if any(
            k_node is None
            or not isinstance(k_node, ast.Constant)
            or not isinstance(k_node.value, str)
            for k_node in val.keys
        ):
            # Dict unpacking (`**runtime_aliases`) or non-literal key can overwrite any static entry.
            unresolved.append(
                UnresolvedItem(
                    kind="dynamic_registry",
                    path=rel_path,
                    line=lineno,
                    reason="`_RESERVED_ALIASES` contains dynamic keys or unpacking and cannot be resolved statically.",
                    raw_expr=ast.unparse(val)[:120],
                )
            )
            return
        for k_node, v_node in zip(val.keys, val.values):
            assert isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)
            key_up = k_node.value.strip().upper()
            if isinstance(v_node, ast.Constant) and isinstance(v_node.value, str):
                # Preserve exact target casing (e.g. `Fast` vs `FAST`).
                aliases[key_up] = v_node.value.strip()
            else:
                dn = _dotted_expr(v_node)
                parts = dn.split(".") if dn else []
                if len(parts) >= 2 and parts[-2] == class_name:
                    aliases[key_up] = parts[-1].strip()
                else:
                    aliases.pop(key_up, None)
                    unresolved.append(
                        UnresolvedItem(
                            kind="dynamic_registry",
                            path=rel_path,
                            line=lineno,
                            reason=f"`_RESERVED_ALIASES[{k_node.value!r}]` cannot be resolved statically.",
                            raw_expr=ast.unparse(v_node)[:120],
                        )
                    )

    def handle_mutation(stmt: ast.AST, lineno: int) -> None:
        nonlocal found_binding
        found_binding = True
        aliases.clear()
        unresolved.append(
            UnresolvedItem(
                kind="dynamic_registry",
                path=rel_path,
                line=lineno,
                reason="`_RESERVED_ALIASES` is mutated dynamically and cannot be resolved statically.",
                raw_expr=ast.unparse(stmt)[:120],
            )
        )

    _MUTATING_DICT_METHODS = frozenset(
        {"update", "pop", "clear", "setdefault", "popitem"}
    )

    def _has_alias_method_mutation(stmt: ast.AST) -> bool:
        # Walk eagerly executed module-level expressions (including top-level class bodies);
        # skip only deferred function/lambda bodies (e.g. `def reset(): _RESERVED_ALIASES.clear()`).
        stack: list[ast.AST] = [stmt]
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if (
                isinstance(cur, ast.Call)
                and isinstance(cur.func, ast.Attribute)
                and isinstance(cur.func.value, ast.Name)
                and cur.func.value.id == "_RESERVED_ALIASES"
                and cur.func.attr in _MUTATING_DICT_METHODS
            ):
                return True
            stack.extend(ast.iter_child_nodes(cur))
        return False

    def _is_alias_target(target: ast.AST) -> bool:
        return (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id == "_RESERVED_ALIASES"
        )

    def visit_stmts(
        stmts: list[ast.stmt], cond: bool, *, in_class: bool = False
    ) -> None:
        for st in stmts:
            if isinstance(st, ast.Delete):
                if any(
                    (
                        not in_class
                        and isinstance(t, ast.Name)
                        and t.id == "_RESERVED_ALIASES"
                    )
                    or _is_alias_target(t)
                    for t in st.targets
                ):
                    handle_mutation(st, st.lineno)
                continue
            if isinstance(st, ast.Assign):
                if not in_class and any(
                    isinstance(t, ast.Name) and t.id == "_RESERVED_ALIASES"
                    for t in st.targets
                ):
                    handle_assign(st.value, st.lineno, cond)
                elif any(
                    _is_alias_target(t) for t in st.targets
                ) or _has_alias_method_mutation(st.value):
                    handle_mutation(st, st.lineno)
            elif isinstance(st, ast.AnnAssign):
                if (
                    not in_class
                    and isinstance(st.target, ast.Name)
                    and st.target.id == "_RESERVED_ALIASES"
                    and st.value is not None
                ):
                    handle_assign(st.value, st.lineno, cond)
                elif _is_alias_target(st.target) and st.value is not None:
                    handle_mutation(st, st.lineno)
                elif st.value is not None and _has_alias_method_mutation(st.value):
                    handle_mutation(st, st.lineno)
            elif isinstance(st, ast.AugAssign):
                # Even inside a class body, `_RESERVED_ALIASES |= ...` loads and mutates the module dict in place.
                if (
                    isinstance(st.target, ast.Name)
                    and st.target.id == "_RESERVED_ALIASES"
                ) or _is_alias_target(st.target):
                    handle_mutation(st, st.lineno)
                elif _has_alias_method_mutation(st.value):
                    handle_mutation(st, st.lineno)
            elif isinstance(st, ast.ClassDef):
                # Module-level class bodies execute eagerly at import time, but local
                # `_RESERVED_ALIASES = ...` binds a class attribute rather than the module global.
                visit_stmts(st.body, cond, in_class=True)
            elif isinstance(st, ast.If):
                if _has_alias_method_mutation(st.test):
                    handle_mutation(st, st.lineno)
                visit_stmts(st.body, True, in_class=in_class)
                visit_stmts(st.orelse, True, in_class=in_class)
            elif isinstance(st, (ast.For, ast.AsyncFor, ast.While)):
                if _has_alias_method_mutation(st):
                    handle_mutation(st, st.lineno)
                visit_stmts(st.body, True, in_class=in_class)
                visit_stmts(st.orelse, True, in_class=in_class)
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                if _has_alias_method_mutation(st):
                    handle_mutation(st, st.lineno)
                visit_stmts(st.body, cond, in_class=in_class)
            elif isinstance(st, (ast.Try, ast.TryStar)):
                visit_stmts(st.body, True, in_class=in_class)
                for h in st.handlers:
                    visit_stmts(h.body, True, in_class=in_class)
                visit_stmts(st.orelse, True, in_class=in_class)
                visit_stmts(st.finalbody, True, in_class=in_class)
            elif isinstance(st, ast.Match):
                for case in st.cases:
                    visit_stmts(case.body, True, in_class=in_class)
            elif isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            elif _has_alias_method_mutation(st):
                handle_mutation(st, st.lineno)

    visit_stmts(tree.body, False)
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
            member_order=(),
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
            member_order=(),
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
            member_order=(),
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
    member_order: list[str] = []
    predicates: dict[str, ast.FunctionDef] = {}
    unresolved: list[UnresolvedItem] = []

    prev_all_known_int = True
    seen_int = False
    max_prev_int = 0

    def record_member(raw_name: str, val_node: ast.expr) -> None:
        nonlocal prev_all_known_int, seen_int, max_prev_int
        if raw_name.startswith("_"):
            return
        mname = raw_name
        if mname not in members:
            member_order.append(mname)
        ok, lit = _extract_static_literal(val_node)
        if ok:
            # `(str, Enum)` coerces literal values via `str(val)` (`A = 1; B = "1"`).
            # `IntEnum` coerces string literals via `int(val)` (`A = "1"; B = 1`).
            eff_known = True
            eff_lit: Any = lit
            if enum_kind == "str_mixin_enum":
                eff_lit = str(lit)
            elif enum_kind == "int_enum" and isinstance(lit, str):
                try:
                    eff_lit = int(lit)
                except ValueError:
                    eff_known = False
                    eff_lit = None
            members[mname] = MemberValue(eff_known, eff_lit, raw_name)
            # Only track raw int literals for subsequent `auto()` inference; Python computes
            # `auto()` from pre-coercion last_values (`A = "10"; B = 1; C = auto()` -> C == 2).
            if (
                eff_known
                and enum_kind != "str_mixin_enum"
                and isinstance(lit, int)
                and not isinstance(lit, bool)
            ):
                max_prev_int = max(max_prev_int, lit) if seen_int else lit
                seen_int = True
            else:
                prev_all_known_int = False
            return
        if _is_auto_call(val_node):
            if not has_custom_gnv and enum_kind == "str_enum":
                members[mname] = MemberValue(True, raw_name.lower(), raw_name)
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
                members[mname] = MemberValue(True, next_val, raw_name)
                return
            members[mname] = MemberValue(False, None, raw_name)
            prev_all_known_int = False
            return
        # Alias to another previously declared member in the same enum class (exact casing)
        dn = _dotted_expr(val_node)
        if dn:
            target_exact = (
                dn.split(".")[-1]
                if "." not in dn or dn.split(".")[-2] == cls_name
                else ""
            )
            if target_exact and target_exact in members:
                target_mv = members[target_exact]
                members[mname] = MemberValue(target_mv.known, target_mv.value, raw_name)
                if not (
                    target_mv.known
                    and isinstance(target_mv.value, int)
                    and not isinstance(target_mv.value, bool)
                ):
                    prev_all_known_int = False
                return
        members[mname] = MemberValue(False, None, raw_name)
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
            member_order=(),
            aliases=aliases,
            predicates=predicates,
            status="no_members",
            unresolved=tuple(unresolved),
        )

    return SpecProfile(
        class_name=cls_name,
        enum_kind=enum_kind,
        members=members,
        member_order=tuple(member_order),
        aliases=aliases,
        predicates=predicates,
        status="ok",
        unresolved=tuple(unresolved),
    )
