"""AST-based SpeculativeAlgorithm member, alias, and predicate derivation for SGLang Focus.

Never imports or executes target code. Any member, alias, or predicate that cannot be
statically proven remains UNKNOWN (fail-open) and never fabricates False to prune branches.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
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
    unresolved_reserved: dict[str, UnresolvedItem] = field(default_factory=dict)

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


@dataclass(frozen=True)
class _ReservedAliasesExtract:
    kind: str  # "none" | "dict" | "set" | "invalid"
    mapping: dict[str, str]
    names: frozenset[str]
    unresolved: tuple[UnresolvedItem, ...]
    path: str
    line: int = 1


def _extract_static_str_set(node: ast.expr) -> tuple[bool, frozenset[str]]:
    """Extract a static set/frozenset/tuple/list of string literals preserving exact casing."""
    seq_node: ast.expr = node
    if isinstance(node, ast.Call):
        if node.keywords or len(node.args) > 1:
            return False, frozenset()
        fn_name = _dotted_expr(node.func)
        if fn_name not in ("frozenset", "set"):
            return False, frozenset()
        if not node.args:
            return True, frozenset()
        seq_node = node.args[0]
    if not isinstance(seq_node, (ast.Set, ast.Tuple, ast.List)):
        return False, frozenset()
    items: set[str] = set()
    for elt in seq_node.elts:
        if not isinstance(elt, ast.Constant) or not isinstance(elt.value, str):
            return False, frozenset()
        items.add(elt.value)
    return True, frozenset(items)


def _is_matchable_upper_literal(value: str) -> bool:
    """True iff `value` can match a non-empty `name.upper()` result without fabricating case folding."""
    return bool(value) and value.strip() == value and value.upper() == value


def _spec_info_binds_reserved_from_registry(
    tree: ast.Module, registry_path: str
) -> bool:
    """Verify top-level `spec_info` binds `_RESERVED_ALIASES` directly from `spec_registry` without shadowing."""
    reg_stem = registry_path.rsplit("/", 1)[-1].removesuffix(".py")
    bound = False

    def _visit_nested_imports(stmts: list[ast.stmt]) -> bool:
        for cur in stmts:
            for node in ast.walk(cur):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    for al in node.names:
                        local = al.asname or al.name.split(".", 1)[0]
                        if local == "_RESERVED_ALIASES":
                            return True
        return False

    for st in tree.body:
        if isinstance(st, ast.ImportFrom):
            for al in st.names:
                local = al.asname or al.name
                if local == "_RESERVED_ALIASES":
                    mod = st.module or ""
                    from_reg = al.name == "_RESERVED_ALIASES" and (
                        mod == reg_stem or mod.endswith(f".{reg_stem}")
                    )
                    bound = from_reg
        elif isinstance(st, ast.Import):
            for al in st.names:
                local = al.asname or al.name.split(".", 1)[0]
                if local == "_RESERVED_ALIASES":
                    bound = False
        elif isinstance(
            st,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.With,
                ast.AsyncWith,
                ast.Try,
                ast.TryStar,
                ast.Match,
            ),
        ):
            if _visit_nested_imports([st]):
                bound = False
    return bound


def _extract_reserved_aliases(
    tree: ast.Module,
    rel_path: str,
    class_name: str,
) -> _ReservedAliasesExtract:
    """Extract static `_RESERVED_ALIASES` (either a mapping dict or a reserved-name set)
    with overwrite and in-place mutation invalidation (fail-open).
    """
    kind = "none"
    aliases: dict[str, str] = {}
    names: frozenset[str] = frozenset()
    unresolved: list[UnresolvedItem] = []
    binding_line = 1

    def handle_assign(val: ast.expr, lineno: int, cond: bool) -> None:
        nonlocal kind, names, binding_line
        binding_line = lineno
        if cond:
            # Conditional override can replace any prior alias at runtime -> invalidate conservatively.
            kind = "invalid"
            aliases.clear()
            names = frozenset()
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
        names = frozenset()
        if isinstance(val, ast.Dict):
            if any(
                k_node is None
                or not isinstance(k_node, ast.Constant)
                or not isinstance(k_node.value, str)
                for k_node in val.keys
            ):
                # Dict unpacking (`**runtime_aliases`) or non-literal key can overwrite any static entry.
                kind = "invalid"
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
            kind = "dict"
            for k_node, v_node in zip(val.keys, val.values):
                assert isinstance(k_node, ast.Constant) and isinstance(
                    k_node.value, str
                )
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
            return

        ok_set, extracted_names = _extract_static_str_set(val)
        if ok_set:
            kind = "set"
            names = extracted_names
            return

        kind = "invalid"
        unresolved.append(
            UnresolvedItem(
                kind="dynamic_registry",
                path=rel_path,
                line=lineno,
                reason="`_RESERVED_ALIASES` is defined dynamically and cannot be resolved statically.",
                raw_expr=ast.unparse(val)[:120],
            )
        )

    def handle_mutation(stmt: ast.AST, lineno: int) -> None:
        nonlocal kind, names, binding_line
        kind = "invalid"
        binding_line = lineno
        aliases.clear()
        names = frozenset()
        unresolved.append(
            UnresolvedItem(
                kind="dynamic_registry",
                path=rel_path,
                line=lineno,
                reason="`_RESERVED_ALIASES` is mutated dynamically and cannot be resolved statically.",
                raw_expr=ast.unparse(stmt)[:120],
            )
        )

    _MUTATING_COLLECTION_METHODS = frozenset(
        {
            "update",
            "pop",
            "clear",
            "setdefault",
            "popitem",
            "add",
            "discard",
            "remove",
            "intersection_update",
            "difference_update",
            "symmetric_difference_update",
        }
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
                and cur.func.attr in _MUTATING_COLLECTION_METHODS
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
                # Even inside a class body, `_RESERVED_ALIASES |= ...` loads and mutates the module collection in place.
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
    return _ReservedAliasesExtract(
        kind=kind,
        mapping=aliases,
        names=names,
        unresolved=tuple(unresolved),
        path=rel_path,
        line=binding_line,
    )


def _extract_from_string_aliases(
    cls_node: ast.ClassDef,
    class_name: str,
    members: dict[str, MemberValue],
    reserved: _ReservedAliasesExtract,
    spec_path: str,
    *,
    reserved_in_scope: bool,
) -> tuple[dict[str, str], dict[str, UnresolvedItem]]:
    """Derive static alias branches along the provably reachable early-return prefix of `from_string`.

    Stops immediately at any unknown runtime condition, non-standard control flow, or unconditional
    return/raise so unreachable or runtime-gated branches never fabricate deterministic aliases.
    """
    from_fn: ast.FunctionDef | None = None
    for st in cls_node.body:
        if isinstance(st, ast.FunctionDef) and st.name == "from_string":
            from_fn = st
            break

    unresolved_reserved: dict[str, UnresolvedItem] = {}
    matchable_reserved = frozenset(
        k for k in reserved.names if _is_matchable_upper_literal(k)
    )

    def mark_reserved_unresolved(item: UnresolvedItem) -> None:
        for k in matchable_reserved:
            unresolved_reserved[k] = item

    if from_fn is None:
        if reserved.kind == "set" and matchable_reserved:
            mark_reserved_unresolved(
                UnresolvedItem(
                    kind="dynamic_registry",
                    path=reserved.path,
                    line=reserved.line,
                    reason=(
                        "`_RESERVED_ALIASES` is defined as a set, but "
                        f"`{class_name}.from_string` was not found to resolve its target member."
                    ),
                )
            )
        return {}, unresolved_reserved

    pos_args = from_fn.args.posonlyargs + from_fn.args.args
    all_param_names = (
        {a.arg for a in (*pos_args, *from_fn.args.kwonlyargs)}
        | ({from_fn.args.vararg.arg} if from_fn.args.vararg else set())
        | ({from_fn.args.kwarg.arg} if from_fn.args.kwarg else set())
    )
    is_staticmethod = any(
        _dotted_expr(d).rsplit(".", 1)[-1] == "staticmethod"
        for d in from_fn.decorator_list
    )
    if is_staticmethod:
        cls_param: str | None = None
        name_param: str | None = pos_args[0].arg if pos_args else None
    else:
        cls_param = pos_args[0].arg if pos_args else None
        name_param = pos_args[1].arg if len(pos_args) >= 2 else None

    if not name_param:
        if reserved.kind == "set" and matchable_reserved:
            mark_reserved_unresolved(
                UnresolvedItem(
                    kind="dynamic_registry",
                    path=reserved.path,
                    line=reserved.line,
                    reason=(
                        "`_RESERVED_ALIASES` is defined as a set, but "
                        f"`{class_name}.from_string` has no input parameter to resolve it."
                    ),
                )
            )
        return {}, unresolved_reserved

    upper_vars: set[str] = set()
    name_valid = True
    cls_valid = cls_param is not None
    class_name_valid = class_name not in all_param_names
    reserved_valid = reserved_in_scope and ("_RESERVED_ALIASES" not in all_param_names)
    reserved_shadowed = not reserved_valid

    def is_valid_enum_ref(expr: ast.expr) -> bool:
        if not isinstance(expr, ast.Name):
            return False
        if cls_param is not None and expr.id == cls_param:
            return cls_valid
        if expr.id == class_name:
            return class_name_valid
        return False

    def is_normalized_upper_call(expr: ast.expr) -> bool:
        """True for `<name>.upper()`, `<name>.strip().upper()`, `<name>.upper().strip()`,
        or `.upper()`/`.strip()` chained on an existing `upper_vars` local."""
        saw_upper = False
        cur: ast.expr = expr
        while isinstance(cur, ast.Call):
            if cur.args or cur.keywords or not isinstance(cur.func, ast.Attribute):
                return False
            attr = cur.func.attr
            if attr == "upper":
                saw_upper = True
            elif attr != "strip":
                return False
            cur = cur.func.value
        if isinstance(cur, ast.Name):
            if cur.id in upper_vars:
                return True
            if name_valid and cur.id == name_param and saw_upper:
                return True
        return False

    def is_upper_expr(expr: ast.expr) -> bool:
        if isinstance(expr, ast.Name) and expr.id in upper_vars:
            return True
        return is_normalized_upper_call(expr)

    def mentions_reserved(node: ast.AST) -> bool:
        return any(
            isinstance(cur, ast.Name) and cur.id == "_RESERVED_ALIASES"
            for cur in ast.walk(node)
        )

    def is_none_or_empty_guard(test: ast.expr) -> bool:
        """True for `name is None` or `not name` guards that never intercept non-empty alias strings."""
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and len(test.comparators) == 1
            and isinstance(test.ops[0], ast.Is)
            and isinstance(test.left, ast.Name)
            and test.left.id == name_param
            and name_valid
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value is None
        ):
            return True
        if (
            isinstance(test, ast.UnaryOp)
            and isinstance(test.op, ast.Not)
            and isinstance(test.operand, ast.Name)
            and test.operand.id == name_param
            and name_valid
        ):
            return True
        return False

    def is_enum_lookup_try(st: ast.Try) -> bool:
        """True for standard `try: return cls[upper] except KeyError: pass` member lookup."""
        if st.orelse or st.finalbody or len(st.body) != 1 or len(st.handlers) != 1:
            return False
        ret = st.body[0]
        if not isinstance(ret, ast.Return) or not isinstance(ret.value, ast.Subscript):
            return False
        sub = ret.value
        if not (is_valid_enum_ref(sub.value) and is_upper_expr(sub.slice)):
            return False
        h = st.handlers[0]
        if h.name is not None:
            return False
        if h.type is None or _dotted_expr(h.type) != "KeyError":
            return False
        return len(h.body) == 1 and isinstance(h.body[0], ast.Pass)

    def parse_cond(test: ast.expr) -> tuple[bool, frozenset[str], bool]:
        """Return `(is_pure_alias_cond, matchable_literal_keys, uses_reserved_set)`."""
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
            keys: set[str] = set()
            uses_res = False
            for v in test.values:
                ok, sub_keys, sub_res = parse_cond(v)
                if not ok:
                    return False, frozenset(), uses_res or mentions_reserved(test)
                keys.update(sub_keys)
                uses_res = uses_res or sub_res
            return True, frozenset(keys), uses_res
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and len(test.comparators) == 1
        ):
            op = test.ops[0]
            left, right = test.left, test.comparators[0]
            if isinstance(op, ast.Eq):
                if (
                    is_upper_expr(left)
                    and isinstance(right, ast.Constant)
                    and isinstance(right.value, str)
                ):
                    matched = (
                        frozenset({right.value})
                        if _is_matchable_upper_literal(right.value)
                        else frozenset()
                    )
                    return True, matched, False
                if (
                    is_upper_expr(right)
                    and isinstance(left, ast.Constant)
                    and isinstance(left.value, str)
                ):
                    matched = (
                        frozenset({left.value})
                        if _is_matchable_upper_literal(left.value)
                        else frozenset()
                    )
                    return True, matched, False
                return False, frozenset(), mentions_reserved(test)
            if isinstance(op, ast.In) and is_upper_expr(left):
                if isinstance(right, ast.Name) and right.id == "_RESERVED_ALIASES":
                    return True, frozenset(), True
                ok_set, lit_set = _extract_static_str_set(right)
                if ok_set:
                    return (
                        True,
                        frozenset(s for s in lit_set if _is_matchable_upper_literal(s)),
                        False,
                    )
        return False, frozenset(), mentions_reserved(test)

    def extract_return_member(body: list[ast.stmt]) -> str | None:
        if len(body) != 1 or not isinstance(body[0], ast.Return):
            return None
        ret = body[0].value
        if (
            isinstance(ret, ast.Attribute)
            and is_valid_enum_ref(ret.value)
            and ret.attr in members
        ):
            return ret.attr
        return None

    merged: dict[str, str] = {}
    intercepted_keys: set[str] = set()
    reserved_bound = False
    reserved_ambiguous_item: UnresolvedItem | None = None

    def note_reserved_ambiguous(lineno: int, raw_expr: str) -> None:
        nonlocal reserved_ambiguous_item
        if reserved.kind == "set" and reserved_ambiguous_item is None:
            reserved_ambiguous_item = UnresolvedItem(
                kind="dynamic_registry",
                path=spec_path,
                line=lineno,
                reason=(
                    f"`_RESERVED_ALIASES` branch in `{class_name}.from_string` "
                    "cannot be resolved to a unique static enum member."
                ),
                raw_expr=raw_expr[:120],
            )

    def invalidate_name(var_name: str) -> None:
        nonlocal name_valid, cls_valid, class_name_valid
        nonlocal reserved_valid, reserved_shadowed
        upper_vars.discard(var_name)
        if var_name == name_param:
            name_valid = False
        if cls_param is not None and var_name == cls_param:
            cls_valid = False
        if var_name == class_name:
            class_name_valid = False
        if var_name == "_RESERVED_ALIASES":
            reserved_valid = False
            reserved_shadowed = True

    def invalidate_target(target: ast.AST) -> None:
        nonlocal reserved_valid, reserved_shadowed
        for node in ast.walk(target):
            if isinstance(node, ast.Name) and isinstance(
                node.ctx, (ast.Store, ast.Del)
            ):
                invalidate_name(node.id)
            elif isinstance(node, ast.Subscript) and isinstance(
                node.ctx, (ast.Store, ast.Del)
            ):
                # In `_RESERVED_ALIASES[0] = ...` or `del _RESERVED_ALIASES[0]`, the base Name
                # has Load context; walk through nested subscripts to catch in-place mutation.
                root: ast.expr = node.value
                while isinstance(root, ast.Subscript):
                    root = root.value
                if isinstance(root, ast.Name) and root.id == "_RESERVED_ALIASES":
                    reserved_valid = False
                    reserved_shadowed = True

    def check_reserved_mutation_in_expr(expr: ast.AST) -> None:
        nonlocal reserved_valid, reserved_shadowed
        for node in ast.walk(expr):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "_RESERVED_ALIASES"
            ):
                reserved_valid = False
                reserved_shadowed = True

    def handle_if_chain(if_stmt: ast.If) -> bool:
        """Process a provably pure early-return `if`/`elif` chain in source order.

        Returns True iff subsequent top-level statements remain unconditionally reachable
        for non-matched non-empty alias strings; False means stop scanning.
        """
        nonlocal reserved_bound
        cur: ast.If | None = if_stmt
        while cur is not None:
            if is_none_or_empty_guard(cur.test):
                # Only intercepts None/empty input; safe if body returns/raises without mutating state.
                if len(cur.body) == 1 and isinstance(
                    cur.body[0], (ast.Return, ast.Raise)
                ):
                    if not cur.orelse:
                        return True
                    if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                        cur = cur.orelse[0]
                        continue
                    return False
                return False

            ok, lit_keys, uses_res = parse_cond(cur.test)
            ret_member = extract_return_member(cur.body)
            if ok and ret_member is not None:
                # If this branch tests `_RESERVED_ALIASES` when the collection is unknown,
                # shadowed, or partially dynamic, it could intercept arbitrary inputs -> bail out.
                static_set_ok = (
                    reserved.kind == "set" and reserved_valid and not reserved_shadowed
                )
                static_dict_ok = (
                    reserved.kind == "dict"
                    and reserved_valid
                    and not reserved_shadowed
                    and not reserved.unresolved
                )
                if uses_res and not (static_set_ok or static_dict_ok):
                    if reserved.kind == "set":
                        note_reserved_ambiguous(cur.lineno, ast.unparse(cur.test))
                    return False

                branch_keys: set[str] = set(lit_keys)
                if uses_res:
                    if static_set_ok:
                        branch_keys.update(matchable_reserved)
                        reserved_bound = True
                    elif static_dict_ok:
                        # Static dict's own mapping carries exact targets; record its keys as
                        # intercepted so disjoint subsequent literal branches remain provable.
                        intercepted_keys.update(reserved.mapping.keys())
                for k in branch_keys:
                    if k not in intercepted_keys:
                        merged[k] = ret_member
                        intercepted_keys.add(k)
            else:
                if uses_res or mentions_reserved(cur.test):
                    note_reserved_ambiguous(cur.lineno, ast.unparse(cur.test))
                return False

            if not cur.orelse:
                return True
            if len(cur.orelse) == 1 and isinstance(cur.orelse[0], ast.If):
                cur = cur.orelse[0]
                continue
            # Non-empty `else:` intercepts remaining inputs without invalidating the branch above.
            return False
        return True

    for st in from_fn.body:
        if isinstance(st, ast.Assign):
            check_reserved_mutation_in_expr(st.value)
            if (
                len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and is_normalized_upper_call(st.value)
            ):
                var = st.targets[0].id
                invalidate_name(var)
                upper_vars.add(var)
            else:
                for t in st.targets:
                    invalidate_target(t)
        elif isinstance(st, ast.AnnAssign):
            if st.value is not None:
                check_reserved_mutation_in_expr(st.value)
            if (
                isinstance(st.target, ast.Name)
                and st.value is not None
                and is_normalized_upper_call(st.value)
            ):
                var = st.target.id
                invalidate_name(var)
                upper_vars.add(var)
            else:
                invalidate_target(st.target)
        elif isinstance(st, ast.AugAssign):
            check_reserved_mutation_in_expr(st.value)
            invalidate_target(st.target)
        elif isinstance(st, ast.Delete):
            for t in st.targets:
                invalidate_target(t)
        elif isinstance(st, (ast.Import, ast.ImportFrom)):
            for al in st.names:
                local = al.asname or al.name.split(".", 1)[0]
                invalidate_name(local)
        elif isinstance(st, ast.Expr):
            # Allow docstring or side-effect-free constant; conservative check on calls.
            if isinstance(st.value, ast.Constant):
                continue
            check_reserved_mutation_in_expr(st.value)
        elif isinstance(st, ast.Try):
            if is_enum_lookup_try(st):
                continue
            if mentions_reserved(st):
                note_reserved_ambiguous(st.lineno, ast.unparse(st))
            break
        elif isinstance(st, ast.If):
            if not handle_if_chain(st):
                break
        elif isinstance(st, (ast.Return, ast.Raise)):
            break
        else:
            if mentions_reserved(st):
                note_reserved_ambiguous(st.lineno, ast.unparse(st))
            break

    if reserved.kind == "set" and matchable_reserved:
        unresolved_keys = [k for k in matchable_reserved if k not in merged]
        if unresolved_keys and (
            reserved_shadowed
            or reserved_ambiguous_item is not None
            or not reserved_bound
        ):
            item = reserved_ambiguous_item or UnresolvedItem(
                kind="dynamic_registry",
                path=reserved.path,
                line=reserved.line,
                reason=(
                    f"`_RESERVED_ALIASES` is shadowed or modified before resolution in `{class_name}.from_string`."
                    if reserved_shadowed
                    else (
                        f"`_RESERVED_ALIASES` is defined as a set without a statically resolvable "
                        f"mapping in `{class_name}.from_string`."
                    )
                ),
            )
            for k in unresolved_keys:
                unresolved_reserved[k] = item

    return merged, unresolved_reserved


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

    info_reserved = _extract_reserved_aliases(tree, spec_path, cls_name)
    reg_reserved = _ReservedAliasesExtract(
        kind="none", mapping={}, names=frozenset(), unresolved=(), path=spec_path
    )
    if adapter.spec_registry_path in graph.snapshot.path_to_sha:
        reg_tree = parse_module_ast(graph, adapter.spec_registry_path, ast_cache)
        if reg_tree is not None:
            reg_reserved = _extract_reserved_aliases(
                reg_tree, adapter.spec_registry_path, cls_name
            )

    # A module-level rebinding/mutation of `_RESERVED_ALIASES` in `spec_info.py` overrides
    # any imported binding from `spec_registry.py`.
    if info_reserved.kind != "none" or info_reserved.unresolved:
        reserved = info_reserved
        reserved_in_scope = info_reserved.kind in ("set", "dict")
    else:
        reserved = reg_reserved
        reserved_in_scope = reg_reserved.kind in (
            "set",
            "dict",
        ) and _spec_info_binds_reserved_from_registry(tree, adapter.spec_registry_path)

    unresolved.extend(reserved.unresolved)
    aliases: dict[str, str] = dict(reserved.mapping)
    fn_aliases, unresolved_reserved = _extract_from_string_aliases(
        cls_node,
        cls_name,
        members,
        reserved,
        spec_path,
        reserved_in_scope=reserved_in_scope,
    )
    for k, target in fn_aliases.items():
        prev = aliases.get(k)
        if prev is not None and prev != target:
            aliases.pop(k, None)
            unresolved_reserved[k] = UnresolvedItem(
                kind="dynamic_registry",
                path=spec_path,
                line=cls_node.lineno,
                reason=(
                    f"Conflicting alias definitions for `{k}` between `_RESERVED_ALIASES` "
                    f"({prev}) and `{cls_name}.from_string` ({target})."
                ),
            )
        else:
            aliases[k] = target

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
            unresolved_reserved=unresolved_reserved,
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
        unresolved_reserved=unresolved_reserved,
    )
