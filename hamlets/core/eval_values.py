"""Value domain for conservative three-valued AST evaluation."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum
from typing import Any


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
    known_truth: bool | None = (
        None  # Separates known truthiness (e.g. `unk or 2`) from known concrete value
    )

    @classmethod
    def from_known(cls, value: Any) -> TriVal:
        if isinstance(value, EnumSymbol):
            if value.is_int_enum and value.int_value is not None:
                truth: bool | None = bool(value.int_value)
            elif value.is_str_backed and value.str_value is not None:
                truth = bool(value.str_value)
            else:
                truth = None
            return cls(
                known=True, value=value, missing=(), symbolic_expr="", known_truth=truth
            )
        return cls(
            known=True,
            value=value,
            missing=(),
            symbolic_expr="",
            known_truth=bool(value),
        )

    @classmethod
    def unknown(
        cls,
        missing: tuple[str, ...],
        symbolic_expr: str = "",
        *,
        known_truth: bool | None = None,
    ) -> TriVal:
        dedup = tuple(dict.fromkeys(m for m in missing if m))
        return cls(
            known=False,
            value=None,
            missing=dedup,
            symbolic_expr=symbolic_expr,
            known_truth=known_truth,
        )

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
    if len(s) >= 2 and (
        (s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")
    ):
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
            isinstance(rhs, (tuple, list, set, frozenset))
            and any(isinstance(x, EnumSymbol) for x in rhs)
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
                member_eq = _compare_values(ast.Eq(), lhs, elem)
                if member_eq is True:
                    return True if isinstance(op, ast.In) else False
                if member_eq is None:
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
                if (
                    lhs.is_int_enum
                    and rhs.is_int_enum
                    and lhs.int_value is not None
                    and rhs.int_value is not None
                ):
                    same = lhs.int_value == rhs.int_value
                    return same if isinstance(op, ast.Is) else (not same)
                if (
                    lhs.is_str_backed
                    and rhs.is_str_backed
                    and lhs.str_value is not None
                    and rhs.str_value is not None
                ):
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
                if (
                    lhs.is_str_backed
                    and rhs.is_str_backed
                    and lhs.str_value is not None
                    and rhs.str_value is not None
                ):
                    enum_eq: bool | None = lhs.str_value == rhs.str_value
                else:
                    return None
            elif lhs.member == rhs.member:
                enum_eq = True
            elif (
                lhs.is_str_backed
                and rhs.is_str_backed
                and lhs.str_value is not None
                and rhs.str_value is not None
            ):
                enum_eq = lhs.str_value == rhs.str_value
            else:
                enum_eq = None
            if enum_eq is None:
                return None
            if isinstance(op, ast.Eq):
                return enum_eq
            if isinstance(op, ast.NotEq):
                return not enum_eq
            return None
        if isinstance(lhs, EnumSymbol) and isinstance(rhs, str):
            if not lhs.is_str_backed:
                return None
            if lhs.allow_name_str_match:
                str_eq = lhs.normalized == rhs.strip().lower() or lhs.member == rhs
            elif lhs.str_value is not None:
                str_eq = lhs.str_value == rhs
            else:
                return None
            if isinstance(op, ast.Eq):
                return str_eq
            if isinstance(op, ast.NotEq):
                return not str_eq
            return None
        if isinstance(rhs, EnumSymbol) and isinstance(lhs, str):
            if not rhs.is_str_backed:
                return None
            if rhs.allow_name_str_match:
                reverse_eq = rhs.normalized == lhs.strip().lower() or rhs.member == lhs
            elif rhs.str_value is not None:
                reverse_eq = rhs.str_value == lhs
            else:
                return None
            if isinstance(op, ast.Eq):
                return reverse_eq
            if isinstance(op, ast.NotEq):
                return not reverse_eq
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
