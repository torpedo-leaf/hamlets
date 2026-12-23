"""Immutable AST facts shared by indexing, resolution, caching, and reports."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

INDEX_SCHEMA_VERSION = "v0.1.7-generic"


class ImportFact(NamedTuple):
    kind: str  # "import" | "from" | "star"
    module: str  # dotted module path (empty for bare relative `from . import X`)
    level: int
    name: str  # imported symbol name ("*" for star, module for bare import)
    alias: str  # local bound name ("" for star)
    lineno: int
    end_lineno: int = 0
    in_type_checking: bool = False
    is_conditional: bool = False
    is_local: bool = False


class AliasFact(NamedTuple):
    target_name: str
    source_expr: str  # dotted name like "BaseMLP" or "mod.Cls"
    lineno: int
    is_conditional: bool = False


class TopBindingFact(NamedTuple):
    name: str
    kind: str  # "name" | "attr" | "list" | "dynamic"
    items: tuple[str, ...]
    raw_expr: str
    lineno: int
    is_conditional: bool = False


class SubmoduleBind(NamedTuple):
    attr_name: str
    rhs_expr: str
    lineno: int
    is_container: bool = False  # True for container / factory bindings
    origin: str = "ctor"  # "ctor" | "param_ann" | "new" | "container" | "factory"
    factory_callee: str = ""  # non-empty only for adapter-gated factory calls
    end_lineno: int = 0
    end_col_offset: int = 0


class MethodRebind(NamedTuple):
    attr_name: str
    target_chain: str  # e.g. "self.thinker.forward"
    lineno: int


class ParamSpec(NamedTuple):
    name: str
    kind: str  # "posonly" | "pos_or_kw" | "kwonly" | "vararg" | "kwarg"
    pos_index: int | None = (
        None  # 0-based positional index in signature (including self/cls)
    )
    has_default: bool = False
    default_repr: str = ""


@dataclass(frozen=True, slots=True)
class GuardFrame:
    kind: str  # "positive" | "prior_branch_neg" | "early_return_neg" | "with_lock"
    expr: str
    lineno: int = 0


class MethodDecl(NamedTuple):
    name: str
    symbol_key: str  # e.g. "forward", "server_status#fget", "server_status#fset"
    start_lineno: int  # decorator-inclusive
    lineno: int
    end_lineno: int
    decorators: tuple[str, ...]
    params_annotations: tuple[tuple[str, str], ...]
    default_class_args: tuple[tuple[str, str], ...]  # (param_name, expr)
    is_static: bool = False
    is_classmethod: bool = False
    is_property: bool = False
    is_conditional: bool = False
    param_defaults: tuple[tuple[str, str], ...] = ()
    params: tuple[ParamSpec, ...] = ()


class FuncDecl(NamedTuple):
    name: str
    start_lineno: int
    lineno: int
    end_lineno: int
    decorators: tuple[str, ...]
    params_annotations: tuple[tuple[str, str], ...]
    default_class_args: tuple[tuple[str, str], ...]
    is_fixture: bool = False
    is_conditional: bool = False
    param_defaults: tuple[tuple[str, str], ...] = ()
    params: tuple[ParamSpec, ...] = ()


class BaseRef(NamedTuple):
    expr: str
    is_static: bool


class ClassAttrDecl(NamedTuple):
    name: str
    lineno: int
    end_lineno: int
    value_repr: str = ""
    is_annotated: bool = False
    annotation_repr: str = ""


class ClassDecl(NamedTuple):
    name: str
    start_lineno: int
    lineno: int
    end_lineno: int
    bases: tuple[BaseRef, ...]
    methods: tuple[MethodDecl, ...]
    class_attrs: tuple[ClassAttrDecl, ...]
    init_submodules: tuple[SubmoduleBind, ...]
    init_rebinds: tuple[MethodRebind, ...]
    is_conditional: bool = False
    decorators: tuple[str, ...] = ()
    keywords: tuple[tuple[str, str], ...] = ()


class DeclSkeleton(NamedTuple):
    parse_error: str | None = None
    imports: tuple[ImportFact, ...] = ()
    has_dynamic_all: bool = False
    static_all: tuple[str, ...] | None = None
    top_aliases: tuple[AliasFact, ...] = ()
    top_bindings: tuple[TopBindingFact, ...] = ()
    functions: tuple[FuncDecl, ...] = ()
    classes: tuple[ClassDecl, ...] = ()


class LocalTypeHint(NamedTuple):
    var_name: str
    type_expr: str
    origin: str
    # Assignments become visible only after the RHS finishes. Parameters use (0, 0).
    lineno: int
    col_offset: int = 0


class SuperCallFact(NamedTuple):
    anchor_expr: str | None  # None for 0-arg super(), else first arg expr
    method_name: str
    kwargs_passed: tuple[str, ...]
    lineno: int


@dataclass(frozen=True, slots=True)
class CallSite:
    """Call syntax, independent of receiver resolution or argument binding."""

    line: int
    col_offset: int  # AST offsets are zero-based UTF-8 byte offsets.
    callee: str
    args: tuple[str, ...]
    keywords: tuple[tuple[str | None, str], ...]  # None denotes ** expansion.


def format_call_site(site: CallSite) -> str:
    """Reconstruct a canonical call expression from structured CallSite data."""
    parts = list(site.args)
    for k, v in site.keywords:
        parts.append(f"**{v}" if k is None else f"{k}={v}")
    return f"{site.callee}({', '.join(parts)})"


class CallFact(NamedTuple):
    callee_kind: str  # "name" | "attr" | "self_attr" | "subscript_call"
    receiver_expr: str  # "" for bare name call
    attr_name: str  # method/attr name ("" for bare name / subscript)
    target_name: str  # bare name, dotted target or indexed expression
    kwargs_passed: tuple[str, ...]
    arg_names: tuple[str, ...]  # simple ast.Name/dotted args for callback tracking
    lineno: int
    site: CallSite
    enclosing_guards: tuple[str, ...] = ()
    has_star_kwargs: bool = False
    guard_frames: tuple[GuardFrame, ...] = ()


class GuardFact(NamedTuple):
    kind: str  # "if" | "early_return_neg" | "ifexp" | "comp_if" | "return_bool" | "with_lock"
    expr: str
    lineno: int
    end_lineno: int
    helper_calls: tuple[str, ...] = ()
    self_attr_reads: tuple[str, ...] = ()
    arg_attr_reads: tuple[str, ...] = ()


class SelfAttrWriteFact(NamedTuple):
    attr_name: str
    rhs_expr: str
    rhs_calls: tuple[str, ...]
    lineno: int
    enclosing_guards: tuple[str, ...] = ()
    guard_frames: tuple[GuardFrame, ...] = ()
    end_lineno: int = 0


class ValueRefFact(NamedTuple):
    kind: str  # "name" | "attr"
    receiver_expr: str
    name: str
    lineno: int
    context: str  # "arg" | "assign" | "container" | "return" | "attr_read"
    col_offset: int = 0


class DynamicFact(NamedTuple):
    kind: str  # "getattr" | "vars_get" | "import_module"
    attr_literal: str
    raw_expr: str
    lineno: int
    target_expr: str = ""


class ScopeBodyFacts(NamedTuple):
    owner_class: str | None
    owner_func: str | None  # None for module-level body
    start_lineno: int = 0
    end_lineno: int = 0
    local_imports: tuple[ImportFact, ...] = ()
    local_types: tuple[LocalTypeHint, ...] = ()
    super_calls: tuple[SuperCallFact, ...] = ()
    calls: tuple[CallFact, ...] = ()
    value_refs: tuple[ValueRefFact, ...] = ()
    fixture_params: tuple[str, ...] = ()
    dynamic_events: tuple[DynamicFact, ...] = ()
    guards: tuple[GuardFact, ...] = ()
    self_attr_writes: tuple[SelfAttrWriteFact, ...] = ()
    self_attr_reads: tuple[tuple[str, int], ...] = ()
    shadowed_names: tuple[str, ...] = ()


class DispatchBinding(NamedTuple):
    """A possible factory in a module-level table, not a resolved call."""

    table: str
    factory: str
    lineno: int


class BodyFacts(NamedTuple):
    parse_error: str | None = None
    scopes: tuple[ScopeBodyFacts, ...] = ()
    dispatch_bindings: tuple[DispatchBinding, ...] = ()
