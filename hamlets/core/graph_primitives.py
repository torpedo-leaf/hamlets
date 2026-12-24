"""Pure graph primitives shared by SnapshotGraph and resolution helpers."""

from __future__ import annotations

import ast
from typing import NamedTuple

from hamlets.core.facts import (
    ClassAttrDecl,
    ClassDecl,
    DeclSkeleton,
    FuncDecl,
    ScopeBodyFacts,
)

_SCHEMA_REFL_CALL_MODULES = frozenset(
    {"dataclasses", "msgspec", "msgspec.structs", "typing", "typing_extensions"}
)
_SCHEMA_REFL_CALL_TAILS = frozenset({"fields", "asdict", "astuple", "get_type_hints"})
_SCHEMA_REFL_ATTRS = frozenset(
    {"__struct_fields__", "__dataclass_fields__", "_fields", "__annotations__"}
)
_SCHEMA_METADATA_APIS = frozenset(
    {"__annotations__", "__dataclass_fields__", "get_type_hints"}
)
# Concrete built-in types whose attribute calls are demoted in ranking when the
# attribute actually exists on the built-in type (e.g. `dict.__getitem__`, never
# shadowed variables like `slice.advance`). `object`, `type`, and exception bases
# are intentionally excluded.
_CONCRETE_BUILTIN_TYPES = frozenset(
    {
        "bool",
        "bytearray",
        "bytes",
        "classmethod",
        "complex",
        "dict",
        "float",
        "frozenset",
        "int",
        "list",
        "memoryview",
        "property",
        "range",
        "set",
        "slice",
        "staticmethod",
        "str",
        "super",
        "tuple",
    }
)


def dotted_name(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = dotted_name(node.value)
        if parent:
            return f"{parent}.{node.attr}"
    return None


def _annotation_node(text: str) -> ast.expr | None:
    # Forward references are arbitrary strings, not necessarily valid Python.
    try:
        return ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return None


def annotation_exprs(ann: ast.AST | str | None) -> tuple[str, ...]:
    """Flatten receiver alternatives, including deferred annotations, without eval."""
    if isinstance(ann, str):
        if ann.isidentifier():
            return () if ann == "None" else (ann,)
        text = ann
        ann = _annotation_node(ann)
        if ann is None:
            return (text,)
    if isinstance(ann, ast.Constant) and isinstance(ann.value, str):
        return annotation_exprs(ann.value)
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return annotation_exprs(ann.left) + annotation_exprs(ann.right)
    if isinstance(ann, ast.Subscript):
        base = (dotted_name(ann.value) or "").rsplit(".", 1)[-1]
        if base in ("Optional", "Type", "type"):
            return annotation_exprs(ann.slice)
        if base == "Union" and isinstance(ann.slice, ast.Tuple):
            return tuple(s for elt in ann.slice.elts for s in annotation_exprs(elt))
    if ann is None or (isinstance(ann, ast.Constant) and ann.value is None):
        return ()
    # Unsupported alternatives are unknown, not evidence that a union is closed.
    name = dotted_name(ann)
    if name:
        return (name,)
    try:
        return (ast.unparse(ann),)
    except RecursionError:
        return ("<complex>",)


def class_attrs_by_name(cls: ClassDecl) -> dict[str, ClassAttrDecl]:
    """An assignment changes the default, not __annotations__ or its insertion order."""
    attrs: dict[str, ClassAttrDecl] = {}
    for attr in cls.class_attrs:
        prev = attrs.get(attr.name)
        if prev and prev.is_annotated:
            if not attr.is_annotated:
                attr = attr._replace(
                    is_annotated=True, annotation_repr=prev.annotation_repr
                )
        elif prev and attr.is_annotated:
            # The first annotation, not an earlier plain assignment, sets field order.
            del attrs[attr.name]
        attrs[attr.name] = attr
    return attrs


def is_kw_only_sentinel(attr: ClassAttrDecl, decl: DeclSkeleton) -> bool:
    """True when `attr` is a `dataclasses.KW_ONLY` sentinel (including import aliases)."""
    if not attr.is_annotated:
        return False
    text = attr.annotation_repr
    if text.startswith(("'", '"')):
        node = _annotation_node(text)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
    outer = text.partition("[")[0].strip()
    head, sep, tail = outer.partition(".")
    for imp in decl.imports:
        if imp.level or imp.alias != head:
            continue
        if imp.kind == "from" and not sep:
            outer = f"{imp.module}.{imp.name}"
        elif imp.kind == "import" and sep:
            outer = f"{imp.module}.{tail}"
    return outer in ("KW_ONLY", "dataclasses.KW_ONLY")


def classify_schema_attr(attr: ClassAttrDecl, decl: DeclSkeleton) -> str:
    """Classify only the outer annotation, resolving imports in its own snapshot."""
    if not attr.is_annotated:
        return "unannotated"
    text = attr.annotation_repr
    if text.startswith(("'", '"')):
        node = _annotation_node(text)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
    outer = text.partition("[")[0].strip()
    head, sep, tail = outer.partition(".")
    for imp in decl.imports:
        if imp.level or imp.alias != head:
            continue
        if imp.kind == "from" and not sep:
            outer = f"{imp.module}.{imp.name}"
        elif imp.kind == "import" and sep:
            outer = f"{imp.module}.{tail}"
    if outer in ("ClassVar", "typing.ClassVar", "typing_extensions.ClassVar"):
        return "classvar"
    if outer in ("InitVar", "dataclasses.InitVar"):
        return "initvar"
    return "field"


def is_schema_class(decl: ClassDecl) -> tuple[bool, str]:
    """Return (is_schema, kind_label) for @dataclass / msgspec.Struct / NamedTuple / TypedDict."""
    for dec in decl.decorators:
        tail = dec.rsplit(".", 1)[-1]
        if tail == "dataclass":
            return True, "@dataclass"
    for base in decl.bases:
        tail = base.expr.rsplit(".", 1)[-1]
        if tail == "Struct" and ("msgspec" in base.expr or base.expr == "Struct"):
            is_array = any(k == "array_like" and v == "True" for k, v in decl.keywords)
            return (
                True,
                "msgspec.Struct(array_like=True)" if is_array else "msgspec.Struct",
            )
        if tail in ("NamedTuple", "TypedDict"):
            return True, tail
    return False, ""


def _imported_schema_refl_names(
    decl: DeclSkeleton, scope: ScopeBodyFacts
) -> tuple[dict[str, str], set[str]]:
    """Map bare aliases to their API names and collect reflection module aliases."""
    bare: dict[str, str] = {}
    mods: set[str] = set()
    for imp in (*decl.imports, *scope.local_imports):
        if imp.kind == "import":
            if imp.module in _SCHEMA_REFL_CALL_MODULES or imp.module.startswith(
                "msgspec."
            ):
                mods.add(imp.alias)
        elif imp.kind == "from":
            if imp.module in _SCHEMA_REFL_CALL_MODULES or imp.module.startswith(
                "msgspec."
            ):
                if imp.name in _SCHEMA_REFL_CALL_TAILS:
                    bare[imp.alias] = imp.name
                elif imp.name == "structs" and imp.module == "msgspec":
                    mods.add(imp.alias)
    return bare, mods


def normalize_rel_path(raw: str) -> str:
    """Normalize explicit current-dir prefixes without stripping `../` or `.hidden/`."""
    s = raw.strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


class SymbolLookupError(KeyError):
    """The requested symbol does not exist in the selected snapshot."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "symbol_not_found",
        suggestions: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.suggestions = tuple(suggestions)

    def __str__(self) -> str:
        return self.message


_COMMON_BUILTIN_ATTRS = frozenset(
    {
        "get",
        "set",
        "pop",
        "items",
        "keys",
        "values",
        "update",
        "append",
        "extend",
        "copy",
        "clear",
        "split",
        "join",
        "strip",
        "replace",
        "format",
        "startswith",
        "endswith",
        "lower",
        "upper",
        "encode",
        "decode",
        "read",
        "write",
        "close",
        "tensor",
        "zeros",
        "ones",
        "empty",
        "randn",
        "rand",
        "cat",
        "stack",
        "view",
        "reshape",
        "permute",
        "transpose",
        "contiguous",
        "clone",
        "detach",
        "to",
        "cpu",
        "cuda",
        "item",
        "tolist",
        "numpy",
        "size",
        "shape",
        "stride",
        "dim",
        "numel",
        "squeeze",
        "unsqueeze",
        "clamp",
        "sum",
        "mean",
        "max",
        "min",
        "zero_",
        "fill_",
        "copy_",
        "add",
        "sub",
        "mul",
        "div",
        "debug",
        "info",
        "warning",
        "error",
        "run",
        "__post_init__",
        "__repr__",
        "__str__",
        "__eq__",
        "__hash__",
        "__len__",
        "__iter__",
        "__enter__",
        "__exit__",
    }
)


def _detect_source_roots(paths: set[str]) -> tuple[str, ...]:
    roots: list[str] = []
    if any(p.startswith("python/") for p in paths):
        roots.append("python/")
    if any(p.startswith("src/") for p in paths):
        roots.append("src/")
    roots.append("")
    return tuple(roots)


def _path_to_module(rel_path: str, source_roots: tuple[str, ...]) -> str:
    p = rel_path
    for root in source_roots:
        if root and p.startswith(root):
            p = p[len(root) :]
            break
    if p.endswith("/__init__.py"):
        p = p[: -len("/__init__.py")]
    elif p.endswith(".py"):
        p = p[: -len(".py")]
    return p.replace("/", ".")


def _resolve_relative_module(
    cur_mod: str, is_pkg_init: bool, rel_mod: str, level: int
) -> str:
    if level == 0:
        return rel_mod
    parts = cur_mod.split(".") if cur_mod else []
    if not is_pkg_init:
        parts = parts[:-1]
    up = level - 1
    if up > 0:
        parts = parts[:-up] if up < len(parts) else []
    if rel_mod:
        return ".".join([*parts, rel_mod]) if parts else rel_mod
    return ".".join(parts)


def _c3_merge(seqs: list[list[str]]) -> list[str] | None:
    res: list[str] = []
    work = [list(s) for s in seqs if s]
    while work:
        cand: str | None = None
        for seq in work:
            head = seq[0]
            if all(head not in s[1:] for s in work):
                cand = head
                break
        if cand is None:
            return None
        res.append(cand)
        work = [[x for x in s if x != cand] for s in work]
        work = [s for s in work if s]
    return res


class ClassNode(NamedTuple):
    class_id: str  # "path::ClassName"
    path: str
    decl: ClassDecl


class FuncNode(NamedTuple):
    func_id: str  # "path::func_name"
    path: str
    decl: FuncDecl


class SubmoduleHolder(NamedTuple):
    holder_path: str
    holder_cls: str
    attr_name: str
    lineno: int
    is_container: bool


class AliasRecord(NamedTuple):
    path: str
    alias_name: str
    lineno: int


class FixtureInfo(NamedTuple):
    bound_class_ids: tuple[str, ...]
    hits_target: bool
    def_path: str
    def_line: int


def make_symbol_id(path: str, qual_name: str) -> str:
    return f"{path}::{qual_name}"


def split_symbol_id(symbol_id: str) -> tuple[str, str]:
    path, _, qual_name = symbol_id.partition("::")
    return path, qual_name


def symbol_path(symbol_id: str) -> str:
    return symbol_id.partition("::")[0]


def symbol_name(symbol_id: str) -> str:
    _, sep, qual_name = symbol_id.partition("::")
    return qual_name if sep else symbol_id
