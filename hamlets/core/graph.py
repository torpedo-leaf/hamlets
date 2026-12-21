"""Static module, symbol, C3 MRO, and local-type resolution graph (`SnapshotGraph`).

Key invariants:
- Zero Tier-2 `N_unique <= 3` blind edge creation.
- Exact MRO for 0-arg and 2-arg `super(Anchor, self)`.
- Host-class Mixin MRO aggregation (`self: Host` annotation > TYPE_CHECKING > host MRO).
- `nn.Module` callable submodule (`self.submod(...)` -> `.forward`) & container iteration tracking.
- Sound candidate frontier with `exhaustive=True` parity testing support.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from hamlets.adapters.base import GenericAdapter, RegistryEntry, RepoConventions
from hamlets.core.index import (
    BodyFacts,
    ClassDecl,
    DeclSkeleton,
    FuncDecl,
    ImportFact,
    MethodDecl,
    ScopeBodyFacts,
)
from hamlets.core.snapshot import SourceSnapshot
from hamlets.schema import (
    ImpactReport,
    TargetInfo,
    UnresolvedItem,
)

_SCHEMA_REFL_CALL_MODULES = frozenset({"dataclasses", "msgspec", "msgspec.structs", "typing", "typing_extensions"})
_SCHEMA_REFL_CALL_TAILS = frozenset({"fields", "asdict", "astuple", "get_type_hints"})
_SCHEMA_REFL_ATTRS = frozenset({"__struct_fields__", "__dataclass_fields__", "_fields", "__annotations__"})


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
            return True, "msgspec.Struct(array_like=True)" if is_array else "msgspec.Struct"
        if tail in ("NamedTuple", "TypedDict"):
            return True, tail
    return False, ""


def _imported_schema_refl_names(decl: DeclSkeleton, scope: ScopeBodyFacts) -> tuple[set[str], set[str]]:
    """Return (bare_call_aliases, module_aliases) imported from dataclasses/msgspec/typing."""
    bare: set[str] = set()
    mods: set[str] = set()
    for imp in (*decl.imports, *scope.local_imports):
        if imp.kind == "import":
            if imp.module in _SCHEMA_REFL_CALL_MODULES or imp.module.startswith("msgspec."):
                mods.add(imp.alias)
        elif imp.kind == "from":
            if imp.module in _SCHEMA_REFL_CALL_MODULES or imp.module.startswith("msgspec."):
                if imp.name in _SCHEMA_REFL_CALL_TAILS:
                    bare.add(imp.alias)
                elif imp.name == "structs" and imp.module == "msgspec":
                    mods.add(imp.alias)
    return bare, mods


class SymbolLookupError(KeyError):
    """The requested symbol does not exist in the selected snapshot."""


_COMMON_BUILTIN_ATTRS = frozenset(
    {
        "get", "set", "pop", "items", "keys", "values", "update", "append", "extend",
        "copy", "clear", "split", "join", "strip", "replace", "format", "startswith",
        "endswith", "lower", "upper", "encode", "decode", "read", "write", "close",
        "tensor", "zeros", "ones", "empty", "randn", "rand", "cat", "stack", "view",
        "reshape", "permute", "transpose", "contiguous", "clone", "detach", "to",
        "cpu", "cuda", "item", "tolist", "numpy", "size", "shape", "stride", "dim",
        "numel", "squeeze", "unsqueeze", "clamp", "sum", "mean", "max", "min", "zero_",
        "fill_", "copy_", "add", "sub", "mul", "div", "debug", "info", "warning", "error",
        "run", "__post_init__", "__repr__", "__str__", "__eq__", "__hash__", "__len__",
        "__iter__", "__enter__", "__exit__",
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


def _resolve_relative_module(cur_mod: str, is_pkg_init: bool, rel_mod: str, level: int) -> str:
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


@dataclass(frozen=True)
class ClassNode:
    class_id: str  # "path::ClassName"
    path: str
    decl: ClassDecl


@dataclass(frozen=True)
class FuncNode:
    func_id: str  # "path::func_name"
    path: str
    decl: FuncDecl


class SnapshotGraph:
    """Phase 1 whole-snapshot skeleton graph with demand-driven Phase 2 body resolution."""

    def __init__(self, snapshot: SourceSnapshot, adapter: RepoConventions | None = None) -> None:
        t0 = time.monotonic()
        self.snapshot = snapshot
        self.adapter: RepoConventions = adapter if adapter is not None else GenericAdapter()
        all_paths = set(snapshot.path_to_sha.keys())
        self.source_roots = _detect_source_roots(all_paths)

        self.path_to_mod: dict[str, str] = {}
        self.mod_to_path: dict[str, str] = {}
        self.classes: dict[str, ClassNode] = {}
        self.functions: dict[str, FuncNode] = {}
        # Conditional dual bindings: (path, local_name) -> list of ClassNode/FuncNode
        self.local_defs: dict[tuple[str, str], list[str]] = defaultdict(list)
        # Name index for fast Phase 1 lookups
        self.class_by_short_name: dict[str, list[str]] = defaultdict(list)
        # Imports index: (path, alias) -> list[ImportFact]
        self.imports_by_alias: dict[tuple[str, str], list[ImportFact]] = defaultdict(list)
        self.star_imports_by_path: dict[str, list[ImportFact]] = defaultdict(list)
        self.aliases_by_name: dict[tuple[str, str], list[str]] = defaultdict(list)
        # Reverse indices built from Phase 1 DeclSkeleton only
        self.reverse_module_importers: dict[str, set[str]] = defaultdict(set)
        self.reverse_subclasses_direct: dict[str, set[str]] = defaultdict(set)
        self.direct_bases: dict[str, list[str]] = {}
        self.unresolved_bases: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self.mixin_hosts: dict[str, set[str]] = defaultdict(set)
        self.submod_holders: dict[str, set[tuple[str, str, str, int, bool]]] = defaultdict(set)
        # target_class_id -> {(holder_path, holder_cls, attr_name, lineno, is_container)}
        self.rebind_targets: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
        # (class_id, method_name) -> [(target_chain, lineno)]
        self.token_to_paths: dict[str, set[str]] = defaultdict(set)
        self._mro_cache: dict[str, tuple[str, ...]] = {}
        self._export_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        self._rev_compose_cache: dict[str, set[str]] | None = None
        self._dynamic_all_touched: set[tuple[str, str]] = set()

        self._build_phase1()

        self.arch_to_entries: dict[str, list[RegistryEntry]] = {}
        self.class_to_entries: dict[str, list[RegistryEntry]] = {}
        self.registry_unresolved: list[UnresolvedItem] = []
        (
            self.arch_to_entries,
            self.class_to_entries,
            self.registry_unresolved,
        ) = self.adapter.discover_model_registry(self)

        self.phase1_ms = round((time.monotonic() - t0) * 1000.0, 2)

    def _build_phase1(self) -> None:
        # Pass 1: modules, definitions, imports, aliases, token index
        for rel_path in self.snapshot.path_to_sha:
            mod = _path_to_module(rel_path, self.source_roots)
            self.path_to_mod[rel_path] = mod
            # Prefer non-test / primary path if duplicate module names occur
            if mod not in self.mod_to_path or (
                self.mod_to_path[mod].startswith("test/") and not rel_path.startswith("test/")
            ):
                self.mod_to_path[mod] = rel_path

            decl = self.snapshot.get_decl(rel_path)
            for tok in self.snapshot.get_tokens(rel_path):
                self.token_to_paths[tok].add(rel_path)

            if decl.parse_error:
                continue

            is_pkg = rel_path.endswith("/__init__.py")
            for imp in decl.imports:
                if imp.kind == "star":
                    self.star_imports_by_path[rel_path].append(imp)
                    tmod = _resolve_relative_module(mod, is_pkg, imp.module, imp.level)
                    if tmod:
                        self.reverse_module_importers[tmod].add(rel_path)
                else:
                    self.imports_by_alias[(rel_path, imp.alias)].append(imp)
                    tmod = _resolve_relative_module(mod, is_pkg, imp.module, imp.level)
                    if tmod:
                        self.reverse_module_importers[tmod].add(rel_path)
                        if imp.kind == "from":
                            self.reverse_module_importers[f"{tmod}.{imp.name}"].add(rel_path)

            for al in decl.top_aliases:
                self.aliases_by_name[(rel_path, al.target_name)].append(al.source_expr)

            for fn in decl.functions:
                fid = f"{rel_path}::{fn.name}"
                self.functions[fid] = FuncNode(fid, rel_path, fn)
                if fid not in self.local_defs[(rel_path, fn.name)]:
                    self.local_defs[(rel_path, fn.name)].append(fid)

            for cls in decl.classes:
                cid = f"{rel_path}::{cls.name}"
                # If conditional dual definition (e.g. real import vs empty stub), keep richest ClassDecl
                if cid not in self.classes or len(cls.methods) > len(self.classes[cid].decl.methods):
                    self.classes[cid] = ClassNode(cid, rel_path, cls)
                if cid not in self.local_defs[(rel_path, cls.name)]:
                    self.local_defs[(rel_path, cls.name)].append(cid)
                if cid not in self.class_by_short_name[cls.name]:
                    self.class_by_short_name[cls.name].append(cid)
                for rb in cls.init_rebinds:
                    self.rebind_targets[(cid, rb.attr_name)].append((rb.target_chain, rb.lineno))

        # Pass 2: resolve class bases, Mixin hosts, and __init__ submodule bindings
        for cid, cnode in self.classes.items():
            resolved_bases: list[str] = []
            for bref in cnode.decl.bases:
                if not bref.is_static:
                    self.unresolved_bases[cid].append((bref.expr, cnode.decl.lineno))
                    continue
                targets = self.resolve_name_in_module(cnode.path, bref.expr)
                # Filter to class IDs (avoid self-inheritance from conditional import/stub union!)
                cls_targets = [t for t in targets if t in self.classes and t != cid]
                for bt in cls_targets:
                    if bt not in resolved_bases:
                        resolved_bases.append(bt)
                        self.reverse_subclasses_direct[bt].add(cid)
            self.direct_bases[cid] = resolved_bases

            # Submodule bindings on this class
            for sb in cnode.decl.init_submodules:
                targets = self.resolve_name_in_module(cnode.path, sb.rhs_expr)
                for tc in targets:
                    if tc in self.classes:
                        self.submod_holders[tc].add((cnode.path, cnode.decl.name, sb.attr_name, sb.lineno, sb.is_container))

        # Pass 3: compute Mixin -> concrete host class mapping
        for cid, bases in self.direct_bases.items():
            if len(bases) >= 2:
                mro = self.get_mro(cid)
                for anc in mro[1:]:
                    anc_node = self.classes.get(anc)
                    if anc_node and not self.direct_bases.get(anc):
                        self.mixin_hosts[anc].add(cid)

    def _module_exports(self, rel_path: str, name: str, visited: set[tuple[str, str]]) -> tuple[str, ...]:
        key = (rel_path, name)
        if key in self._export_cache:
            return self._export_cache[key]
        if key in visited:
            return ()
        visited.add(key)

        results: list[str] = []
        decl = self.snapshot.get_decl(rel_path)

        # 1. Local class/function defs
        for sym_id in self.local_defs.get((rel_path, name), ()):
            if sym_id not in results:
                results.append(sym_id)

        # 2. Local aliases (e.g., Qwen3MLP = Qwen2MLP)
        for src_expr in self.aliases_by_name.get((rel_path, name), ()):
            for sym_id in self.resolve_name_in_module(rel_path, src_expr, _visited=visited):
                if sym_id not in results:
                    results.append(sym_id)

        # 3. Direct imports (union across conditional branches!)
        cur_mod = self.path_to_mod.get(rel_path, "")
        is_pkg = rel_path.endswith("/__init__.py")
        for imp in self.imports_by_alias.get((rel_path, name), ()):
            tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
            if imp.kind == "from":
                target_path = self.mod_to_path.get(tmod)
                if target_path:
                    for sym_id in self._module_exports(target_path, imp.name, visited):
                        if sym_id not in results:
                            results.append(sym_id)
                # Could also be importing a submodule: `from pkg import submod`
                sub_path = self.mod_to_path.get(f"{tmod}.{imp.name}" if tmod else imp.name)
                if sub_path:
                    mod_sym = f"{sub_path}::__module__"
                    if mod_sym not in results:
                        results.append(mod_sym)
            elif imp.kind == "import":
                target_path = self.mod_to_path.get(tmod)
                if target_path:
                    mod_sym = f"{target_path}::__module__"
                    if mod_sym not in results:
                        results.append(mod_sym)

        # 4. Intra-repo star imports (`from pkg import *`)
        if not results and rel_path in self.star_imports_by_path:
            for imp in self.star_imports_by_path[rel_path]:
                tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
                target_path = self.mod_to_path.get(tmod)
                if not target_path:
                    continue
                tdecl = self.snapshot.get_decl(target_path)
                if tdecl.static_all is not None and name not in tdecl.static_all:
                    continue
                if tdecl.has_dynamic_all:
                    self._dynamic_all_touched.add((target_path, name))
                for sym_id in self._module_exports(target_path, name, visited):
                    if sym_id not in results:
                        results.append(sym_id)

        out = tuple(results)
        self._export_cache[key] = out
        return out

    def resolve_name_in_module(
        self,
        rel_path: str,
        expr: str,
        extra_imports: tuple[ImportFact, ...] = (),
        local_aliases: dict[str, str] | None = None,
        _visited: set[tuple[str, str]] | None = None,
    ) -> tuple[str, ...]:
        """Resolve a dotted symbol expression (e.g. `Qwen2Model`, `mod.Cls`) in `rel_path`."""
        visited = _visited if _visited is not None else set()
        if not expr:
            return ()
        parts = expr.split(".")
        head = parts[0]

        # Check scope-local aliases first (e.g. `_TM, _MI = mod.A, mod.B`)
        if local_aliases and head in local_aliases:
            rewritten = local_aliases[head] + ("." + ".".join(parts[1:]) if len(parts) > 1 else "")
            if rewritten != expr:
                return self.resolve_name_in_module(rel_path, rewritten, extra_imports, None, visited)

        # Check scope-local imports first (lazy imports inside functions)
        cur_mod = self.path_to_mod.get(rel_path, "")
        is_pkg = rel_path.endswith("/__init__.py")
        local_hits: list[str] = []
        for imp in extra_imports:
            if imp.kind != "star" and imp.alias == head:
                tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
                if imp.kind == "from":
                    tpath = self.mod_to_path.get(tmod)
                    if tpath:
                        if len(parts) == 1:
                            local_hits.extend(self._module_exports(tpath, imp.name, visited))
                        else:
                            # `from pkg import submod; submod.Cls`
                            sub_path = self.mod_to_path.get(f"{tmod}.{imp.name}" if tmod else imp.name)
                            if sub_path and len(parts) == 2:
                                local_hits.extend(self._module_exports(sub_path, parts[1], visited))
                    else:
                        sub_path = self.mod_to_path.get(f"{tmod}.{imp.name}" if tmod else imp.name)
                        if sub_path and len(parts) == 2:
                            local_hits.extend(self._module_exports(sub_path, parts[1], visited))
                elif imp.kind == "import":
                    full_mod = ".".join([imp.module, *parts[1:-1]]) if len(parts) > 1 else imp.module
                    tpath = self.mod_to_path.get(full_mod)
                    if tpath and len(parts) >= 2:
                        local_hits.extend(self._module_exports(tpath, parts[-1], visited))
        if local_hits:
            return tuple(dict.fromkeys(local_hits))

        # Single identifier in module scope
        if len(parts) == 1:
            return self._module_exports(rel_path, head, visited)

        # Dotted expression: `mod_alias.Symbol` or `pkg.mod.Symbol`
        out: list[str] = []
        for imp in self.imports_by_alias.get((rel_path, head), ()):
            tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
            if imp.kind == "import":
                # `import a.b as ab` -> ab.Sym OR `import a.b` -> a.b.Sym
                base_mod = tmod if imp.alias != imp.name.split(".")[0] else head
                cand_mod = ".".join([base_mod, *parts[1:-1]])
                tpath = self.mod_to_path.get(cand_mod)
                if tpath:
                    out.extend(self._module_exports(tpath, parts[-1], visited))
            elif imp.kind == "from":
                sub_mod = f"{tmod}.{imp.name}" if tmod else imp.name
                cand_mod = ".".join([sub_mod, *parts[1:-1]])
                tpath = self.mod_to_path.get(cand_mod)
                if tpath:
                    out.extend(self._module_exports(tpath, parts[-1], visited))
        return tuple(dict.fromkeys(out))

    def get_mro(self, class_id: str, _stack: set[str] | None = None) -> tuple[str, ...]:
        if class_id in self._mro_cache:
            return self._mro_cache[class_id]
        stack = _stack if _stack is not None else set()
        if class_id in stack or class_id not in self.classes:
            return (class_id,)
        stack.add(class_id)
        bases = [b for b in self.direct_bases.get(class_id, ()) if b not in stack]
        if not bases:
            mro = (class_id,)
        else:
            parent_mros = [list(self.get_mro(b, stack)) for b in bases]
            merged = _c3_merge([*parent_mros, list(bases)])
            if merged is None:
                # Fallback to DFS preorder if C3 fails
                seen: list[str] = []
                for pm in parent_mros:
                    for x in pm:
                        if x not in seen:
                            seen.append(x)
                mro = (class_id, *seen)
            else:
                mro = (class_id, *merged)
        stack.discard(class_id)
        self._mro_cache[class_id] = mro
        return mro

    def get_transitive_subclasses(self, class_id: str) -> set[str]:
        seen: set[str] = set()
        q: deque[str] = deque(self.reverse_subclasses_direct.get(class_id, ()))
        while q:
            cur = q.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            for nxt in self.reverse_subclasses_direct.get(cur, ()):
                if nxt not in seen:
                    q.append(nxt)
        return seen

    def class_defines_method(self, class_id: str, method_name: str) -> MethodDecl | None:
        cnode = self.classes.get(class_id)
        if not cnode:
            return None
        for m in cnode.decl.methods:
            if m.symbol_key == method_name or m.name == method_name:
                return m
        return None

    def resolve_target_spec(self, symbol_spec: str) -> TargetInfo:
        """Parse `<path_or_module>::<QualName>` into a concrete TargetInfo."""
        if "::" not in symbol_spec:
            raise ValueError(f"Symbol must be formatted as `<path_or_module>::<QualName>`, got: {symbol_spec}")
        lhs, rhs = symbol_spec.split("::", 1)
        lhs = lhs.strip().lstrip("./")
        rhs = rhs.strip()

        if lhs in self.snapshot.path_to_sha:
            rel_path = lhs
        elif lhs in self.mod_to_path:
            rel_path = self.mod_to_path[lhs]
        else:
            raise SymbolLookupError(f"Module/path not found in snapshot: {lhs}")

        # Resolve `Class.method` or `Class.prop#fget` or `Class` or `func`
        if "." in rhs:
            cls_name, member = rhs.split(".", 1)
            cid = f"{rel_path}::{cls_name}"
            if cid not in self.classes:
                raise SymbolLookupError(f"Class not found: {cid}")
            cnode = self.classes[cid]
            mdecl = self.class_defines_method(cid, member)
            if mdecl:
                mro_names = tuple(x.split("::", 1)[1] for x in self.get_mro(cid))
                return TargetInfo(
                    symbol=f"{rel_path}::{cls_name}.{mdecl.symbol_key}",
                    path=rel_path,
                    line=mdecl.start_lineno,
                    end_line=mdecl.end_lineno,
                    granularity="method",
                    mro=mro_names,
                )
            for cattr in cnode.decl.class_attrs:
                if cattr.name == member:
                    return TargetInfo(
                        symbol=f"{rel_path}::{cls_name}.{cattr.name}",
                        path=rel_path,
                        line=cattr.lineno,
                        end_line=cattr.end_lineno,
                        granularity="class_attr",
                    )
            raise SymbolLookupError(f"Member `{member}` not found on `{cid}`")

        # Class or top-level function or alias
        cid = f"{rel_path}::{rhs}"
        if cid in self.classes:
            cnode = self.classes[cid]
            mro_names = tuple(x.split("::", 1)[1] for x in self.get_mro(cid))
            return TargetInfo(
                symbol=cid,
                path=rel_path,
                line=cnode.decl.start_lineno,
                end_line=cnode.decl.end_lineno,
                granularity="class",
                mro=mro_names,
            )
        if cid in self.functions:
            fnode = self.functions[cid]
            return TargetInfo(
                symbol=cid,
                path=rel_path,
                line=fnode.decl.start_lineno,
                end_line=fnode.decl.end_lineno,
                granularity="function",
            )
        # Check top-level alias (e.g. `MiniMaxSparseAttnBackend`)
        resolved = self.resolve_name_in_module(rel_path, rhs)
        if resolved:
            first = resolved[0]
            if first in self.classes:
                cnode = self.classes[first]
                mro_names = tuple(x.split("::", 1)[1] for x in self.get_mro(first))
                return TargetInfo(
                    symbol=first,
                    path=cnode.path,
                    line=cnode.decl.start_lineno,
                    end_line=cnode.decl.end_lineno,
                    granularity="class",
                    mro=mro_names,
                )
        candidates = sorted({
            f"{rel_path}::{cls.name}.{method.symbol_key}"
            for cls in self.snapshot.get_decl(rel_path).classes
            for method in cls.methods
            if method.name == rhs or method.symbol_key == rhs
        })
        message = f"Symbol `{rhs}` not found in `{rel_path}`"
        if candidates:
            message += ". Local methods for --symbol: " + ", ".join(candidates)
        raise SymbolLookupError(message)

    def _collect_aliases_of_symbol(self, canonical_id: str) -> list[tuple[str, str, int]]:
        """Return [(path, alias_name, lineno)] for all module-level aliases resolving to canonical_id."""
        hits: list[tuple[str, str, int]] = []
        for (p, alias_name), _ in self.aliases_by_name.items():
            decl = self.snapshot.get_decl(p)
            for al in decl.top_aliases:
                if al.target_name != alias_name:
                    continue
                res = self.resolve_name_in_module(p, al.source_expr)
                if canonical_id in res and f"{p}::{alias_name}" != canonical_id:
                    hits.append((p, alias_name, al.lineno))
        return hits

    def _reverse_importers_closure(self, paths: set[str], max_depth: int = 2) -> set[str]:
        """All files that import (directly or via re-export) any module in `paths`."""
        out: set[str] = set(paths)
        frontier = set(paths)
        for _ in range(max_depth):
            nxt: set[str] = set()
            for p in frontier:
                mod = self.path_to_mod.get(p)
                if not mod:
                    continue
                for imp_p in self.reverse_module_importers.get(mod, ()):
                    if imp_p not in out:
                        out.add(imp_p)
                        nxt.add(imp_p)
                # Also check parent package re-exports (e.g., minimax_sparse/__init__.py)
                if "." in mod:
                    pkg_mod = mod.rsplit(".", 1)[0]
                    pkg_path = self.mod_to_path.get(pkg_mod)
                    if pkg_path and pkg_path not in out:
                        out.add(pkg_path)
                        nxt.add(pkg_path)
            frontier = nxt
            if not frontier:
                break
        return out

    def _sound_candidate_files(
        self,
        target: TargetInfo,
        closure_classes: set[str],
        alias_names: set[str],
        exhaustive: bool,
    ) -> set[str]:
        """Compute the sound candidate file set for Phase 2 BodyFacts loading."""
        if exhaustive:
            return set(self.snapshot.path_to_sha.keys())

        cands: set[str] = {target.path}
        base_paths: set[str] = {target.path}

        # 1. All files defining classes in Closure(TargetCls) + their aliases + Mixin hosts
        for cid in closure_classes:
            cpath = cid.split("::", 1)[0]
            cands.add(cpath)
            base_paths.add(cpath)
            for holder_p, _, _, _, _ in self.submod_holders.get(cid, ()):
                cands.add(holder_p)
                base_paths.add(holder_p)
            for host_cid in self.mixin_hosts.get(cid, ()):
                hp = host_cid.split("::", 1)[0]
                cands.add(hp)
                base_paths.add(hp)
            # If cid is a concrete host class, include all its Mixin files
            for anc in self.get_mro(cid)[1:]:
                ap = anc.split("::", 1)[0]
                cands.add(ap)
                base_paths.add(ap)

        # 2. All files importing any module in base_paths (up to 2-hop re-export)
        cands.update(self._reverse_importers_closure(base_paths, max_depth=2))

        # 3. Token frontier for class names, alias names, and non-ubiquitous method/function names
        tok_seeds: set[str] = set(alias_names)
        for cid in closure_classes:
            tok_seeds.add(cid.split("::", 1)[1])
        sym_tail = target.symbol.split("::", 1)[1]
        if target.granularity == "function":
            tok_seeds.add(sym_tail)
        elif target.granularity == "method":
            mname = sym_tail.split(".", 1)[1].split("#", 1)[0]
            if mname not in ("__init__", "forward", "__call__") and mname not in _COMMON_BUILTIN_ATTRS:
                tok_seeds.add(mname)
        elif target.granularity == "class":
            tok_seeds.add(sym_tail)
        elif target.granularity == "class_attr":
            aname = sym_tail.split(".", 1)[1]
            if aname not in _COMMON_BUILTIN_ATTRS:
                tok_seeds.add(aname)

        for tok in tok_seeds:
            cands.update(self.token_to_paths.get(tok, ()))

        # 4. If any candidate `conftest.py` defines `@pytest.fixture` functions, include test files under
        #    that conftest directory mentioning those fixture names (guarantees fixture parity with exhaustive).
        extra_fix_cands: set[str] = set()
        for cp in list(cands):
            if PurePosixPath(cp).name != "conftest.py":
                continue
            cdir = PurePosixPath(cp).parent.as_posix()
            cdir_prefix = "" if cdir == "." else cdir + "/"
            cdecl = self.snapshot.get_decl(cp)
            for fn in cdecl.functions:
                if not fn.is_fixture:
                    continue
                for tp in self.token_to_paths.get(fn.name, ()):
                    if (not cdir_prefix or tp.startswith(cdir_prefix)) and self._is_test_path(tp) is not None:
                        extra_fix_cands.add(tp)
        cands.update(extra_fix_cands)

        return cands

    def classify_schema_class(self, cls_id: str) -> tuple[bool, str]:
        """Classify a class as a schema/struct type across its MRO.

        `@dataclass` applies only when decorated on the class itself; inheritance propagates
        `msgspec.Struct` (including `array_like` unless explicitly overridden), `NamedTuple`,
        and `TypedDict` from MRO ancestors.
        """
        cnode = self.classes.get(cls_id)
        if cnode is None:
            return False, ""
        direct_ok, direct_kind = is_schema_class(cnode.decl)
        if direct_ok and direct_kind == "@dataclass":
            return True, direct_kind

        # Walk MRO from concrete class to ancestors so child `array_like=False` overrides parent.
        array_like_override: bool | None = None
        for k, v in cnode.decl.keywords:
            if k == "array_like" and v in ("True", "False"):
                array_like_override = v == "True"

        if direct_ok:
            return True, direct_kind

        for anc_id in self.get_mro(cls_id)[1:]:
            anc = self.classes.get(anc_id)
            if anc is None:
                continue
            if array_like_override is None:
                for k, v in anc.decl.keywords:
                    if k == "array_like" and v in ("True", "False"):
                        array_like_override = v == "True"
            ok, kind = is_schema_class(anc.decl)
            if not ok or kind == "@dataclass":
                continue
            if kind.startswith("msgspec.Struct"):
                is_arr = array_like_override if array_like_override is not None else ("array_like=True" in kind)
                return True, "msgspec.Struct(array_like=True)" if is_arr else "msgspec.Struct"
            return True, kind
        return False, ""

    def _is_test_path(self, rel_path: str) -> str | None:
        return self.adapter.classify_test_subsystem(rel_path)

    def _collect_fixtures_for_test_file(
        self,
        rel_path: str,
        bodies: dict[str, BodyFacts],
        active_classes: set[str],
        target_func_id: str | None,
    ) -> dict[str, tuple[list[str], bool, str, int]]:
        """Map fixture_name -> (bound_class_ids, calls_or_constructs_target, def_path, def_line)."""
        fixture_files: list[str] = [rel_path]
        cur_dir = PurePosixPath(rel_path).parent
        while True:
            cf = (cur_dir / "conftest.py").as_posix() if cur_dir.as_posix() != "." else "conftest.py"
            if cf != rel_path and cf in self.snapshot.path_to_sha:
                fixture_files.append(cf)
            if cur_dir == cur_dir.parent:
                break
            cur_dir = cur_dir.parent

        out: dict[str, tuple[list[str], bool, str, int]] = {}
        for fpath in fixture_files:
            fdecl = self.snapshot.get_decl(fpath)
            fix_fns = [fn for fn in fdecl.functions if fn.is_fixture]
            if not fix_fns:
                continue
            bf = bodies.get(fpath)
            if bf is None:
                bf = self.snapshot.get_bodies({fpath}).get(fpath)
                if bf is not None:
                    bodies[fpath] = bf
            if not bf:
                continue
            for fn in fix_fns:
                if fn.name in out:
                    continue
                sc = self._find_scope(bf, None, fn.name)
                if not sc:
                    continue
                loc_aliases = {lt.var_name: lt.type_expr for lt in sc.local_types if lt.origin == "alias"}
                bound_cids: list[str] = []
                hits_target = False
                for lt in sc.local_types:
                    if lt.origin in ("ctor", "new", "annotation", "mock_spec"):
                        for cid in self.resolve_name_in_module(fpath, lt.type_expr, sc.local_imports, loc_aliases):
                            if cid in self.classes and cid not in bound_cids:
                                bound_cids.append(cid)
                for cf_call in sc.calls:
                    if cf_call.callee_kind == "name":
                        res = self._resolve_body_name(fpath, cf_call.target_name, sc, cf_call.lineno, loc_aliases)
                        if target_func_id and target_func_id in res:
                            hits_target = True
                        for r in res:
                            if r in self.classes and r not in bound_cids:
                                bound_cids.append(r)
                            if r in active_classes:
                                hits_target = True
                    elif cf_call.callee_kind == "attr":
                        if cf_call.attr_name == "__new__" and cf_call.arg_names:
                            a0 = self._resolve_body_name(fpath, cf_call.arg_names[0], sc, cf_call.lineno, loc_aliases)
                            for r in a0:
                                if r in self.classes and r not in bound_cids:
                                    bound_cids.append(r)
                                if r in active_classes:
                                    hits_target = True
                        else:
                            res = self._resolve_body_name(fpath, cf_call.target_name, sc, cf_call.lineno, loc_aliases)
                            if target_func_id and target_func_id in res:
                                hits_target = True
                            for r in res:
                                if r in self.classes and r not in bound_cids:
                                    bound_cids.append(r)
                                if r in active_classes:
                                    hits_target = True
                if bound_cids or hits_target:
                    out[fn.name] = (bound_cids, hits_target, fpath, fn.lineno)
        return out

    def _resolve_body_name(
        self,
        path: str,
        expr: str,
        scope: ScopeBodyFacts,
        lineno: int,
        aliases: dict[str, str] | None = None,
    ) -> tuple[str, ...]:
        """Resolve a call or reference without treating local bindings as module imports."""
        head = expr.partition(".")[0]
        if head in scope.shadowed_names:
            # Function locals bind throughout the function. Class bodies instead
            # evaluate a right-hand side before installing its name in the namespace.
            if scope.owner_func:
                return ()
            owner = self.classes.get(f"{path}::{scope.owner_class}")
            if owner and any(a.name == head and a.end_lineno < lineno for a in owner.decl.class_attrs):
                return ()
        return self.resolve_name_in_module(path, expr, scope.local_imports, aliases)

    def _resolve_scope_local_type(
        self,
        rel_path: str,
        scope: ScopeBodyFacts,
        receiver: str,
        owner_cls_id: str | None,
        fixture_types: dict[str, tuple[list[str], bool, str, int]] | None = None,
        *,
        lineno: int = 0,
    ) -> list[tuple[str, str]]:
        """Resolve `receiver` in `scope` to [(class_id, origin)] where origin != 'unknown'.

        Origins: 'self', 'annotation', 'ctor', 'new', 'isinstance', 'self_attr', 'mock_spec'.
        """
        if receiver == "self" and owner_cls_id:
            # Priority: explicit `self: Host` annotation > owner class
            ann_hits: list[tuple[str, str]] = []
            for lt in scope.local_types:
                if lt.var_name == "self" and lt.origin == "annotation":
                    for cid in self.resolve_name_in_module(rel_path, lt.type_expr, scope.local_imports):
                        if cid in self.classes:
                            ann_hits.append((cid, "self_annotation"))
            if ann_hits:
                return ann_hits
            return [(owner_cls_id, "self")]

        if receiver == "cls" and owner_cls_id:
            # Explicit annotation, local rebinding (`cls = Other`), or nested parameter shadowing takes priority.
            cls_hints = [lt for lt in scope.local_types if lt.var_name == "cls" and lt.origin != "alias"]
            if cls_hints:
                ann_hits: list[tuple[str, str]] = []
                for lt in cls_hints:
                    if lt.origin == "shadowed":
                        return []
                    if lt.type_expr:
                        for cid in self.resolve_name_in_module(rel_path, lt.type_expr, scope.local_imports):
                            if cid in self.classes:
                                ann_hits.append((cid, f"cls_{lt.origin}"))
                if ann_hits:
                    return list(dict.fromkeys(ann_hits))
                if any(lt.origin == "rebind" for lt in cls_hints):
                    return []
            owner_node = self.classes.get(owner_cls_id)
            if owner_node and scope.owner_func:
                top_fn = scope.owner_func.split(".", 1)[0]
                mdecl = next(
                    (m for m in owner_node.decl.methods if m.symbol_key == top_fn or m.name == top_fn),
                    None,
                )
                if mdecl is not None and mdecl.is_classmethod:
                    return [(owner_cls_id, "cls")]

        # Build local alias map from scope tuple-unpacking aliases
        loc_aliases = {lt.var_name: lt.type_expr for lt in scope.local_types if lt.origin == "alias"}

        # Check `self.<attr>` submodule bindings from owner class `__init__` / `setUp`
        if receiver.startswith("self.") and owner_cls_id and owner_cls_id in self.classes:
            attr = receiver[len("self.") :]
            out: list[tuple[str, str]] = []
            for anc in self.get_mro(owner_cls_id):
                anode = self.classes.get(anc)
                if not anode:
                    continue
                for sb in anode.decl.init_submodules:
                    if sb.attr_name == attr:
                        for cid in self.resolve_name_in_module(anode.path, sb.rhs_expr):
                            if cid in self.classes:
                                out.append((cid, "self_attr"))
            for lt in scope.local_types:
                if lt.var_name == receiver and lt.origin not in ("alias", "container_iter"):
                    for cid in self.resolve_name_in_module(rel_path, lt.type_expr, scope.local_imports, loc_aliases):
                        if cid in self.classes:
                            out.append((cid, lt.origin))
            if out:
                return list(dict.fromkeys(out))

        # Check local variable type hints (annotation / ctor / new / isinstance / mock_spec / container_iter)
        out2: list[tuple[str, str]] = []
        for lt in scope.local_types:
            if lt.var_name == receiver and lt.origin != "alias":
                if lt.origin == "container_iter" and lt.type_expr.startswith("self.") and owner_cls_id:
                    for cid, _ in self._resolve_scope_local_type(
                        rel_path, scope, lt.type_expr, owner_cls_id, fixture_types, lineno=lineno
                    ):
                        out2.append((cid, "container_iter"))
                    continue
                for cid in self.resolve_name_in_module(rel_path, lt.type_expr, scope.local_imports, loc_aliases):
                    if cid in self.classes:
                        out2.append((cid, lt.origin))
        if out2:
            return list(dict.fromkeys(out2))

        # Check `@pytest.fixture` parameter injection in test scopes
        if fixture_types and receiver in fixture_types and receiver in scope.fixture_params:
            cids, _, _, _ = fixture_types[receiver]
            if cids:
                return [(cid, "fixture") for cid in cids]

        # Check if receiver is itself a class or module-level symbol (`Cls.method(self, ...)`)
        direct = self._resolve_body_name(rel_path, receiver, scope, lineno, loc_aliases)
        cls_direct = [(cid, "class_ref") for cid in direct if cid in self.classes]
        return cls_direct

    def _get_rev_compose(self) -> dict[str, set[str]]:
        if self._rev_compose_cache is not None:
            return self._rev_compose_cache
        rev_compose: dict[str, set[str]] = defaultdict(set)
        for target_cls, holders in self.submod_holders.items():
            for hp, hcls, _, _, _ in holders:
                rev_compose[target_cls].add(f"{hp}::{hcls}")
        for cid, cnode in self.classes.items():
            for m in cnode.decl.methods:
                if m.name == "__init__":
                    for _, def_expr in m.default_class_args:
                        for tc in self.resolve_name_in_module(cnode.path, def_expr):
                            if tc in self.classes:
                                rev_compose[tc].add(cid)
        self._rev_compose_cache = rev_compose
        return rev_compose

    def _rollup_entrypoints(
        self,
        seed_classes: set[str],
        blocked_default_arg_callers: set[str],
        max_hops: int = 4,
    ) -> tuple[dict[str, tuple[str, ...]], bool]:
        """Walk reverse composition/inheritance/registry edges from seed_classes to EntryClass names."""
        if not self.class_to_entries:
            return {}, False

        rev_compose = self._get_rev_compose()

        result: dict[str, tuple[str, ...]] = {}
        truncated_any = False

        for start in seed_classes:
            eps: list[str] = []
            visited: set[str] = {start}
            q: deque[tuple[str, int]] = deque([(start, 0)])
            while q:
                cur, depth = q.popleft()
                for entry in self.class_to_entries.get(cur, ()):
                    label = entry.arch_name
                    if entry.reg_path != cur.split("::", 1)[0]:
                        label = f"{entry.arch_name} ({PurePosixPath(entry.reg_path).name})"
                    elif len(self.arch_to_entries.get(entry.arch_name, ())) > 1:
                        label = f"{entry.arch_name} ({PurePosixPath(entry.reg_path).name})"
                    if label not in eps:
                        eps.append(label)
                if depth >= max_hops:
                    truncated_any = True
                    continue
                for nxt in rev_compose.get(cur, ()):
                    if nxt in blocked_default_arg_callers:
                        continue
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append((nxt, depth + 1))
                for sub in self.reverse_subclasses_direct.get(cur, ()):
                    if sub in blocked_default_arg_callers:
                        continue
                    if sub not in visited:
                        visited.add(sub)
                        q.append((sub, depth + 1))
            if eps:
                result[start] = tuple(eps)

        return result, truncated_any

    def analyze_symbol(
        self,
        symbol_spec: str,
        context: dict[str, str] | None = None,
        max_hops: int = 4,
        exhaustive: bool = False,
    ) -> ImpactReport:
        """Delegate reverse impact analysis for a single symbol to `hamlets.core.impact`."""
        from hamlets.core.impact import analyze_symbol_impact

        return analyze_symbol_impact(
            self,
            symbol_spec,
            context=context,
            max_hops=max_hops,
            exhaustive=exhaustive,
        )

    @staticmethod
    def _find_scope(body: BodyFacts | None, cls_name: str | None, func_key: str) -> ScopeBodyFacts | None:
        if not body:
            return None
        for sc in body.scopes:
            if sc.owner_class == cls_name and sc.owner_func == func_key:
                return sc
        return None

    def _next_method_provider(self, mro: tuple[str, ...], after_cls: str, method_name: str) -> str | None:
        if after_cls not in mro:
            return None
        idx = mro.index(after_cls)
        for anc in mro[idx + 1 :]:
            if self.class_defines_method(anc, method_name) is not None:
                return anc
        return None
