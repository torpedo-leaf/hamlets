"""Phase 1 whole-snapshot skeleton graph + Phase 2 on-demand semantic impact resolver.

Key invariants (locked by L2 Design Pre-mortem):
- Zero Tier-2 `N_unique <= 3` blind edge creation.
- Strict separation of relation kind vs confidence.
- Exact MRO for 0-arg and 2-arg `super(Anchor, self)`.
- Host-class Mixin MRO aggregation (`self: Host` annotation > TYPE_CHECKING > host MRO).
- `nn.Module` callable submodule (`self.submod(...)` -> `.forward`) & default kwarg override blocking.
- Sound candidate frontier with `exhaustive=True` parity testing support.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from hamlets.core.index import (
    BodyFacts,
    CallFact,
    CallSite,
    ClassAttrDecl,
    ClassDecl,
    DeclSkeleton,
    FuncDecl,
    GuardFrame,
    ImportFact,
    MethodDecl,
    ScopeBodyFacts,
)
from hamlets.core.snapshot import SourceSnapshot
from hamlets.schema import (
    EvidenceItem,
    GuardChainItem,
    ImpactReport,
    TargetInfo,
    TestHit,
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


if TYPE_CHECKING:
    from hamlets.adapters.sglang import RegistryEntry, SGLangAdapter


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

    def __init__(self, snapshot: SourceSnapshot, adapter: SGLangAdapter | None = None) -> None:
        t0 = time.monotonic()
        self.snapshot = snapshot
        self.adapter = adapter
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
        self._dynamic_all_touched: set[tuple[str, str]] = set()

        self._build_phase1()

        # Adapter model registry (optional)
        self.arch_to_entries: dict[str, list[RegistryEntry]] = {}
        self.class_to_entries: dict[str, list[RegistryEntry]] = {}
        self.registry_unresolved: list[UnresolvedItem] = []
        if adapter is not None:
            (
                self.arch_to_entries,
                self.class_to_entries,
                self.registry_unresolved,
            ) = adapter.discover_model_registry(self)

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
        if self.adapter is not None:
            return self.adapter.classify_test_subsystem(rel_path)
        p = PurePosixPath(rel_path)
        if p.parts and p.parts[0] == "test":
            return "test"
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            return "subpackage_test"
        if "tests" in p.parts:
            return "tests"
        return None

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
                if lt.var_name == receiver and lt.origin != "alias":
                    for cid in self.resolve_name_in_module(rel_path, lt.type_expr, scope.local_imports, loc_aliases):
                        if cid in self.classes:
                            out.append((cid, lt.origin))
            if out:
                return list(dict.fromkeys(out))

        # Check local variable type hints (annotation / ctor / new / isinstance / mock_spec)
        out2: list[tuple[str, str]] = []
        for lt in scope.local_types:
            if lt.var_name == receiver and lt.origin != "alias":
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

    def _rollup_entrypoints(
        self,
        seed_classes: set[str],
        blocked_default_arg_callers: set[str],
        max_hops: int = 4,
    ) -> tuple[dict[str, tuple[str, ...]], bool]:
        """Walk reverse composition/inheritance/registry edges from seed_classes to EntryClass names."""
        if not self.class_to_entries:
            return {}, False

        # Build reverse composition map from Phase 1 SubmoduleBind + default class args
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
        t0 = time.monotonic()
        ctx = context or {}
        target = self.resolve_target_spec(symbol_spec)
        self._dynamic_all_touched.clear()

        facts: list[EvidenceItem] = []
        excluded: list[EvidenceItem] = []
        inferred: list[EvidenceItem] = []
        guard_chains: list[GuardChainItem] = []
        unresolved: list[UnresolvedItem] = []
        direct_tests: list[TestHit] = []
        indirect_test_hubs: list[dict[str, Any]] = []
        test_subsystems_seen: set[tuple[str, int, str]] = set()

        target_cls_id: str | None = None
        target_method_name: str | None = None
        target_attr_name: str | None = None
        target_func_id: str | None = None

        if target.granularity == "method":
            cls_part, meth_part = target.symbol.split("::", 1)[1].split(".", 1)
            target_cls_id = f"{target.path}::{cls_part}"
            target_method_name = meth_part.split("#", 1)[0]
        elif target.granularity == "class_attr":
            cls_part, attr_part = target.symbol.split("::", 1)[1].split(".", 1)
            target_cls_id = f"{target.path}::{cls_part}"
            target_attr_name = attr_part
        elif target.granularity == "class":
            target_cls_id = target.symbol
        elif target.granularity == "function":
            target_func_id = target.symbol

        # Collect closure classes & aliases
        closure_classes: set[str] = set()
        alias_records: list[tuple[str, str, int]] = []
        alias_names: set[str] = set()

        if target_cls_id:
            closure_classes.add(target_cls_id)
            closure_classes.update(self.get_transitive_subclasses(target_cls_id))
            alias_records = self._collect_aliases_of_symbol(target_cls_id)
            for ap, aname, aline in alias_records:
                alias_names.add(aname)
                facts.append(
                    EvidenceItem(
                        path=ap,
                        line=aline,
                        symbol=aname,
                        relation="alias",
                        status="confirmed",
                        confidence="fact",
                        detail=f"alias of {target_cls_id.split('::', 1)[1]}",
                    )
                )
        elif target_func_id:
            alias_records = self._collect_aliases_of_symbol(target_func_id)
            for ap, aname, aline in alias_records:
                alias_names.add(aname)
                facts.append(
                    EvidenceItem(
                        path=ap,
                        line=aline,
                        symbol=aname,
                        relation="alias",
                        status="confirmed",
                        confidence="fact",
                        detail=f"alias of {target_func_id.split('::', 1)[1]}",
                    )
                )

        # Phase 2: demand-load BodyFacts ONLY for sound candidate files
        cand_files = self._sound_candidate_files(target, closure_classes, alias_names, exhaustive)
        bodies = self.snapshot.get_bodies(cand_files)

        # Track active vs excluded classes for method targets
        active_classes: set[str] = set()
        excluded_classes: set[str] = set()
        blocked_default_callers: set[str] = set()

        if target_cls_id and target_method_name:
            active_classes.add(target_cls_id)
            subclasses = sorted(self.get_transitive_subclasses(target_cls_id))
            # Classify every transitive subclass (direct overrides first, then non-overriding)
            direct_override_status: dict[str, str] = {}

            for sub_cid in subclasses:
                snode = self.classes[sub_cid]
                sub_test_sys = self._is_test_path(snode.path)
                if sub_test_sys is not None:
                    # Keep test doubles physically out of production Facts & Excluded Overrides!
                    excluded_classes.add(sub_cid)
                    tkey = (snode.path, snode.decl.lineno, snode.decl.name)
                    if tkey not in test_subsystems_seen:
                        test_subsystems_seen.add(tkey)
                        direct_tests.append(
                            TestHit(
                                path=snode.path,
                                line=snode.decl.lineno,
                                symbol=snode.decl.name,
                                relation="subclass_ref",
                                hops=1,
                                subsystem=sub_test_sys,
                                detail=f"test subclass of {target_cls_id.split('::', 1)[1]}",
                            )
                        )
                    direct_override_status[sub_cid] = "test_double"
                    continue
                # 1. Check __init__ instance method rebinding (`self.forward = self.thinker.forward`)
                rebinds = self.rebind_targets.get((sub_cid, target_method_name), [])
                if rebinds:
                    chain, rb_line = rebinds[0]
                    direct_override_status[sub_cid] = "rebinds_method"
                    excluded_classes.add(sub_cid)
                    excluded.append(
                        EvidenceItem(
                            path=snode.path,
                            line=rb_line,
                            symbol=f"{snode.decl.name}.{target_method_name}",
                            relation="rebinds_method",
                            status="excluded",
                            confidence="fact",
                            detail=f"instance attribute rebound to `{chain}` in __init__",
                        )
                    )
                    continue

                mdecl = self.class_defines_method(sub_cid, target_method_name)
                if not mdecl:
                    continue

                # Inspect BodyFacts of Sub.target_method
                sub_body = bodies.get(snode.path)
                scope = self._find_scope(sub_body, snode.decl.name, mdecl.symbol_key)
                mro = self.get_mro(sub_cid)
                calls_target_via_super = False
                skips_target_anchor: str | None = None
                super_line = mdecl.lineno

                if scope:
                    for sc in scope.super_calls:
                        if sc.method_name != target_method_name:
                            continue
                        super_line = sc.lineno
                        if sc.anchor_expr is None:
                            # 0-arg super(): next class in MRO defining target_method_name
                            next_provider = self._next_method_provider(mro, sub_cid, target_method_name)
                            if next_provider == target_cls_id:
                                calls_target_via_super = True
                        else:
                            # 2-arg super(Anchor, self).m(): search MRO strictly AFTER Anchor!
                            anchor_cids = self._resolve_body_name(snode.path, sc.anchor_expr, scope, sc.lineno)
                            matched_anchor = next((a for a in anchor_cids if a in mro), None)
                            if matched_anchor:
                                next_provider = self._next_method_provider(mro, matched_anchor, target_method_name)
                                if next_provider == target_cls_id:
                                    calls_target_via_super = True
                                else:
                                    skips_target_anchor = sc.anchor_expr

                    # Also check explicit Base.method(self, ...) call
                    if not calls_target_via_super:
                        for cf in scope.calls:
                            if cf.callee_kind == "attr" and cf.attr_name == target_method_name:
                                rtargets = self._resolve_body_name(snode.path, cf.receiver_expr, scope, cf.lineno)
                                if target_cls_id in rtargets:
                                    calls_target_via_super = True
                                    super_line = cf.lineno

                if calls_target_via_super:
                    direct_override_status[sub_cid] = "overrides_with_super"
                    active_classes.add(sub_cid)
                    facts.append(
                        EvidenceItem(
                            path=snode.path,
                            line=super_line,
                            symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                            relation="overrides_with_super",
                            status="confirmed",
                            confidence="fact",
                            detail=f"invokes super().{target_method_name}() -> {target_cls_id.split('::', 1)[1]}",
                        )
                    )
                elif skips_target_anchor is not None:
                    direct_override_status[sub_cid] = "overrides_skipping_target"
                    excluded_classes.add(sub_cid)
                    excluded.append(
                        EvidenceItem(
                            path=snode.path,
                            line=super_line,
                            symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                            relation="overrides_skipping_target",
                            status="excluded",
                            confidence="fact",
                            detail=f"2-arg super({skips_target_anchor}, self).{target_method_name}() skips {target_cls_id.split('::', 1)[1]}",
                        )
                    )
                else:
                    direct_override_status[sub_cid] = "overrides_without_super"
                    excluded_classes.add(sub_cid)
                    excluded.append(
                        EvidenceItem(
                            path=snode.path,
                            line=mdecl.start_lineno,
                            symbol=f"{snode.decl.name}.{mdecl.symbol_key}",
                            relation="overrides_without_super",
                            status="excluded",
                            confidence="fact",
                            detail=f"overrides `{target_method_name}` without calling {target_cls_id.split('::', 1)[1]}.{target_method_name}",
                        )
                    )

            # Second pass: classify subclasses that do NOT override target_method_name
            for sub_cid in subclasses:
                if sub_cid in direct_override_status:
                    continue
                snode = self.classes[sub_cid]
                mro = self.get_mro(sub_cid)
                # Walk ancestors strictly between sub_cid and target_cls_id
                blocked_by: str | None = None
                for anc in mro[1:]:
                    if anc == target_cls_id:
                        break
                    st = direct_override_status.get(anc)
                    if st in ("overrides_without_super", "overrides_skipping_target", "rebinds_method"):
                        blocked_by = anc
                        break
                if blocked_by:
                    excluded_classes.add(sub_cid)
                    excluded.append(
                        EvidenceItem(
                            path=snode.path,
                            line=snode.decl.lineno,
                            symbol=snode.decl.name,
                            relation="excluded_via_intermediate_override",
                            status="excluded",
                            confidence="fact",
                            detail=f"inherits `{target_method_name}` from {blocked_by.split('::', 1)[1]} (not {target_cls_id.split('::', 1)[1]})",
                        )
                    )
                else:
                    active_classes.add(sub_cid)
                    hop_n = mro.index(target_cls_id) if target_cls_id in mro else 1
                    facts.append(
                        EvidenceItem(
                            path=snode.path,
                            line=snode.decl.lineno,
                            symbol=snode.decl.name,
                            relation="inherits_unmodified",
                            status="confirmed",
                            confidence="fact",
                            hops=hop_n,
                            detail=f"inherits {target_cls_id.split('::', 1)[1]}.{target_method_name} unmodified ({hop_n}-hop MRO)",
                        )
                    )

        elif target_cls_id and target_attr_name:
            # Class-attribute target (e.g. `Glm5NextForConditionalGeneration.supports_...` or `CommonKVReceiver._lifecycle_lock`)
            active_classes.add(target_cls_id)
            for sub_cid in sorted(self.get_transitive_subclasses(target_cls_id)):
                snode = self.classes[sub_cid]
                sub_test_sys = self._is_test_path(snode.path)
                if sub_test_sys is not None:
                    tkey = (snode.path, snode.decl.lineno, snode.decl.name)
                    if tkey not in test_subsystems_seen:
                        test_subsystems_seen.add(tkey)
                        direct_tests.append(
                            TestHit(
                                path=snode.path,
                                line=snode.decl.lineno,
                                symbol=snode.decl.name,
                                relation="subclass_ref",
                                hops=1,
                                subsystem=sub_test_sys,
                                detail=f"test subclass of {target_cls_id.split('::', 1)[1]}",
                            )
                        )
                    continue
                active_classes.add(sub_cid)
                redecl = next((a for a in snode.decl.class_attrs if a.name == target_attr_name), None)
                if redecl:
                    facts.append(
                        EvidenceItem(
                            path=snode.path,
                            line=redecl.lineno,
                            symbol=f"{snode.decl.name}.{target_attr_name}",
                            relation="overrides_class_attr",
                            status="confirmed",
                            confidence="fact",
                            detail=f"redeclares `{target_attr_name} = {redecl.value_repr}`",
                        )
                    )
                else:
                    facts.append(
                        EvidenceItem(
                            path=snode.path,
                            line=snode.decl.lineno,
                            symbol=snode.decl.name,
                            relation="inherits_unmodified",
                            status="confirmed",
                            confidence="fact",
                            detail=f"subclass of {target_cls_id.split('::', 1)[1]} (inherits class attr unless vars()-checked)",
                        )
                    )

        elif target_cls_id:
            # Class target (e.g. `Qwen2DecoderLayer` or `Qwen2MLP`)
            active_classes.add(target_cls_id)
            for sub_cid in sorted(self.get_transitive_subclasses(target_cls_id)):
                snode = self.classes[sub_cid]
                sub_test_sys = self._is_test_path(snode.path)
                if sub_test_sys is not None:
                    tkey = (snode.path, snode.decl.lineno, snode.decl.name)
                    if tkey not in test_subsystems_seen:
                        test_subsystems_seen.add(tkey)
                        direct_tests.append(
                            TestHit(
                                path=snode.path,
                                line=snode.decl.lineno,
                                symbol=snode.decl.name,
                                relation="subclass_ref",
                                hops=1,
                                subsystem=sub_test_sys,
                                detail=f"test subclass of {target_cls_id.split('::', 1)[1]}",
                            )
                        )
                    continue
                active_classes.add(sub_cid)
                facts.append(
                    EvidenceItem(
                        path=snode.path,
                        line=snode.decl.lineno,
                        symbol=snode.decl.name,
                        relation="inherits_unmodified",
                        status="confirmed",
                        confidence="fact",
                        detail=f"subclass of {target_cls_id.split('::', 1)[1]}",
                    )
                )

            # Default class parameter references + explicit keyword override blocking
            # (e.g., Qwen2Model.__init__(..., decoder_layer_type=Qwen2DecoderLayer) overridden by Qwen3Model)
            default_param_hosts: dict[str, set[str]] = defaultdict(set)
            for cid, cnode in self.classes.items():
                for m in cnode.decl.methods:
                    if m.name != "__init__":
                        continue
                    for pname, pexpr in m.default_class_args:
                        res = self.resolve_name_in_module(cnode.path, pexpr)
                        if any(r in active_classes for r in res):
                            default_param_hosts[cid].add(pname)
                            facts.append(
                                EvidenceItem(
                                    path=cnode.path,
                                    line=m.lineno,
                                    symbol=f"{cnode.decl.name}.__init__",
                                    relation="default_param_ref",
                                    status="confirmed",
                                    confidence="fact",
                                    detail=f"default parameter `{pname}={pexpr}`",
                                )
                            )
            # Check subclasses of default_param_hosts for explicit keyword overrides
            for host_cid, param_names in default_param_hosts.items():
                for sub_cid in self.get_transitive_subclasses(host_cid):
                    snode = self.classes[sub_cid]
                    sbody = bodies.get(snode.path)
                    init_scope = self._find_scope(sbody, snode.decl.name, "__init__")
                    if init_scope:
                        for sc in init_scope.super_calls:
                            if sc.method_name == "__init__" and any(kw in param_names for kw in sc.kwargs_passed):
                                blocked_default_callers.add(sub_cid)
                                excluded.append(
                                    EvidenceItem(
                                        path=snode.path,
                                        line=sc.lineno,
                                        symbol=f"{snode.decl.name}.__init__",
                                        relation="overrides_default_param",
                                        status="excluded",
                                        confidence="fact",
                                        detail=f"explicitly overrides `{', '.join(sorted(param_names & set(sc.kwargs_passed)))}` in super().__init__",
                                    )
                                )

        # Phase 2 scan of candidate BodyFacts for callers, constructions, __call__->forward, callbacks, mocks, tests
        ambiguous_attr_sites: dict[str, list[CallSite]] = defaultdict(list)
        direct_sites: dict[tuple[str, int, str, str], list[CallSite]] = defaultdict(list)
        seen_fact_keys: set[tuple[str, int, str, str]] = {
            (f.path, f.line, f.symbol, f.relation) for f in facts
        }

        def add_fact_or_test(
            path: str,
            line: int,
            sym_label: str,
            relation: str,
            detail: str,
            is_test_helper: bool = False,
            hops: int = 1,
            call: CallFact | None = None,
            guard_frames: tuple[GuardFrame, ...] = (),
        ) -> None:
            subsys = self.adapter.classify_test_subsystem(path, sym_label) if self.adapter else (
                "test" if path.startswith("test/") or PurePosixPath(path).name.startswith("test_") else None
            )
            if subsys is not None:
                trel = relation
                if relation in ("calls", "constructs", "callback_ref", "delegates"):
                    trel = "file_direct_via_helper" if is_test_helper else "direct_call"
                tkey = (path, line, sym_label)
                if tkey not in test_subsystems_seen:
                    test_subsystems_seen.add(tkey)
                    direct_tests.append(
                        TestHit(
                            path=path,
                            line=line,
                            symbol=sym_label,
                            relation=trel,
                            hops=2 if is_test_helper else hops,
                            subsystem=subsys,
                            detail=detail,
                        )
                    )
                return

            fkey = (path, line, sym_label, relation)
            # A line-level relationship can have multiple distinct call expressions.
            if call is not None and (relation in ("calls", "delegates") or (relation == "constructs" and hops == 1)):
                direct_sites[fkey].append(call.site)
            if fkey in seen_fact_keys:
                return
            seen_fact_keys.add(fkey)
            eff_guards = guard_frames or (call.guard_frames if call is not None else ())
            facts.append(
                EvidenceItem(
                    path=path,
                    line=line,
                    symbol=sym_label,
                    relation=relation,
                    status="confirmed",
                    confidence="fact",
                    hops=hops,
                    detail=detail,
                    passed_kwargs=call.kwargs_passed if call else (),
                    has_star_kwargs=call.has_star_kwargs if call else False,
                    guards=eff_guards,
                )
            )

        schema_owner_kind = ""
        if target_cls_id and target_cls_id in self.classes:
            is_sc, sc_kind = self.classify_schema_class(target_cls_id)
            if is_sc and (target.granularity == "class_attr" or target.granularity == "class"):
                schema_owner_kind = sc_kind

        for rel_path in sorted(cand_files):
            bf = bodies.get(rel_path)
            if not bf or bf.parse_error:
                if bf and bf.parse_error:
                    unresolved.append(UnresolvedItem("parse_error", rel_path, 1, bf.parse_error))
                continue

            rel_decl = self.snapshot.get_decl(rel_path)
            rel_test_subsys = self._is_test_path(rel_path)
            fixture_map = (
                self._collect_fixtures_for_test_file(rel_path, bodies, active_classes, target_func_id)
                if rel_test_subsys is not None
                else None
            )

            owner_sites = (
                target_cls_id is not None
                and target_method_name not in (None, "__init__")
                and rel_path != target.path
                and rel_test_subsys is None
            )
            tables: dict[str, int] = {}
            if target_cls_id and not target_attr_name and rel_test_subsys is None:
                for binding in bf.dispatch_bindings:
                    if target_cls_id in self.resolve_name_in_module(rel_path, binding.factory):
                        tables.setdefault(binding.table, binding.lineno)

            for scope in bf.scopes:
                owner_cls_id = f"{rel_path}::{scope.owner_class}" if scope.owner_class else None
                scope_label = (
                    f"{scope.owner_class}.{scope.owner_func}"
                    if scope.owner_class and scope.owner_func
                    else (scope.owner_func or scope.owner_class or "<module>")
                )
                is_test_helper = bool(
                    scope.owner_func and not scope.owner_func.startswith("test_")
                )
                loc_aliases = {lt.var_name: lt.type_expr for lt in scope.local_types if lt.origin == "alias"}
                direct_before_scope = len(direct_tests)

                # Check calls (structured guard frames stay lossless on EvidenceItem.guards)
                for cf in scope.calls:
                    if (
                        cf.callee_kind == "subscript_call"
                        and cf.receiver_expr in tables
                        and cf.receiver_expr not in scope.shadowed_names
                        and not any(i.alias == cf.receiver_expr for i in scope.local_imports)
                    ):
                        # A matching table entry does not prove which key a deployment selects.
                        unresolved.append(UnresolvedItem(
                            kind="dynamic_dispatch", path=rel_path, line=cf.lineno,
                            reason=(
                                f"`{cf.target_name}` may select `{target_cls_id.split('::')[-1]}` "
                                f"(table binding L{tables[cf.receiver_expr]}), "
                                f"unconfirmed path to `{target.symbol}`."
                            ),
                            raw_expr=cf.target_name,
                        ))

                    # Constructor evidence identifies the owner, not an invocation of its method.
                    if (
                        owner_sites
                        and (cf.callee_kind == "name" or (cf.callee_kind == "attr" and "." in cf.target_name))
                    ):
                        res = self._resolve_body_name(rel_path, cf.target_name, scope, cf.lineno, loc_aliases)
                        if target_cls_id in res:
                            add_fact_or_test(
                                rel_path, cf.lineno, scope_label, "constructs",
                                f"instantiates `{cf.target_name}(...)` (owner of `{target_method_name}`)",
                                hops=2,
                            )
                        if cf.callee_kind == "name":
                            continue

                    # 1. Direct name call: `Foo(...)` or `_dispatch_event_loop_once(...)`
                    if cf.callee_kind == "name":
                        res = self._resolve_body_name(rel_path, cf.target_name, scope, cf.lineno, loc_aliases)
                        if target_func_id and target_func_id in res:
                            add_fact_or_test(
                                rel_path, cf.lineno, scope_label, "calls",
                                f"calls `{cf.target_name}(...)`", is_test_helper=is_test_helper,
                                call=cf,
                            )
                        elif target_cls_id and (target_method_name in (None, "__init__")) and not target_attr_name:
                            matched = [r for r in res if r in active_classes]
                            if matched:
                                add_fact_or_test(
                                    rel_path, cf.lineno, scope_label, "constructs",
                                    f"instantiates `{cf.target_name}(...)` -> {matched[0].split('::', 1)[1]}",
                                    is_test_helper=is_test_helper,
                                    call=cf,
                                )
                        continue

                    # 2. `self.<attr>(...)` — could be a method call OR an nn.Module callable submodule (`self.model(...)`)
                    if cf.callee_kind == "self_attr":
                        if target_cls_id and target_method_name:
                            # Case 2a: `self.target_method(...)` on an active class, `self: Host` annotation, or Mixin of an active host
                            if cf.attr_name == target_method_name and owner_cls_id:
                                rtypes = self._resolve_scope_local_type(rel_path, scope, "self", owner_cls_id)
                                matched_self = False
                                for rcid, orig in rtypes:
                                    if rcid in active_classes:
                                        add_fact_or_test(
                                            rel_path, cf.lineno, scope_label, "calls",
                                            f"self.{cf.attr_name}() via {orig}", is_test_helper=is_test_helper,
                                            call=cf,
                                        )
                                        matched_self = True
                                        break
                                if not matched_self and owner_cls_id in self.mixin_hosts:
                                    for hcid in self.mixin_hosts[owner_cls_id]:
                                        if hcid in active_classes:
                                            add_fact_or_test(
                                                rel_path, cf.lineno, scope_label, "calls",
                                                f"self.{cf.attr_name}() via host Mixin MRO ({hcid.split('::', 1)[1]})",
                                                is_test_helper=is_test_helper,
                                                call=cf,
                                            )
                                            break
                            # Case 2b: `nn.Module.__call__`: `self.model(...)` / `self.mlp(...)` -> `.forward`
                            if target_method_name in ("forward", "__call__") and owner_cls_id:
                                sub_types = self._resolve_scope_local_type(rel_path, scope, f"self.{cf.attr_name}", owner_cls_id)
                                for scid, orig in sub_types:
                                    if scid in active_classes:
                                        rel = "mock_spec_ref" if orig == "mock_spec" else "calls"
                                        add_fact_or_test(
                                            rel_path, cf.lineno, scope_label, rel,
                                            f"`self.{cf.attr_name}(...)` invokes `{scid.split('::', 1)[1]}.forward` via nn.Module.__call__",
                                            is_test_helper=is_test_helper, call=cf,
                                        )
                        continue

                    # 3. `self.layers[i](...)` subscript call -> `.forward`
                    if cf.callee_kind == "subscript_call" and target_cls_id and target_method_name in ("forward", "__call__"):
                        if owner_cls_id and cf.receiver_expr.startswith("self."):
                            sub_types = self._resolve_scope_local_type(rel_path, scope, cf.receiver_expr, owner_cls_id)
                            for scid, orig in sub_types:
                                if scid in active_classes:
                                    add_fact_or_test(
                                        rel_path, cf.lineno, scope_label, "calls",
                                        f"`{cf.receiver_expr}[...](...)` invokes `{scid.split('::', 1)[1]}.forward`",
                                        is_test_helper=is_test_helper, call=cf,
                                    )
                        continue

                    # 4. General attribute call: `recv.attr(...)`
                    if cf.callee_kind == "attr":
                        # 4a. Module-qualified function/class call: `mod.func(...)` or `mod.Cls(...)`
                        if target_func_id:
                            res = self._resolve_body_name(rel_path, cf.target_name, scope, cf.lineno, loc_aliases)
                            if target_func_id in res:
                                add_fact_or_test(
                                    rel_path, cf.lineno, scope_label, "calls",
                                    f"calls `{cf.target_name}(...)`", is_test_helper=is_test_helper,
                                    call=cf,
                                )
                            continue

                        if target_cls_id and target_method_name in (None, "__init__") and not target_attr_name:
                            # `Cls.__new__(Cls)` / `object.__new__(Cls)`
                            if cf.attr_name == "__new__" and cf.arg_names:
                                a0_res = self._resolve_body_name(rel_path, cf.arg_names[0], scope, cf.lineno, loc_aliases)
                                if any(r in active_classes for r in a0_res):
                                    add_fact_or_test(
                                        rel_path, cf.lineno, scope_label, "constructs",
                                        f"allocates via `{cf.target_name}({cf.arg_names[0]})`",
                                        is_test_helper=is_test_helper,
                                        call=cf,
                                    )
                                    continue
                            res = self._resolve_body_name(rel_path, cf.target_name, scope, cf.lineno, loc_aliases)
                            if any(r in active_classes for r in res):
                                add_fact_or_test(
                                    rel_path, cf.lineno, scope_label, "constructs",
                                    f"instantiates `{cf.target_name}(...)`", is_test_helper=is_test_helper,
                                    call=cf,
                                )
                                continue

                        if target_cls_id and target_method_name and cf.attr_name == target_method_name:
                            rtypes = self._resolve_scope_local_type(
                                rel_path, scope, cf.receiver_expr, owner_cls_id, fixture_map, lineno=cf.lineno
                            )
                            if rtypes:
                                for rcid, orig in rtypes:
                                    if rcid not in active_classes:
                                        continue
                                    if orig == "mock_spec":
                                        add_fact_or_test(
                                            rel_path, cf.lineno, scope_label, "mock_spec_ref",
                                            f"`{cf.receiver_expr}.{cf.attr_name}()` on Mock(spec={rcid.split('::', 1)[1]}) (signature only)",
                                            is_test_helper=is_test_helper,
                                        )
                                    elif orig == "class_ref":
                                        # Skip if already counted as subclass super/Base call
                                        if owner_cls_id and owner_cls_id in self.get_transitive_subclasses(target_cls_id):
                                            continue
                                        add_fact_or_test(
                                            rel_path, cf.lineno, scope_label, "delegates",
                                            f"cross-class unbound delegation `{cf.receiver_expr}.{cf.attr_name}(...)`",
                                            is_test_helper=is_test_helper,
                                            call=cf,
                                        )
                                    else:
                                        add_fact_or_test(
                                            rel_path, cf.lineno, scope_label, "calls",
                                            f"`{cf.receiver_expr}.{cf.attr_name}()` (receiver typed via {orig} -> {rcid.split('::', 1)[1]})",
                                            is_test_helper=is_test_helper,
                                            call=cf,
                                        )
                            elif (
                                rel_test_subsys is None
                                and not rel_path.startswith(".")
                                and not ("multimodal_gen" in rel_path and "multimodal_gen" not in target.path)
                                and target_method_name not in _COMMON_BUILTIN_ATTRS
                                and target_method_name not in ("__init__", "forward", "__call__")
                            ):
                                # NEVER create a Tier-2 fact edge! Record scoped production unresolved ambiguity instead.
                                ambiguous_attr_sites[rel_path].append(cf.site)

                # Check non-call ValueRefFact (callbacks, TypeBasedDispatcher, class-attr refs)
                for vr in scope.value_refs:
                    if target_func_id and vr.kind == "name":
                        res = self._resolve_body_name(rel_path, vr.name, scope, vr.lineno, loc_aliases)
                        if target_func_id in res:
                            add_fact_or_test(
                                rel_path, vr.lineno, scope_label, "callback_ref",
                                f"passes `{vr.name}` as {vr.context} reference", is_test_helper=is_test_helper,
                            )
                    elif target_cls_id and target_method_name and vr.kind == "attr" and vr.name == target_method_name:
                        rtypes = self._resolve_scope_local_type(rel_path, scope, vr.receiver_expr, owner_cls_id, lineno=vr.lineno)
                        for rcid, orig in rtypes:
                            if rcid in active_classes:
                                rel = "mock_spec_ref" if orig == "mock_spec" else "callback_ref"
                                add_fact_or_test(
                                    rel_path, vr.lineno, scope_label, rel,
                                    f"references `{vr.receiver_expr}.{vr.name}` as {vr.context}",
                                    is_test_helper=is_test_helper,
                                )

                    elif target_cls_id and target_attr_name and vr.kind == "attr" and vr.name == target_attr_name:
                        rtypes = self._resolve_scope_local_type(rel_path, scope, vr.receiver_expr, owner_cls_id, lineno=vr.lineno)
                        for rcid, orig in rtypes:
                            if rcid in active_classes:
                                add_fact_or_test(
                                    rel_path, vr.lineno, scope_label, "attr_ref",
                                    f"reads `{vr.receiver_expr}.{vr.name}` (via {orig} -> {rcid.split('::', 1)[1]})",
                                    is_test_helper=is_test_helper,
                                )

                # Same-class / subclass `self.<target_attr>` reads & writes when querying a class_attr
                if target_cls_id and target_attr_name and owner_cls_id in active_classes:
                    for rattr, rline in scope.self_attr_reads:
                        if rattr == target_attr_name:
                            add_fact_or_test(
                                rel_path, rline, scope_label, "attr_ref",
                                f"reads `self.{rattr}`", is_test_helper=is_test_helper,
                            )
                    for sw in scope.self_attr_writes:
                        if sw.attr_name == target_attr_name:
                            add_fact_or_test(
                                rel_path, sw.lineno, scope_label, "attr_write",
                                f"writes `self.{sw.attr_name} = {sw.rhs_expr}`",
                                is_test_helper=is_test_helper,
                                guard_frames=sw.guard_frames,
                            )

                # Dynamic dispatch & reflected class-attribute events in reachable production files.
                # Scope `resolve_model_cls` strictly to model-registry targets and isolate `multimodal_gen/`.
                is_model_target = bool(
                    self.adapter and self.adapter._is_direct_model_module(target.path)
                ) or bool(target_cls_id and target_cls_id in self.class_to_entries)
                for de in scope.dynamic_events:
                    if (
                        de.kind == "resolve_model_cls"
                        and is_model_target
                        and rel_path in cand_files
                        and rel_test_subsys is None
                        and not ("multimodal_gen" in rel_path and "multimodal_gen" not in target.path)
                    ):
                        unresolved.append(
                            UnresolvedItem(
                                kind="dynamic_dispatch",
                                path=rel_path,
                                line=de.lineno,
                                reason="Dynamic ModelRegistry.resolve_model_cls call in candidate scope cannot be statically resolved.",
                                raw_expr=de.raw_expr,
                            )
                        )
                    elif target_attr_name and de.kind in ("vars_get", "getattr") and de.attr_literal == target_attr_name:
                        inh_note = "non-inheriting vars(cls).get" if de.kind == "vars_get" else "inheriting getattr"
                        add_fact_or_test(
                            rel_path, de.lineno, scope_label, "reflected_attribute",
                            f"reflects `{de.attr_literal}` via {inh_note}: `{de.raw_expr}`",
                            is_test_helper=is_test_helper,
                        )

                # Schema-class metadata reflection consumers (`dataclasses.fields(Cls)`, `Cls.__struct_fields__`, etc.)
                if schema_owner_kind and target_cls_id:
                    bare_refl, mod_refl = _imported_schema_refl_names(rel_decl, scope)
                    container_mentions_owner = False
                    for vr in scope.value_refs:
                        if vr.context in ("container", "assign", "arg"):
                            nm = f"{vr.receiver_expr}.{vr.name}" if vr.kind == "attr" else vr.name
                            if any(r in active_classes for r in self._resolve_body_name(rel_path, nm, scope, vr.lineno, loc_aliases)):
                                container_mentions_owner = True
                                break
                    for cf in scope.calls:
                        is_refl_call = False
                        if cf.callee_kind == "name" and cf.target_name in bare_refl:
                            is_refl_call = True
                        elif cf.callee_kind == "attr" and cf.attr_name in _SCHEMA_REFL_CALL_TAILS:
                            head_mod = cf.receiver_expr.split(".", 1)[0]
                            if head_mod in mod_refl or cf.receiver_expr in mod_refl:
                                is_refl_call = True
                        if not is_refl_call:
                            continue
                        matched_cls = ""
                        for aname in cf.arg_names:
                            res_c = self._resolve_body_name(rel_path, aname, scope, cf.lineno, loc_aliases)
                            hit = next((r for r in res_c if r in active_classes), None)
                            if hit:
                                matched_cls = hit.split("::", 1)[1]
                                break
                            rtypes = self._resolve_scope_local_type(rel_path, scope, aname, owner_cls_id, lineno=cf.lineno)
                            hit_t = next((rcid for rcid, _ in rtypes if rcid in active_classes), None)
                            if hit_t:
                                matched_cls = hit_t.split("::", 1)[1]
                                break
                        if not matched_cls and container_mentions_owner:
                            matched_cls = target_cls_id.split("::", 1)[1]
                        if matched_cls:
                            add_fact_or_test(
                                rel_path, cf.lineno, scope_label, "schema_reflection",
                                f"reflects {schema_owner_kind} `{matched_cls}` fields via `{cf.target_name}(...)`",
                                is_test_helper=is_test_helper,
                                call=cf,
                            )
                    for vr in scope.value_refs:
                        if vr.kind == "attr" and vr.name in _SCHEMA_REFL_ATTRS:
                            res_c = self._resolve_body_name(rel_path, vr.receiver_expr, scope, vr.lineno, loc_aliases)
                            hit = next((r for r in res_c if r in active_classes), None)
                            if not hit:
                                rtypes = self._resolve_scope_local_type(rel_path, scope, vr.receiver_expr, owner_cls_id, lineno=vr.lineno)
                                hit = next((rcid for rcid, _ in rtypes if rcid in active_classes), None)
                            if hit:
                                add_fact_or_test(
                                    rel_path, vr.lineno, scope_label, "schema_reflection",
                                    f"reflects {schema_owner_kind} `{hit.split('::', 1)[1]}` via `{vr.receiver_expr}.{vr.name}`",
                                    is_test_helper=is_test_helper,
                                )

                # `@pytest.fixture` fallback: if test scope didn't directly call the target, link via fixture that exercises target
                if fixture_map and scope.fixture_params and len(direct_tests) == direct_before_scope:
                    for fp in scope.fixture_params:
                        if fp in fixture_map:
                            _, hits_t, fpath, _ = fixture_map[fp]
                            if hits_t:
                                add_fact_or_test(
                                    rel_path,
                                    scope.start_lineno or 1,
                                    scope_label,
                                    "calls",
                                    f"via @pytest.fixture `{fp}` ({PurePosixPath(fpath).name})",
                                    is_test_helper=True,
                                )

        # 2-hop reverse caller expansion for function targets (bounded fan-out <= 8)
        # e.g. `_dispatch_event_loop_once` <- `dispatch_event_loop` <- `Scheduler.run_scheduler_process`
        second_hop_hub_classes: set[str] = set()
        if target_func_id and max_hops >= 2:
            hop1_funcs: list[tuple[str, str]] = []
            for f in facts:
                if f.relation in ("calls", "callback_ref") and "." not in f.symbol and f.symbol != "<module>":
                    fid = f"{f.path}::{f.symbol}"
                    if fid in self.functions and (f.path, f.symbol) not in hop1_funcs:
                        hop1_funcs.append((f.path, f.symbol))
            if 0 < len(hop1_funcs) <= 8:
                hop2_files: set[str] = set()
                for hp, hfn in hop1_funcs:
                    hop2_files.add(hp)
                    hop2_files.update(self.token_to_paths.get(hfn, ()))
                hop2_bodies = self.snapshot.get_bodies(hop2_files - set(bodies.keys()))
                all_bodies = {**bodies, **hop2_bodies}
                for hp, hfn in hop1_funcs:
                    hfid = f"{hp}::{hfn}"
                    for p2 in sorted(hop2_files):
                        if self._is_test_path(p2) is not None:
                            continue
                        bf2 = all_bodies.get(p2)
                        if not bf2 or bf2.parse_error:
                            continue
                        for sc2 in bf2.scopes:
                            sc2_lbl = (
                                f"{sc2.owner_class}.{sc2.owner_func}"
                                if sc2.owner_class and sc2.owner_func
                                else (sc2.owner_func or sc2.owner_class or "<module>")
                            )
                            loc_al2 = {lt.var_name: lt.type_expr for lt in sc2.local_types if lt.origin == "alias"}
                            for cf2 in sc2.calls:
                                if cf2.callee_kind in ("name", "attr"):
                                    res2 = self._resolve_body_name(p2, cf2.target_name, sc2, cf2.lineno, loc_al2)
                                    if hfid in res2:
                                        if sc2.owner_class:
                                            second_hop_hub_classes.add(f"{p2}::{sc2.owner_class}")
                                        fkey2 = (p2, cf2.lineno, sc2_lbl, "calls")
                                        if fkey2 not in seen_fact_keys:
                                            seen_fact_keys.add(fkey2)
                                            facts.append(
                                                EvidenceItem(
                                                    path=p2,
                                                    line=cf2.lineno,
                                                    symbol=sc2_lbl,
                                                    relation="calls",
                                                    status="confirmed",
                                                    confidence="fact",
                                                    hops=2,
                                                    via=hfn,
                                                    detail=f"calls `{hfn}(...)` -> `{target.symbol.split('::', 1)[1]}`",
                                                )
                                            )

        # Target-scope categorized guard chains (for `--symbol` dispatch/branch visibility, e.g. I3)
        if target.granularity in ("function", "method") and target.path in bodies:
            t_cls = target_cls_id.split("::", 1)[1] if target_cls_id else None
            t_fn = target_method_name if target.granularity == "method" else target.symbol.split("::", 1)[1]
            t_scope = self._find_scope(bodies.get(target.path), t_cls, t_fn)
            if t_scope and self.adapter is not None:
                sym_lbl = target.symbol.split("::", 1)[1]
                seen_g: set[tuple[str, int, str, str]] = set()
                for g in t_scope.guards:
                    cat = self.adapter.classify_guard_category(g.expr, g.kind)
                    if cat == "other_runtime" and g.kind != "with_lock":
                        continue
                    cs = self.adapter.evaluate_guard_context(g.expr, cat, ctx)
                    gk = (target.path, g.lineno, g.kind, g.expr)
                    if gk not in seen_g:
                        seen_g.add(gk)
                        guard_chains.append(
                            GuardChainItem(
                                path=target.path,
                                line=g.lineno,
                                symbol=sym_lbl,
                                kind=g.kind,
                                expr=g.expr,
                                category=cat,
                                inheriting=None,
                                context_status=cs,
                            )
                        )

        # Roll up EntryClass entrypoints for active classes (NEVER walking through excluded overrides!)
        blocked_rollup = blocked_default_callers | excluded_classes
        entrypoints_map, truncated_hops = self._rollup_entrypoints(
            active_classes, blocked_rollup, max_hops=max_hops
        )
        if truncated_hops:
            unresolved.append(
                UnresolvedItem(
                    kind="hop_limit",
                    path=target.path,
                    line=target.line,
                    reason=f"Reverse entrypoint rollup hit max_hops={max_hops}; additional callers beyond depth {max_hops} were not expanded.",
                )
            )

        # Attach entrypoints to facts & split into current_context vs external_impact
        facts_current: list[EvidenceItem] = []
        facts_external: list[EvidenceItem] = []

        for it in facts:
            cls_guess = f"{it.path}::{it.symbol.split('.', 1)[0]}"
            eps = entrypoints_map.get(cls_guess, ())
            # Also check if the file itself registers an EntryClass wrapping an active class
            if not eps:
                for ac in active_classes:
                    if ac.startswith(f"{it.path}::"):
                        eps = entrypoints_map.get(ac, ())
                        if eps:
                            break
            sites = direct_sites.get((it.path, it.line, it.symbol, it.relation), [])
            enriched = replace(
                it, entrypoints=eps, target_symbol=it.target_symbol or target.symbol,
                call_sites=tuple(dict.fromkeys(sites)),
            )
            if self.adapter and self.adapter.matches_context(eps, it.path, ctx):
                facts_current.append(enriched)
            else:
                facts_external.append(enriched)

        # Also surface direct EntryClass entrypoints reached via composition (e.g. Qwen3ForCausalLM, qwen3_embedding.Qwen3Model, MiMoForCausalLM)
        existing_syms = {(x.path, x.symbol) for x in facts_current + facts_external}
        for ac, eps in sorted(entrypoints_map.items()):
            for ep_label in eps:
                arch_clean = ep_label.split(" (", 1)[0]
                for reg in self.arch_to_entries.get(arch_clean, ()):
                    key = (reg.reg_path, reg.arch_name)
                    if key in existing_syms:
                        continue
                    existing_syms.add(key)
                    item = EvidenceItem(
                        path=reg.reg_path,
                        line=reg.reg_line,
                        symbol=reg.arch_name,
                        relation="registry_entry",
                        status="confirmed",
                        confidence="fact",
                        detail=f"registered EntryClass reaching `{ac.split('::', 1)[1]}`",
                        entrypoints=(ep_label,),
                        target_symbol=target.symbol,
                    )
                    if self.adapter and self.adapter.matches_context((ep_label,), reg.reg_path, ctx):
                        facts_current.append(item)
                    else:
                        facts_external.append(item)

        # Surface existing test files that import any active class/alias directly (if not already in direct_tests)
        direct_test_paths = {t.path for t in direct_tests}
        for p in sorted(cand_files):
            subsys = self.adapter.classify_test_subsystem(p) if self.adapter else (
                "test" if p.startswith("test/") or PurePosixPath(p).name.startswith("test_") else None
            )
            if subsys is None or p in direct_test_paths:
                continue
            decl = self.snapshot.get_decl(p)
            for imp in decl.imports:
                if imp.kind == "from":
                    res = self.resolve_name_in_module(p, imp.alias)
                    if (target_func_id and target_func_id in res) or any(r in active_classes for r in res):
                        direct_tests.append(
                            TestHit(
                                path=p,
                                line=imp.lineno,
                                symbol=imp.alias,
                                relation="import_ref",
                                hops=1,
                                subsystem=subsys,
                                detail=f"imports `{imp.name}`",
                            )
                        )
                        direct_test_paths.add(p)
                        break

        # Scoped unresolved items:
        # 1. Unresolved bases on target/subclasses
        for cid in sorted(closure_classes):
            for bexpr, bline in self.unresolved_bases.get(cid, ()):
                unresolved.append(
                    UnresolvedItem(
                        kind="unresolved_mro",
                        path=cid.split("::", 1)[0],
                        line=bline,
                        reason=f"Dynamic or unresolvable base class `{bexpr}` on `{cid.split('::', 1)[1]}`",
                        raw_expr=bexpr,
                    )
                )
        # 2. Dynamic __all__ touched specifically while resolving target/closure symbols
        target_short_names = {c.split("::", 1)[1] for c in closure_classes} | alias_names
        if target_func_id:
            target_short_names.add(target_func_id.split("::", 1)[1])
        for dp, dname in sorted(self._dynamic_all_touched):
            if dname in target_short_names:
                unresolved.append(
                    UnresolvedItem(
                        kind="dynamic_all",
                        path=dp,
                        line=1,
                        reason=f"Module constructs `__all__` dynamically; star-import of `{dname}` is a candidate.",
                    )
                )
        # 3. Scoped dynamic EntryClass registrations (only if in candidate files or when target is in model dir)
        for u in self.registry_unresolved:
            if u.path in cand_files or (self.adapter and self.adapter._is_direct_model_module(target.path)):
                unresolved.append(u)
        # 4. Aggregated ambiguous unannotated attribute calls (never promoted to fact edges!)
        for ap, sites in sorted(ambiguous_attr_sites.items()):
            sites.sort(key=lambda site: (site.line, site.col_offset))
            unresolved.append(
                UnresolvedItem(
                    kind="ambiguous_call",
                    path=ap,
                    line=sites[0].line,
                    reason=f"receiver unresolved for `{target.symbol}`.",
                    count=len(sites),
                    call_sites=tuple(sites),
                )
            )

        # Sort direct tests: schema_reflection > direct_call > file_direct_via_helper > subclass_ref > import_ref > mock_spec_ref
        # Primary `test` subsystem ranks ahead of subpackage tests on equal relation.
        rank_map = {
            "schema_reflection": 0,
            "direct_call": 1,
            "file_direct_via_helper": 2,
            "subclass_ref": 3,
            "import_ref": 4,
            "mock_spec_ref": 5,
        }
        direct_tests.sort(
            key=lambda t: (
                rank_map.get(t.relation, 9),
                0 if t.subsystem == "test" else 1,
                t.hops,
                t.path,
                t.line,
            )
        )

        # Hub-grouped indirect existing tests (strictly separate from & ranked below direct_tests!)
        hub_specs: list[tuple[str, str, str]] = []  # (hub_path, hub_short_name, hub_label)
        seen_hubs: set[tuple[str, str]] = set()

        def add_hub(hpath: str, hname: str) -> None:
            if not hname or hname.startswith("_") or self._is_test_path(hpath) is not None:
                return
            hk = (hpath, hname)
            if hk not in seen_hubs:
                seen_hubs.add(hk)
                hub_specs.append((hpath, hname, f"{PurePosixPath(hpath).stem}.{hname}"))

        # 1. Public classes reached via 2-hop callers (e.g., Scheduler for _dispatch_event_loop_once)
        for hcid in sorted(second_hop_hub_classes):
            hp, hc = hcid.split("::", 1)
            add_hub(hp, hc)
        # 2. Public parameter-annotated hub classes of a function target (e.g., `scheduler: Scheduler`)
        if target_func_id and target_func_id in self.functions:
            fnode = self.functions[target_func_id]
            for _, pexpr in fnode.decl.params_annotations:
                for rcid in self.resolve_name_in_module(fnode.path, pexpr):
                    if rcid in self.classes:
                        hp, hc = rcid.split("::", 1)
                        add_hub(hp, hc)
        # 3. Direct 1-hop/2-hop public production callers
        for ev in facts_current + facts_external:
            if ev.relation in ("calls", "callback_ref", "constructs"):
                root_sym = ev.symbol.split(".", 1)[0]
                add_hub(ev.path, root_sym)
        # 4. Target's own public class if querying a private/internal method
        if target_cls_id and target_cls_id in self.classes:
            tp, tc = target_cls_id.split("::", 1)
            add_hub(tp, tc)

        indirect_seen_paths = set(direct_test_paths)
        for hpath, hname, hlabel in hub_specs[:6]:
            hmod = self.path_to_mod.get(hpath, "")
            if not hmod:
                continue
            cand_test_files = (
                self.reverse_module_importers.get(hmod, set())
                | self.reverse_module_importers.get(f"{hmod}.{hname}", set())
            )
            matched_paths: list[str] = []
            sub_counts: dict[str, int] = defaultdict(int)
            for tp in sorted(cand_test_files):
                if tp in indirect_seen_paths:
                    continue
                subsys = self._is_test_path(tp)
                if subsys is None:
                    continue
                if hname not in self.snapshot.get_tokens(tp):
                    continue
                matched_paths.append(tp)
                sub_counts[subsys] += 1
            if matched_paths:
                # Sort primary `test/` samples before subpackage tests
                matched_paths.sort(key=lambda p: (0 if self._is_test_path(p) == "test" else 1, p))
                indirect_test_hubs.append(
                    {
                        "hub": hlabel,
                        "count": len(matched_paths),
                        "subsystems": dict(sorted(sub_counts.items())),
                        "samples": matched_paths[:5],
                    }
                )
                indirect_seen_paths.update(matched_paths)

        # Deduplicate unresolved
        dedup_u: list[UnresolvedItem] = []
        seen_u: set[tuple[str, str, int, str]] = set()
        for u in unresolved:
            uk = (u.kind, u.path, u.line, u.reason)
            if uk not in seen_u:
                seen_u.add(uk)
                dedup_u.append(u)

        query_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return ImpactReport(
            repo={
                "path": str(self.snapshot.repo),
                "rev": self.snapshot.resolved_sha,
                "dirty": self.snapshot.dirty,
                "adapter": self.adapter.name if self.adapter else "generic",
            },
            query={
                "mode": "symbol",
                "target": symbol_spec,
                "context": ctx,
                "max_hops": max_hops,
                "exhaustive": exhaustive,
            },
            targets=[target],
            facts_current_context=facts_current,
            facts_external=facts_external,
            excluded_overrides=excluded,
            inferred=inferred,
            guard_chains=guard_chains,
            unresolved=dedup_u,
            tests_direct=direct_tests,
            tests_indirect_grouped=indirect_test_hubs,
            stats={
                "total_py_files": self.snapshot.stats.total_py_files,
                "unique_blobs": self.snapshot.stats.unique_blobs,
                "cache_hits": self.snapshot.stats.cache_hits,
                "cache_misses": self.snapshot.stats.cache_misses,
                "candidate_body_files": len(cand_files),
                "snapshot_load_ms": self.snapshot.stats.load_ms,
                "phase1_graph_ms": self.phase1_ms,
                "query_ms": query_ms,
            },
        )

    @staticmethod
    def _find_scope(body: BodyFacts | None, cls_name: str, func_key: str) -> ScopeBodyFacts | None:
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
