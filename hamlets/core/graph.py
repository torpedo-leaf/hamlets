"""Static module, symbol, C3 MRO, and local-type resolution graph (`SnapshotGraph`).

Key invariants:
- Zero Tier-2 `N_unique <= 3` blind edge creation.
- Exact MRO for 0-arg and 2-arg `super(Anchor, self)`.
- Host-class Mixin MRO aggregation (`self: Host` annotation > TYPE_CHECKING > host MRO).
- `nn.Module` callable submodule (`self.submod(...)` -> `.forward`) & container iteration tracking.
- Sound candidate frontier with `exhaustive=True` parity testing support.
"""

from __future__ import annotations

import difflib
import time
from collections import defaultdict, deque
from collections.abc import Iterable
from pathlib import PurePosixPath

from hamlets.adapters.base import GenericAdapter, RegistryEntry, RepoConventions
from hamlets.core.facts import (
    BodyFacts,
    ImportFact,
    MethodDecl,
    ScopeBodyFacts,
    SubmoduleBind,
)
from hamlets.core.graph_primitives import (
    _COMMON_BUILTIN_ATTRS,
    AliasRecord,
    ClassNode,
    FixtureInfo,
    FuncNode,
    SubmoduleHolder,
    _c3_merge,
    _detect_source_roots,
    _path_to_module,
    _resolve_relative_module,
    annotation_exprs,
    is_schema_class,
    make_symbol_id,
    normalize_rel_path,
    symbol_name,
    symbol_path,
)
from hamlets.core.graph_primitives import SymbolLookupError as SymbolLookupError
from hamlets.core.snapshot import SourceSnapshot
from hamlets.schema import (
    ImpactReport,
    TargetInfo,
    UnresolvedItem,
)


def _binding_visible(
    scope: ScopeBodyFacts, line: int, col: int, lineno: int, col_offset: int | None
) -> bool:
    # A closure may run after assignments that follow its definition.
    if (
        not line
        or not lineno
        or (scope.end_lineno and not scope.start_lineno <= line <= scope.end_lineno)
    ):
        return True
    return line < lineno or (
        line == lineno and (col_offset is None or col < col_offset)
    )


class SnapshotGraph:
    """Phase 1 whole-snapshot skeleton graph with demand-driven Phase 2 body resolution."""

    def __init__(
        self,
        snapshot: SourceSnapshot,
        adapter: RepoConventions | None = None,
        *,
        lazy: bool = False,
        preload_paths: Iterable[str] | None = None,
        discover_registry: bool = True,
    ) -> None:
        t0 = time.monotonic()
        self.snapshot = snapshot
        self.adapter: RepoConventions = (
            adapter if adapter is not None else GenericAdapter()
        )
        all_paths = set(snapshot.path_to_sha.keys())
        self.source_roots = _detect_source_roots(all_paths)

        self.path_to_mod: dict[str, str] = {}
        self.mod_to_path: dict[str, str] = {}
        self.classes: dict[str, ClassNode] = {}
        self.functions: dict[str, FuncNode] = {}
        self.local_defs: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.class_by_short_name: dict[str, list[str]] = defaultdict(list)
        self.imports_by_alias: dict[tuple[str, str], list[ImportFact]] = defaultdict(
            list
        )
        self.star_imports_by_path: dict[str, list[ImportFact]] = defaultdict(list)
        self.aliases_by_name: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.reverse_module_importers: dict[str, set[str]] = defaultdict(set)
        self.reverse_bare_pkg_importers: dict[str, set[str]] = defaultdict(set)
        self.reverse_subclasses_direct: dict[str, set[str]] = defaultdict(set)
        self.direct_bases: dict[str, list[str]] = {}
        self.unresolved_bases: dict[str, list[tuple[str, int]]] = defaultdict(list)
        self.mixin_hosts: dict[str, set[str]] = defaultdict(set)
        self.submod_holders: dict[str, set[SubmoduleHolder]] = defaultdict(set)
        self.class_ann_holders: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self.rebind_targets: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(
            list
        )
        self._sha_to_paths: dict[str, list[str]] = defaultdict(list)
        self._token_hits_cache: dict[str, set[str]] = {}
        self._paths_with_aliases: list[str] = []
        self._reverse_aliases_cache: dict[str, list[AliasRecord]] | None = None
        self._mro_cache: dict[str, tuple[str, ...]] = {}
        self._export_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        self._export_dyn_all: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {}
        self._rev_compose_cache: dict[str, set[str]] | None = None
        self._dynamic_all_touched: set[tuple[str, str]] = set()
        self._indexed_paths: set[str] = set()
        self._all_indexed: bool = False
        self._phase1_complete: bool = False
        self._registry_discovered: bool = False

        if lazy:
            self._build_module_map()
            if preload_paths:
                self.ensure_paths_indexed(preload_paths)
        else:
            self._build_phase1()

        self.arch_to_entries: dict[str, list[RegistryEntry]] = {}
        self.class_to_entries: dict[str, list[RegistryEntry]] = {}
        self.registry_unresolved: list[UnresolvedItem] = []
        if discover_registry:
            self.ensure_registry()

        self.phase1_ms = round((time.monotonic() - t0) * 1000.0, 2)

    # ── Phase 1 Indexing & Lifecycle ────────────────────────────────────────

    def _build_module_map(self) -> None:
        if self.path_to_mod:
            return
        for rel_path, sha in self.snapshot.path_to_sha.items():
            self._sha_to_paths[sha].append(rel_path)
            mod = _path_to_module(rel_path, self.source_roots)
            self.path_to_mod[rel_path] = mod
            if mod not in self.mod_to_path or (
                self.mod_to_path[mod].startswith("test/")
                and not rel_path.startswith("test/")
            ):
                self.mod_to_path[mod] = rel_path

    def _index_path_decl(self, rel_path: str) -> None:
        if rel_path in self._indexed_paths:
            return
        self._indexed_paths.add(rel_path)
        sha = self.snapshot.path_to_sha.get(rel_path)
        if not sha:
            return
        decl = self.snapshot.decls[sha]
        if decl.parse_error:
            return

        mod = self.path_to_mod[rel_path]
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
                        sub_target = f"{tmod}.{imp.name}"
                        self.reverse_module_importers[sub_target].add(rel_path)
                        self.reverse_bare_pkg_importers[sub_target].add(rel_path)
                    elif imp.kind == "import":
                        self.reverse_bare_pkg_importers[tmod].add(rel_path)
                elif imp.kind == "from" and imp.name:
                    self.reverse_bare_pkg_importers[imp.name].add(rel_path)

        if decl.top_aliases:
            self._paths_with_aliases.append(rel_path)
            for al in decl.top_aliases:
                self.aliases_by_name[(rel_path, al.target_name)].append(al.source_expr)

        for fn in decl.functions:
            fid = make_symbol_id(rel_path, fn.name)
            self.functions[fid] = FuncNode(fid, rel_path, fn)
            if fid not in self.local_defs[(rel_path, fn.name)]:
                self.local_defs[(rel_path, fn.name)].append(fid)

        for cls in decl.classes:
            cid = make_symbol_id(rel_path, cls.name)
            if cid not in self.classes or len(cls.methods) > len(
                self.classes[cid].decl.methods
            ):
                self.classes[cid] = ClassNode(cid, rel_path, cls)
            if cid not in self.local_defs[(rel_path, cls.name)]:
                self.local_defs[(rel_path, cls.name)].append(cid)
            if cid not in self.class_by_short_name[cls.name]:
                self.class_by_short_name[cls.name].append(cid)
            for rb in cls.init_rebinds:
                self.rebind_targets[(cid, rb.attr_name)].append(
                    (rb.target_chain, rb.lineno)
                )

    def ensure_path_indexed(self, rel_path: str) -> None:
        if (
            self._all_indexed
            or rel_path in self._indexed_paths
            or rel_path not in self.snapshot.path_to_sha
        ):
            return
        self.snapshot.ensure_decls((rel_path,))
        self._index_path_decl(rel_path)

    def ensure_paths_indexed(self, rel_paths: Iterable[str]) -> None:
        if self._all_indexed:
            return
        pending = [
            p
            for p in rel_paths
            if p not in self._indexed_paths and p in self.snapshot.path_to_sha
        ]
        if not pending:
            return
        self.snapshot.ensure_decls(pending)
        for p in pending:
            self._index_path_decl(p)

    def ensure_all_indexed(self) -> None:
        if self._all_indexed:
            return
        pending = [p for p in self.snapshot.path_to_sha if p not in self._indexed_paths]
        if pending:
            self.snapshot.ensure_decls(pending)
            for p in pending:
                self._index_path_decl(p)
        self._all_indexed = True

    def _accepts_submodule_bind(self, sb: SubmoduleBind) -> bool:
        return (
            not sb.factory_callee
            or sb.factory_callee in self.adapter.submodule_factory_names()
        )

    def _build_phase1(self) -> None:
        if self._phase1_complete:
            return
        self.snapshot.ensure_decls(self.snapshot.path_to_sha.keys(), load_tokens=True)
        self._build_module_map()
        for rel_path in self.snapshot.path_to_sha:
            self._index_path_decl(rel_path)
        self._all_indexed = True
        for cid, cnode in self.classes.items():
            self._resolve_class_bases(cid)
            for attr in cnode.decl.class_attrs:
                if not attr.is_annotated:
                    continue
                for expr in annotation_exprs(attr.annotation_repr):
                    for tc in self.resolve_name_in_module(cnode.path, expr):
                        if tc in self.classes:
                            self.class_ann_holders[tc].add((cid, attr.name))
            for sb in cnode.decl.init_submodules:
                if not self._accepts_submodule_bind(sb):
                    continue
                for tc in self.resolve_name_in_module(cnode.path, sb.rhs_expr):
                    if tc in self.classes:
                        self.submod_holders[tc].add(
                            SubmoduleHolder(
                                holder_path=cnode.path,
                                holder_cls=cnode.decl.name,
                                attr_name=sb.attr_name,
                                lineno=sb.lineno,
                                is_container=sb.is_container,
                            )
                        )
        for cid, bases in self.direct_bases.items():
            if len(bases) >= 2:
                for anc in self.get_mro(cid)[1:]:
                    anc_node = self.classes.get(anc)
                    if anc_node and not self.direct_bases.get(anc):
                        self.mixin_hosts[anc].add(cid)
        self._phase1_complete = True

    def ensure_full_impact_graph(self) -> None:
        """Promote a lazy Focus graph to a full Phase 1 reverse graph if needed for Impact queries."""
        if not self._phase1_complete:
            self._build_phase1()
        self.ensure_registry()

    def ensure_registry(self) -> None:
        """Discover adapter registry entries once for the currently indexed graph."""
        if not self._registry_discovered:
            (
                self.arch_to_entries,
                self.class_to_entries,
                self.registry_unresolved,
            ) = self.adapter.discover_model_registry(self)
            self._registry_discovered = True

    # ── Hierarchy, MRO & Schema Classification ──────────────────────────────

    def _resolve_class_bases(self, cid: str) -> list[str]:
        if cid in self.direct_bases:
            return self.direct_bases[cid]
        cnode = self.classes.get(cid)
        if cnode is None:
            return []
        resolved_bases: list[str] = []
        for bref in cnode.decl.bases:
            if not bref.is_static:
                self.unresolved_bases[cid].append((bref.expr, cnode.decl.lineno))
                continue
            targets = self.resolve_name_in_module(cnode.path, bref.expr)
            # Avoid self-inheritance from conditional import/stub union.
            for bt in targets:
                if bt in self.classes and bt != cid and bt not in resolved_bases:
                    resolved_bases.append(bt)
                    self.reverse_subclasses_direct[bt].add(cid)
        self.direct_bases[cid] = resolved_bases
        return resolved_bases

    def get_direct_bases(self, class_id: str) -> list[str]:
        if not self._all_indexed and "::" in class_id:
            self.ensure_path_indexed(symbol_path(class_id))
        return self._resolve_class_bases(class_id)

    def get_mro(self, class_id: str, _stack: set[str] | None = None) -> tuple[str, ...]:
        if class_id in self._mro_cache:
            return self._mro_cache[class_id]
        if not self._all_indexed and "::" in class_id:
            self.ensure_path_indexed(symbol_path(class_id))
        stack = _stack if _stack is not None else set()
        if class_id in stack or class_id not in self.classes:
            return (class_id,)
        stack.add(class_id)
        bases = [b for b in self._resolve_class_bases(class_id) if b not in stack]
        mro: tuple[str, ...]
        if not bases:
            mro = (class_id,)
        else:
            parent_mros = [list(self.get_mro(b, stack)) for b in bases]
            merged = _c3_merge([*parent_mros, list(bases)])
            if merged is None:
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

    def get_mro_names(self, class_id: str) -> tuple[str, ...]:
        """Return deduplicated display class names along MRO while keeping internal class_ids intact."""
        return tuple(dict.fromkeys(symbol_name(x) for x in self.get_mro(class_id)))

    def get_transitive_subclasses(self, class_id: str) -> set[str]:
        if not self._phase1_complete:
            self._build_phase1()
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

    def class_defines_method(
        self, class_id: str, method_name: str
    ) -> MethodDecl | None:
        if not self._all_indexed and "::" in class_id:
            self.ensure_path_indexed(symbol_path(class_id))
        cnode = self.classes.get(class_id)
        if not cnode:
            return None
        for m in cnode.decl.methods:
            if m.symbol_key == method_name or m.name == method_name:
                return m
        return None

    def _next_method_provider(
        self, mro: tuple[str, ...], after_cls: str, method_name: str
    ) -> str | None:
        if after_cls not in mro:
            return None
        idx = mro.index(after_cls)
        for anc in mro[idx + 1 :]:
            if self.class_defines_method(anc, method_name) is not None:
                return anc
        return None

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
                is_arr = (
                    array_like_override
                    if array_like_override is not None
                    else ("array_like=True" in kind)
                )
                return (
                    True,
                    "msgspec.Struct(array_like=True)" if is_arr else "msgspec.Struct",
                )
            return True, kind
        return False, ""

    # ── Module, Import & Target Symbol Resolution ───────────────────────────

    def _module_exports(
        self, rel_path: str, name: str, visited: set[tuple[str, str]]
    ) -> tuple[str, ...]:
        key = (rel_path, name)
        if key in self._export_cache:
            cached_dyn = self._export_dyn_all.get(key)
            if cached_dyn:
                self._dynamic_all_touched.update(cached_dyn)
            return self._export_cache[key]
        if key in visited:
            return ()
        visited.add(key)
        if not self._all_indexed:
            self.ensure_path_indexed(rel_path)

        prev_dyn = self._dynamic_all_touched
        local_dyn: set[tuple[str, str]] = set()
        self._dynamic_all_touched = local_dyn
        try:
            results: list[str] = []
            self.snapshot.get_decl(rel_path)

            for sym_id in self.local_defs.get((rel_path, name), ()):
                if sym_id not in results:
                    results.append(sym_id)

            for src_expr in self.aliases_by_name.get((rel_path, name), ()):
                for sym_id in self.resolve_name_in_module(
                    rel_path, src_expr, _visited=visited
                ):
                    if sym_id not in results:
                        results.append(sym_id)

            cur_mod = self.path_to_mod.get(rel_path, "")
            is_pkg = rel_path.endswith("/__init__.py")
            for imp in self.imports_by_alias.get((rel_path, name), ()):
                tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
                if imp.kind == "from":
                    target_path = self.mod_to_path.get(tmod)
                    if target_path:
                        for sym_id in self._module_exports(
                            target_path, imp.name, visited
                        ):
                            if sym_id not in results:
                                results.append(sym_id)
                    sub_path = self.mod_to_path.get(
                        f"{tmod}.{imp.name}" if tmod else imp.name
                    )
                    if sub_path:
                        mod_sym = make_symbol_id(sub_path, "__module__")
                        if mod_sym not in results:
                            results.append(mod_sym)
                elif imp.kind == "import":
                    target_path = self.mod_to_path.get(tmod)
                    if target_path:
                        mod_sym = make_symbol_id(target_path, "__module__")
                        if mod_sym not in results:
                            results.append(mod_sym)

            if not results and rel_path in self.star_imports_by_path:
                for imp in self.star_imports_by_path[rel_path]:
                    tmod = _resolve_relative_module(
                        cur_mod, is_pkg, imp.module, imp.level
                    )
                    target_path = self.mod_to_path.get(tmod)
                    if not target_path:
                        continue
                    tdecl = self.snapshot.get_decl(target_path)
                    if tdecl.static_all is not None and name not in tdecl.static_all:
                        continue
                    if tdecl.has_dynamic_all:
                        local_dyn.add((target_path, name))
                    for sym_id in self._module_exports(target_path, name, visited):
                        if sym_id not in results:
                            results.append(sym_id)
        finally:
            self._dynamic_all_touched = prev_dyn
            if local_dyn:
                prev_dyn.update(local_dyn)

        out = tuple(results)
        self._export_cache[key] = out
        if local_dyn:
            self._export_dyn_all[key] = tuple(sorted(local_dyn))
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
        if not self._all_indexed:
            self.ensure_path_indexed(rel_path)
        parts = expr.split(".")
        head = parts[0]

        if local_aliases and head in local_aliases:
            rewritten = local_aliases[head] + (
                "." + ".".join(parts[1:]) if len(parts) > 1 else ""
            )
            if rewritten != expr:
                return self.resolve_name_in_module(
                    rel_path, rewritten, extra_imports, None, visited
                )

        cur_mod = self.path_to_mod.get(rel_path, "")
        is_pkg = rel_path.endswith("/__init__.py")
        local_hits: list[str] = []
        for imp in extra_imports:
            if imp.kind != "star" and imp.alias == head:
                tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
                if imp.kind == "from":
                    tpath = self.mod_to_path.get(tmod)
                    if tpath and len(parts) == 1:
                        local_hits.extend(
                            self._module_exports(tpath, imp.name, visited)
                        )
                    else:
                        sub_path = self.mod_to_path.get(
                            f"{tmod}.{imp.name}" if tmod else imp.name
                        )
                        if sub_path and len(parts) == 2:
                            local_hits.extend(
                                self._module_exports(sub_path, parts[1], visited)
                            )
                elif imp.kind == "import":
                    full_mod = (
                        ".".join([imp.module, *parts[1:-1]])
                        if len(parts) > 1
                        else imp.module
                    )
                    tpath = self.mod_to_path.get(full_mod)
                    if tpath and len(parts) >= 2:
                        local_hits.extend(
                            self._module_exports(tpath, parts[-1], visited)
                        )
        if local_hits:
            return tuple(dict.fromkeys(local_hits))

        if len(parts) == 1:
            return self._module_exports(rel_path, head, visited)

        out: list[str] = []
        for imp in self.imports_by_alias.get((rel_path, head), ()):
            tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
            if imp.kind == "import":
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

    @staticmethod
    def parse_path_line_spec(spec: str) -> tuple[str, int] | None:
        """Parse `<path_or_module>:<positive_line>` when `::` is absent."""
        raw = spec.strip()
        if not raw or "::" in raw or ":" not in raw:
            return None
        lhs, line_str = raw.rsplit(":", 1)
        lhs = lhs.strip()
        line_str = line_str.strip()
        if not lhs or not line_str.isdigit():
            return None
        line = int(line_str)
        if line <= 0:
            return None
        return lhs, line

    def _suggest_paths(
        self, lhs: str, *, suffix_sym: str | None = None, limit: int = 5
    ) -> tuple[str, ...]:
        norm = normalize_rel_path(lhs)
        all_paths = sorted(self.snapshot.path_to_sha.keys())
        suffix_hits: list[str] = []
        if norm:
            for p in all_paths:
                if p == norm or p.endswith("/" + norm):
                    suffix_hits.append(p)
        if not suffix_hits and norm:
            low = norm.lower()
            base = low.rsplit("/", 1)[-1]
            for p in all_paths:
                if p.lower().endswith("/" + base) or p.lower() == base:
                    suffix_hits.append(p)
        close = difflib.get_close_matches(norm, all_paths, n=limit, cutoff=0.5)
        mod_close = difflib.get_close_matches(
            norm, sorted(self.mod_to_path.keys()), n=limit, cutoff=0.6
        )
        merged: list[str] = []
        for cand in [
            *suffix_hits,
            *close,
            *(self.mod_to_path[m] for m in mod_close),
        ]:
            if cand not in merged:
                merged.append(cand)
            if len(merged) >= limit:
                break
        if suffix_sym:
            return tuple(f"{p}::{suffix_sym}" for p in merged)
        return tuple(merged)

    def resolve_file_spec(
        self, file_spec: str, *, suffix_sym: str | None = None
    ) -> str:
        """Resolve a snapshot path or dotted module name, raising actionable suggestions on miss."""
        lhs = normalize_rel_path(file_spec)
        if lhs in self.snapshot.path_to_sha:
            return lhs
        if lhs in self.mod_to_path:
            return self.mod_to_path[lhs]
        suggestions = self._suggest_paths(lhs, suffix_sym=suffix_sym)
        msg = f"Module/path not found in snapshot: {lhs}"
        if suggestions:
            msg += ". Did you mean: " + ", ".join(suggestions)
        raise SymbolLookupError(
            msg,
            error_code="path_not_found",
            suggestions=suggestions,
        )

    def _is_known_stdlib_marker_base(self, path: str, expr: str) -> bool:
        if expr == "object":
            return True
        # Only pure typing/ABC markers with no runtime method implementations may be
        # skipped when assessing whether an external base could shadow a method.
        _PURE_MARKERS: dict[str, frozenset[str]] = {
            "typing": frozenset({"Generic", "Protocol"}),
            "typing_extensions": frozenset({"Generic", "Protocol"}),
            "abc": frozenset({"ABC"}),
        }
        decl = self.snapshot.get_decl(path)
        head, sep, tail = expr.partition(".")
        for imp in decl.imports:
            if imp.is_local:
                continue
            if imp.kind == "import" and imp.alias == head and sep:
                allowed = _PURE_MARKERS.get(imp.module)
                if allowed is not None and tail in allowed:
                    return True
            elif (
                imp.kind == "from" and imp.alias == head and not sep and imp.level == 0
            ):
                allowed = _PURE_MARKERS.get(imp.module)
                if allowed is not None and imp.name in allowed:
                    return True
        return False

    def _external_or_unresolved_bases(
        self, cid: str, *, include_markers: bool = False
    ) -> tuple[str, ...]:
        cnode = self.classes.get(cid)
        if cnode is None:
            return ()
        unknown: list[str] = []
        for bref in cnode.decl.bases:
            if not bref.is_static:
                if bref.expr not in unknown:
                    unknown.append(bref.expr)
                continue
            targets = self.resolve_name_in_module(cnode.path, bref.expr)
            if not any(bt in self.classes and bt != cid for bt in targets):
                if (
                    bref.expr != "object"
                    and bref.expr not in unknown
                    and (
                        include_markers
                        or not self._is_known_stdlib_marker_base(cnode.path, bref.expr)
                    )
                ):
                    unknown.append(bref.expr)
        return tuple(unknown)

    def resolve_line_spec(self, rel_path: str, line: int) -> TargetInfo:
        """Resolve `(rel_path, 1-indexed line)` to the innermost queryable declaration."""
        self.ensure_path_indexed(rel_path)
        decl = self.snapshot.get_decl(rel_path)
        if decl.parse_error:
            raise SymbolLookupError(
                f"Cannot resolve `{rel_path}:{line}` due to syntax error: {decl.parse_error}",
                error_code="parse_error",
            )

        # (span_len, granularity_rank, start_lineno, TargetInfo, canonical_mismatch_note, mro_cid)
        candidates: list[tuple[int, int, int, TargetInfo, str, str | None]] = []

        for fn in decl.functions:
            if fn.start_lineno <= line <= fn.end_lineno:
                cid = make_symbol_id(rel_path, fn.name)
                # Impact resolves classes ahead of same-named top-level functions.
                if cid in self.classes:
                    cnode_sh = self.classes[cid]
                    sh_note = (
                        f"line {line} is in conditional function `{fn.name}` at "
                        f"L{fn.start_lineno}-{fn.end_lineno} shadowed by class `{fn.name}`; "
                        f"resolved to canonical class L{cnode_sh.decl.start_lineno}-{cnode_sh.decl.end_lineno}"
                    )
                    ti_sh = TargetInfo(
                        symbol=cid,
                        path=rel_path,
                        line=cnode_sh.decl.start_lineno,
                        end_line=cnode_sh.decl.end_lineno,
                        granularity="class",
                    )
                    candidates.append(
                        (
                            fn.end_lineno - fn.start_lineno,
                            1,
                            fn.start_lineno,
                            ti_sh,
                            sh_note,
                            cid,
                        )
                    )
                    continue
                note = ""
                fnode = self.functions.get(cid)
                eff_start, eff_end = fn.start_lineno, fn.end_lineno
                if fnode is not None and fnode.decl.start_lineno != fn.start_lineno:
                    eff_start = fnode.decl.start_lineno
                    eff_end = fnode.decl.end_lineno
                    note = (
                        f"line {line} is in conditional duplicate `{fn.name}` at "
                        f"L{fn.start_lineno}-{fn.end_lineno}; resolved to canonical "
                        f"L{eff_start}-{eff_end}"
                    )
                ti = TargetInfo(
                    symbol=cid,
                    path=rel_path,
                    line=eff_start,
                    end_line=eff_end,
                    granularity="function",
                )
                candidates.append(
                    (
                        fn.end_lineno - fn.start_lineno,
                        1,
                        fn.start_lineno,
                        ti,
                        note,
                        None,
                    )
                )

        for cls in decl.classes:
            if not (cls.start_lineno <= line <= cls.end_lineno):
                continue
            cid = make_symbol_id(rel_path, cls.name)
            cnode = self.classes.get(cid)
            is_canon_cls = (
                cnode is not None and cnode.decl.start_lineno == cls.start_lineno
            )
            canon_cls_start = (
                cnode.decl.start_lineno if cnode is not None else cls.start_lineno
            )
            canon_cls_end = (
                cnode.decl.end_lineno if cnode is not None else cls.end_lineno
            )
            cls_note = (
                ""
                if is_canon_cls or cnode is None
                else (
                    f"line {line} is in conditional duplicate `{cls.name}` at "
                    f"L{cls.start_lineno}-{cls.end_lineno}; resolved to canonical "
                    f"L{canon_cls_start}-{canon_cls_end}"
                )
            )
            ti_cls = TargetInfo(
                symbol=cid,
                path=rel_path,
                line=canon_cls_start,
                end_line=canon_cls_end,
                granularity="class",
            )
            candidates.append(
                (
                    cls.end_lineno - cls.start_lineno,
                    2,
                    cls.start_lineno,
                    ti_cls,
                    cls_note,
                    cid if cid in self.classes else None,
                )
            )
            for m in cls.methods:
                if not (m.start_lineno <= line <= m.end_lineno):
                    continue
                canon_m = self.class_defines_method(cid, m.symbol_key)
                if canon_m is None:
                    # Method exists only in a non-canonical conditional class branch;
                    # fall back to the canonical class so the returned ID stays queryable.
                    fb_note = (
                        f"line {line} is in non-canonical conditional method "
                        f"`{cls.name}.{m.symbol_key}` at L{m.start_lineno}-{m.end_lineno}; "
                        f"resolved to canonical class `{cls.name}`"
                    )
                    candidates.append(
                        (
                            m.end_lineno - m.start_lineno,
                            0,
                            m.start_lineno,
                            ti_cls,
                            fb_note,
                            cid if cid in self.classes else None,
                        )
                    )
                    continue
                m_note = ""
                if (
                    canon_m.symbol_key != m.symbol_key
                    or canon_m.start_lineno != m.start_lineno
                ):
                    m_note = (
                        f"line {line} is in conditional duplicate `{cls.name}.{m.symbol_key}` "
                        f"at L{m.start_lineno}-{m.end_lineno}; resolved to canonical "
                        f"`{cls.name}.{canon_m.symbol_key}` at L{canon_m.start_lineno}-{canon_m.end_lineno}"
                    )
                ti_m = TargetInfo(
                    symbol=make_symbol_id(rel_path, f"{cls.name}.{canon_m.symbol_key}"),
                    path=rel_path,
                    line=canon_m.start_lineno,
                    end_line=canon_m.end_lineno,
                    granularity="method",
                )
                candidates.append(
                    (
                        m.end_lineno - m.start_lineno,
                        0,
                        m.start_lineno,
                        ti_m,
                        m_note,
                        cid if cid in self.classes else None,
                    )
                )
            for cattr in cls.class_attrs:
                if not (cattr.lineno <= line <= cattr.end_lineno):
                    continue
                # Impact resolves methods ahead of same-named class attributes; stay consistent.
                shadowing_m = self.class_defines_method(cid, cattr.name)
                if shadowing_m is not None:
                    sh_note = (
                        f"line {line} assigns class attribute `{cls.name}.{cattr.name}` "
                        f"shadowing method `{cls.name}.{shadowing_m.symbol_key}`; "
                        f"resolved to method"
                    )
                    ti_sh = TargetInfo(
                        symbol=make_symbol_id(
                            rel_path, f"{cls.name}.{shadowing_m.symbol_key}"
                        ),
                        path=rel_path,
                        line=shadowing_m.start_lineno,
                        end_line=shadowing_m.end_lineno,
                        granularity="method",
                    )
                    candidates.append(
                        (
                            cattr.end_lineno - cattr.lineno,
                            0,
                            cattr.lineno,
                            ti_sh,
                            sh_note,
                            cid if cid in self.classes else None,
                        )
                    )
                    continue
                canon_attr = (
                    next(
                        (a for a in cnode.decl.class_attrs if a.name == cattr.name),
                        None,
                    )
                    if cnode is not None
                    else None
                )
                if canon_attr is None:
                    fb_note = (
                        f"line {line} is in non-canonical conditional class attribute "
                        f"`{cls.name}.{cattr.name}` at L{cattr.lineno}-{cattr.end_lineno}; "
                        f"resolved to canonical class `{cls.name}`"
                    )
                    candidates.append(
                        (
                            cattr.end_lineno - cattr.lineno,
                            0,
                            cattr.lineno,
                            ti_cls,
                            fb_note,
                            cid if cid in self.classes else None,
                        )
                    )
                    continue
                attr_note = ""
                if canon_attr.lineno != cattr.lineno:
                    attr_note = (
                        f"line {line} is in conditional duplicate `{cls.name}.{cattr.name}` "
                        f"at L{cattr.lineno}-{cattr.end_lineno}; resolved to canonical "
                        f"L{canon_attr.lineno}-{canon_attr.end_lineno}"
                    )
                ti_a = TargetInfo(
                    symbol=make_symbol_id(rel_path, f"{cls.name}.{canon_attr.name}"),
                    path=rel_path,
                    line=canon_attr.lineno,
                    end_line=canon_attr.end_lineno,
                    granularity="class_attr",
                )
                candidates.append(
                    (
                        cattr.end_lineno - cattr.lineno,
                        0,
                        cattr.lineno,
                        ti_a,
                        attr_note,
                        None,
                    )
                )

        if not candidates:
            nearest: list[tuple[int, str]] = []
            for fn in decl.functions:
                dist = min(abs(line - fn.start_lineno), abs(line - fn.end_lineno))
                nearest.append((dist, make_symbol_id(rel_path, fn.name)))
            for cls in decl.classes:
                dist = min(abs(line - cls.start_lineno), abs(line - cls.end_lineno))
                nearest.append((dist, make_symbol_id(rel_path, cls.name)))
                cid = make_symbol_id(rel_path, cls.name)
                for m in cls.methods:
                    if self.class_defines_method(cid, m.symbol_key) is not None:
                        mdist = min(
                            abs(line - m.start_lineno), abs(line - m.end_lineno)
                        )
                        nearest.append(
                            (
                                mdist,
                                make_symbol_id(rel_path, f"{cls.name}.{m.symbol_key}"),
                            )
                        )
            nearest.sort(key=lambda pair: (pair[0], pair[1]))
            suggestions = tuple(dict.fromkeys(sym for _, sym in nearest))[:5]
            msg = f"No queryable symbol encloses `{rel_path}:{line}`"
            if suggestions:
                msg += ". Nearest symbols: " + ", ".join(suggestions)
            raise SymbolLookupError(
                msg,
                error_code="no_enclosing_symbol",
                suggestions=suggestions,
            )

        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        _, _, _, best, note, mro_cid = candidates[0]
        mro_names = self.get_mro_names(mro_cid) if mro_cid is not None else ()

        # Surface nested closure fallback explicitly when line falls inside a local function.
        notes: list[str] = [note] if note else []
        if best.granularity in ("function", "method"):
            body = self.snapshot.get_bodies({rel_path}).get(rel_path)
            nested_matches: list[tuple[int, str]] = []
            outer_tail = symbol_name(best.symbol)
            outer_cls, _, outer_fn = (
                outer_tail.partition(".")
                if best.granularity == "method"
                else ("", "", outer_tail)
            )
            outer_prefixes: tuple[str, ...] = (outer_fn + ".",)
            outer_fn_base = outer_fn.split("#", 1)[0]
            if outer_fn_base != outer_fn:
                outer_prefixes = (outer_fn + ".", outer_fn_base + ".")
            for sc in body.scopes if body is not None else ():
                if not sc.owner_func or "." not in sc.owner_func:
                    continue
                if sc.start_lineno <= line <= sc.end_lineno:
                    if best.granularity == "method":
                        if sc.owner_class != outer_cls:
                            continue
                    elif sc.owner_class is not None:
                        continue
                    if sc.owner_func.startswith(outer_prefixes):
                        nested_matches.append(
                            (sc.end_lineno - sc.start_lineno, sc.owner_func)
                        )
            if nested_matches:
                nested_matches.sort(key=lambda x: x[0])
                nested_name = nested_matches[0][1]
                notes.append(
                    f"line {line} is inside nested function `{nested_name}`; "
                    f"resolved to enclosing queryable symbol"
                )

        return TargetInfo(
            symbol=best.symbol,
            path=best.path,
            line=best.line,
            end_line=best.end_line,
            granularity=best.granularity,
            mro=mro_names,
            fallback_reason="; ".join(notes),
        )

    def resolve_target_spec(self, symbol_spec: str) -> TargetInfo:
        """Parse `<path_or_module>::<QualName>` or `<path_or_module>:<line>` into a concrete TargetInfo."""
        line_parsed = self.parse_path_line_spec(symbol_spec)
        if line_parsed is not None:
            lhs, line = line_parsed
            rel_path = self.resolve_file_spec(lhs)
            return self.resolve_line_spec(rel_path, line)

        if "::" not in symbol_spec:
            raise ValueError(
                f"Symbol must be formatted as `<path_or_module>::<QualName>` or `<path>:<line>`, got: {symbol_spec}"
            )
        lhs_raw, rhs = symbol_spec.split("::", 1)
        rhs = rhs.strip()
        rel_path = self.resolve_file_spec(lhs_raw, suffix_sym=rhs)
        self.ensure_path_indexed(rel_path)

        if "." in rhs:
            cls_name, member = rhs.split(".", 1)
            cid = make_symbol_id(rel_path, cls_name)
            if cid not in self.classes:
                decl = self.snapshot.get_decl(rel_path)
                cls_names = [c.name for c in decl.classes]
                fn_names = [f.name for f in decl.functions]
                close = difflib.get_close_matches(cls_name, cls_names, n=5, cutoff=0.4)
                pool = list(dict.fromkeys([*close, *cls_names[:5]]))
                suggestions = tuple(make_symbol_id(rel_path, c) for c in pool[:5])
                msg = f"Class not found: {cid}"
                if cls_name in fn_names:
                    fn_sym = make_symbol_id(rel_path, cls_name)
                    suggestions = (fn_sym, *suggestions)[:5]
                    msg += f" (`{cls_name}` is a top-level function: {fn_sym})"
                elif suggestions:
                    msg += ". Classes in file: " + ", ".join(suggestions)
                raise SymbolLookupError(
                    msg,
                    error_code="class_not_found",
                    suggestions=suggestions,
                )
            cnode = self.classes[cid]
            mdecl = self.class_defines_method(cid, member)
            if mdecl:
                mro_names = self.get_mro_names(cid)
                return TargetInfo(
                    symbol=make_symbol_id(rel_path, f"{cls_name}.{mdecl.symbol_key}"),
                    path=rel_path,
                    line=mdecl.start_lineno,
                    end_line=mdecl.end_lineno,
                    granularity="method",
                    mro=mro_names,
                )
            for cattr in cnode.decl.class_attrs:
                if cattr.name == member:
                    return TargetInfo(
                        symbol=make_symbol_id(rel_path, f"{cls_name}.{cattr.name}"),
                        path=rel_path,
                        line=cattr.lineno,
                        end_line=cattr.end_lineno,
                        granularity="class_attr",
                    )

            # Actionable diagnostics: check init rebinds, MRO base providers, and fuzzy local members.
            suggestions_list: list[str] = []
            hints: list[str] = []

            rebinds = [rb for rb in cnode.decl.init_rebinds if rb.attr_name == member]
            if rebinds:
                chains = ", ".join(
                    dict.fromkeys(
                        f"self.{rb.attr_name} = {rb.target_chain}" for rb in rebinds
                    )
                )
                hints.append(f"rebound on self ({chains})")

            mro_ids = self.get_mro(cid)
            inherited_providers: list[str] = []
            unresolved_before_provider: list[str] = []
            seen_unresolved: set[str] = set()
            for idx_b in self._external_or_unresolved_bases(cid):
                if idx_b not in seen_unresolved:
                    seen_unresolved.add(idx_b)
                    unresolved_before_provider.append(idx_b)
            for base_cid in mro_ids[1:]:
                if base_cid not in self.classes:
                    continue
                base_m = self.class_defines_method(base_cid, member)
                base_node = self.classes[base_cid]
                if base_m is not None:
                    prov = make_symbol_id(
                        base_node.path, f"{base_node.decl.name}.{base_m.symbol_key}"
                    )
                    if prov not in inherited_providers:
                        inherited_providers.append(prov)
                    break
                if any(a.name == member for a in base_node.decl.class_attrs):
                    prov = make_symbol_id(
                        base_node.path, f"{base_node.decl.name}.{member}"
                    )
                    if prov not in inherited_providers:
                        inherited_providers.append(prov)
                    break
                for idx_b in self._external_or_unresolved_bases(base_cid):
                    if idx_b not in seen_unresolved:
                        seen_unresolved.add(idx_b)
                        unresolved_before_provider.append(idx_b)

            if inherited_providers:
                prov = inherited_providers[0]
                suggestions_list.append(prov)
                if unresolved_before_provider:
                    hints.append(
                        f"candidate MRO provider: {prov} "
                        f"(note: external/unresolved base(s) {', '.join(unresolved_before_provider[:3])} may shadow it; "
                        f"querying base covers all its subclasses)"
                    )
                else:
                    hints.append(
                        f"inherited from MRO provider: {prov} "
                        f"(querying base covers all its subclasses)"
                    )

            local_members = list(
                dict.fromkeys(
                    [
                        *(m.symbol_key for m in cnode.decl.methods),
                        *(a.name for a in cnode.decl.class_attrs),
                    ]
                )
            )
            fuzzy_members = difflib.get_close_matches(
                member, local_members, n=5, cutoff=0.45
            )
            for fm in fuzzy_members:
                cand = make_symbol_id(rel_path, f"{cls_name}.{fm}")
                if cand not in suggestions_list:
                    suggestions_list.append(cand)
            if not suggestions_list and local_members:
                for lm in local_members[:5]:
                    suggestions_list.append(
                        make_symbol_id(rel_path, f"{cls_name}.{lm}")
                    )

            msg = f"Member `{member}` not found on `{cid}`"
            if hints:
                msg += ". " + "; ".join(hints)
            elif suggestions_list:
                msg += ". Defined members: " + ", ".join(suggestions_list[:5])
            raise SymbolLookupError(
                msg,
                error_code="member_not_found",
                suggestions=tuple(suggestions_list[:5]),
            )

        cid = make_symbol_id(rel_path, rhs)
        if cid in self.classes:
            cnode = self.classes[cid]
            mro_names = self.get_mro_names(cid)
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
        resolved = self.resolve_name_in_module(rel_path, rhs)
        if resolved:
            first = resolved[0]
            if first in self.classes:
                cnode = self.classes[first]
                mro_names = self.get_mro_names(first)
                return TargetInfo(
                    symbol=first,
                    path=cnode.path,
                    line=cnode.decl.start_lineno,
                    end_line=cnode.decl.end_lineno,
                    granularity="class",
                    mro=mro_names,
                )
        decl = self.snapshot.get_decl(rel_path)
        candidates = sorted(
            {
                make_symbol_id(rel_path, f"{cls.name}.{method.symbol_key}")
                for cls in decl.classes
                for method in cls.methods
                if method.name == rhs or method.symbol_key == rhs
            }
        )
        message = f"Symbol `{rhs}` not found in `{rel_path}`"
        if candidates:
            message += ". Local methods for --symbol: " + ", ".join(candidates)
            raise SymbolLookupError(
                message,
                error_code="symbol_not_found",
                suggestions=tuple(candidates[:5]),
            )
        top_names = list(
            dict.fromkeys(
                [*(c.name for c in decl.classes), *(f.name for f in decl.functions)]
            )
        )
        fuzzy_top = difflib.get_close_matches(rhs, top_names, n=5, cutoff=0.45)
        pool = fuzzy_top if fuzzy_top else top_names[:5]
        suggestions = tuple(make_symbol_id(rel_path, n) for n in pool[:5])
        if suggestions:
            message += ". Defined symbols in file: " + ", ".join(suggestions)
        raise SymbolLookupError(
            message,
            error_code="symbol_not_found",
            suggestions=suggestions,
        )

    # ── Local Receiver & Type-Hint Resolution ───────────────────────────────

    def _resolve_body_name(
        self,
        path: str,
        expr: str,
        scope: ScopeBodyFacts,
        lineno: int,
        aliases: dict[str, str] | None = None,
        col_offset: int | None = None,
    ) -> tuple[str, ...]:
        """Resolve a call or reference without treating local bindings as module imports."""
        head = expr.partition(".")[0]
        if aliases and head in aliases:
            resolved_all: list[str] = []
            for hint in reversed(scope.local_types):
                if hint.var_name != head or not _binding_visible(
                    scope, hint.lineno, hint.col_offset, lineno, col_offset
                ):
                    continue
                if hint.origin == "alias":
                    rhs = hint.type_expr
                    if rhs.partition(".")[0] in scope.shadowed_names:
                        continue
                    for r in self.resolve_name_in_module(
                        path, rhs + expr[len(head) :], scope.local_imports
                    ):
                        if r not in resolved_all:
                            resolved_all.append(r)
                elif hint.origin in ("ctor", "new", "rebind", "mock_spec"):
                    break
            return tuple(resolved_all)
        if head in scope.shadowed_names:
            # Function locals bind throughout the function; class bodies evaluate RHS first.
            if scope.owner_func:
                return ()
            owner = self.classes.get(make_symbol_id(path, scope.owner_class or ""))
            if owner and any(
                a.name == head and a.end_lineno < lineno for a in owner.decl.class_attrs
            ):
                return ()
        return self.resolve_name_in_module(path, expr, scope.local_imports)

    def _resolve_scope_local_type(
        self,
        rel_path: str,
        scope: ScopeBodyFacts,
        receiver: str,
        owner_cls_id: str | None,
        fixture_types: dict[str, FixtureInfo] | None = None,
        *,
        lineno: int = 0,
        col_offset: int | None = None,
    ) -> list[tuple[str, str]]:
        return self._resolve_receiver(
            rel_path,
            scope,
            receiver,
            owner_cls_id,
            fixture_types,
            lineno=lineno,
            col_offset=col_offset,
        )[0]

    def _resolve_receiver(
        self,
        rel_path: str,
        scope: ScopeBodyFacts,
        receiver: str,
        owner_cls_id: str | None,
        fixture_types: dict[str, FixtureInfo] | None = None,
        *,
        lineno: int = 0,
        col_offset: int | None = None,
    ) -> tuple[list[tuple[str, str]], bool]:
        """Return resolved alternatives and whether any visible branch remains open."""
        out: list[tuple[str, str]] = []
        unresolved = False
        loc_aliases = {
            lt.var_name: lt.type_expr
            for lt in scope.local_types
            if lt.origin == "alias"
            and lt.type_expr.partition(".")[0] not in scope.shadowed_names
            and _binding_visible(scope, lt.lineno, lt.col_offset, lineno, col_offset)
        }
        if receiver.partition(".")[0] in loc_aliases:
            unresolved = True
        for lt in scope.local_types:
            if lt.var_name != receiver or lt.origin == "alias":
                continue
            if lt.origin == "subscript":
                if (lt.lineno, lt.col_offset) != (lineno, col_offset):
                    continue
            elif not _binding_visible(
                scope, lt.lineno, lt.col_offset, lineno, col_offset
            ):
                continue
            if lt.origin == "shadowed":
                return [], True
            if lt.origin == "container_iter":
                unresolved = True
                if lt.type_expr.startswith("self.") and owner_cls_id:
                    members, unknown = self._resolve_receiver(
                        rel_path,
                        scope,
                        lt.type_expr,
                        owner_cls_id,
                        fixture_types,
                        lineno=lineno,
                        col_offset=col_offset,
                    )
                    unresolved |= unknown or not members
                    out.extend((cid, "container_iter") for cid, _ in members)
                    continue
                if lt.type_expr.partition(".")[0] in scope.shadowed_names:
                    continue
            origin = lt.origin
            if origin in ("cond_ctor", "cond_new"):
                unresolved = True
            if receiver in ("self", "cls") and owner_cls_id:
                origin = f"{receiver}_{origin}"
            before = len(out)
            if lt.origin != "annotation":
                if lt.type_expr.partition(".")[0] in loc_aliases:
                    unresolved = True
                resolved_cids = self._resolve_body_name(
                    rel_path,
                    lt.type_expr,
                    scope,
                    lt.lineno,
                    loc_aliases,
                    lt.col_offset,
                )
            else:
                resolved_cids = self.resolve_name_in_module(
                    rel_path, lt.type_expr, scope.local_imports, loc_aliases
                )
            for cid in resolved_cids:
                if cid in self.classes:
                    out.append((cid, origin))
            unresolved |= len(out) == before

        if receiver == "self" and owner_cls_id and not out:
            return [(owner_cls_id, "self")], unresolved
        if receiver == "cls" and owner_cls_id and not out:
            if any(
                lt.var_name == "cls"
                and lt.origin == "rebind"
                and _binding_visible(
                    scope, lt.lineno, lt.col_offset, lineno, col_offset
                )
                for lt in scope.local_types
            ):
                return [], True
            owner_node = self.classes.get(owner_cls_id)
            if owner_node and scope.owner_func:
                top_fn = scope.owner_func.split(".", 1)[0]
                mdecl = next(
                    (
                        m
                        for m in owner_node.decl.methods
                        if m.symbol_key == top_fn or m.name == top_fn
                    ),
                    None,
                )
                if mdecl is not None and mdecl.is_classmethod:
                    return [(owner_cls_id, "cls")], unresolved

        if (
            receiver.startswith("self.")
            and owner_cls_id
            and owner_cls_id in self.classes
            and not any(origin in ("ctor", "new") for _, origin in out)
        ):
            attr = receiver[len("self.") :]
            for anc in self.get_mro(owner_cls_id):
                anode = self.classes.get(anc)
                if not anode:
                    continue
                for sb in anode.decl.init_submodules:
                    if anc == owner_cls_id and not _binding_visible(
                        scope, sb.end_lineno, sb.end_col_offset, lineno, col_offset
                    ):
                        continue
                    if sb.attr_name == attr and self._accepts_submodule_bind(sb):
                        for cid in self.resolve_name_in_module(anode.path, sb.rhs_expr):
                            if cid in self.classes:
                                out.append((cid, "self_attr"))
        if out:
            return list(dict.fromkeys(out)), unresolved

        if (
            fixture_types
            and receiver in fixture_types
            and receiver in scope.fixture_params
        ):
            fixture = fixture_types[receiver]
            if fixture.bound_class_ids:
                return [(cid, "fixture") for cid in fixture.bound_class_ids], unresolved

        direct = self._resolve_body_name(
            rel_path, receiver, scope, lineno, loc_aliases, col_offset
        )
        return [(cid, "class_ref") for cid in direct if cid in self.classes], unresolved

    # ── Candidate Frontier & Reverse Indices ────────────────────────────────

    def paths_with_tokens(self, tokens: Iterable[str]) -> set[str]:
        """Demand-scan snapshot token sets for the requested identifiers and memoize per token."""
        tok_list = [t for t in tokens if t]
        if not tok_list:
            return set()
        uncached = [
            t for t in dict.fromkeys(tok_list) if t not in self._token_hits_cache
        ]
        if uncached:
            if len(self.snapshot.tokens) < len(self._sha_to_paths):
                self.snapshot.ensure_decls(
                    self.snapshot.path_to_sha.keys(), load_tokens=True
                )
            hits_by_tok: dict[str, set[str]] = {t: set() for t in uncached}
            sha_to_paths = self._sha_to_paths
            snap_tokens = self.snapshot.tokens
            if len(uncached) == 1:
                t0 = uncached[0]
                dst = hits_by_tok[t0]
                for sha, paths in sha_to_paths.items():
                    toks = snap_tokens.get(sha)
                    if toks and t0 in toks:
                        dst.update(paths)
            else:
                for sha, paths in sha_to_paths.items():
                    toks = snap_tokens.get(sha)
                    if not toks:
                        continue
                    for t in uncached:
                        if t in toks:
                            hits_by_tok[t].update(paths)
            self._token_hits_cache.update(hits_by_tok)
        out: set[str] = set()
        for t in tok_list:
            out.update(self._token_hits_cache[t])
        return out

    def _collect_aliases_of_symbol(self, canonical_id: str) -> list[AliasRecord]:
        """Return module-level aliases resolving to `canonical_id`."""
        rev = self._reverse_aliases_cache
        if rev is None:
            rev = defaultdict(list)
            for p in self._paths_with_aliases:
                decl = self.snapshot.get_decl(p)
                for al in decl.top_aliases:
                    res = self.resolve_name_in_module(p, al.source_expr)
                    self_id = make_symbol_id(p, al.target_name)
                    for target_id in res:
                        if target_id != self_id:
                            rev[target_id].append(
                                AliasRecord(
                                    path=p, alias_name=al.target_name, lineno=al.lineno
                                )
                            )
            self._reverse_aliases_cache = rev
        return list(rev.get(canonical_id, ()))

    def _reverse_importers_closure(
        self, paths: set[str], max_depth: int = 2
    ) -> set[str]:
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
                anc_mod = mod
                parent_mod = mod.rsplit(".", 1)[0] if "." in mod else ""
                while "." in anc_mod:
                    anc_mod, sub_name = anc_mod.rsplit(".", 1)
                    for bare_imp in self.reverse_bare_pkg_importers.get(anc_mod, ()):
                        if bare_imp not in out:
                            out.add(bare_imp)
                            nxt.add(bare_imp)
                    if anc_mod == parent_mod:
                        pkg_path = self.mod_to_path.get(anc_mod)
                        if pkg_path and pkg_path not in out:
                            pdecl = self.snapshot.get_decl(pkg_path)
                            if pdecl.has_dynamic_all or (
                                pdecl.static_all is not None
                                and sub_name in pdecl.static_all
                            ):
                                out.add(pkg_path)
                                nxt.add(pkg_path)
            frontier = nxt
            if not frontier:
                break
        return out

    def _reexport_paths(self, symbols: set[str]) -> set[str]:
        """Follow matching from-imports and module-qualified imports referencing re-exported names."""
        pending = [(symbol_path(cid), symbol_name(cid)) for cid in symbols]
        seen = set(pending)
        paths: set[str] = set()
        while pending:
            path, name = pending.pop()
            mod = self.path_to_mod[path]
            for importer in self.reverse_module_importers.get(f"{mod}.{name}", ()):
                for imp in self.snapshot.get_decl(importer).imports:
                    if imp.kind != "from" or imp.name != name:
                        continue
                    key = (importer, imp.alias)
                    if (
                        key in seen
                        or _resolve_relative_module(
                            self.path_to_mod[importer],
                            importer.endswith("/__init__.py"),
                            imp.module,
                            imp.level,
                        )
                        != mod
                    ):
                        continue
                    seen.add(key)
                    paths.add(importer)
                    pending.append(key)
            for importer in self.reverse_module_importers.get(mod, ()):
                if importer in paths:
                    continue
                imp_mod = self.path_to_mod[importer]
                imp_is_pkg = importer.endswith("/__init__.py")
                imports_mod = False
                for imp in self.snapshot.get_decl(importer).imports:
                    if imp.kind == "import" and imp.module == mod:
                        imports_mod = True
                        break
                    if imp.kind == "from" and imp.name:
                        parent = _resolve_relative_module(
                            imp_mod, imp_is_pkg, imp.module, imp.level
                        )
                        target_mod = f"{parent}.{imp.name}" if parent else imp.name
                        if target_mod == mod:
                            imports_mod = True
                            break
                if imports_mod and name in self.snapshot.get_tokens(importer):
                    paths.add(importer)
        return paths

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

        for cid in closure_classes:
            cpath = symbol_path(cid)
            cands.add(cpath)
            base_paths.add(cpath)
            for holder in self.submod_holders.get(cid, ()):
                cands.add(holder.holder_path)
                base_paths.add(holder.holder_path)
            for host_cid in self.mixin_hosts.get(cid, ()):
                hp = symbol_path(host_cid)
                cands.add(hp)
                base_paths.add(hp)
            for anc in self.get_mro(cid)[1:]:
                ap = symbol_path(anc)
                cands.add(ap)
                base_paths.add(ap)

        cands.update(self._reverse_importers_closure(base_paths, max_depth=2))
        reexport_seeds = set(closure_classes)
        if target.granularity == "function":
            reexport_seeds.add(target.symbol)
        cands.update(self._reexport_paths(reexport_seeds))

        tok_seeds: set[str] = set(alias_names)
        for cid in closure_classes:
            tok_seeds.add(symbol_name(cid))
        sym_tail = symbol_name(target.symbol)
        if target.granularity == "function":
            tok_seeds.add(sym_tail)
        elif target.granularity == "method":
            mname = sym_tail.split(".", 1)[1].split("#", 1)[0]
            if (
                mname not in ("__init__", "forward", "__call__")
                and mname not in _COMMON_BUILTIN_ATTRS
            ):
                tok_seeds.add(mname)
        elif target.granularity == "class":
            tok_seeds.add(sym_tail)
        elif target.granularity == "class_attr":
            aname = sym_tail.split(".", 1)[1]
            if aname not in _COMMON_BUILTIN_ATTRS:
                tok_seeds.add(aname)

        cands.update(self.paths_with_tokens(tok_seeds))

        extra_fix_cands: set[str] = set()
        fix_queries: list[tuple[str, str]] = []
        for cp in cands:
            if PurePosixPath(cp).name != "conftest.py":
                continue
            cdir = PurePosixPath(cp).parent.as_posix()
            cdir_prefix = "" if cdir == "." else cdir + "/"
            cdecl = self.snapshot.get_decl(cp)
            for fn in cdecl.functions:
                if fn.is_fixture:
                    fix_queries.append((fn.name, cdir_prefix))
        if fix_queries:
            self.paths_with_tokens([fn_name for fn_name, _ in fix_queries])
            for fn_name, cdir_prefix in fix_queries:
                for tp in self._token_hits_cache.get(fn_name, ()):
                    if (
                        not cdir_prefix or tp.startswith(cdir_prefix)
                    ) and self._is_test_path(tp) is not None:
                        extra_fix_cands.add(tp)
        cands.update(extra_fix_cands)

        return cands

    def _is_test_path(self, rel_path: str) -> str | None:
        return self.adapter.classify_test_subsystem(rel_path)

    def get_rev_compose(self) -> dict[str, set[str]]:
        if self._rev_compose_cache is not None:
            return self._rev_compose_cache
        rev_compose: dict[str, set[str]] = defaultdict(set)
        for target_cls, holders in self.submod_holders.items():
            for holder in holders:
                rev_compose[target_cls].add(
                    make_symbol_id(holder.holder_path, holder.holder_cls)
                )
        for cid, cnode in self.classes.items():
            for m in cnode.decl.methods:
                if m.name == "__init__":
                    for _, def_expr in m.default_class_args:
                        for tc in self.resolve_name_in_module(cnode.path, def_expr):
                            if tc in self.classes:
                                rev_compose[tc].add(cid)
        self._rev_compose_cache = rev_compose
        return rev_compose

    def analyze_symbol(
        self,
        symbol_spec: str,
        context: dict[str, str] | None = None,
        max_hops: int = 4,
        exhaustive: bool = False,
    ) -> ImpactReport:
        """Delegate reverse impact analysis for a single symbol to `hamlets.core.impact`."""
        from hamlets.core.impact import analyze_symbol_impact

        self.ensure_full_impact_graph()
        return analyze_symbol_impact(
            self,
            symbol_spec,
            context=context,
            max_hops=max_hops,
            exhaustive=exhaustive,
        )

    @staticmethod
    def _find_scope(
        body: BodyFacts | None, cls_name: str | None, func_key: str
    ) -> ScopeBodyFacts | None:
        if not body:
            return None
        for sc in body.scopes:
            if sc.owner_class == cls_name and sc.owner_func == func_key:
                return sc
        return None
