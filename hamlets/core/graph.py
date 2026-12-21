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
from collections import defaultdict
from collections.abc import Iterable

from hamlets.adapters.base import GenericAdapter, RegistryEntry, RepoConventions
from hamlets.core import (
    graph_candidates as _candidates,
)
from hamlets.core import (
    graph_hierarchy as _hierarchy,
)
from hamlets.core import (
    graph_resolution as _resolution,
)
from hamlets.core import (
    graph_types as _types,
)
from hamlets.core.facts import (
    BodyFacts,
    ImportFact,
    MethodDecl,
    ScopeBodyFacts,
)
from hamlets.core.graph_primitives import (
    ClassNode,
    FuncNode,
    _detect_source_roots,
    _path_to_module,
    _resolve_relative_module,
)
from hamlets.core.graph_primitives import SymbolLookupError as SymbolLookupError
from hamlets.core.snapshot import SourceSnapshot
from hamlets.schema import (
    ImpactReport,
    TargetInfo,
    UnresolvedItem,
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
        self.submod_holders: dict[str, set[tuple[str, str, str, int, bool]]] = (
            defaultdict(set)
        )
        self.rebind_targets: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(
            list
        )
        self._sha_to_paths: dict[str, list[str]] = defaultdict(list)
        self._token_hits_cache: dict[str, set[str]] = {}
        self._paths_with_aliases: list[str] = []
        self._reverse_aliases_cache: dict[str, list[tuple[str, str, int]]] | None = None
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
            fid = f"{rel_path}::{fn.name}"
            self.functions[fid] = FuncNode(fid, rel_path, fn)
            if fid not in self.local_defs[(rel_path, fn.name)]:
                self.local_defs[(rel_path, fn.name)].append(fid)

        for cls in decl.classes:
            cid = f"{rel_path}::{cls.name}"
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

    def _build_phase1(self) -> None:
        _hierarchy.build_phase1(self)

    def ensure_full_impact_graph(self) -> None:
        if not self._phase1_complete:
            _hierarchy.build_phase1(self)
        _hierarchy.ensure_registry(self)

    def ensure_registry(self) -> None:
        _hierarchy.ensure_registry(self)

    def get_direct_bases(self, class_id: str) -> list[str]:
        return _hierarchy.get_direct_bases(self, class_id)

    def get_mro(self, class_id: str, _stack: set[str] | None = None) -> tuple[str, ...]:
        return _hierarchy.get_mro(self, class_id, _stack)

    def get_transitive_subclasses(self, class_id: str) -> set[str]:
        return _hierarchy.get_transitive_subclasses(self, class_id)

    def class_defines_method(
        self, class_id: str, method_name: str
    ) -> MethodDecl | None:
        return _hierarchy.class_defines_method(self, class_id, method_name)

    def _next_method_provider(
        self, mro: tuple[str, ...], after_cls: str, method_name: str
    ) -> str | None:
        return _hierarchy.next_method_provider(self, mro, after_cls, method_name)

    def classify_schema_class(self, cls_id: str) -> tuple[bool, str]:
        return _hierarchy.classify_schema_class(self, cls_id)

    def _module_exports(
        self, rel_path: str, name: str, visited: set[tuple[str, str]]
    ) -> tuple[str, ...]:
        return _resolution.module_exports(self, rel_path, name, visited)

    def resolve_name_in_module(
        self,
        rel_path: str,
        expr: str,
        extra_imports: tuple[ImportFact, ...] = (),
        local_aliases: dict[str, str] | None = None,
        _visited: set[tuple[str, str]] | None = None,
    ) -> tuple[str, ...]:
        return _resolution.resolve_name_in_module(
            self, rel_path, expr, extra_imports, local_aliases, _visited
        )

    def resolve_target_spec(self, symbol_spec: str) -> TargetInfo:
        return _resolution.resolve_target_spec(self, symbol_spec)

    def _resolve_body_name(
        self,
        path: str,
        expr: str,
        scope: ScopeBodyFacts,
        lineno: int,
        aliases: dict[str, str] | None = None,
    ) -> tuple[str, ...]:
        return _types.resolve_body_name(self, path, expr, scope, lineno, aliases)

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
        return _types.resolve_scope_local_type(
            self,
            rel_path,
            scope,
            receiver,
            owner_cls_id,
            fixture_types,
            lineno=lineno,
        )

    def paths_with_tokens(self, tokens: Iterable[str]) -> set[str]:
        return _candidates.paths_with_tokens(self, tokens)

    def _collect_aliases_of_symbol(
        self, canonical_id: str
    ) -> list[tuple[str, str, int]]:
        return _candidates.collect_aliases_of_symbol(self, canonical_id)

    def _reverse_importers_closure(
        self, paths: set[str], max_depth: int = 2
    ) -> set[str]:
        return _candidates.reverse_importers_closure(self, paths, max_depth)

    def _sound_candidate_files(
        self,
        target: TargetInfo,
        closure_classes: set[str],
        alias_names: set[str],
        exhaustive: bool,
    ) -> set[str]:
        return _candidates.sound_candidate_files(
            self, target, closure_classes, alias_names, exhaustive
        )

    def _is_test_path(self, rel_path: str) -> str | None:
        return self.adapter.classify_test_subsystem(rel_path)

    def get_rev_compose(self) -> dict[str, set[str]]:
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
