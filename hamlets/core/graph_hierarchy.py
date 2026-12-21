"""Hierarchy, schema-class classification, and registry helpers for SnapshotGraph."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

from hamlets.core.facts import MethodDecl
from hamlets.core.graph_primitives import _c3_merge, is_schema_class

if TYPE_CHECKING:
    from hamlets.core.graph import SnapshotGraph


def resolve_class_bases(graph: SnapshotGraph, cid: str) -> list[str]:
    if cid in graph.direct_bases:
        return graph.direct_bases[cid]
    cnode = graph.classes.get(cid)
    if cnode is None:
        return []
    resolved_bases: list[str] = []
    for bref in cnode.decl.bases:
        if not bref.is_static:
            graph.unresolved_bases[cid].append((bref.expr, cnode.decl.lineno))
            continue
        targets = graph.resolve_name_in_module(cnode.path, bref.expr)
        # Filter to class IDs (avoid self-inheritance from conditional import/stub union!)
        cls_targets = [t for t in targets if t in graph.classes and t != cid]
        for bt in cls_targets:
            if bt not in resolved_bases:
                resolved_bases.append(bt)
                graph.reverse_subclasses_direct[bt].add(cid)
    graph.direct_bases[cid] = resolved_bases
    return resolved_bases


def get_direct_bases(graph: SnapshotGraph, class_id: str) -> list[str]:
    if not graph._all_indexed and "::" in class_id:
        graph.ensure_path_indexed(class_id.split("::", 1)[0])
    return resolve_class_bases(graph, class_id)


def build_phase1(graph: SnapshotGraph) -> None:
    if graph._phase1_complete:
        return
    # Ensure full declarations and tokens are loaded even if `snapshot` was created lazily.
    graph.snapshot.ensure_decls(graph.snapshot.path_to_sha.keys(), load_tokens=True)
    # Pass 1: modules, definitions, imports, aliases (tokens scanned on demand, never eagerly inverted)
    graph._build_module_map()
    for rel_path in graph.snapshot.path_to_sha:
        graph._index_path_decl(rel_path)
    graph._all_indexed = True
    # Pass 2: resolve class bases, Mixin hosts, and __init__ submodule bindings
    for cid, cnode in graph.classes.items():
        resolve_class_bases(graph, cid)
        for sb in cnode.decl.init_submodules:
            targets = graph.resolve_name_in_module(cnode.path, sb.rhs_expr)
            for tc in targets:
                if tc in graph.classes:
                    graph.submod_holders[tc].add(
                        (
                            cnode.path,
                            cnode.decl.name,
                            sb.attr_name,
                            sb.lineno,
                            sb.is_container,
                        )
                    )
    # Pass 3: compute Mixin -> concrete host class mapping
    for cid, bases in graph.direct_bases.items():
        if len(bases) >= 2:
            mro = get_mro(graph, cid)
            for anc in mro[1:]:
                anc_node = graph.classes.get(anc)
                if anc_node and not graph.direct_bases.get(anc):
                    graph.mixin_hosts[anc].add(cid)
    graph._phase1_complete = True


def ensure_registry(graph: SnapshotGraph) -> None:
    """Discover adapter registry entries once for the currently indexed graph."""
    if not graph._registry_discovered:
        (
            graph.arch_to_entries,
            graph.class_to_entries,
            graph.registry_unresolved,
        ) = graph.adapter.discover_model_registry(graph)
        graph._registry_discovered = True


def get_mro(
    graph: SnapshotGraph, class_id: str, _stack: set[str] | None = None
) -> tuple[str, ...]:
    if class_id in graph._mro_cache:
        return graph._mro_cache[class_id]
    if not graph._all_indexed and "::" in class_id:
        graph.ensure_path_indexed(class_id.split("::", 1)[0])
    stack = _stack if _stack is not None else set()
    if class_id in stack or class_id not in graph.classes:
        return (class_id,)
    stack.add(class_id)
    bases = [b for b in resolve_class_bases(graph, class_id) if b not in stack]
    mro: tuple[str, ...]
    if not bases:
        mro = (class_id,)
    else:
        parent_mros = [list(get_mro(graph, b, stack)) for b in bases]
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
    graph._mro_cache[class_id] = mro
    return mro


def get_transitive_subclasses(graph: SnapshotGraph, class_id: str) -> set[str]:
    if not graph._phase1_complete:
        build_phase1(graph)
    seen: set[str] = set()
    q: deque[str] = deque(graph.reverse_subclasses_direct.get(class_id, ()))
    while q:
        cur = q.popleft()
        if cur in seen:
            continue
        seen.add(cur)
        for nxt in graph.reverse_subclasses_direct.get(cur, ()):
            if nxt not in seen:
                q.append(nxt)
    return seen


def class_defines_method(
    graph: SnapshotGraph, class_id: str, method_name: str
) -> MethodDecl | None:
    if not graph._all_indexed and "::" in class_id:
        graph.ensure_path_indexed(class_id.split("::", 1)[0])
    cnode = graph.classes.get(class_id)
    if not cnode:
        return None
    for m in cnode.decl.methods:
        if m.symbol_key == method_name or m.name == method_name:
            return m
    return None


def next_method_provider(
    graph: SnapshotGraph, mro: tuple[str, ...], after_cls: str, method_name: str
) -> str | None:
    if after_cls not in mro:
        return None
    idx = mro.index(after_cls)
    for anc in mro[idx + 1 :]:
        if class_defines_method(graph, anc, method_name) is not None:
            return anc
    return None


def classify_schema_class(graph: SnapshotGraph, cls_id: str) -> tuple[bool, str]:
    """Classify a class as a schema/struct type across its MRO.

    `@dataclass` applies only when decorated on the class itself; inheritance propagates
    `msgspec.Struct` (including `array_like` unless explicitly overridden), `NamedTuple`,
    and `TypedDict` from MRO ancestors.
    """
    cnode = graph.classes.get(cls_id)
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

    for anc_id in get_mro(graph, cls_id)[1:]:
        anc = graph.classes.get(anc_id)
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
