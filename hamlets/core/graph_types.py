"""Local receiver and type-hint resolution helpers for SnapshotGraph."""

from __future__ import annotations

from typing import TYPE_CHECKING

from hamlets.core.facts import ScopeBodyFacts

if TYPE_CHECKING:
    from hamlets.core.graph import SnapshotGraph


def resolve_body_name(
    graph: SnapshotGraph,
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
        owner = graph.classes.get(f"{path}::{scope.owner_class}")
        if owner and any(
            a.name == head and a.end_lineno < lineno for a in owner.decl.class_attrs
        ):
            return ()
    return graph.resolve_name_in_module(path, expr, scope.local_imports, aliases)


def resolve_scope_local_type(
    graph: SnapshotGraph,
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
        ann_hits: list[tuple[str, str]] = []
        for lt in scope.local_types:
            if lt.var_name == "self" and lt.origin == "annotation":
                for cid in graph.resolve_name_in_module(
                    rel_path, lt.type_expr, scope.local_imports
                ):
                    if cid in graph.classes:
                        ann_hits.append((cid, "self_annotation"))
        if ann_hits:
            return ann_hits
        return [(owner_cls_id, "self")]

    if receiver == "cls" and owner_cls_id:
        cls_hints = [
            lt
            for lt in scope.local_types
            if lt.var_name == "cls" and lt.origin != "alias"
        ]
        if cls_hints:
            cls_ann_hits: list[tuple[str, str]] = []
            for lt in cls_hints:
                if lt.origin == "shadowed":
                    return []
                if lt.type_expr:
                    for cid in graph.resolve_name_in_module(
                        rel_path, lt.type_expr, scope.local_imports
                    ):
                        if cid in graph.classes:
                            cls_ann_hits.append((cid, f"cls_{lt.origin}"))
            if cls_ann_hits:
                return list(dict.fromkeys(cls_ann_hits))
            if any(lt.origin == "rebind" for lt in cls_hints):
                return []
        owner_node = graph.classes.get(owner_cls_id)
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
                return [(owner_cls_id, "cls")]

    loc_aliases = {
        lt.var_name: lt.type_expr for lt in scope.local_types if lt.origin == "alias"
    }

    if receiver.startswith("self.") and owner_cls_id and owner_cls_id in graph.classes:
        attr = receiver[len("self.") :]
        out: list[tuple[str, str]] = []
        for anc in graph.get_mro(owner_cls_id):
            anode = graph.classes.get(anc)
            if not anode:
                continue
            for sb in anode.decl.init_submodules:
                if sb.attr_name == attr:
                    for cid in graph.resolve_name_in_module(anode.path, sb.rhs_expr):
                        if cid in graph.classes:
                            out.append((cid, "self_attr"))
        for lt in scope.local_types:
            if lt.var_name == receiver and lt.origin not in ("alias", "container_iter"):
                for cid in graph.resolve_name_in_module(
                    rel_path, lt.type_expr, scope.local_imports, loc_aliases
                ):
                    if cid in graph.classes:
                        out.append((cid, lt.origin))
        if out:
            return list(dict.fromkeys(out))

    out2: list[tuple[str, str]] = []
    for lt in scope.local_types:
        if lt.var_name == receiver and lt.origin != "alias":
            if (
                lt.origin == "container_iter"
                and lt.type_expr.startswith("self.")
                and owner_cls_id
            ):
                for cid, _ in resolve_scope_local_type(
                    graph,
                    rel_path,
                    scope,
                    lt.type_expr,
                    owner_cls_id,
                    fixture_types,
                    lineno=lineno,
                ):
                    out2.append((cid, "container_iter"))
                continue
            for cid in graph.resolve_name_in_module(
                rel_path, lt.type_expr, scope.local_imports, loc_aliases
            ):
                if cid in graph.classes:
                    out2.append((cid, lt.origin))
    if out2:
        return list(dict.fromkeys(out2))

    if fixture_types and receiver in fixture_types and receiver in scope.fixture_params:
        cids, _, _, _ = fixture_types[receiver]
        if cids:
            return [(cid, "fixture") for cid in cids]

    direct = resolve_body_name(graph, rel_path, receiver, scope, lineno, loc_aliases)
    return [(cid, "class_ref") for cid in direct if cid in graph.classes]
