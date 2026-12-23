"""Cross-method guard chain and self-attribute write flow extraction for diffs."""

from __future__ import annotations

import ast
import re
from collections import deque
from typing import Any, NamedTuple

from hamlets.adapters.base import RepoConventions
from hamlets.core.diff_symbols import ChangedScope
from hamlets.core.facts import DynamicFact, ScopeBodyFacts, SelfAttrWriteFact
from hamlets.core.graph import SnapshotGraph
from hamlets.core.graph_primitives import make_symbol_id, split_symbol_id, symbol_name
from hamlets.schema import GuardChainItem, TargetInfo, UnresolvedItem

_GENERIC_ATTRS = frozenset(
    {
        "weight",
        "bias",
        "config",
        "dtype",
        "device",
        "shape",
        "name",
        "value",
        "data",
        "scale",
        "forward",
    }
)


def _is_predicate_write(write: SelfAttrWriteFact) -> bool:
    if write.rhs_expr in ("True", "False"):
        return True
    if write.rhs_expr.isidentifier():
        return False
    if write.rhs_expr.endswith("..."):
        # Clipping can leave either invalid syntax or a parseable ellipsis.
        return bool(re.search(r"\b(?:and|or|not|is)\b|==|!=|[<>]", write.rhs_expr))
    try:
        expr = ast.parse(write.rhs_expr, mode="eval").body
    except SyntaxError:
        return False
    if isinstance(expr, ast.Call):
        # Constructor arguments can themselves contain predicate calls.
        name = write.rhs_calls[0].rsplit(".", 1)[-1] if write.rhs_calls else ""
        return bool(name) and not name.lstrip("_")[:1].isupper()
    return isinstance(expr, (ast.BoolOp, ast.Compare, ast.IfExp, ast.Attribute)) or (
        isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not)
    )


class _GuardSeed(NamedTuple):
    path: str
    owner_class: str | None
    owner_func: str | None
    depth: int
    via: str
    hunk_ranges: list[tuple[int, int]] | None


def _extract_guard_chains(
    head_graph: SnapshotGraph,
    changed_head_scopes: list[ChangedScope],
    targets: list[TargetInfo],
    context: dict[str, str],
    adapter: RepoConventions | None,
) -> tuple[list[GuardChainItem], list[UnresolvedItem]]:
    """Trace cross-method guard chains, same-class unique-writer `self._attr` flow, and vars/getattr reflections."""
    items: list[GuardChainItem] = []
    unresolved: list[UnresolvedItem] = []
    seen_items: set[tuple[str, int, str, str]] = set()
    visited_scopes: set[tuple[str, str | None, str | None]] = set()
    seen_reflected: set[
        tuple[str, str, str, str, tuple[tuple[str, str], ...], bool]
    ] = set()
    declarations: dict[str, list[str]] | None = None

    def cat_and_ctx(expr: str, kind: str) -> tuple[str, str]:
        if adapter is not None:
            cat = adapter.classify_guard_category(expr, kind)
            cs = adapter.evaluate_guard_context(expr, cat, context)
            return cat, cs
        return "other_runtime", ""

    def emit(item: GuardChainItem) -> None:
        k = (item.path, item.line, item.kind, item.expr)
        if k not in seen_items:
            seen_items.add(k)
            items.append(item)

    # For modified scopes at depth=0, restrict initial seeds to lines overlapping diff hunks (+/-2 lines)
    # so large modified functions never leak unrelated legacy guards/getattrs.
    q: deque[_GuardSeed] = deque(
        _GuardSeed(sc.path, sc.owner_class, sc.owner_func, 0, "", sc.hunk_ranges)
        for sc in changed_head_scopes
    )

    # Cache loaded bodies lazily
    bodies_cache: dict[str, Any] = {}

    def get_body(path: str) -> Any:
        if path not in bodies_cache and path in head_graph.snapshot.path_to_sha:
            bodies_cache.update(head_graph.snapshot.get_bodies({path}))
        return bodies_cache.get(path)

    def find_scope_in_file(
        path: str, cls_name: str | None, func_key: str | None
    ) -> ScopeBodyFacts | None:
        bf = get_body(path)
        if not bf:
            return None
        for sc in bf.scopes:
            if sc.owner_class == cls_name and (
                sc.owner_func == func_key
                or (
                    sc.owner_func
                    and func_key
                    and sc.owner_func.split("#", 1)[0] == func_key
                )
            ):
                return sc
        return None

    def collect_class_attr_writers(
        path: str, cls_name: str, attr_name: str
    ) -> list[tuple[str, SelfAttrWriteFact]]:
        bf = get_body(path)
        writers: list[tuple[str, SelfAttrWriteFact]] = []
        if not bf:
            return writers
        for sc in bf.scopes:
            if sc.owner_class == cls_name and sc.owner_func:
                for w in sc.self_attr_writes:
                    if w.attr_name == attr_name:
                        writers.append((sc.owner_func, w))
        return writers

    def expand_helper(
        path: str,
        cls_name: str | None,
        scope: ScopeBodyFacts,
        helper_expr: str,
        depth: int,
        via: str,
    ) -> None:
        if depth >= 3:
            return
        if helper_expr.startswith("self.") and cls_name:
            mname = helper_expr[len("self.") :]
            if "." in mname:
                return
            cid = make_symbol_id(path, cls_name)
            if cid in head_graph.classes:
                for anc in head_graph.get_mro(cid):
                    mdecl = head_graph.class_defines_method(anc, mname)
                    if mdecl:
                        ap, ac = split_symbol_id(anc)
                        q.append(
                            _GuardSeed(ap, ac, mdecl.symbol_key, depth + 1, via, None)
                        )
                        return
        else:
            res = head_graph.resolve_name_in_module(
                path, helper_expr, scope.local_imports
            )
            for sym_id in res:
                if sym_id in head_graph.functions:
                    fp, fn = split_symbol_id(sym_id)
                    q.append(_GuardSeed(fp, None, fn, depth + 1, via, None))

    def reflected_classes(
        path: str, scope: ScopeBodyFacts, de: DynamicFact
    ) -> list[str]:
        nonlocal declarations
        inheriting = de.kind == "getattr"
        if inheriting and de.attr_literal in _GENERIC_ATTRS:
            return []
        owner = make_symbol_id(path, scope.owner_class) if scope.owner_class else None
        raw_types, unresolved = head_graph._resolve_receiver(
            path, scope, de.target_expr, owner, lineno=de.lineno
        )
        resolved = tuple(
            (cid, orig) for cid, orig in raw_types if cid in head_graph.classes
        )
        types = tuple(cid for cid, _ in resolved)
        key = (path, de.kind, de.attr_literal, de.target_expr, resolved, unresolved)
        if key in seen_reflected:
            return []
        seen_reflected.add(key)
        if resolved and not unresolved:
            exact_only = all(
                orig in ("class_ref", "ctor", "new") for _, orig in resolved
            )
            if not inheriting and exact_only:
                return list(dict.fromkeys(types))
            ancestors = {anc for cid in types for anc in head_graph.get_mro(cid)}
            if not any(
                symbol_name(anc) in ("Protocol", "ABC")
                or head_graph._external_or_unresolved_bases(anc, include_markers=True)
                for anc in ancestors
            ):
                targets_out = set(ancestors) if inheriting else set(types)
                for cid in types:
                    targets_out.update(head_graph.get_transitive_subclasses(cid))
                return sorted(targets_out)

        # Visibility depends on the probing file, not just the reflected name.
        if declarations is None:
            declarations = {}
            for cid, node in head_graph.classes.items():
                for attr in node.decl.class_attrs:
                    declarations.setdefault(attr.name, []).append(cid)
        return declarations.get(de.attr_literal, [])

    def _in_hunk(
        start_ln: int, end_ln: int, hranges: list[tuple[int, int]] | None, pad: int = 2
    ) -> bool:
        if hranges is None:
            return True
        return any(
            (rs - pad) <= end_ln and start_ln <= (re_ + pad) for rs, re_ in hranges
        )

    while q:
        seed = q.popleft()
        path, cls_name, func_key, depth, via, hranges = seed
        skey = (path, cls_name, func_key)
        if skey in visited_scopes:
            continue
        visited_scopes.add(skey)

        scope = find_scope_in_file(path, cls_name, func_key)
        if not scope:
            continue

        sym_label = (
            f"{cls_name}.{func_key}"
            if cls_name and func_key
            else (func_key or "<module>")
        )

        # 1. Record guard predicates in this scope (hunk-scoped when depth==0 on a modified function)
        for g in scope.guards:
            if not _in_hunk(g.lineno, g.end_lineno, hranges):
                continue
            cat, cs = cat_and_ctx(g.expr, g.kind)
            emit(
                GuardChainItem(
                    path=path,
                    line=g.lineno,
                    symbol=sym_label,
                    kind=g.kind,
                    expr=g.expr,
                    category=cat,
                    inheriting=None,
                    via=via,
                    context_status=cs,
                )
            )
            # Follow 1-hop predicate helpers
            for hc in g.helper_calls:
                expand_helper(path, cls_name, scope, hc, depth, f"{sym_label} -> {hc}")

            # Follow same-class unique-writer `self.<attr>` write -> read link
            if cls_name:
                for sattr in g.self_attr_reads:
                    writers = collect_class_attr_writers(path, cls_name, sattr)
                    if len(writers) == 1:
                        w_meth, w_fact = writers[0]
                        if not _is_predicate_write(w_fact):
                            continue
                        w_cat, w_cs = cat_and_ctx(
                            f"self.{sattr} = {w_fact.rhs_expr}", "attr_write_link"
                        )
                        emit(
                            GuardChainItem(
                                path=path,
                                line=w_fact.lineno,
                                symbol=f"{cls_name}.{w_meth}",
                                kind="attr_write_link",
                                expr=f"self.{sattr} = {w_fact.rhs_expr}",
                                category=w_cat,
                                inheriting=None,
                                via=f"unique writer for `{sym_label}`",
                                context_status=w_cs,
                            )
                        )
                        for rhc in w_fact.rhs_calls:
                            expand_helper(
                                path,
                                cls_name,
                                scope,
                                rhc,
                                depth,
                                f"self.{sattr} writer {cls_name}.{w_meth} -> {rhc}",
                            )
                    elif len({wm for wm, _ in writers}) >= 2:
                        # Multiple distinct writing methods -> stay unresolved, never guess!
                        unresolved.append(
                            UnresolvedItem(
                                kind="multi_writer_attr",
                                target_symbol=make_symbol_id(path, sym_label),
                                path=path,
                                line=g.lineno,
                                reason=f"`self.{sattr}` is written in {len({wm for wm, _ in writers})} distinct methods on `{cls_name}`; guard flow cannot prove a single writer.",
                            )
                        )

        # 2. If this scope calls a same-class helper inside a `self._attr = self._helper()` write directly (changed writer scope!)
        if cls_name and depth == 0:
            for w in scope.self_attr_writes:
                if not _in_hunk(w.lineno, w.lineno, hranges):
                    continue
                for rhc in w.rhs_calls:
                    if rhc.startswith("self.") and any(
                        tok in rhc.lower()
                        for tok in (
                            "resolve",
                            "support",
                            "can_",
                            "is_",
                            "check",
                            "has_",
                        )
                    ):
                        expand_helper(
                            path,
                            cls_name,
                            scope,
                            rhc,
                            depth,
                            f"{sym_label} writes self.{w.attr_name}",
                        )

        # 3. Record reflected class-attribute checks (`vars(cls).get(...)` non-inheriting vs `getattr(cls, ...)` inheriting)
        for de in scope.dynamic_events:
            if not _in_hunk(de.lineno, de.lineno, hranges):
                continue
            if de.kind in ("vars_get", "getattr") and de.attr_literal:
                inh = de.kind == "getattr"
                cat, cs = cat_and_ctx(de.raw_expr, de.kind)
                emit(
                    GuardChainItem(
                        path=path,
                        line=de.lineno,
                        symbol=sym_label,
                        kind=de.kind,
                        expr=de.raw_expr,
                        category=cat,
                        inheriting=inh,
                        via=via,
                        context_status=cs,
                    )
                )
                for cid in reflected_classes(path, scope, de):
                    cnode = head_graph.classes[cid]
                    if head_graph._is_test_path(cnode.path) is not None or (
                        head_graph.adapter.is_isolated_subpackage(cnode.path, path)
                    ):
                        continue
                    for cattr in cnode.decl.class_attrs:
                        if cattr.name != de.attr_literal:
                            continue
                        decl_expr = (
                            f"{cnode.decl.name}.{cattr.name} = {cattr.value_repr}"
                        )
                        d_cat, d_cs = cat_and_ctx(decl_expr, "class_attr_decl")
                        emit(
                            GuardChainItem(
                                path=cnode.path,
                                line=cattr.lineno,
                                symbol=f"{cnode.decl.name}.{cattr.name}",
                                kind="class_attr_decl",
                                expr=decl_expr,
                                category=d_cat,
                                inheriting=inh,
                                via=f"matched by {'non-inheriting vars().get' if not inh else 'inheriting getattr'} in {sym_label}",
                                context_status=d_cs,
                            )
                        )

    # 4. Also surface class-body lock/attribute sibling guards when a `class_attr` was deleted/modified (e.g. `_lifecycle_lock`)
    for t in targets:
        if t.granularity == "class_attr" and "." in t.symbol.split("::", 1)[-1]:
            cls_name, attr_name = t.symbol.split("::", 1)[1].split(".", 1)
            attr_pattern = re.compile(rf"\b{re.escape(attr_name)}\b")
            head_path = t.path if t.path in head_graph.snapshot.path_to_sha else None
            if head_path:
                bf = get_body(head_path)
                if bf:
                    for sc in bf.scopes:
                        if sc.owner_class == cls_name and sc.owner_func:
                            for g in sc.guards:
                                if (
                                    attr_name in g.self_attr_reads
                                    or attr_pattern.search(g.expr)
                                ):
                                    cat, cs = cat_and_ctx(g.expr, g.kind)
                                    emit(
                                        GuardChainItem(
                                            path=head_path,
                                            line=g.lineno,
                                            symbol=f"{cls_name}.{sc.owner_func}",
                                            kind=g.kind,
                                            expr=g.expr,
                                            category=cat,
                                            inheriting=None,
                                            via=f"uses `{cls_name}.{attr_name}`",
                                            context_status=cs,
                                        )
                                    )

    return items, unresolved
