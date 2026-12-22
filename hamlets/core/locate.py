"""Lightweight read-only symbol discovery (`hamlets locate`).

Framework-agnostic: operates solely on `SnapshotGraph` declaration skeletons and
never imports or executes target code.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from hamlets.core.facts import ClassDecl, FuncDecl, MethodDecl, ParamSpec
from hamlets.core.graph_primitives import (
    SymbolLookupError,
    make_symbol_id,
    normalize_rel_path,
    symbol_name,
)
from hamlets.schema import LocateItem, LocateReport

if TYPE_CHECKING:
    from hamlets.core.graph import SnapshotGraph


def _format_param_list(params: tuple[ParamSpec, ...]) -> str:
    if not params:
        return "()"
    parts: list[str] = []
    seen_posonly = False
    seen_kwonly_marker = False
    for p in params:
        if p.kind == "posonly":
            seen_posonly = True
        elif seen_posonly:
            parts.append("/")
            seen_posonly = False
        if p.kind == "kwonly" and not seen_kwonly_marker:
            parts.append("*")
            seen_kwonly_marker = True
        if p.kind == "vararg":
            seen_kwonly_marker = True
            parts.append(f"*{p.name}")
        elif p.kind == "kwarg":
            parts.append(f"**{p.name}")
        elif p.has_default:
            parts.append(f"{p.name}=...")
        else:
            parts.append(p.name)
    if seen_posonly:
        parts.append("/")
    return f"({', '.join(parts)})"


def _matches_prefixes(path: str, prefixes: tuple[str, ...]) -> bool:
    if not prefixes:
        return True
    norm_p = normalize_rel_path(path)
    for raw in prefixes:
        pref = normalize_rel_path(raw)
        if not pref:
            continue
        if (
            norm_p == pref
            or norm_p.startswith(pref.rstrip("/") + "/")
            or f"/{pref.rstrip('/')}/" in f"/{norm_p}/"
        ):
            return True
    return False


def _repo_meta(graph: SnapshotGraph) -> dict[str, object]:
    return {
        "path": str(graph.snapshot.repo),
        "rev": graph.snapshot.resolved_sha,
        "dirty": graph.snapshot.dirty,
        "adapter": graph.adapter.name,
    }


def _func_item(rel_path: str, fn: FuncDecl, *, note: str = "") -> LocateItem:
    return LocateItem(
        symbol=make_symbol_id(rel_path, fn.name),
        path=rel_path,
        line=fn.start_lineno,
        end_line=fn.end_lineno,
        granularity="function",
        signature=_format_param_list(fn.params),
        note=note,
    )


def _method_item(
    graph: SnapshotGraph,
    rel_path: str,
    cls: ClassDecl,
    m: MethodDecl,
    *,
    include_mro: bool = False,
    note: str = "",
) -> LocateItem:
    cid = make_symbol_id(rel_path, cls.name)
    mro = tuple(symbol_name(x) for x in graph.get_mro(cid)) if include_mro else ()
    return LocateItem(
        symbol=make_symbol_id(rel_path, f"{cls.name}.{m.symbol_key}"),
        path=rel_path,
        line=m.start_lineno,
        end_line=m.end_lineno,
        granularity="method",
        mro=mro,
        signature=_format_param_list(m.params),
        note=note,
    )


def _class_item(
    graph: SnapshotGraph,
    rel_path: str,
    cls: ClassDecl,
    *,
    include_mro: bool = False,
    note: str = "",
) -> LocateItem:
    cid = make_symbol_id(rel_path, cls.name)
    mro = tuple(symbol_name(x) for x in graph.get_mro(cid)) if include_mro else ()
    return LocateItem(
        symbol=cid,
        path=rel_path,
        line=cls.start_lineno,
        end_line=cls.end_lineno,
        granularity="class",
        mro=mro,
        note=note,
    )


def locate_at(graph: SnapshotGraph, at_spec: str) -> LocateReport:
    """Resolve `<path_or_module>:<line>` to its innermost queryable declaration."""
    t0 = time.monotonic()
    spec = at_spec.strip()
    parsed = graph.parse_path_line_spec(spec)
    if parsed is None:
        raise ValueError(
            f"`--at` must be formatted as `<path_or_module>:<line>`, got: {at_spec}"
        )
    lhs, line = parsed
    rel_path = graph.resolve_file_spec(lhs)
    graph.ensure_path_indexed(rel_path)
    target = graph.resolve_line_spec(rel_path, line)

    sig = ""
    decl = graph.snapshot.get_decl(rel_path)
    if target.granularity == "function":
        fname = symbol_name(target.symbol)
        fnode = graph.functions.get(target.symbol)
        if fnode is not None:
            sig = _format_param_list(fnode.decl.params)
        else:
            for fn in decl.functions:
                if fn.name == fname and fn.start_lineno == target.line:
                    sig = _format_param_list(fn.params)
                    break
    elif target.granularity == "method":
        tail = symbol_name(target.symbol)
        cls_name, _, mkey = tail.partition(".")
        cid = make_symbol_id(rel_path, cls_name)
        mdecl = graph.class_defines_method(cid, mkey)
        if mdecl is not None:
            sig = _format_param_list(mdecl.params)

    item = LocateItem(
        symbol=target.symbol,
        path=target.path,
        line=target.line,
        end_line=target.end_line,
        granularity=target.granularity,
        mro=target.mro,
        signature=sig,
        note=target.fallback_reason,
    )
    elapsed = round((time.monotonic() - t0) * 1000.0, 2)
    return LocateReport(
        repo=_repo_meta(graph),
        query={"kind": "at", "at": spec, "resolved_path": rel_path, "line": line},
        items=[item],
        truncated=False,
        total_matches=1,
        stats={
            "locate_ms": elapsed,
            "indexed_files": len(graph.snapshot.decls),
            "total_py_files": graph.snapshot.stats.total_py_files,
        },
    )


def locate_file(graph: SnapshotGraph, file_spec: str) -> LocateReport:
    """List queryable top-level classes, methods, functions, and class attrs in one file."""
    t0 = time.monotonic()
    rel_path = graph.resolve_file_spec(file_spec)
    graph.ensure_path_indexed(rel_path)
    decl = graph.snapshot.get_decl(rel_path)
    if decl.parse_error:
        raise SymbolLookupError(
            f"Cannot outline `{rel_path}` due to syntax error: {decl.parse_error}",
            error_code="parse_error",
        )

    items: list[LocateItem] = []
    # Deduplicate identically named conditional declarations to match canonical Impact targets.
    seen_funcs: set[str] = set()
    for fn in decl.functions:
        cid = make_symbol_id(rel_path, fn.name)
        if cid in seen_funcs or cid in graph.classes:
            continue
        fnode = graph.functions.get(cid)
        if fnode is not None and fnode.decl.start_lineno != fn.start_lineno:
            continue
        seen_funcs.add(cid)
        items.append(_func_item(rel_path, fn))

    seen_classes: set[str] = set()
    for cls in decl.classes:
        cid = make_symbol_id(rel_path, cls.name)
        if cid in seen_classes:
            continue
        cnode = graph.classes.get(cid)
        if cnode is not None and cnode.decl.start_lineno != cls.start_lineno:
            continue
        seen_classes.add(cid)
        items.append(_class_item(graph, rel_path, cls, include_mro=True))
        seen_methods: set[str] = set()
        method_names: set[str] = set()
        for m in cls.methods:
            canon_m = graph.class_defines_method(cid, m.symbol_key)
            if (
                canon_m is None
                or canon_m.symbol_key != m.symbol_key
                or canon_m.start_lineno != m.start_lineno
            ):
                continue
            if m.symbol_key in seen_methods:
                continue
            seen_methods.add(m.symbol_key)
            method_names.add(m.name)
            method_names.add(m.symbol_key)
            items.append(_method_item(graph, rel_path, cls, m))
        seen_attrs: set[str] = set()
        for attr in cls.class_attrs:
            if attr.name in seen_attrs or attr.name in method_names:
                continue
            seen_attrs.add(attr.name)
            items.append(
                LocateItem(
                    symbol=make_symbol_id(rel_path, f"{cls.name}.{attr.name}"),
                    path=rel_path,
                    line=attr.lineno,
                    end_line=attr.end_lineno,
                    granularity="class_attr",
                )
            )

    items.sort(key=lambda it: (it.line, it.end_line, it.symbol))
    elapsed = round((time.monotonic() - t0) * 1000.0, 2)
    return LocateReport(
        repo=_repo_meta(graph),
        query={"kind": "file", "file": file_spec, "resolved_path": rel_path},
        items=items,
        truncated=False,
        total_matches=len(items),
        stats={
            "locate_ms": elapsed,
            "indexed_files": len(graph.snapshot.decls),
            "total_py_files": graph.snapshot.stats.total_py_files,
        },
    )


def locate_name(
    graph: SnapshotGraph,
    pattern: str,
    *,
    limit: int = 30,
    path_prefixes: tuple[str, ...] = (),
) -> LocateReport:
    """Search queryable declarations across the snapshot by name/suffix pattern."""
    t0 = time.monotonic()
    pat = pattern.strip()
    if not pat:
        raise ValueError("`--name` pattern must be non-empty")
    if limit <= 0:
        raise ValueError("`--limit` must be a positive integer")

    graph.ensure_all_indexed()
    pat_low = pat.lower()
    want_dotted = "." in pat

    scored: list[tuple[tuple[int, int, str, int], LocateItem]] = []

    def _score(qual: str, short: str) -> int | None:
        ql = qual.lower()
        sl = short.lower()
        if ql == pat_low or sl == pat_low:
            return 0
        if ql.endswith("." + pat_low):
            return 1
        if ql.startswith(pat_low) or sl.startswith(pat_low):
            return 2
        if pat_low in ql:
            return 3
        return None

    for cid, fnode in graph.functions.items():
        if cid in graph.classes:
            continue
        if not _matches_prefixes(fnode.path, path_prefixes):
            continue
        rank = _score(fnode.decl.name, fnode.decl.name)
        if rank is None:
            continue
        item = _func_item(fnode.path, fnode.decl)
        scored.append(((rank, 1, item.path, item.line), item))

    for cid, cnode in graph.classes.items():
        if not _matches_prefixes(cnode.path, path_prefixes):
            continue
        if not want_dotted:
            rank = _score(cnode.decl.name, cnode.decl.name)
            if rank is not None:
                item = _class_item(graph, cnode.path, cnode.decl)
                scored.append(((rank, 0, item.path, item.line), item))
        seen_methods: set[str] = set()
        method_names: set[str] = set()
        for m in cnode.decl.methods:
            canon_m = graph.class_defines_method(cid, m.symbol_key)
            if (
                canon_m is None
                or canon_m.symbol_key != m.symbol_key
                or canon_m.start_lineno != m.start_lineno
            ):
                continue
            if m.symbol_key in seen_methods:
                continue
            seen_methods.add(m.symbol_key)
            method_names.add(m.name)
            method_names.add(m.symbol_key)
            qual = f"{cnode.decl.name}.{m.symbol_key}"
            rank = _score(qual, m.name)
            if rank is None:
                continue
            item = _method_item(graph, cnode.path, cnode.decl, m)
            scored.append(((rank, 1, item.path, item.line), item))
        seen_attrs: set[str] = set()
        for attr in cnode.decl.class_attrs:
            if attr.name in seen_attrs or attr.name in method_names:
                continue
            seen_attrs.add(attr.name)
            qual = f"{cnode.decl.name}.{attr.name}"
            rank = _score(qual, attr.name)
            if rank is None:
                continue
            item = LocateItem(
                symbol=make_symbol_id(cnode.path, qual),
                path=cnode.path,
                line=attr.lineno,
                end_line=attr.end_lineno,
                granularity="class_attr",
            )
            scored.append(((rank, 2, item.path, item.line), item))

    scored.sort(key=lambda pair: (pair[0], pair[1].symbol))
    total = len(scored)
    kept = [it for _, it in scored[:limit]]
    truncated = total > limit
    elapsed = round((time.monotonic() - t0) * 1000.0, 2)
    return LocateReport(
        repo=_repo_meta(graph),
        query={
            "kind": "name",
            "name": pat,
            "limit": limit,
            "path_prefixes": list(path_prefixes),
        },
        items=kept,
        truncated=truncated,
        total_matches=total,
        stats={
            "locate_ms": elapsed,
            "indexed_files": len(graph.snapshot.decls),
            "total_py_files": graph.snapshot.stats.total_py_files,
        },
    )
