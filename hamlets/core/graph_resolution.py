"""Module, import, and target-symbol resolution helpers for SnapshotGraph."""

from __future__ import annotations

from typing import TYPE_CHECKING

from hamlets.core.facts import ImportFact
from hamlets.core.graph_primitives import SymbolLookupError, _resolve_relative_module
from hamlets.schema import TargetInfo

if TYPE_CHECKING:
    from hamlets.core.graph import SnapshotGraph


def module_exports(
    graph: SnapshotGraph, rel_path: str, name: str, visited: set[tuple[str, str]]
) -> tuple[str, ...]:
    key = (rel_path, name)
    if key in graph._export_cache:
        cached_dyn = graph._export_dyn_all.get(key)
        if cached_dyn:
            graph._dynamic_all_touched.update(cached_dyn)
        return graph._export_cache[key]
    if key in visited:
        return ()
    visited.add(key)
    if not graph._all_indexed:
        graph.ensure_path_indexed(rel_path)

    prev_dyn = graph._dynamic_all_touched
    local_dyn: set[tuple[str, str]] = set()
    graph._dynamic_all_touched = local_dyn
    try:
        results: list[str] = []
        graph.snapshot.get_decl(rel_path)

        # 1. Local class/function defs
        for sym_id in graph.local_defs.get((rel_path, name), ()):
            if sym_id not in results:
                results.append(sym_id)

        # 2. Local aliases (e.g., Qwen3MLP = Qwen2MLP)
        for src_expr in graph.aliases_by_name.get((rel_path, name), ()):
            for sym_id in resolve_name_in_module(
                graph, rel_path, src_expr, _visited=visited
            ):
                if sym_id not in results:
                    results.append(sym_id)

        # 3. Direct imports (union across conditional branches!)
        cur_mod = graph.path_to_mod.get(rel_path, "")
        is_pkg = rel_path.endswith("/__init__.py")
        for imp in graph.imports_by_alias.get((rel_path, name), ()):
            tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
            if imp.kind == "from":
                target_path = graph.mod_to_path.get(tmod)
                if target_path:
                    for sym_id in module_exports(graph, target_path, imp.name, visited):
                        if sym_id not in results:
                            results.append(sym_id)
                # Could also be importing a submodule: `from pkg import submod`
                sub_path = graph.mod_to_path.get(
                    f"{tmod}.{imp.name}" if tmod else imp.name
                )
                if sub_path:
                    mod_sym = f"{sub_path}::__module__"
                    if mod_sym not in results:
                        results.append(mod_sym)
            elif imp.kind == "import":
                target_path = graph.mod_to_path.get(tmod)
                if target_path:
                    mod_sym = f"{target_path}::__module__"
                    if mod_sym not in results:
                        results.append(mod_sym)

        # 4. Intra-repo star imports (`from pkg import *`)
        if not results and rel_path in graph.star_imports_by_path:
            for imp in graph.star_imports_by_path[rel_path]:
                tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
                target_path = graph.mod_to_path.get(tmod)
                if not target_path:
                    continue
                tdecl = graph.snapshot.get_decl(target_path)
                if tdecl.static_all is not None and name not in tdecl.static_all:
                    continue
                if tdecl.has_dynamic_all:
                    local_dyn.add((target_path, name))
                for sym_id in module_exports(graph, target_path, name, visited):
                    if sym_id not in results:
                        results.append(sym_id)
    finally:
        graph._dynamic_all_touched = prev_dyn
        if local_dyn:
            prev_dyn.update(local_dyn)

    out = tuple(results)
    graph._export_cache[key] = out
    if local_dyn:
        graph._export_dyn_all[key] = tuple(sorted(local_dyn))
    return out


def resolve_name_in_module(
    graph: SnapshotGraph,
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
    if not graph._all_indexed:
        graph.ensure_path_indexed(rel_path)
    parts = expr.split(".")
    head = parts[0]

    # Check scope-local aliases first (e.g. `_TM, _MI = mod.A, mod.B`)
    if local_aliases and head in local_aliases:
        rewritten = local_aliases[head] + (
            "." + ".".join(parts[1:]) if len(parts) > 1 else ""
        )
        if rewritten != expr:
            return resolve_name_in_module(
                graph, rel_path, rewritten, extra_imports, None, visited
            )

    # Check scope-local imports first (lazy imports inside functions)
    cur_mod = graph.path_to_mod.get(rel_path, "")
    is_pkg = rel_path.endswith("/__init__.py")
    local_hits: list[str] = []
    for imp in extra_imports:
        if imp.kind != "star" and imp.alias == head:
            tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
            if imp.kind == "from":
                tpath = graph.mod_to_path.get(tmod)
                if tpath:
                    if len(parts) == 1:
                        local_hits.extend(
                            module_exports(graph, tpath, imp.name, visited)
                        )
                    else:
                        sub_path = graph.mod_to_path.get(
                            f"{tmod}.{imp.name}" if tmod else imp.name
                        )
                        if sub_path and len(parts) == 2:
                            local_hits.extend(
                                module_exports(graph, sub_path, parts[1], visited)
                            )
                else:
                    sub_path = graph.mod_to_path.get(
                        f"{tmod}.{imp.name}" if tmod else imp.name
                    )
                    if sub_path and len(parts) == 2:
                        local_hits.extend(
                            module_exports(graph, sub_path, parts[1], visited)
                        )
            elif imp.kind == "import":
                full_mod = (
                    ".".join([imp.module, *parts[1:-1]])
                    if len(parts) > 1
                    else imp.module
                )
                tpath = graph.mod_to_path.get(full_mod)
                if tpath and len(parts) >= 2:
                    local_hits.extend(module_exports(graph, tpath, parts[-1], visited))
    if local_hits:
        return tuple(dict.fromkeys(local_hits))

    if len(parts) == 1:
        return module_exports(graph, rel_path, head, visited)

    # Dotted expression: `mod_alias.Symbol` or `pkg.mod.Symbol`
    out: list[str] = []
    for imp in graph.imports_by_alias.get((rel_path, head), ()):
        tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
        if imp.kind == "import":
            base_mod = tmod if imp.alias != imp.name.split(".")[0] else head
            cand_mod = ".".join([base_mod, *parts[1:-1]])
            tpath = graph.mod_to_path.get(cand_mod)
            if tpath:
                out.extend(module_exports(graph, tpath, parts[-1], visited))
        elif imp.kind == "from":
            sub_mod = f"{tmod}.{imp.name}" if tmod else imp.name
            cand_mod = ".".join([sub_mod, *parts[1:-1]])
            tpath = graph.mod_to_path.get(cand_mod)
            if tpath:
                out.extend(module_exports(graph, tpath, parts[-1], visited))
    return tuple(dict.fromkeys(out))


def resolve_target_spec(graph: SnapshotGraph, symbol_spec: str) -> TargetInfo:
    """Parse `<path_or_module>::<QualName>` into a concrete TargetInfo."""
    if "::" not in symbol_spec:
        raise ValueError(
            f"Symbol must be formatted as `<path_or_module>::<QualName>`, got: {symbol_spec}"
        )
    lhs, rhs = symbol_spec.split("::", 1)
    lhs = lhs.strip().lstrip("./")
    rhs = rhs.strip()

    if lhs in graph.snapshot.path_to_sha:
        rel_path = lhs
    elif lhs in graph.mod_to_path:
        rel_path = graph.mod_to_path[lhs]
    else:
        raise SymbolLookupError(f"Module/path not found in snapshot: {lhs}")

    # Resolve `Class.method` or `Class.prop#fget` or `Class` or `func`
    if "." in rhs:
        cls_name, member = rhs.split(".", 1)
        cid = f"{rel_path}::{cls_name}"
        if cid not in graph.classes:
            raise SymbolLookupError(f"Class not found: {cid}")
        cnode = graph.classes[cid]
        mdecl = graph.class_defines_method(cid, member)
        if mdecl:
            mro_names = tuple(x.split("::", 1)[1] for x in graph.get_mro(cid))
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
    if cid in graph.classes:
        cnode = graph.classes[cid]
        mro_names = tuple(x.split("::", 1)[1] for x in graph.get_mro(cid))
        return TargetInfo(
            symbol=cid,
            path=rel_path,
            line=cnode.decl.start_lineno,
            end_line=cnode.decl.end_lineno,
            granularity="class",
            mro=mro_names,
        )
    if cid in graph.functions:
        fnode = graph.functions[cid]
        return TargetInfo(
            symbol=cid,
            path=rel_path,
            line=fnode.decl.start_lineno,
            end_line=fnode.decl.end_lineno,
            granularity="function",
        )
    resolved = resolve_name_in_module(graph, rel_path, rhs)
    if resolved:
        first = resolved[0]
        if first in graph.classes:
            cnode = graph.classes[first]
            mro_names = tuple(x.split("::", 1)[1] for x in graph.get_mro(first))
            return TargetInfo(
                symbol=first,
                path=cnode.path,
                line=cnode.decl.start_lineno,
                end_line=cnode.decl.end_lineno,
                granularity="class",
                mro=mro_names,
            )
    candidates = sorted(
        {
            f"{rel_path}::{cls.name}.{method.symbol_key}"
            for cls in graph.snapshot.get_decl(rel_path).classes
            for method in cls.methods
            if method.name == rhs or method.symbol_key == rhs
        }
    )
    message = f"Symbol `{rhs}` not found in `{rel_path}`"
    if candidates:
        message += ". Local methods for --symbol: " + ", ".join(candidates)
    raise SymbolLookupError(message)
