"""AST source helpers shared by adapters and the evaluator."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from hamlets.core.graph import SnapshotGraph


def find_function_ast(
    tree: ast.Module, func_name: str, class_name: str | None = None
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    if class_name is None:
        for stmt in tree.body:
            if (
                isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                and stmt.name == func_name
            ):
                return stmt
        return None
    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef) and stmt.name == class_name:
            for item in stmt.body:
                if (
                    isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and item.name == func_name
                ):
                    return item
    return None


def parse_module_ast(
    graph: SnapshotGraph, rel_path: str, cache: dict[str, ast.Module]
) -> ast.Module | None:
    if rel_path in cache:
        return cache[rel_path]
    if rel_path not in graph.snapshot.path_to_sha:
        return None
    try:
        src = graph.snapshot.get_source(rel_path)
        tree = ast.parse(src, filename=rel_path)
    except (KeyError, SyntaxError):
        return None
    cache[rel_path] = tree
    return tree


def resolve_alias_in_module(
    graph: SnapshotGraph, rel_path: str, local_name: str
) -> tuple[str, int, str] | None:
    """If `local_name` is an import alias (`from m import X as Y`) or top-level alias (`Y = X`),
    return `(relation, lineno, original_name)`."""
    graph.ensure_path_indexed(rel_path)
    for imp in graph.imports_by_alias.get((rel_path, local_name), ()):
        if imp.kind == "from" and imp.alias and imp.name and imp.alias != imp.name:
            return ("import_alias", imp.lineno, imp.name)
    decl = graph.snapshot.get_decl(rel_path)
    for al in decl.top_aliases:
        if al.target_name == local_name and al.source_expr != local_name:
            return ("assign_alias", al.lineno, al.source_expr)
    return None


def resolve_class_attr_on_mro(
    graph: SnapshotGraph,
    concrete_cid: str,
    attr_name: str,
) -> list[tuple[str, str, str, int]]:
    """Resolve `self.<attr_name>` against class attributes along `concrete_cid`'s MRO."""
    for mro_cid in graph.get_mro(concrete_cid):
        mnode = graph.classes.get(mro_cid)
        if not mnode:
            continue
        for ca in mnode.decl.class_attrs:
            if ca.name == attr_name and ca.value_repr:
                expr = ca.value_repr.strip()
                cids = [
                    tc
                    for tc in graph.resolve_name_in_module(mnode.path, expr)
                    if tc in graph.classes
                ]
                if cids:
                    return [(tc, mnode.path, expr, ca.lineno) for tc in cids]
                return []
    return []


def extract_super_init_kwarg_classes(
    tree: ast.Module | None,
    class_name: str,
) -> list[tuple[str, str, int]]:
    """Return `[(kwarg_name, expr_str, lineno)]` for class-like kwargs passed to `super().__init__(...)`."""
    if tree is None:
        return []
    fn = find_function_ast(tree, "__init__", class_name=class_name)
    if fn is None:
        return []
    out: list[tuple[str, str, int]] = []
    for node in ast.walk(fn):
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "__init__"
            and isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Name)
            and node.func.value.func.id == "super"
        ):
            for kw in node.keywords:
                if kw.arg and isinstance(kw.value, (ast.Name, ast.Attribute)):
                    out.append((kw.arg, ast.unparse(kw.value), kw.value.lineno))
    return out


def load_model_config_architectures(config_path: Path) -> list[str]:
    """Read `architectures` from a local model config JSON (pure data, zero code execution)."""
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return []
    archs = data.get("architectures")
    if isinstance(archs, list):
        return [a for a in archs if isinstance(a, str) and a.strip()]
    if isinstance(archs, str) and archs.strip():
        return [archs.strip()]
    return []
