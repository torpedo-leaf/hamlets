"""Executable maintenance contracts for the current architecture migration."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestMaintenanceGuardrails(unittest.TestCase):
    def test_api_does_not_mutate_graph_private_state(self) -> None:
        path = ROOT / "hamlets/api.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                if (
                    isinstance(node.value, ast.Attribute)
                    and node.value.attr == "_graph"
                ):
                    violations.append(
                        f"{path.relative_to(ROOT)}:{node.lineno} uses {node.attr}"
                    )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_snapshot_does_not_mutate_cache_private_state(self) -> None:
        path = ROOT / "hamlets/core/snapshot.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        violations = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                if (
                    isinstance(node.value, ast.Attribute)
                    and node.value.attr == "_cache"
                ):
                    violations.append(
                        f"{path.relative_to(ROOT)}:{node.lineno} uses {node.attr}"
                    )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_production_code_has_no_unbounded_exception_catches(self) -> None:
        violations = []
        for path in (ROOT / "hamlets").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ExceptHandler):
                    continue
                if node.type is None:
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno} (bare)")
                    continue
                names = [n.id for n in ast.walk(node.type) if isinstance(n, ast.Name)]
                if any(name in {"Exception", "BaseException"} for name in names):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")
        self.assertEqual(violations, [], "\n".join(violations))

    def test_production_modules_import_domain_facts_not_index_reexports(self) -> None:
        allowed_index_names = {"extract_decl_and_tokens", "extract_file_facts"}
        violations = []
        for path in sorted((ROOT / "hamlets").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module == "hamlets.core.index"
                ):
                    bad = [
                        alias.name
                        for alias in node.names
                        if alias.name not in allowed_index_names
                    ]
                    if bad:
                        violations.append(
                            f"{path.relative_to(ROOT)}:{node.lineno} imports {', '.join(bad)} from hamlets.core.index"
                        )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_production_modules_import_cache_directly(self) -> None:
        cache_names = {"BlobAstCache", "default_cache_path", "git_blob_sha1"}
        violations = []
        for path in sorted((ROOT / "hamlets").rglob("*.py")):
            if path == ROOT / "hamlets/core/snapshot.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module == "hamlets.core.snapshot"
                ):
                    bad = [
                        alias.name for alias in node.names if alias.name in cache_names
                    ]
                    if bad:
                        violations.append(
                            f"{path.relative_to(ROOT)}:{node.lineno} imports {', '.join(bad)} from hamlets.core.snapshot"
                        )
        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
