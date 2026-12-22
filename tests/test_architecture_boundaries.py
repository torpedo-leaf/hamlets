"""Architectural boundary tests locking core/ and schema.py free of framework coupling."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORE_DIR = ROOT / "hamlets" / "core"
RENDER_DIR = ROOT / "hamlets" / "render"
SCHEMA_FILE = ROOT / "hamlets" / "schema.py"

FORBIDDEN_FRAMEWORK_LITERALS = (
    "SGLANG_",
    "DisaggregationMode",
    "multimodal_gen",
    "python/sglang/test/test_utils.py",
    "scheduler.disaggregation_mode",
    "EntryClass",
    "resolve_model_cls",
    "make_pp_layers",
    "make_layers",
    "disagg_role",
    "model_capability",
)

FORBIDDEN_CORE_RENDER_STRING_CONSTANTS = frozenset(
    {
        "EntryClass",
        "_aliases",
        "resolve_model_cls",
        "make_pp_layers",
        "make_layers",
        "disagg_role",
        "model_capability",
        "speculative",
        "request_field",
        "scheduler_dispatch",
    }
)


class TestArchitectureBoundaries(unittest.TestCase):
    def _checked_files(self) -> list[Path]:
        return [
            SCHEMA_FILE,
            *sorted(CORE_DIR.rglob("*.py")),
            *sorted(RENDER_DIR.rglob("*.py")),
        ]

    def test_core_and_schema_never_import_framework_adapters(self) -> None:
        violations: list[str] = []
        for path in self._checked_files():
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith("hamlets.adapters.sglang"):
                        violations.append(
                            f"{path.relative_to(ROOT)}:{node.lineno} imports {node.module}"
                        )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("hamlets.adapters.sglang"):
                            violations.append(
                                f"{path.relative_to(ROOT)}:{node.lineno} imports {alias.name}"
                            )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_core_and_schema_contain_no_framework_hardcoding(self) -> None:
        violations: list[str] = []
        for path in self._checked_files():
            text = path.read_text(encoding="utf-8")
            for literal in FORBIDDEN_FRAMEWORK_LITERALS:
                if literal in text:
                    violations.append(
                        f"{path.relative_to(ROOT)} contains forbidden literal {literal!r}"
                    )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_core_and_render_string_constants_stay_framework_agnostic(self) -> None:
        violations: list[str] = []
        for path in (
            *sorted(CORE_DIR.rglob("*.py")),
            *sorted(RENDER_DIR.rglob("*.py")),
        ):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and node.value in FORBIDDEN_CORE_RENDER_STRING_CONSTANTS
                ):
                    violations.append(
                        f"{path.relative_to(ROOT)}:{node.lineno} contains forbidden string constant {node.value!r}"
                    )
        self.assertEqual(violations, [], "\n".join(violations))

    def test_snapshot_cache_never_imports_pickle(self) -> None:
        violations: list[str] = []
        for path in sorted(CORE_DIR.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "pickle":
                            violations.append(
                                f"{path.relative_to(ROOT)}:{node.lineno} imports pickle"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module == "pickle":
                    violations.append(
                        f"{path.relative_to(ROOT)}:{node.lineno} imports pickle"
                    )
        self.assertEqual(violations, [], "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
