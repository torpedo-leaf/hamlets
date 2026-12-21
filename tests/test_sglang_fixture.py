"""Default SGLang adapter contract tests using a checked-in minimal fixture."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from hamlets.api import analyze_focus

FIXTURE = Path(__file__).parent / "fixtures" / "sglang_minimal"


class TestSGLangFixture(unittest.TestCase):
    def test_model_and_attention_focus_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            shutil.copytree(FIXTURE, repo)
            report = analyze_focus(repo, arch="MiniModel", attn_backend="mini")
        groups = report.to_dict()["groups"]

        self.assertEqual(set(groups), {"model", "attention_backend"})
        self.assertIn(
            "MiniModel", {entry["symbol"] for entry in groups["model"]["selected"]}
        )
        self.assertIn(
            "create_mini_backend",
            {entry["symbol"] for entry in groups["attention_backend"]["selected"]},
        )
        self.assertIn(
            "MiniBackend",
            {entry["symbol"] for entry in groups["attention_backend"]["selected"]},
        )
        self.assertEqual(report.to_dict()["unresolved"], [])


if __name__ == "__main__":
    unittest.main()
