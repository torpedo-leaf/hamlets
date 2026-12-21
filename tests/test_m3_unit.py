"""Deterministic M3 unit tests: test recall ranking, @pytest.fixture injection, setUp, Mock(spec=),
indirect hub grouping, subsystem partitioning, and production-vs-test isolation."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from hamlets.api import analyze_diff, analyze_symbol


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _init_repo(repo: Path, files: dict[str, str]) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Hamlets Test")
    for rel, content in files.items():
        fp = repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    return _git(repo, "rev-parse", "HEAD")


class TestM3TestRecallAndHygiene(unittest.TestCase):
    def test_pytest_fixture_setup_mock_spec_hub_grouping_and_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "python/sglang/srt/core/engine.py": (
                        "class Engine:\n"
                        "    def run_step(self):\n"
                        "        return 1\n"
                        "\n"
                        "class HubRunner:\n"
                        "    def __init__(self):\n"
                        "        self.engine = Engine()\n"
                        "    def execute(self):\n"
                        "        return self.engine.run_step()\n"
                    ),
                    "test/conftest.py": (
                        "import pytest\n"
                        "from sglang.srt.core.engine import Engine\n"
                        "\n"
                        "@pytest.fixture\n"
                        "def shared_engine():\n"
                        "    return Engine()\n"
                    ),
                    "test/test_direct_fixture.py": (
                        "def test_via_fixture(shared_engine):\n"
                        "    assert shared_engine.run_step() == 1\n"
                    ),
                    "test/test_setup_and_mock.py": (
                        "import unittest\n"
                        "from unittest.mock import Mock\n"
                        "from sglang.srt.core.engine import Engine\n"
                        "\n"
                        "class TestEngineSetup(unittest.TestCase):\n"
                        "    def setUp(self):\n"
                        "        self.eng = Engine()\n"
                        "    def test_direct_setup(self):\n"
                        "        self.eng.run_step()\n"
                        "    def test_mock_only(self):\n"
                        "        m = Mock(spec=Engine)\n"
                        "        m.run_step()\n"
                    ),
                    "test/test_indirect_hub_1.py": (
                        "from sglang.srt.core.engine import HubRunner\n"
                        "def test_hub_1():\n"
                        "    assert HubRunner is not None\n"
                    ),
                    "test/test_indirect_hub_2.py": (
                        "from sglang.srt.core.engine import HubRunner\n"
                        "def test_hub_2():\n"
                        "    assert HubRunner is not None\n"
                    ),
                    "python/sglang/multimodal_gen/test_mm_engine.py": (
                        "from sglang.srt.core.engine import Engine\n"
                        "def test_mm_call():\n"
                        "    e = Engine()\n"
                        "    e.run_step()\n"
                    ),
                    "test/test_double_override.py": (
                        "from sglang.srt.core.engine import Engine\n"
                        "class _FakeEngine(Engine):\n"
                        "    def run_step(self):\n"
                        "        return 0\n"
                        "def test_ambig(obj):\n"
                        "    obj.run_step()\n"
                    ),
                },
            )

            rep = analyze_symbol(
                repo,
                "python/sglang/srt/core/engine.py::Engine.run_step",
                adapter="sglang",
                cache_path=cache,
            )
            rep_ex = analyze_symbol(
                repo,
                "python/sglang/srt/core/engine.py::Engine.run_step",
                adapter="sglang",
                cache_path=cache,
                exhaustive=True,
            )

            # 1. Zero test-file leakage into production Excluded Overrides or Unresolved Boundaries
            self.assertEqual(rep.excluded_overrides, [])
            self.assertFalse(any(u.path.startswith("test/") for u in rep.unresolved))

            # 2. Direct tests include fixture-injected test, setUp test, Mock(spec=) test, mm subpackage test, test double
            by_path = {(t.path, t.symbol): t for t in rep.tests_direct}
            self.assertIn(("test/test_direct_fixture.py", "test_via_fixture"), by_path)
            self.assertEqual(
                by_path[("test/test_direct_fixture.py", "test_via_fixture")].relation,
                "direct_call",
            )
            self.assertIn(
                ("test/test_setup_and_mock.py", "TestEngineSetup.test_direct_setup"),
                by_path,
            )
            self.assertEqual(
                by_path[
                    ("test/test_setup_and_mock.py", "TestEngineSetup.test_direct_setup")
                ].relation,
                "direct_call",
            )
            self.assertIn(
                ("test/test_setup_and_mock.py", "TestEngineSetup.test_mock_only"),
                by_path,
            )
            self.assertEqual(
                by_path[
                    ("test/test_setup_and_mock.py", "TestEngineSetup.test_mock_only")
                ].relation,
                "mock_spec_ref",
            )
            self.assertIn(
                ("python/sglang/multimodal_gen/test_mm_engine.py", "test_mm_call"),
                by_path,
            )
            self.assertEqual(
                by_path[
                    ("python/sglang/multimodal_gen/test_mm_engine.py", "test_mm_call")
                ].subsystem,
                "multimodal_gen_test",
            )
            self.assertIn(("test/test_double_override.py", "_FakeEngine"), by_path)
            self.assertEqual(
                by_path[("test/test_double_override.py", "_FakeEngine")].relation,
                "subclass_ref",
            )

            # 3. Ranking invariant: direct_call > mock_spec_ref; primary `test` before `multimodal_gen_test`
            rels = [t.relation for t in rep.tests_direct]
            self.assertLess(rels.index("direct_call"), rels.index("mock_spec_ref"))
            direct_paths_ordered = [
                t.path for t in rep.tests_direct if t.relation == "direct_call"
            ]
            self.assertLess(
                direct_paths_ordered.index("test/test_direct_fixture.py"),
                direct_paths_ordered.index(
                    "python/sglang/multimodal_gen/test_mm_engine.py"
                ),
            )

            # 4. Hub-grouped indirect tests capture HubRunner tests strictly separate from direct_tests
            hubs = {g["hub"]: g for g in rep.tests_indirect_grouped}
            self.assertIn("engine.HubRunner", hubs)
            self.assertEqual(hubs["engine.HubRunner"]["count"], 2)
            self.assertNotIn(
                "test/test_indirect_hub_1.py", {t.path for t in rep.tests_direct}
            )

            # 5. Demand-driven vs exhaustive parity holds 100% (including conftest.py fixtures!)
            self.assertEqual(
                {(t.path, t.symbol, t.relation) for t in rep.tests_direct},
                {(t.path, t.symbol, t.relation) for t in rep_ex.tests_direct},
            )
            self.assertEqual(
                {(x.path, x.symbol, x.relation) for x in rep.facts_external},
                {(x.path, x.symbol, x.relation) for x in rep_ex.facts_external},
            )

            # 6. Navigation-aid disclaimer present in agent brief & strictly <= 3072B
            brief = rep.to_agent_brief(3072)
            self.assertIn("navigation aid, not coverage proof", brief)
            self.assertLessEqual(len(brief.encode("utf-8")), 3072)

    def test_diff_merges_indirect_hubs_and_excludes_added_tests(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "python/sglang/srt/core/mod.py": (
                        "class PublicHub:\n"
                        "    def run(self):\n"
                        "        return _helper(1)\n"
                        "\n"
                        "def _helper(x):\n"
                        "    return x + 1\n"
                    ),
                    "test/test_existing_hub.py": (
                        "from sglang.srt.core.mod import PublicHub\n"
                        "def test_old():\n"
                        "    assert PublicHub().run() == 2\n"
                    ),
                },
            )
            # Modify ONLY _helper (leaving PublicHub.run untouched) and add a new test file in working tree
            (repo / "python/sglang/srt/core/mod.py").write_text(
                "class PublicHub:\n"
                "    def run(self):\n"
                "        return _helper(1)\n"
                "\n"
                "def _helper(x, scale=1):\n"
                "    return x * scale + 1\n",
                encoding="utf-8",
            )
            (repo / "test/test_newly_added.py").write_text(
                "from sglang.srt.core.mod import PublicHub, _helper\n"
                "def test_new():\n"
                "    assert _helper(2, scale=3) == 7\n",
                encoding="utf-8",
            )
            rep = analyze_diff(repo, base="HEAD", adapter="sglang", cache_path=cache)
            self.assertIn(
                "test/test_newly_added.py", {t.path for t in rep.tests_added_in_diff}
            )
            self.assertNotIn(
                "test/test_newly_added.py", {t.path for t in rep.tests_direct}
            )
            hub_samples = {s for g in rep.tests_indirect_grouped for s in g["samples"]}
            self.assertIn("test/test_existing_hub.py", hub_samples)
            self.assertNotIn("test/test_newly_added.py", hub_samples)


if __name__ == "__main__":
    unittest.main()
