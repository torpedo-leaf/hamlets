"""Offline deterministic unit regressions for Hamlets v0.0.7 (post-L2 red-team fixes)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from hamlets.api import analyze_diff
from hamlets.schema import (
    EvidenceItem,
    GuardChainItem,
    ImpactReport,
    TargetInfo,
    TestHit,
    UnresolvedItem,
    adaptive_brief_budget,
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _init_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@hamlets.invalid")
    _git(repo, "config", "user.name", "hamlets-test")
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")


class TestV007EngineAndProjectionInvariants(unittest.TestCase):
    def test_fourth_kwarg_and_star_kwargs_never_false_omits(self) -> None:
        """Regression for P1-1: resolve.py 3-kwarg detail truncation must NEVER cause false `[omits ...]`
        on the 4th+ keyword argument or on `**kwargs` forwarding calls."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/target.py": "def compute(a=1, b=2, c=3):\n    return a + b + c\n",
                    "pkg/caller_ok.py": (
                        "from pkg.target import compute\n"
                        "def run_ok():\n"
                        "    return compute(a=1, b=2, c=3, allow_fast=True)\n"
                    ),
                    "pkg/caller_star.py": (
                        "from pkg.target import compute\n"
                        "def run_star(**kw):\n"
                        "    return compute(**kw)\n"
                    ),
                    "pkg/caller_miss.py": (
                        "from pkg.target import compute\n"
                        "def run_miss():\n"
                        "    return compute(a=1, b=2)\n"
                    ),
                },
            )
            (repo / "pkg/target.py").write_text(
                "def compute(a=1, b=2, c=3, allow_fast=False):\n    return a + b + c\n",
                encoding="utf-8",
            )
            rep = analyze_diff(repo, base="HEAD", adapter="generic", cache_path=cache)
            brief = rep.to_agent_brief(4096)
            lines = {ln for ln in brief.splitlines() if "pkg/caller_" in ln}
            ok_ln = next(ln for ln in lines if "caller_ok.py" in ln)
            star_ln = next(ln for ln in lines if "caller_star.py" in ln)
            miss_ln = next(ln for ln in lines if "caller_miss.py" in ln)

            self.assertNotIn("omits", ok_ln)
            self.assertNotIn("omits", star_ln)
            self.assertIn("[omits `allow_fast`]", miss_ln)

    def test_no_silent_25_target_truncation_and_explicit_cap_records_unresolved(
        self,
    ) -> None:
        """Regression for P0-2: diffs with >25 changed symbols must query ALL targets by default,
        and explicit `max_targets` must record a visible `target_cap` UnresolvedItem."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            base_funcs = "\n".join(
                f"def fn_{i:02d}(x):\n    return x + {i}\n" for i in range(30)
            )
            _init_repo(
                repo,
                {
                    "pkg/many.py": base_funcs,
                    "pkg/consumer.py": "from pkg.many import fn_29\ndef use_last():\n    return fn_29(1)\n",
                },
            )
            head_funcs = "\n".join(
                f"def fn_{i:02d}(x):\n    return x + {i + 100}\n" for i in range(30)
            )
            (repo / "pkg/many.py").write_text(head_funcs, encoding="utf-8")

            rep_all = analyze_diff(
                repo, base="HEAD", adapter="generic", cache_path=cache
            )
            self.assertEqual(rep_all.stats["targets_queryable"], 30)
            self.assertEqual(rep_all.stats["targets_queried"], 30)
            self.assertEqual(rep_all.stats["targets_dropped_by_cap"], 0)
            self.assertTrue(
                any(
                    it.path == "pkg/consumer.py" and it.symbol == "use_last"
                    for it in rep_all.facts_external
                )
            )

            rep_cap = analyze_diff(
                repo, base="HEAD", adapter="generic", cache_path=cache, max_targets=10
            )
            self.assertEqual(rep_cap.stats["targets_queried"], 10)
            self.assertEqual(rep_cap.stats["targets_dropped_by_cap"], 20)
            self.assertTrue(
                any(
                    u.kind == "target_cap" and u.count == 20 for u in rep_cap.unresolved
                )
            )

    def test_multi_target_dedup_preserves_distinct_target_symbols(self) -> None:
        """Regression for P1-1: subclass inheriting two modified methods on the same class-def line
        must produce distinct EvidenceItems for both target symbols."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/base.py": (
                        "class Base:\n"
                        "    def alpha(self):\n"
                        "        return 1\n"
                        "    def beta(self):\n"
                        "        return 2\n"
                    ),
                    "pkg/sub.py": "from pkg.base import Base\nclass Sub(Base):\n    pass\n",
                },
            )
            (repo / "pkg/base.py").write_text(
                "class Base:\n"
                "    def alpha(self):\n"
                "        return 10\n"
                "    def beta(self):\n"
                "        return 20\n",
                encoding="utf-8",
            )
            rep = analyze_diff(repo, base="HEAD", adapter="generic", cache_path=cache)
            sub_targets = {
                it.target_symbol
                for it in rep.facts_external
                if it.path == "pkg/sub.py" and it.relation == "inherits_unmodified"
            }
            self.assertEqual(
                sub_targets, {"pkg/base.py::Base.alpha", "pkg/base.py::Base.beta"}
            )

    def test_sglang_test_utils_separates_helpers_from_test_methods(self) -> None:
        """Regression for F2.5: `python/sglang/test/test_utils.py` helper functions calling prod APIs
        belong in `facts_external`, while `CustomTestCase.test_*` belongs in `tests_direct`."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "python/sglang/benchmark/server_traffic.py": "def run_benchmark(x=1):\n    return x\n",
                    "python/sglang/test/test_utils.py": (
                        "from sglang.benchmark.server_traffic import run_benchmark\n"
                        "def run_bench_helper():\n"
                        "    return run_benchmark(x=2)\n"
                        "class CustomTestCase:\n"
                        "    def test_bench_smoke(self):\n"
                        "        return run_benchmark(x=3)\n"
                    ),
                },
            )
            (repo / "python/sglang/benchmark/server_traffic.py").write_text(
                "def run_benchmark(x=1, y=2):\n    return x + y\n",
                encoding="utf-8",
            )
            rep = analyze_diff(repo, base="HEAD", adapter="sglang", cache_path=cache)
            self.assertTrue(
                any(
                    it.path == "python/sglang/test/test_utils.py"
                    and it.symbol == "run_bench_helper"
                    for it in rep.facts_external
                )
            )
            self.assertTrue(
                any(
                    th.path == "python/sglang/test/test_utils.py"
                    and th.symbol == "CustomTestCase.test_bench_smoke"
                    for th in rep.tests_direct
                )
            )

    def test_adaptive_budget_scaling_guaranteed_footer_and_cli_hint_gating(
        self,
    ) -> None:
        """Regression for P0-2/F2.3: budgets scale beyond 6 targets / 4 tests, truncation footer is
        always reserved before section packing, and CLI hints are suppressed unless `include_cli_hint=True`."""
        self.assertEqual(adaptive_brief_budget(2), 4096)
        self.assertEqual(adaptive_brief_budget(6), 8192)
        self.assertEqual(adaptive_brief_budget(15), 12288)
        self.assertEqual(adaptive_brief_budget(30), 16384)

        targets = [
            TargetInfo(
                f"pkg/mod_{i:02d}.py::fn_{i:02d}",
                f"pkg/mod_{i:02d}.py",
                1,
                10,
                "function",
                change_kind=("deleted" if i == 0 else "modified"),
                sig_change="removed param: "
                + ", ".join(f"very_long_param_{j}" for j in range(30)),
            )
            for i in range(20)
        ]
        facts = [
            EvidenceItem(
                path=f"pkg/caller_{i:02d}.py",
                line=10 + i,
                symbol=f"use_{i:02d}",
                relation="calls",
                status="confirmed",
                confidence="fact",
                detail="calls fn(...)",
                target_symbol="pkg/mod_01.py::fn_01",
            )
            for i in range(60)
        ]
        tests = [
            TestHit(
                f"test/unit/test_case_{i:02d}.py",
                20,
                f"test_fn_{i:02d}",
                "direct_call",
                1,
            )
            for i in range(12)
        ]
        rep = ImpactReport(
            targets=targets,
            facts_external=facts,
            tests_direct=tests,
            query={"changed_py_files": 20},
        )

        b3k = rep.to_agent_brief(3072)
        b12k = rep.to_agent_brief(12288)
        b12k_cli = rep.to_agent_brief(12288, include_cli_hint=True)

        self.assertLessEqual(len(b3k.encode("utf-8")), 3072)
        self.assertLessEqual(len(b12k.encode("utf-8")), 12288)
        self.assertLessEqual(len(b12k_cli.encode("utf-8")), 12288)
        # Guaranteed truncation footer present even under tight 3KB saturation
        self.assertIn("> Truncated view (", b3k)
        self.assertNotIn("hamlets impact --symbol", b3k)
        self.assertNotIn("hamlets impact --symbol", b12k)
        # Hybrid CLI hint includes `--rev HEAD` when deleted targets exist
        self.assertIn("hamlets impact --symbol", b12k_cli)
        self.assertIn("--rev HEAD", b12k_cli)
        # Adaptive 12KB actually scales targets & tests past old 6-target / 4-test ceilings
        self.assertGreater(b12k.count("pkg/mod_"), b3k.count("pkg/mod_"))
        self.assertGreater(b12k.count("test/unit/test_case_"), 6)

    def test_migration_snapshot_labels_base_vs_head(self) -> None:
        """Regression for P0-4: caller_deleted and ref_removed carry `snapshot='base'`; head migrations carry `'head'`."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/old.py": "def obsolete():\n    return 1\n",
                    "pkg/gone_caller.py": "from pkg.old import obsolete\ndef a():\n    return obsolete()\n",
                    "pkg/cleaned_caller.py": "from pkg.old import obsolete\ndef b():\n    return obsolete()\n",
                    "pkg/stale_caller.py": "from pkg.old import obsolete\ndef c():\n    return obsolete()\n",
                },
            )
            (repo / "pkg/old.py").write_text("# deleted obsolete\n", encoding="utf-8")
            (repo / "pkg/gone_caller.py").unlink()
            (repo / "pkg/cleaned_caller.py").write_text(
                "def b():\n    return 2\n", encoding="utf-8"
            )

            rep = analyze_diff(repo, base="HEAD", adapter="generic", cache_path=cache)
            by_path = {m.caller_path: m for m in rep.migrations}
            self.assertEqual(by_path["pkg/gone_caller.py"].state, "caller_deleted")
            self.assertEqual(by_path["pkg/gone_caller.py"].snapshot, "base")
            self.assertEqual(by_path["pkg/cleaned_caller.py"].state, "ref_removed")
            self.assertEqual(by_path["pkg/cleaned_caller.py"].snapshot, "base")
            self.assertEqual(by_path["pkg/stale_caller.py"].state, "stale_reference")
            self.assertEqual(by_path["pkg/stale_caller.py"].snapshot, "head")
            brief = rep.to_agent_brief(4096)
            self.assertIn("[base] `pkg/gone_caller.py:", brief)

    def test_brief_collapses_duplicate_constructs_prioritizes_prod_and_balances_test_buckets(
        self,
    ) -> None:
        """Projection hygiene: collapse duplicate same-site constructs/reflected_attribute,
        keep core prod ahead of test helpers/benchmarks, cap repeated class_attr_decl guards,
        deduplicate unresolved boundaries, and round-robin tests across directory buckets."""
        targets = [
            TargetInfo(
                path="python/sglang/srt/layers/kda.py",
                line=10,
                end_line=20,
                symbol=f"KDABackend.m{i}",
                granularity="method",
                change_kind="modified",
            )
            for i in range(5)
        ] + [
            TargetInfo(
                path="python/sglang/srt/mem_cache/plan.py",
                line=10,
                end_line=20,
                symbol="plan_kv",
                granularity="function",
                change_kind="modified",
            )
        ]

        # Same constructor site repeated for 5 modified methods (plus benchmark + test/kits)
        facts = [
            EvidenceItem(
                path="python/sglang/test/kits/kda_fixture.py",
                line=637,
                symbol="build_kda_fixture",
                relation="constructs",
                status="confirmed",
                confidence="fact",
                hops=1,
                detail=f"instantiates `KDABackend(...)` (owner of `m{i}`)",
                target_symbol=f"KDABackend.m{i}",
            )
            for i in range(5)
        ] + [
            EvidenceItem(
                path="benchmark/bench_kda.py",
                line=44,
                symbol="make_kernel",
                relation="constructs",
                status="confirmed",
                confidence="fact",
                hops=1,
                detail="instantiates `KDABackend(...)` (owner of `m0`)",
                target_symbol="KDABackend.m0",
            ),
            # Same reflected_attribute site reflecting 4 sibling classes
            *[
                EvidenceItem(
                    path="python/sglang/srt/layers/verify_writers.py",
                    line=79,
                    symbol="undeclared_writers",
                    relation="reflected_attribute",
                    status="confirmed",
                    confidence="fact",
                    hops=1,
                    detail="reflects `supports_scratch` via getattr",
                    target_symbol=f"Backend{i}.supports_scratch",
                )
                for i in range(4)
            ],
            EvidenceItem(
                path="python/sglang/srt/mem_cache/configurator.py",
                line=100,
                symbol="init_pools",
                relation="calls",
                status="confirmed",
                confidence="fact",
                hops=1,
                detail="calls `plan_kv(...)`",
                target_symbol="plan_kv",
            ),
        ]

        # 6 sibling class_attr_decl for the same flag + 1 getattr reflection guard
        guards = [
            GuardChainItem(
                path=f"python/sglang/srt/layers/b{i}.py",
                line=10,
                symbol=f"B{i}.supports_scratch",
                kind="class_attr_decl",
                category="model_capability",
                expr=f"B{i}.supports_scratch = True",
                inheriting=True,
            )
            for i in range(6)
        ] + [
            GuardChainItem(
                path="python/sglang/srt/layers/verify_writers.py",
                line=79,
                symbol="undeclared_writers",
                kind="getattr",
                category="other_runtime",
                expr="getattr(k, 'supports_scratch', False)",
                inheriting=True,
            )
        ]

        # 8 tests in layers/, 3 helper-based tests in mem_cache/, plus 5 unrelated-subsystem dirs
        tests = (
            [
                TestHit(
                    path=f"test/registered/unit/layers/test_l{i}.py",
                    line=20,
                    symbol=f"test_l{i}",
                    relation="direct_call",
                    hops=1,
                )
                for i in range(8)
            ]
            + [
                TestHit(
                    path=f"test/registered/unit/mem_cache/test_mc{i}.py",
                    line=30,
                    symbol="_build",
                    relation="file_direct_via_helper",
                    hops=1,
                )
                for i in range(3)
            ]
            + [
                TestHit(
                    path=f"test/registered/unit/unrelated_{i}/test_misc_{i}.py",
                    line=10,
                    symbol="test_misc",
                    relation="direct_call",
                    hops=1,
                )
                for i in range(5)
            ]
        )

        unresolved = [
            UnresolvedItem(
                path="python/sglang/srt/layers/a.py",
                line=50,
                kind="ambiguous_call",
                reason="dup call A",
            ),
            UnresolvedItem(
                path="python/sglang/srt/layers/a.py",
                line=50,
                kind="ambiguous_call",
                reason="dup call B",
            ),
        ]

        rep = ImpactReport(
            query={"mode": "diff", "changed_py_files": 4},
            targets=targets,
            facts_external=facts,
            guard_chains=guards,
            tests_direct=tests,
            unresolved=unresolved,
        )
        brief = rep.to_agent_brief(8192)
        self.assertLessEqual(len(brief.encode("utf-8")), 8192)
        # Collapsed to 1 line each (not 5 or 4)
        self.assertEqual(brief.count("kda_fixture.py:637"), 1)
        self.assertIn("owner of `m0`, `m1`, `m2`, +2", brief)
        self.assertEqual(
            brief.count(
                "verify_writers.py:79` :: `undeclared_writers` [reflected_attribute]"
            ),
            1,
        )
        self.assertIn("(+3 targets)", brief)
        # Core prod appears ahead of test/kits and benchmark
        self.assertLess(
            brief.index("verify_writers.py:79"), brief.index("kda_fixture.py:637")
        )
        self.assertLess(
            brief.index("configurator.py:100"), brief.index("bench_kda.py:44")
        )
        # class_attr_decl capped at 2 for same attr so getattr guard is NOT crowded out
        self.assertEqual(brief.count("supports_scratch = True"), 2)
        self.assertIn("[other_runtime/getattr]", brief)
        # Both affinity-matched test directory buckets represented and ranked ahead of unrelated dirs
        self.assertIn("test/registered/unit/layers/test_l7.py", brief)
        self.assertIn("test/registered/unit/mem_cache/test_mc2.py", brief)
        if "test/registered/unit/unrelated_0/" in brief:
            self.assertLess(brief.index("test_mc2.py"), brief.index("unrelated_0"))
            self.assertLess(brief.index("test_l7.py"), brief.index("unrelated_0"))
        # Unresolved deduplicated by (path, line, kind) under shared base prefix
        self.assertIn("base: python/sglang/", brief)
        self.assertEqual(brief.count("srt/layers/a.py:50"), 1)


if __name__ == "__main__":
    unittest.main()
