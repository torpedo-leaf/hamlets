"""Deterministic M3 integration tests against real SGLang snapshots (I3)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from hamlets.api import analyze_symbol

SGLANG_REV = "4629df29925d11b4aed97e41f2eaaa82d917cebe"
_SGLANG_REPO = os.environ.get("HAMLETS_SGLANG_REPO", "")


@unittest.skipUnless(
    _SGLANG_REPO and Path(_SGLANG_REPO).is_dir(),
    "Set HAMLETS_SGLANG_REPO to local SGLang git checkout",
)
class TestM3SGLangReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory()
        cache_env = os.environ.get("HAMLETS_TEST_CACHE")
        cls.cache_path = (
            Path(cache_env)
            if cache_env
            else (Path(cls._td.name) / "ast_cache_v1.sqlite")
        )
        cls.repo = Path(_SGLANG_REPO)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_i3_complete_shared_dispatch_branches_and_test_ranking(self) -> None:
        """I3 full spec: Decode context -> shared dispatch entry, NULL/PREFILL/DECODE branches,
        direct Prefill test NOT filtered out, ranked strictly ahead of hub-grouped Scheduler tests."""
        rep = analyze_symbol(
            self.repo,
            "python/sglang/srt/managers/scheduler.py::_dispatch_event_loop_once",
            rev=SGLANG_REV,
            context={"role": "decode"},
            adapter="sglang",
            cache_path=self.cache_path,
        )

        # 1. Shared dispatch entrypoint + 2-hop Scheduler caller
        ext_syms = {(x.symbol, x.relation) for x in rep.facts_external}
        self.assertIn(("dispatch_event_loop", "calls"), ext_syms)
        self.assertIn(("dispatch_event_loop", "callback_ref"), ext_syms)
        self.assertIn(("Scheduler.run_event_loop", "calls"), ext_syms)

        # 2. All 3 dispatch role groups present (non-disagg NULL, PREFILL, DECODE) without pruning
        g_exprs = {g.expr: g.context_status for g in rep.guard_chains}
        self.assertIn("disaggregation_mode == DisaggregationMode.NULL", g_exprs)
        self.assertIn("disaggregation_mode == DisaggregationMode.PREFILL", g_exprs)
        self.assertIn("disaggregation_mode == DisaggregationMode.DECODE", g_exprs)
        self.assertEqual(
            g_exprs["disaggregation_mode == DisaggregationMode.DECODE"], "known_match"
        )
        self.assertEqual(
            g_exprs["disaggregation_mode == DisaggregationMode.PREFILL"],
            "other_context",
        )
        self.assertEqual(
            g_exprs["disaggregation_mode == DisaggregationMode.NULL"], "other_context"
        )

        # 3. Direct Prefill test recalled & NOT filtered out by role=decode
        direct_paths = [t.path for t in rep.tests_direct]
        self.assertIn(
            "test/registered/unit/disaggregation/test_prefill_result_polling.py",
            direct_paths,
        )

        # 4. Indirect hub tests grouped under Scheduler, strictly separate from & ranked below direct_tests
        hubs = {g["hub"]: g for g in rep.tests_indirect_grouped}
        self.assertIn("scheduler.Scheduler", hubs)
        self.assertGreaterEqual(hubs["scheduler.Scheduler"]["count"], 20)
        self.assertNotIn(
            "test/registered/unit/disaggregation/test_prefill_result_polling.py",
            hubs["scheduler.Scheduler"]["samples"],
        )

        # 5. Agent brief strictly <= 3072B and places direct Prefill test ahead of Indirect hub
        brief = rep.to_agent_brief(3072)
        self.assertLessEqual(len(brief.encode("utf-8")), 3072)
        self.assertIn("test_prefill_result_polling.py", brief)
        self.assertIn("Indirect hub `scheduler.Scheduler`", brief)
        self.assertLess(
            brief.index("test_prefill_result_polling.py"), brief.index("Indirect hub")
        )


if __name__ == "__main__":
    unittest.main()
