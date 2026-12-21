"""Deterministic M2 integration tests against real SGLang snapshots (I4).

Skipped automatically if `HAMLETS_SGLANG_REPO` is not set or does not exist.
"""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

from hamlets.api import analyze_diff

_SGLANG_REPO = os.environ.get("HAMLETS_SGLANG_REPO", "")


@unittest.skipUnless(
    _SGLANG_REPO and Path(_SGLANG_REPO).is_dir(),
    "Set HAMLETS_SGLANG_REPO to local SGLang git checkout",
)
class TestM2SGLangReal(unittest.TestCase):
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

    def test_i4_pr54560_cross_method_guard_chain_and_test_split(self) -> None:
        """I4: 4629df29..6d9222de (PR #54560) — model capability (vars non-inheriting), draft/EAGLE3, request session, test split."""
        t0 = time.monotonic()
        rep = analyze_diff(
            self.repo,
            base="4629df29925d11b4aed97e41f2eaaa82d917cebe",
            head="6d9222de492d81a9fcf199d172c8d576edee03d4",
            diff_mode="exact",
            adapter="sglang",
            context={
                "arch": "Glm5NextForConditionalGeneration",
                "role": "decode",
                "spec": "EAGLE3",
            },
            cache_path=self.cache_path,
        )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 120.0)

        # 1. Added tests MUST be separated into tests_added_in_diff, NEVER mixed into tests_direct!
        added_paths = {t.path for t in rep.tests_added_in_diff}
        existing_paths = {t.path for t in rep.tests_direct}
        self.assertIn(
            "test/registered/unit/managers/test_pd_decode_mm_features.py", added_paths
        )
        self.assertNotIn(
            "test/registered/unit/managers/test_pd_decode_mm_features.py",
            existing_paths,
        )

        # 2. Cross-method guard chain must connect:
        #    _prepare_mm_features_for_dispatch (IfExp) -> _can_strip_decode_mm_features (session_id/session_params)
        #    -> unique writer self._pd_decode_metadata_only_mm_inputs -> _resolve_pd_decode_mm_feature_support (EAGLE3 / draft_config)
        #    -> supports_pd_decode_metadata_only_mm_inputs (non-inheriting vars(model_cls).get) -> glm5_next & glm5_next_nextn
        cats = {g.category for g in rep.guard_chains}
        self.assertIn("model_capability", cats)
        self.assertIn("speculative", cats)
        self.assertIn("request_field", cats)
        self.assertIn("disagg_role", cats)

        # Verify non-inheriting vars(model_cls).get('supports_pd_decode_metadata_only_mm_inputs')
        vars_checks = [
            g
            for g in rep.guard_chains
            if g.kind == "vars_get"
            and "supports_pd_decode_metadata_only_mm_inputs" in g.expr
        ]
        self.assertTrue(
            vars_checks,
            "Missing vars_get check for supports_pd_decode_metadata_only_mm_inputs",
        )
        self.assertIs(vars_checks[0].inheriting, False)

        # Verify unique-writer self._pd_decode_metadata_only_mm_inputs bridge
        self.assertTrue(
            any(
                g.kind == "attr_write_link"
                and "_pd_decode_metadata_only_mm_inputs" in g.expr
                for g in rep.guard_chains
            ),
            "Missing unique-writer attr_write_link for _pd_decode_metadata_only_mm_inputs",
        )

        # Verify both Glm5NextForConditionalGeneration and Glm5NextForConditionalGenerationNextN declarations linked
        decl_syms = {g.symbol for g in rep.guard_chains if g.kind == "class_attr_decl"}
        self.assertIn(
            "Glm5NextForConditionalGeneration.supports_pd_decode_metadata_only_mm_inputs",
            decl_syms,
        )
        self.assertIn(
            "Glm5NextForConditionalGenerationNextN.supports_pd_decode_metadata_only_mm_inputs",
            decl_syms,
        )

        # Verify request-level session_id / session_params guard captured as unconfirmed_runtime
        req_guards = [
            g
            for g in rep.guard_chains
            if "session_id" in g.expr or "session_params" in g.expr
        ]
        self.assertTrue(
            req_guards, "Missing request-level session_id/session_params guard"
        )
        self.assertTrue(
            any(g.context_status == "unconfirmed_runtime" for g in req_guards)
        )

        # Verify compact <=3072B agent brief fits strictly within cap
        brief = rep.to_agent_brief(3072)
        self.assertLessEqual(len(brief.encode("utf-8")), 3072)


if __name__ == "__main__":
    unittest.main()
