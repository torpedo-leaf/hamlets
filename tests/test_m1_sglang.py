"""Real SGLang 4629df29 integration tests (I1, I2, I3-symbol, MiniMax sparse, registry isolation).

Skips cleanly unless `HAMLETS_SGLANG_REPO` points to a local SGLang git repository
containing commit `4629df29925d11b4aed97e41f2eaaa82d917cebe`.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from hamlets.api import analyze_symbol

SGLANG_REV = "4629df29925d11b4aed97e41f2eaaa82d917cebe"


def _get_sglang_repo() -> Path | None:
    raw = os.environ.get("HAMLETS_SGLANG_REPO")
    if not raw:
        return None
    p = Path(raw)
    return p if p.exists() else None


class TestM1SGLangIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo = _get_sglang_repo()
        if cls.repo is None:
            raise unittest.SkipTest("HAMLETS_SGLANG_REPO not set")
        cls.tmp = tempfile.TemporaryDirectory()
        cache_env = os.environ.get("HAMLETS_TEST_CACHE")
        cls.cache_path = (
            Path(cache_env) if cache_env else (Path(cls.tmp.name) / "sglang_m1.sqlite")
        )

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    def test_i1_qwen2_init_finds_qwen3_and_mimo_with_entrypoints(self) -> None:
        rep = analyze_symbol(
            self.repo,
            "python/sglang/srt/models/qwen2.py::Qwen2Model.__init__",
            rev=SGLANG_REV,
            context={"arch": "Qwen3ForCausalLM"},
            cache_path=self.cache_path,
        )
        cur = {(x.path, x.symbol, x.relation) for x in rep.facts_current_context}
        ext = {(x.path, x.symbol, x.relation) for x in rep.facts_external}
        self.assertIn(
            (
                "python/sglang/srt/models/qwen3.py",
                "Qwen3Model.__init__",
                "overrides_with_super",
            ),
            cur,
        )
        self.assertIn(
            (
                "python/sglang/srt/models/mimo.py",
                "MiMoModel.__init__",
                "overrides_with_super",
            ),
            ext,
        )
        # Entrypoint rollup checks
        all_eps = {
            ep
            for x in rep.facts_current_context + rep.facts_external
            for ep in x.entrypoints
        }
        self.assertIn("Qwen3ForCausalLM", all_eps)
        self.assertIn("MiMoForCausalLM", all_eps)
        # Registry isolation: multimodal_gen/runtime/models/encoders/qwen3.py must NOT appear as EntryClass
        reg_paths = {
            x.path
            for x in rep.facts_current_context + rep.facts_external
            if x.relation == "registry_entry"
        }
        self.assertFalse(any("multimodal_gen" in p for p in reg_paths))

    def test_i2_qwen2_forward_excludes_qwen3_and_includes_mimo(self) -> None:
        rep = analyze_symbol(
            self.repo,
            "python/sglang/srt/models/qwen2.py::Qwen2Model.forward",
            rev=SGLANG_REV,
            context={"arch": "Qwen3ForCausalLM"},
            cache_path=self.cache_path,
        )
        excl = {(x.path, x.symbol, x.relation) for x in rep.excluded_overrides}
        ext = {(x.path, x.symbol, x.relation) for x in rep.facts_external}
        self.assertIn(
            (
                "python/sglang/srt/models/qwen3.py",
                "Qwen3Model.forward",
                "overrides_without_super",
            ),
            excl,
        )
        self.assertIn(
            ("python/sglang/srt/models/mimo.py", "MiMoModel", "inherits_unmodified"),
            ext,
        )
        # Qwen3Model and Qwen3ForCausalLM must NOT appear in active facts for Qwen2Model.forward!
        active_syms = {x.symbol for x in rep.facts_current_context + rep.facts_external}
        self.assertNotIn("Qwen3ForCausalLM", active_syms)
        self.assertNotIn("Qwen3Model", active_syms)
        # Section-budgeted agent brief must preserve Excluded Overrides even under 3072B cap
        brief = rep.to_agent_brief(3072)
        self.assertLessEqual(len(brief.encode("utf-8")), 3072)
        self.assertIn("Excluded Overrides", brief)
        self.assertIn("Qwen3Model.forward", brief)

    def test_dynamic_vision_runner_is_unresolved(self) -> None:
        report = analyze_symbol(
            self.repo,
            "python/sglang/srt/multimodal/vit_cuda_graph_runner.py::ViTCudaGraphRunner.replay",
            rev=SGLANG_REV,
            cache_path=self.cache_path,
        )
        path = "python/sglang/srt/models/qwen3_vl.py"
        self.assertIn(
            (path, 482, "dynamic_dispatch"),
            {(u.path, u.line, u.kind) for u in report.unresolved},
        )
        self.assertFalse(any(f.path == path for f in report.facts_external))
        self.assertIn("qwen3_vl.py:482", report.to_agent_brief(4096))

    def test_weights_mapper_class_attribute_site(self) -> None:
        report = analyze_symbol(
            self.repo,
            "python/sglang/srt/model_loader/auto_loader.py::WeightsMapper._map_name",
            rev=SGLANG_REV,
            cache_path=self.cache_path,
        )
        sites = {
            (f.path, f.line)
            for f in report.facts_external
            if f.relation == "constructs"
        }
        self.assertIn(("python/sglang/srt/models/cosmos3_edge.py", 141), sites)
        self.assertGreater(len(sites), 5)

    def test_i3_dispatch_event_loop_once_finds_prefill_test(self) -> None:
        rep = analyze_symbol(
            self.repo,
            "python/sglang/srt/managers/scheduler.py::_dispatch_event_loop_once",
            rev=SGLANG_REV,
            context={"role": "decode"},
            cache_path=self.cache_path,
        )
        ext = {(x.symbol, x.relation) for x in rep.facts_external}
        self.assertIn(("dispatch_event_loop", "calls"), ext)
        self.assertIn(("dispatch_event_loop", "callback_ref"), ext)
        test_paths = {t.path for t in rep.tests_direct}
        self.assertIn(
            "test/registered/unit/disaggregation/test_prefill_result_polling.py",
            test_paths,
        )

    def test_minimax_sparse_base_backend_forward(self) -> None:
        rep = analyze_symbol(
            self.repo,
            "python/sglang/srt/layers/attention/minimax_sparse/base.py::MiniMaxSparseBaseBackend.forward",
            rev=SGLANG_REV,
            cache_path=self.cache_path,
        )
        ext = {(x.path, x.symbol, x.relation) for x in rep.facts_external}
        excl = {(x.path, x.symbol, x.relation) for x in rep.excluded_overrides}
        self.assertIn(
            (
                "python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py",
                "MiniMaxBF16SparseAttnBackend",
                "inherits_unmodified",
            ),
            ext,
        )
        self.assertIn(
            (
                "python/sglang/srt/layers/attention/minimax_sparse/npu_backend.py",
                "MiniMaxNPUSparseAttnBackend",
                "inherits_unmodified",
            ),
            ext,
        )
        self.assertIn(
            (
                "python/sglang/srt/layers/attention/minimax_sparse/rocm_backend.py",
                "MiniMaxROCmSparseAttnBackend",
                "inherits_unmodified",
            ),
            ext,
        )
        self.assertIn(
            (
                "python/sglang/srt/layers/attention/minimax_sparse/hybrid_backend.py",
                "MiniMaxHybridAttnBackend.forward",
                "calls",
            ),
            ext,
        )
        self.assertIn(
            (
                "python/sglang/srt/layers/attention/minimax_sparse/base.py",
                "MiniMaxSparseAttnBackend",
                "alias",
            ),
            ext,
        )
        self.assertIn(
            (
                "python/sglang/srt/layers/attention/minimax_sparse/msa_v1_backend.py",
                "MiniMaxMSAV1AttnBackend.forward",
                "overrides_skipping_target",
            ),
            excl,
        )
        # Agent brief stays strictly <= 3072B
        brief = rep.to_agent_brief(3072)
        self.assertLessEqual(len(brief.encode("utf-8")), 3072)


if __name__ == "__main__":
    unittest.main()
