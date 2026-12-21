"""Real SGLang 4629df29 Focus Mode acceptance tests (F1, F2, F3, F4, F5).

Skips cleanly unless `HAMLETS_SGLANG_REPO` points to a local SGLang git repository
containing commit `4629df29925d11b4aed97e41f2eaaa82d917cebe`.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from hamlets.adapters.sglang import SGLangAdapter
from hamlets.adapters.sglang import analyze_sglang_focus as analyze_focus_graph
from hamlets.core.graph import SnapshotGraph
from hamlets.core.snapshot import BlobAstCache, SourceSnapshot

SGLANG_REV = "4629df29925d11b4aed97e41f2eaaa82d917cebe"


def _get_sglang_repo() -> Path | None:
    raw = os.environ.get("HAMLETS_SGLANG_REPO")
    if not raw:
        return None
    p = Path(raw)
    return p if p.exists() else None


class TestFocusSGLangAcceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo = _get_sglang_repo()
        if cls.repo is None:
            raise unittest.SkipTest("HAMLETS_SGLANG_REPO not set")
        cls.tmp = tempfile.TemporaryDirectory()
        cache_env = os.environ.get("HAMLETS_TEST_CACHE")
        cls.cache_path = (
            Path(cache_env)
            if cache_env
            else (Path(cls.tmp.name) / "sglang_focus.sqlite")
        )
        cls.cache = BlobAstCache(cls.cache_path)
        cls.snap = SourceSnapshot.from_git_rev(cls.repo, SGLANG_REV, cls.cache)
        cls.graph = SnapshotGraph(cls.snap, adapter=SGLangAdapter())

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "cache"):
            cls.cache.close()
        if hasattr(cls, "tmp"):
            cls.tmp.cleanup()

    @staticmethod
    def _default_confirmed(**overrides: object) -> dict[str, object]:
        cfg: dict[str, object] = {
            "arch": "Qwen3ForCausalLM",
            "role": "decode",
            "pp_size": 1,
            "overlap": False,
            "role_switch": False,
            "attn_backend": "triton",
        }
        for k, v in overrides.items():
            if v is None:
                cfg.pop(k, None)
            else:
                cfg[k] = v
        return cfg

    def test_f1_default_qwen3_reuse_alias_and_override_boundary(self) -> None:
        rep = analyze_focus_graph(self.graph, confirmed=self._default_confirmed())
        m = rep.groups["model"]
        sel = {(x.path, x.symbol) for x in m.selected}
        self.assertIn(("python/sglang/srt/models/qwen3.py", "Qwen3ForCausalLM"), sel)
        self.assertIn(("python/sglang/srt/models/qwen3.py", "Qwen3Model"), sel)
        self.assertIn(("python/sglang/srt/models/qwen3.py", "Qwen3DecoderLayer"), sel)

        # Must NOT exclude qwen2.py by filename, and must NOT mark all of Qwen2 as selected
        self.assertFalse(any(x.path.endswith("qwen2.py") for x in m.selected))
        shared = {(x.path, x.symbol) for x in m.shared_dependencies}
        self.assertIn(
            ("python/sglang/srt/models/qwen2.py", "Qwen2Model.__init__"), shared
        )
        self.assertIn(("python/sglang/srt/models/qwen2.py", "Qwen2MLP"), shared)
        # Qwen3Model.forward overrides Qwen2Model.forward without super -> excluded_overrides
        excl = {(x.path, x.symbol) for x in m.excluded_overrides}
        self.assertIn(("python/sglang/srt/models/qwen2.py", "Qwen2Model.forward"), excl)
        # Explains Qwen3MLP is an alias of Qwen2MLP
        self.assertTrue(
            any(
                a.path == "python/sglang/srt/models/qwen3.py"
                and a.symbol == "Qwen3MLP -> Qwen2MLP"
                for a in m.aliases
            )
        )

    def test_f2_qwen3_model_hits_embedding_registry_then_qwen3_backbone(self) -> None:
        rep = analyze_focus_graph(
            self.graph, confirmed=self._default_confirmed(arch="Qwen3Model")
        )
        m = rep.groups["model"]
        # Must NOT blindly pick qwen3.py::Qwen3Model as the registry entry
        reg_entries = [x for x in m.selected if x.relation == "registry_entry"]
        self.assertEqual(len(reg_entries), 1)
        self.assertEqual(
            reg_entries[0].path, "python/sglang/srt/models/qwen3_embedding.py"
        )
        self.assertEqual(reg_entries[0].symbol, "Qwen3Model")
        # Then resolves via alias Qwen3TransformerModel back to qwen3.py::Qwen3Model
        self.assertIn(
            ("python/sglang/srt/models/qwen3.py", "Qwen3Model"),
            {(x.path, x.symbol) for x in m.selected},
        )
        self.assertTrue(
            any(
                a.path == "python/sglang/srt/models/qwen3_embedding.py"
                and a.symbol == "Qwen3TransformerModel -> Qwen3Model"
                for a in m.aliases
            )
        )

    def test_f3_decode_vs_prefill_dispatches_to_mixin_definitions(self) -> None:
        rep_dec = analyze_focus_graph(
            self.graph, confirmed=self._default_confirmed(role="decode")
        )
        sc_dec = rep_dec.groups["scheduler"]
        self.assertEqual(len(sc_dec.selected), 1)
        self.assertEqual(
            sc_dec.selected[0].path, "python/sglang/srt/disaggregation/decode.py"
        )
        self.assertEqual(
            sc_dec.selected[0].symbol,
            "SchedulerDisaggregationDecodeMixin.event_loop_normal_disagg_decode",
        )
        self.assertEqual(sc_dec.candidates, [])
        # Prefill loop must be folded (expandable), NOT selected
        self.assertTrue(
            any(
                f.path == "python/sglang/srt/disaggregation/prefill.py"
                and f.symbol
                == "SchedulerDisaggregationPrefillMixin.event_loop_normal_disagg_prefill"
                for f in sc_dec.folded_branches
            )
        )

        rep_pre = analyze_focus_graph(
            self.graph, confirmed=self._default_confirmed(role="prefill")
        )
        sc_pre = rep_pre.groups["scheduler"]
        self.assertEqual(len(sc_pre.selected), 1)
        self.assertEqual(
            sc_pre.selected[0].path, "python/sglang/srt/disaggregation/prefill.py"
        )
        self.assertEqual(
            sc_pre.selected[0].symbol,
            "SchedulerDisaggregationPrefillMixin.event_loop_normal_disagg_prefill",
        )
        self.assertEqual(sc_pre.candidates, [])
        self.assertTrue(
            any(
                f.path == "python/sglang/srt/disaggregation/decode.py"
                and f.symbol
                == "SchedulerDisaggregationDecodeMixin.event_loop_normal_disagg_decode"
                for f in sc_pre.folded_branches
            )
        )

    def test_f4_pp2_unknown_overlap_and_role_switch(self) -> None:
        # 1. PP=2 -> locates PP Decode loop in scheduler_pp_mixin.py
        rep_pp2 = analyze_focus_graph(
            self.graph, confirmed=self._default_confirmed(pp_size=2)
        )
        sc_pp2 = rep_pp2.groups["scheduler"]
        self.assertEqual(len(sc_pp2.selected), 1)
        self.assertEqual(
            sc_pp2.selected[0].path, "python/sglang/srt/managers/scheduler_pp_mixin.py"
        )
        self.assertEqual(
            sc_pp2.selected[0].symbol, "SchedulerPPMixin.event_loop_pp_disagg_decode"
        )

        # 2. Remove overlap -> MUST NOT fill default; retains BOTH normal & overlap candidates
        rep_no_ov = analyze_focus_graph(
            self.graph,
            confirmed=self._default_confirmed(overlap=None),
            desired={"overlap": True},
        )
        sc_no_ov = rep_no_ov.groups["scheduler"]
        self.assertEqual(sc_no_ov.selected, [])
        cands = [(x.path, x.symbol) for x in sc_no_ov.candidates]
        self.assertEqual(
            cands,
            [
                (
                    "python/sglang/srt/disaggregation/decode.py",
                    "SchedulerDisaggregationDecodeMixin.event_loop_overlap_disagg_decode",
                ),
                (
                    "python/sglang/srt/disaggregation/decode.py",
                    "SchedulerDisaggregationDecodeMixin.event_loop_normal_disagg_decode",
                ),
            ],
        )
        self.assertTrue(sc_no_ov.candidates[0].desired_match)
        self.assertFalse(sc_no_ov.candidates[1].desired_match)
        self.assertTrue(
            any(
                u.expr == "get_schedule().launches_before_result"
                for u in sc_no_ov.unconfirmed_conditions
            )
        )

        # 3. Enable role_switch=True -> surfaces role_switch supervisor & handler, marks role mutable (NOT permanent)
        rep_rs = analyze_focus_graph(
            self.graph, confirmed=self._default_confirmed(role_switch=True)
        )
        sc_rs = rep_rs.groups["scheduler"]
        sel_syms = {(x.path, x.symbol) for x in sc_rs.selected}
        self.assertIn(
            (
                "python/sglang/srt/disaggregation/role_switch.py",
                "run_event_loop_supervisor",
            ),
            sel_syms,
        )
        self.assertIn(
            (
                "python/sglang/srt/disaggregation/role_switch.py",
                "handle_pd_role_switch",
            ),
            sel_syms,
        )
        # Current decode loop MUST NOT be locked as permanent selected; both decode & switchable prefill appear in candidates
        self.assertFalse(
            any("event_loop_normal_disagg_decode" in x.symbol for x in sc_rs.selected)
        )
        cand_syms = {(x.path, x.symbol) for x in sc_rs.candidates}
        self.assertIn(
            (
                "python/sglang/srt/disaggregation/decode.py",
                "SchedulerDisaggregationDecodeMixin.event_loop_normal_disagg_decode",
            ),
            cand_syms,
        )
        self.assertIn(
            (
                "python/sglang/srt/disaggregation/prefill.py",
                "SchedulerDisaggregationPrefillMixin.event_loop_normal_disagg_prefill",
            ),
            cand_syms,
        )
        self.assertTrue(any("mutable" in n.lower() for n in sc_rs.notes))

    def test_spec_pp_gate_without_event_loops_or_stale_reads(self) -> None:
        inputs = {
            "spec": "EAGLE3",
            "pp_size": 2,
            "envs.SGLANG_ENABLE_PP_SPEC.get()": True,
            "get_parallel().pp_rank": 0,
            "self.get_platform_worker_cls()": None,
        }
        rep = analyze_focus_graph(self.graph, confirmed=inputs)
        self.assertEqual(list(rep.groups), ["speculative"])
        self.assertTrue(
            any(
                x.symbol.endswith("create_worker")
                for x in rep.groups["speculative"].folded_branches
            )
        )
        usage = rep.deployment["input_usage"]["confirmed"]
        self.assertEqual(
            usage["pp_size"]["reads"]["speculative"], ["get_parallel().pp_size"]
        )
        self.assertEqual(usage["self.get_platform_worker_cls()"]["reads"], {})
        final = analyze_focus_graph(
            self.graph, confirmed={**inputs, "get_parallel().pp_rank": 1}
        )
        final_usage = final.deployment["input_usage"]["confirmed"]
        self.assertIn(
            "speculative", final_usage["self.get_platform_worker_cls()"]["reads"]
        )
        self.assertEqual(usage["self.get_platform_worker_cls()"]["reads"], {})

    def test_f5_triton_vs_flashinfer_missing_mla(self) -> None:
        # 1. Triton -> locates TritonAttnBackend directly
        rep_tri = analyze_focus_graph(
            self.graph, confirmed=self._default_confirmed(attn_backend="triton")
        )
        at_tri = rep_tri.groups["attention_backend"]
        sel_tri = {(x.path, x.symbol) for x in at_tri.selected}
        self.assertIn(
            (
                "python/sglang/srt/layers/attention/attention_registry.py",
                "create_triton_backend",
            ),
            sel_tri,
        )
        self.assertIn(
            (
                "python/sglang/srt/layers/attention/triton_backend.py",
                "TritonAttnBackend",
            ),
            sel_tri,
        )
        self.assertEqual(at_tri.candidates, [])

        # 2. FlashInfer without runner.use_mla_backend -> MUST NOT mark lazy imports as selected;
        # 1-hop wrapper evaluation also surfaces BeamSharedContextFlashInferAttnBackend
        rep_fi = analyze_focus_graph(
            self.graph, confirmed=self._default_confirmed(attn_backend="flashinfer")
        )
        at_fi = rep_fi.groups["attention_backend"]
        self.assertEqual(
            {(x.path, x.symbol) for x in at_fi.selected},
            {
                (
                    "python/sglang/srt/layers/attention/attention_registry.py",
                    "create_flashinfer_backend",
                )
            },
        )
        cand_fi = {(x.path, x.symbol) for x in at_fi.candidates}
        self.assertEqual(
            cand_fi,
            {
                (
                    "python/sglang/srt/layers/attention/flashinfer_backend.py",
                    "FlashInferAttnBackend",
                ),
                (
                    "python/sglang/srt/beam_search/shared_context_backend.py",
                    "BeamSharedContextFlashInferAttnBackend",
                ),
                (
                    "python/sglang/srt/layers/attention/flashinfer_mla_backend.py",
                    "FlashInferMLAAttnBackend",
                ),
            },
        )
        self.assertTrue(
            any(
                u.expr == "runner.use_mla_backend" for u in at_fi.unconfirmed_conditions
            )
        )
        self.assertTrue(all("not (not " not in c.condition for c in at_fi.candidates))

        # 3. Confirming runner.use_mla_backend=False folds MLA, while Beam wrapper stays candidate until beam env confirmed (A4)
        rep_fi_conf = analyze_focus_graph(
            self.graph,
            confirmed={
                **self._default_confirmed(attn_backend="flashinfer"),
                "runner.use_mla_backend": False,
            },
        )
        at_fi2 = rep_fi_conf.groups["attention_backend"]
        self.assertEqual(
            [f.symbol for f in at_fi2.folded_branches], ["FlashInferMLAAttnBackend"]
        )
        self.assertEqual(
            {c.symbol for c in at_fi2.candidates},
            {"FlashInferAttnBackend", "BeamSharedContextFlashInferAttnBackend"},
        )
        # Confirming beam shared context disabled as well collapses cleanly to FlashInferAttnBackend
        rep_fi_full = analyze_focus_graph(
            self.graph,
            confirmed={
                **self._default_confirmed(attn_backend="flashinfer"),
                "runner.use_mla_backend": False,
                "envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.get()": False,
            },
        )
        at_fi3 = rep_fi_full.groups["attention_backend"]
        self.assertIn(
            (
                "python/sglang/srt/layers/attention/flashinfer_backend.py",
                "FlashInferAttnBackend",
            ),
            {(x.path, x.symbol) for x in at_fi3.selected},
        )
        self.assertEqual(at_fi3.candidates, [])
        self.assertEqual(
            {f.symbol for f in at_fi3.folded_branches},
            {"FlashInferMLAAttnBackend", "BeamSharedContextFlashInferAttnBackend"},
        )

    def test_complex_production_models_fa3_and_spec_eagle3(self) -> None:
        # 1. MiMoModel inherits Qwen2Model.forward unmodified (symmetry with Qwen3Model overriding forward)
        rep_mimo = analyze_focus_graph(
            self.graph,
            confirmed=self._default_confirmed(
                arch="MiMoForCausalLM", attn_backend="fa3"
            ),
        )
        m_mimo = rep_mimo.groups["model"]
        self.assertIn(
            (
                "python/sglang/srt/models/qwen2.py",
                "Qwen2Model.forward",
                "inherits_unmodified",
            ),
            {(x.path, x.symbol, x.relation) for x in m_mimo.shared_dependencies},
        )
        # fa3 early-return negation + tuple-unpack source expression
        at_fa3 = rep_mimo.groups["attention_backend"]
        fa3_map = {c.symbol: c for c in at_fa3.candidates}
        self.assertIn("not (_is_sail)", fa3_map["FlashAttentionBackend"].condition)
        self.assertTrue(
            any(
                u.expr == "get_device_capability()[0]"
                for u in at_fa3.unconfirmed_conditions
            )
        )

        # 2. DeepseekV3ForCausalLM pure inheritance + self.model_cls + self.decoder_layer_cls + EAGLE3 spec group
        rep_ds = analyze_focus_graph(
            self.graph,
            confirmed=self._default_confirmed(
                arch="DeepseekV3ForCausalLM",
                pp_size=2,
                overlap=True,
                attn_backend="flashinfer",
                spec="EAGLE3",
            ),
        )
        m_ds = rep_ds.groups["model"]
        sel_ds = {x.symbol for x in m_ds.selected}
        cand_ds = {x.symbol: x for x in m_ds.candidates}
        self.assertTrue(
            {
                "DeepseekV3ForCausalLM",
                "DeepseekV2Model",
                "DeepseekV2DecoderLayer",
                "DeepseekV2AttentionMLA",
            }
            <= sel_ds
        )
        # Branch-guarded MoE/MLP inside DeepseekV2DecoderLayer.__init__ must be candidates (NOT unconditional facts)
        self.assertIn("DeepseekV2MoE", cand_ds)
        self.assertIn("is_layer_sparse", cand_ds["DeepseekV2MoE"].condition)
        self.assertIn("DeepseekV2MLP", cand_ds)
        self.assertIn(
            ("DeepseekV2ForCausalLM.__init__", "inherits_unmodified_init"),
            {(x.symbol, x.relation) for x in m_ds.shared_dependencies},
        )
        sp_ds = rep_ds.groups["speculative"]
        self.assertTrue(
            {"EAGLEWorkerV2", "MultiLayerEagleWorkerV2"}
            <= {c.symbol for c in sp_ds.candidates}
        )
        self.assertTrue(
            any(
                u.expr == "resolving_view(server_args).enable_multi_layer_eagle"
                for u in sp_ds.unconfirmed_conditions
            )
        )
        # Adaptive agent brief stays strictly within budget and preserves all 4 groups + key unconfirmed conditions
        brief = rep_ds.to_agent_brief(max_bytes=0)
        self.assertLessEqual(len(brief.encode("utf-8")), rep_ds.adaptive_budget())
        natural = rep_ds.to_agent_brief()
        self.assertNotIn("Truncated", natural)
        base_prefix = "python/sglang/srt/"
        self.assertIn(f"base: {base_prefix}", natural)
        for group in rep_ds.groups.values():
            for entry in group.selected + group.candidates + group.shared_dependencies:
                rp = entry.path.removeprefix(base_prefix)
                self.assertIn(f"`{entry.symbol}`  `{rp}:{entry.line}`", natural)
        for heading in (
            "=== Model Entry",
            "=== Scheduler Event Loop",
            "=== Attention Backend",
            "=== Speculative Decoding",
        ):
            self.assertIn(heading, brief)
        self.assertIn("enable_multi_layer_eagle", brief)
        self.assertIn("flashinfer_backend_cls", brief)

        # 3. Qwen3MoeForCausalLM resolves self.model_cls + default param decoder_layer_type=Qwen3MoeDecoderLayer
        rep_q3m = analyze_focus_graph(
            self.graph, confirmed=self._default_confirmed(arch="Qwen3MoeForCausalLM")
        )
        self.assertTrue(
            {"Qwen3MoeForCausalLM", "Qwen3MoeModel", "Qwen3MoeDecoderLayer"}
            <= {x.symbol for x in rep_q3m.groups["model"].selected}
        )

    def test_sglang_soundness_dsv4_nextn_pp_spec_gate_and_triton_assert(self) -> None:
        # A5 + A12: dsv4 CUDA path (`backend = create_deepseek_v4_attn_backend(runner); return backend`) surfaces unresolved
        rep_dsv4 = analyze_focus_graph(
            self.graph,
            confirmed={"attn_backend": "dsv4", "_is_npu": False, "_is_hip": False},
        )
        self.assertIn("_is_npu", rep_dsv4.deployment["confirmed"])
        self.assertTrue(
            any("deepseek_v4_trtllm_backend.py" in u.path for u in rep_dsv4.unresolved)
        )

        # A6 + A12: NEXTN maps to EAGLE, explicit None binds platform hook cleanly
        rep_nextn = analyze_focus_graph(
            self.graph,
            confirmed={
                "spec": "NEXTN",
                "pp_size": 1,
                "self.get_platform_worker_cls()": None,
                "resolving_view(server_args).enable_multi_layer_eagle": False,
            },
        )
        sp_n = rep_nextn.groups["speculative"]
        self.assertIn("EAGLEWorkerV2", {x.symbol for x in sp_n.selected})
        self.assertEqual(sp_n.candidates, [])

        # A7: PP=2, rank=0, SGLANG_ENABLE_PP_SPEC=True folds create_worker
        rep_skip = analyze_focus_graph(
            self.graph,
            confirmed={
                "spec": "EAGLE3",
                "pp_size": 2,
                "envs.SGLANG_ENABLE_PP_SPEC.get()": True,
                "get_parallel().pp_rank": 0,
            },
        )
        sp_s = rep_skip.groups["speculative"]
        self.assertEqual(sp_s.selected, [])
        self.assertTrue(
            any(
                f.symbol == "SpeculativeAlgorithm.create_worker"
                for f in sp_s.folded_branches
            )
        )

        # A3: triton with is_encoder_decoder=True fails precondition and folds TritonAttnBackend
        rep_tri_fail = analyze_focus_graph(
            self.graph,
            confirmed={
                "attn_backend": "triton",
                "runner.model_config.is_encoder_decoder": True,
            },
        )
        at_tf = rep_tri_fail.groups["attention_backend"]
        self.assertEqual([x.symbol for x in at_tf.selected], ["create_triton_backend"])
        self.assertEqual(
            [f.symbol for f in at_tf.folded_branches], ["TritonAttnBackend"]
        )

        # N1: Gemma2ForCausalLM `make_layers(..., lambda: Gemma2DecoderLayer(...))` retains layer + Attention + MLP
        rep_g2 = analyze_focus_graph(
            self.graph, confirmed=self._default_confirmed(arch="Gemma2ForCausalLM")
        )
        sel_g2 = {x.symbol for x in rep_g2.groups["model"].selected}
        self.assertTrue(
            {
                "Gemma2ForCausalLM",
                "Gemma2Model",
                "Gemma2DecoderLayer",
                "Gemma2Attention",
                "Gemma2MLP",
            }
            <= sel_g2
        )

        # N2: DeepSeekV3 MoE condition must preserve `not (not hasattr(...) and ...)` (NOT strip leading `not`!)
        rep_ds = analyze_focus_graph(
            self.graph, confirmed=self._default_confirmed(arch="DeepseekV3ForCausalLM")
        )
        moe_cand = {c.symbol: c for c in rep_ds.groups["model"].candidates}[
            "DeepseekV2MoE"
        ]
        self.assertIn(
            "not (not hasattr(config, 'q_lora_rank') and envs.SGLANG_USE_AG_AFTER_QLORA.get())",
            moe_cand.condition,
        )

        # N7: FA3 with major=9 and unknown _is_musa scopes MUSA assert failure to branch `_is_musa` (keeps FlashAttentionBackend)
        rep_fa3 = analyze_focus_graph(
            self.graph,
            confirmed={"attn_backend": "fa3", "get_device_capability()[0]": 9},
        )
        at_fa3 = rep_fa3.groups["attention_backend"]
        self.assertTrue(any("Under branch `_is_musa`" in n for n in at_fa3.notes))
        self.assertIn(
            "MusaFlashAttentionBackend", {f.symbol for f in at_fa3.folded_branches}
        )
        self.assertIn("FlashAttentionBackend", {c.symbol for c in at_fa3.candidates})


if __name__ == "__main__":
    unittest.main()
