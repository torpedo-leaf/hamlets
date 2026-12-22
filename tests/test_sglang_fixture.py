"""Default SGLang adapter contract and drift-hardening tests using an offline fixture."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from hamlets.api import analyze_focus

FIXTURE = Path(__file__).parent / "fixtures" / "sglang_minimal"


class TestSGLangFixture(unittest.TestCase):
    def _copy_fixture(self, tmp: str) -> Path:
        repo = Path(tmp) / "repo"
        shutil.copytree(FIXTURE, repo)
        return repo

    def test_four_subsystem_focus_contract_and_alias_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._copy_fixture(tmp)
            report = analyze_focus(
                repo,
                arch="MiniModel",
                role="prefill",
                role_switch=False,
                attn_backend="mini",
                spec="NEXTN",
                cache_path=Path(tmp) / "cache.sqlite",
            )
        data = report.to_dict()
        groups = data["groups"]

        self.assertEqual(
            set(groups), {"model", "scheduler", "attention_backend", "speculative"}
        )
        self.assertIn(
            "MiniModel", {entry["symbol"] for entry in groups["model"]["selected"]}
        )
        self.assertIn(
            "Scheduler.event_loop_normal_disagg_prefill",
            {entry["symbol"] for entry in groups["scheduler"]["selected"]},
        )
        self.assertIn(
            "MiniBackend",
            {entry["symbol"] for entry in groups["attention_backend"]["selected"]},
        )
        self.assertIn(
            "MiniEagleWorker",
            {entry["symbol"] for entry in groups["speculative"]["selected"]},
        )
        self.assertIn(
            "MiniNgramWorker",
            {b["symbol"] for b in groups["speculative"]["folded_branches"]},
        )
        # Input usage must attribute derived speculative predicates back to confirmed `spec`
        spec_reads = data["deployment"]["input_usage"]["confirmed"]["spec"][
            "reads"
        ].get("speculative", [])
        self.assertIn("self.is_eagle()", spec_reads)
        self.assertEqual(data["unresolved"], [])

    def test_conditional_entry_class_stays_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._copy_fixture(tmp)
            report = analyze_focus(
                repo,
                arch="CondMiniModel",
                cache_path=Path(tmp) / "cache.sqlite",
            )
        m = report.groups["model"]
        self.assertEqual(m.selected, [])
        self.assertIn("CondMiniModel", {c.symbol for c in m.candidates})

    def test_forked_custom_speculative_member_works_without_adapter_edits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._copy_fixture(tmp)
            spec_info = repo / "python/sglang/srt/speculative/spec_info.py"
            spec_info.write_text(
                "from enum import IntEnum, auto\n"
                "class SpeculativeAlgorithm(IntEnum):\n"
                "    NONE = auto()\n"
                "    EAGLE = auto()\n"
                "    CUSTOM_MTP = auto()\n"
                "    def is_eagle(self):\n"
                "        return self == SpeculativeAlgorithm.EAGLE\n"
                "    def is_custom_mtp(self):\n"
                "        return self == SpeculativeAlgorithm.CUSTOM_MTP\n"
                "    def create_worker(self, server_args):\n"
                "        if self.is_custom_mtp():\n"
                "            from sglang.srt.speculative.workers import MiniCustomWorker\n"
                "            return MiniCustomWorker\n"
                "        if self.is_eagle():\n"
                "            from sglang.srt.speculative.workers import MiniEagleWorker\n"
                "            return MiniEagleWorker\n",
                encoding="utf-8",
            )
            report = analyze_focus(
                repo,
                spec="CUSTOM_MTP",
                cache_path=Path(tmp) / "cache.sqlite",
            )
        sp = report.groups["speculative"]
        self.assertIn("MiniCustomWorker", {e.symbol for e in sp.selected})
        self.assertIn("MiniEagleWorker", {f.symbol for f in sp.folded_branches})
        self.assertEqual(report.unresolved, [])

    def test_mixed_auto_enum_alias_and_dynamic_member_never_false_fold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._copy_fixture(tmp)
            spec_info = repo / "python/sglang/srt/speculative/spec_info.py"
            spec_info.write_text(
                "from enum import IntEnum, auto\n"
                "class SpeculativeAlgorithm(IntEnum):\n"
                "    A = auto()\n"
                "    B = 1\n"
                "    DYN = compute_runtime_id()\n"
                "    def is_b(self):\n"
                "        return self == SpeculativeAlgorithm.B\n"
                "    def is_dyn(self):\n"
                "        return self == SpeculativeAlgorithm.DYN\n"
                "    def create_worker(self, server_args):\n"
                "        if self.is_b():\n"
                "            from sglang.srt.speculative.workers import MiniEagleWorker\n"
                "            return MiniEagleWorker\n"
                "        if self.is_dyn():\n"
                "            from sglang.srt.speculative.workers import MiniNgramWorker\n"
                "            return MiniNgramWorker\n",
                encoding="utf-8",
            )
            # A = auto() resolves to 1 == B, so is_b() is True and MiniEagleWorker is selected!
            rep_a = analyze_focus(repo, spec="A", cache_path=Path(tmp) / "c1.sqlite")
            sp_a = rep_a.groups["speculative"]
            self.assertIn("MiniEagleWorker", {e.symbol for e in sp_a.selected})
            self.assertNotIn(
                "MiniEagleWorker", {f.symbol for f in sp_a.folded_branches}
            )

            # DYN has unknown runtime value -> neither is_b() nor is_dyn() false-folds MiniEagleWorker
            rep_dyn = analyze_focus(
                repo, spec="DYN", cache_path=Path(tmp) / "c2.sqlite"
            )
            sp_dyn = rep_dyn.groups["speculative"]
            self.assertNotIn(
                "MiniEagleWorker", {f.symbol for f in sp_dyn.folded_branches}
            )
            self.assertIn("MiniEagleWorker", {c.symbol for c in sp_dyn.candidates})

    def test_spec_predicates_are_scoped_and_user_override_wins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._copy_fixture(tmp)
            # Model class defines an unrelated method with the same name `is_eagle()`
            (repo / "python/sglang/srt/models/mini.py").write_text(
                "class EagleBranchLayer:\n    pass\n"
                "class MiniModel:\n"
                "    def is_eagle(self):\n        return True\n"
                "    def __init__(self, config):\n"
                "        if self.is_eagle():\n"
                "            self.extra = EagleBranchLayer()\n"
                "EntryClass = MiniModel\n",
                encoding="utf-8",
            )
            # spec=NGRAM derives self.is_eagle()=False ONLY for SpeculativeAlgorithm,
            # NOT for MiniModel.__init__!
            rep = analyze_focus(
                repo,
                arch="MiniModel",
                spec="NGRAM",
                cache_path=Path(tmp) / "c1.sqlite",
            )
            self.assertNotIn(
                "EagleBranchLayer",
                {f.symbol for f in rep.groups["model"].folded_branches},
            )
            self.assertIn(
                "EagleBranchLayer",
                {c.symbol for c in rep.groups["model"].candidates},
            )
            self.assertIn(
                "MiniNgramWorker",
                {e.symbol for e in rep.groups["speculative"].selected},
            )

            # Explicit `--set self.is_eagle()=True` overrides AST-derived False inside speculative group
            rep_override = analyze_focus(
                repo,
                spec="NGRAM",
                confirmed={"self.is_eagle()": True, "self.is_ngram()": False},
                cache_path=Path(tmp) / "c2.sqlite",
            )
            sp_ov = rep_override.groups["speculative"]
            self.assertIn("MiniEagleWorker", {e.symbol for e in sp_ov.selected})
            self.assertIn("MiniNgramWorker", {f.symbol for f in sp_ov.folded_branches})

    def test_drift_detection_for_empty_spec_dynamic_aliases_scheduler_and_attention(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = self._copy_fixture(tmp)
            # 1. SpeculativeAlgorithm with no static enum members -> adapter_drift + fail-open candidates
            (repo / "python/sglang/srt/speculative/spec_info.py").write_text(
                "class SpeculativeAlgorithm:\n"
                "    def create_worker(self, server_args):\n"
                "        if self.is_eagle():\n"
                "            from sglang.srt.speculative.workers import MiniEagleWorker\n"
                "            return MiniEagleWorker\n",
                encoding="utf-8",
            )
            # 2. Dynamic _RESERVED_ALIASES -> dynamic_registry
            (repo / "python/sglang/srt/speculative/spec_registry.py").write_text(
                "_RESERVED_ALIASES = build_aliases()\n",
                encoding="utf-8",
            )
            # 3. Renamed scheduler dispatch hook -> adapter_drift
            (repo / "python/sglang/srt/managers/scheduler.py").write_text(
                "class Scheduler:\n    pass\n"
                "def renamed_dispatch_loop(scheduler):\n    pass\n",
                encoding="utf-8",
            )
            # 4. Deleted attention registry -> adapter_drift
            (repo / "python/sglang/srt/layers/attention/attention_registry.py").unlink()

            rep = analyze_focus(
                repo,
                role="prefill",
                attn_backend="mini",
                spec="EAGLE",
                cache_path=Path(tmp) / "cache.sqlite",
            )
            kinds_by_path = {(u.kind, u.path) for u in rep.unresolved}
            self.assertIn(
                ("adapter_drift", "python/sglang/srt/speculative/spec_info.py"),
                kinds_by_path,
            )
            self.assertIn(
                ("dynamic_registry", "python/sglang/srt/speculative/spec_registry.py"),
                kinds_by_path,
            )
            self.assertIn(
                ("adapter_drift", "python/sglang/srt/managers/scheduler.py"),
                kinds_by_path,
            )
            self.assertIn(
                (
                    "adapter_drift",
                    "python/sglang/srt/layers/attention/attention_registry.py",
                ),
                kinds_by_path,
            )
            # Fail-open: MiniEagleWorker stays candidate, never falsely folded
            sp = rep.groups["speculative"]
            self.assertIn("MiniEagleWorker", {c.symbol for c in sp.candidates})
            self.assertEqual(sp.folded_branches, [])


if __name__ == "__main__":
    unittest.main()
