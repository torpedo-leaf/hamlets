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
            "create_mini_backend",
            {entry["symbol"] for entry in groups["attention_backend"]["selected"]},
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

    def test_enum_alias_name_unknown_base_strenum_gnv_sequential_locals_and_cycles(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Alias `.name` (`A = auto(); B = 1` -> `B.name == "A"`), sequential locals,
            #    bare name isolation, and cyclic predicate fail-open
            repo1 = self._copy_fixture(tmp)
            (repo1 / "python/sglang/srt/speculative/spec_info.py").write_text(
                "from enum import IntEnum, auto\n"
                "class SpeculativeAlgorithm(IntEnum):\n"
                "    A = auto()\n"
                "    B = 1\n"
                "    C = 2\n"
                "    def is_named_a(self):\n"
                "        return self.name == 'A'\n"
                "    def is_seq_a(self):\n"
                "        x = self.A\n"
                "        y = x\n"
                "        x = self.C\n"
                "        return self == y\n"
                "    def is_bare_global(self):\n"
                "        return self == C\n"
                "    def is_cyc_a(self):\n"
                "        return self.is_cyc_b()\n"
                "    def is_cyc_b(self):\n"
                "        return self.is_cyc_a()\n"
                "    def create_worker(self, server_args):\n"
                "        if mode == 'name' and self.is_named_a():\n"
                "            from sglang.srt.speculative.workers import MiniEagleWorker\n"
                "            return MiniEagleWorker\n"
                "        if mode == 'seq' and self.is_seq_a():\n"
                "            from sglang.srt.speculative.workers import MiniNgramWorker\n"
                "            return MiniNgramWorker\n"
                "        if mode == 'bare' and self.is_bare_global():\n"
                "            from sglang.srt.speculative.workers import MiniCustomWorker\n"
                "            return MiniCustomWorker\n"
                "        if mode == 'cyc' and self.is_cyc_a():\n"
                "            from sglang.srt.speculative.workers import MiniNgramWorker\n"
                "            return MiniNgramWorker\n",
                encoding="utf-8",
            )
            rep_name = analyze_focus(
                repo1,
                spec="B",
                confirmed={"mode": "name"},
                cache_path=Path(tmp) / "c_name.sqlite",
            )
            self.assertIn(
                "MiniEagleWorker",
                {e.symbol for e in rep_name.groups["speculative"].selected},
            )
            rep_seq = analyze_focus(
                repo1,
                spec="B",
                confirmed={"mode": "seq"},
                cache_path=Path(tmp) / "c_seq.sqlite",
            )
            self.assertIn(
                "MiniNgramWorker",
                {e.symbol for e in rep_seq.groups["speculative"].selected},
            )
            # Bare name `C` is module global -> stays UNKNOWN (candidate, NOT folded or selected)
            rep_bare = analyze_focus(
                repo1,
                spec="B",
                confirmed={"mode": "bare"},
                cache_path=Path(tmp) / "c_bare.sqlite",
            )
            self.assertIn(
                "MiniCustomWorker",
                {c.symbol for c in rep_bare.groups["speculative"].candidates},
            )
            self.assertNotIn(
                "MiniCustomWorker",
                {f.symbol for f in rep_bare.groups["speculative"].folded_branches},
            )
            # Cyclic predicate `is_cyc_a <-> is_cyc_b` stays UNKNOWN (candidate, no crash/false fold)
            rep_cyc = analyze_focus(
                repo1,
                spec="B",
                confirmed={"mode": "cyc"},
                cache_path=Path(tmp) / "c_cyc.sqlite",
            )
            self.assertTrue(
                any(
                    c.symbol == "MiniNgramWorker" and "is_cyc_a" in c.condition
                    for c in rep_cyc.groups["speculative"].candidates
                )
            )
            self.assertFalse(
                any(
                    "is_cyc_a" in f.condition
                    for f in rep_cyc.groups["speculative"].folded_branches
                )
            )

            # 2. Aliased unknown base (`IntEnum as Base`): `self == 1` must stay UNKNOWN, never False
            repo2 = Path(tmp) / "repo2"
            shutil.copytree(FIXTURE, repo2)
            (repo2 / "python/sglang/srt/speculative/spec_info.py").write_text(
                "from enum import IntEnum as Base\n"
                "class SpeculativeAlgorithm(Base):\n"
                "    A = 1\n"
                "    def is_one(self):\n"
                "        return self == 1\n"
                "    def create_worker(self, server_args):\n"
                "        if self.is_one():\n"
                "            from sglang.srt.speculative.workers import MiniEagleWorker\n"
                "            return MiniEagleWorker\n",
                encoding="utf-8",
            )
            rep2 = analyze_focus(repo2, spec="A", cache_path=Path(tmp) / "c2.sqlite")
            self.assertIn(
                "MiniEagleWorker",
                {c.symbol for c in rep2.groups["speculative"].candidates},
            )
            self.assertEqual(rep2.groups["speculative"].folded_branches, [])

            # 3. `(str, Enum)` auto() stays UNKNOWN; real `StrEnum` auto() evaluates to name.lower();
            #    custom `_generate_next_value_` stays UNKNOWN
            repo3 = Path(tmp) / "repo3"
            shutil.copytree(FIXTURE, repo3)
            (repo3 / "python/sglang/srt/speculative/spec_info.py").write_text(
                "from enum import Enum, auto\n"
                "class SpeculativeAlgorithm(str, Enum):\n"
                "    First = 1\n"
                "    B = '1'\n"
                "    A = auto()\n"
                "    def is_a_str(self):\n"
                "        return self == 'a'\n"
                "    def is_first_alias(self):\n"
                "        return self == SpeculativeAlgorithm.First and self.name == 'First'\n"
                "    def create_worker(self, server_args):\n"
                "        if mode == 'auto' and self.is_a_str():\n"
                "            from sglang.srt.speculative.workers import MiniEagleWorker\n"
                "            return MiniEagleWorker\n"
                "        if mode == 'alias' and self.is_first_alias():\n"
                "            from sglang.srt.speculative.workers import MiniNgramWorker\n"
                "            return MiniNgramWorker\n",
                encoding="utf-8",
            )
            rep3 = analyze_focus(
                repo3,
                spec="A",
                confirmed={"mode": "auto"},
                cache_path=Path(tmp) / "c3.sqlite",
            )
            self.assertIn(
                "MiniEagleWorker",
                {c.symbol for c in rep3.groups["speculative"].candidates},
            )
            # In `(str, Enum)`, `First = 1; B = "1"` are same-value aliases with `.name == "First"` (exact casing)
            rep3_alias = analyze_focus(
                repo3,
                spec="B",
                confirmed={"mode": "alias"},
                cache_path=Path(tmp) / "c3_alias.sqlite",
            )
            self.assertIn(
                "MiniNgramWorker",
                {e.symbol for e in rep3_alias.groups["speculative"].selected},
            )

            repo4 = Path(tmp) / "repo4"
            shutil.copytree(FIXTURE, repo4)
            (repo4 / "python/sglang/srt/speculative/spec_info.py").write_text(
                "from enum import StrEnum, auto\n"
                "class SpeculativeAlgorithm(StrEnum):\n"
                "    A = auto()\n"
                "    def is_a_str(self):\n"
                "        return self == 'a'\n"
                "    def create_worker(self, server_args):\n"
                "        if self.is_a_str():\n"
                "            from sglang.srt.speculative.workers import MiniEagleWorker\n"
                "            return MiniEagleWorker\n",
                encoding="utf-8",
            )
            rep4 = analyze_focus(repo4, spec="A", cache_path=Path(tmp) / "c4.sqlite")
            self.assertIn(
                "MiniEagleWorker",
                {e.symbol for e in rep4.groups["speculative"].selected},
            )

            repo5 = Path(tmp) / "repo5"
            shutil.copytree(FIXTURE, repo5)
            (repo5 / "python/sglang/srt/speculative/spec_info.py").write_text(
                "from enum import IntEnum, auto\n"
                "class SpeculativeAlgorithm(IntEnum):\n"
                "    def _generate_next_value_(name, start, count, last_values):\n"
                "        return 100 + count\n"
                "    A = auto()\n"
                "    B = 1\n"
                "    def is_b(self):\n"
                "        return self == SpeculativeAlgorithm.B\n"
                "    def create_worker(self, server_args):\n"
                "        if self.is_b():\n"
                "            from sglang.srt.speculative.workers import MiniEagleWorker\n"
                "            return MiniEagleWorker\n",
                encoding="utf-8",
            )
            rep5 = analyze_focus(repo5, spec="A", cache_path=Path(tmp) / "c5.sqlite")
            self.assertIn(
                "MiniEagleWorker",
                {c.symbol for c in rep5.groups["speculative"].candidates},
            )
            self.assertEqual(rep5.groups["speculative"].folded_branches, [])

            # 4. Distinct case-sensitive members (`Fast = 1; FAST = 2`), exact-case `_RESERVED_ALIASES`,
            #    IntEnum str->int coercion (`A = "1"; B = 1`), unknown-base fail-open (`"01"` vs `"1"`),
            #    and local receiver rebinding (`cls = SpeculativeAlgorithm.B; cls.name == "B"`)
            repo6 = Path(tmp) / "repo6"
            shutil.copytree(FIXTURE, repo6)
            (repo6 / "python/sglang/srt/speculative/spec_registry.py").write_text(
                "_RESERVED_ALIASES = {'X': SpeculativeAlgorithm.Fast}\n",
                encoding="utf-8",
            )
            (repo6 / "python/sglang/srt/speculative/spec_info.py").write_text(
                "from enum import IntEnum\n"
                "class SpeculativeAlgorithm(IntEnum):\n"
                "    Fast = 1\n"
                "    FAST = 2\n"
                "    STR_ONE = '1'\n"
                "    def is_fast_title(self):\n"
                "        return self == SpeculativeAlgorithm.Fast\n"
                "    def is_fast_upper(self):\n"
                "        return self == SpeculativeAlgorithm.FAST\n"
                "    def is_rebound_cls_name(self):\n"
                "        cls = SpeculativeAlgorithm.FAST\n"
                "        return cls.name == 'FAST'\n"
                "    def create_worker(self, server_args):\n"
                "        if mode == 'fast' and self.is_fast_title():\n"
                "            from sglang.srt.speculative.workers import MiniEagleWorker\n"
                "            return MiniEagleWorker\n"
                "        if mode == 'fast' and self.is_fast_upper():\n"
                "            from sglang.srt.speculative.workers import MiniNgramWorker\n"
                "            return MiniNgramWorker\n"
                "        if mode == 'rebound' and self.is_rebound_cls_name():\n"
                "            from sglang.srt.speculative.workers import MiniCustomWorker\n"
                "            return MiniCustomWorker\n",
                encoding="utf-8",
            )
            # `_RESERVED_ALIASES['X'] = SpeculativeAlgorithm.Fast` keeps exact casing -> selects MiniEagleWorker
            rep6_alias = analyze_focus(
                repo6,
                spec="X",
                confirmed={"mode": "fast"},
                cache_path=Path(tmp) / "c6_alias.sqlite",
            )
            self.assertIn(
                "MiniEagleWorker",
                {e.symbol for e in rep6_alias.groups["speculative"].selected},
            )
            self.assertIn(
                "MiniNgramWorker",
                {f.symbol for f in rep6_alias.groups["speculative"].folded_branches},
            )
            # IntEnum `STR_ONE = "1"` coerces to 1 == `Fast`
            rep6_int = analyze_focus(
                repo6,
                spec="STR_ONE",
                confirmed={"mode": "fast"},
                cache_path=Path(tmp) / "c6_int.sqlite",
            )
            self.assertIn(
                "MiniEagleWorker",
                {e.symbol for e in rep6_int.groups["speculative"].selected},
            )
            # Local rebinding `cls = SpeculativeAlgorithm.FAST; cls.name == 'FAST'` is True even when spec=Fast
            rep6_reb = analyze_focus(
                repo6,
                spec="Fast",
                confirmed={"mode": "rebound"},
                cache_path=Path(tmp) / "c6_reb.sqlite",
            )
            self.assertIn(
                "MiniCustomWorker",
                {e.symbol for e in rep6_reb.groups["speculative"].selected},
            )

            # Unknown base (`IntEnum as Base`): both `self == B` and `self.value == 1` stay UNKNOWN
            repo7 = Path(tmp) / "repo7"
            shutil.copytree(FIXTURE, repo7)
            (repo7 / "python/sglang/srt/speculative/spec_info.py").write_text(
                "from enum import IntEnum as Base\n"
                "class SpeculativeAlgorithm(Base):\n"
                "    A = '01'\n"
                "    B = '1'\n"
                "    def is_b(self):\n"
                "        return self == SpeculativeAlgorithm.B\n"
                "    def is_val_one(self):\n"
                "        return self.value == 1\n"
                "    def create_worker(self, server_args):\n"
                "        if mode == 'eq' and self.is_b():\n"
                "            from sglang.srt.speculative.workers import MiniEagleWorker\n"
                "            return MiniEagleWorker\n"
                "        if mode == 'val' and self.is_val_one():\n"
                "            from sglang.srt.speculative.workers import MiniNgramWorker\n"
                "            return MiniNgramWorker\n",
                encoding="utf-8",
            )
            rep7_eq = analyze_focus(
                repo7,
                spec="A",
                confirmed={"mode": "eq"},
                cache_path=Path(tmp) / "c7_eq.sqlite",
            )
            self.assertIn(
                "MiniEagleWorker",
                {c.symbol for c in rep7_eq.groups["speculative"].candidates},
            )
            rep7_val = analyze_focus(
                repo7,
                spec="A",
                confirmed={"mode": "val"},
                cache_path=Path(tmp) / "c7_val.sqlite",
            )
            self.assertIn(
                "MiniNgramWorker",
                {c.symbol for c in rep7_val.groups["speculative"].candidates},
            )

            # IntEnum with prior raw string literal (`A = "10"; B = 1; C = auto(); D = 2`):
            # C stays UNKNOWN so `C == D` is never falsely folded
            repo8 = Path(tmp) / "repo8"
            shutil.copytree(FIXTURE, repo8)
            (repo8 / "python/sglang/srt/speculative/spec_info.py").write_text(
                "from enum import IntEnum, auto\n"
                "class SpeculativeAlgorithm(IntEnum):\n"
                "    A = '10'\n"
                "    B = 1\n"
                "    C = auto()\n"
                "    D = 2\n"
                "    def is_d(self):\n"
                "        return self == SpeculativeAlgorithm.D\n"
                "    def create_worker(self, server_args):\n"
                "        if self.is_d():\n"
                "            from sglang.srt.speculative.workers import MiniEagleWorker\n"
                "            return MiniEagleWorker\n",
                encoding="utf-8",
            )
            rep8 = analyze_focus(repo8, spec="C", cache_path=Path(tmp) / "c8.sqlite")
            self.assertIn(
                "MiniEagleWorker",
                {c.symbol for c in rep8.groups["speculative"].candidates},
            )
            self.assertEqual(rep8.groups["speculative"].folded_branches, [])

    def test_reserved_aliases_overwrite_unpacking_desired_usage_and_lazy_no_spec_preload(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. `_RESERVED_ALIASES` overwrite and `**runtime_aliases` unpacking invalidate stale aliases
            repo1 = self._copy_fixture(tmp)
            (repo1 / "python/sglang/srt/speculative/spec_registry.py").write_text(
                "_RESERVED_ALIASES = {'X': 'EAGLE'}\n_RESERVED_ALIASES = {}\n",
                encoding="utf-8",
            )
            rep_ov = analyze_focus(repo1, spec="X", cache_path=Path(tmp) / "c1.sqlite")
            self.assertTrue(
                any(u.kind == "dynamic_registry" for u in rep_ov.unresolved)
            )
            self.assertEqual(rep_ov.groups["speculative"].selected, [])

            (repo1 / "python/sglang/srt/speculative/spec_registry.py").write_text(
                "_RESERVED_ALIASES = {'X': 'EAGLE', **runtime_aliases}\n",
                encoding="utf-8",
            )
            rep_unp = analyze_focus(repo1, spec="X", cache_path=Path(tmp) / "c2.sqlite")
            self.assertTrue(
                any(u.kind == "dynamic_registry" for u in rep_unp.unresolved)
            )
            self.assertEqual(rep_unp.groups["speculative"].selected, [])

            # `del`, nested `.pop()`, loop mutation, annotated subscript, augassign subscript, and eager class body
            for idx, reg_src in enumerate(
                (
                    "_RESERVED_ALIASES = {'X': 'EAGLE'}\ndel _RESERVED_ALIASES['X']\n",
                    "_RESERVED_ALIASES = {'X': 'EAGLE'}\nremoved = _RESERVED_ALIASES.pop('X')\n",
                    "_RESERVED_ALIASES = {'X': 'EAGLE'}\nfor k in keys:\n    _RESERVED_ALIASES[k] = 'NGRAM'\n",
                    "_RESERVED_ALIASES = {'X': 'EAGLE'}\n_RESERVED_ALIASES['X']: str = 'NGRAM'\n",
                    "_RESERVED_ALIASES = {'X': 'EAGLE'}\n_RESERVED_ALIASES['X'] += '3'\n",
                    "_RESERVED_ALIASES = {'X': 'EAGLE'}\nclass Bootstrap:\n    _RESERVED_ALIASES.clear()\n",
                    "_RESERVED_ALIASES = {'X': 'EAGLE'}\nclass Bootstrap:\n    _RESERVED_ALIASES |= {'X': 'NGRAM'}\n",
                )
            ):
                (repo1 / "python/sglang/srt/speculative/spec_registry.py").write_text(
                    reg_src, encoding="utf-8"
                )
                rep_mut = analyze_focus(
                    repo1, spec="X", cache_path=Path(tmp) / f"c_mut_{idx}.sqlite"
                )
                self.assertTrue(
                    any(u.kind == "dynamic_registry" for u in rep_mut.unresolved),
                    reg_src,
                )
                self.assertEqual(rep_mut.groups["speculative"].selected, [], reg_src)

            # Unexecuted helper `def reset()` and class-local `_RESERVED_ALIASES = ...` attribute
            # must NOT clobber the module-level `_RESERVED_ALIASES` mapping
            (repo1 / "python/sglang/srt/speculative/spec_registry.py").write_text(
                "_RESERVED_ALIASES = {'X': 'EAGLE'}\n"
                "class Other:\n"
                "    _RESERVED_ALIASES = {'X': 'NGRAM'}\n"
                "def reset():\n"
                "    _RESERVED_ALIASES.clear()\n",
                encoding="utf-8",
            )
            rep_def = analyze_focus(
                repo1, spec="X", cache_path=Path(tmp) / "c_def.sqlite"
            )
            self.assertIn(
                "MiniEagleWorker",
                {e.symbol for e in rep_def.groups["speculative"].selected},
            )
            self.assertEqual(rep_def.unresolved, [])

            # 2. Desired-only spec attributes reads to desired.spec, not confirmed
            repo2 = Path(tmp) / "repo_des"
            shutil.copytree(FIXTURE, repo2)
            rep_des = analyze_focus(
                repo2,
                desired={"spec": "EAGLE"},
                cache_path=Path(tmp) / "c3.sqlite",
            )
            des_reads = rep_des.deployment["input_usage"]["desired"]["spec"][
                "reads"
            ].get("speculative", [])
            self.assertIn("self.is_eagle()", des_reads)
            self.assertNotIn("spec", rep_des.deployment["input_usage"]["confirmed"])

            # 3. Query without `spec` does NOT preload or parse spec_info.py / spec_registry.py
            from hamlets.api import HamletsSession

            with HamletsSession(
                repo2, adapter="sglang", cache_path=Path(tmp) / "c_lazy.sqlite"
            ) as sess:
                rep_attn = sess.analyze_focus(attn_backend="mini")
                self.assertEqual(set(rep_attn.groups), {"attention_backend"})
                assert sess._snapshot is not None
                spec_info_sha = sess._snapshot.path_to_sha[
                    "python/sglang/srt/speculative/spec_info.py"
                ]
                spec_reg_sha = sess._snapshot.path_to_sha[
                    "python/sglang/srt/speculative/spec_registry.py"
                ]
                self.assertNotIn(spec_info_sha, sess._snapshot.decls)
                self.assertNotIn(spec_reg_sha, sess._snapshot.decls)
                # Subsequent spec query on the same session loads spec files on demand
                rep_sp = sess.analyze_focus(spec="NEXTN")
                self.assertIn(spec_info_sha, sess._snapshot.decls)
                self.assertIn(
                    "MiniEagleWorker",
                    {e.symbol for e in rep_sp.groups["speculative"].selected},
                )


if __name__ == "__main__":
    unittest.main()
