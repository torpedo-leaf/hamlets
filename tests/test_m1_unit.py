"""Closed-fixture M1 unit tests: X1, L2 semantic guardrails, and demand-vs-exhaustive parity."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from hamlets.api import analyze_symbol


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


class TestM1CoreInvariants(unittest.TestCase):
    def test_x1_static_then_dynamic_entry_class_no_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            cache_dir = Path(tmp) / "cache"
            # Poison top-level raise proves Hamlets NEVER imports/executes target repo
            _write_files(
                repo,
                {
                    "python/sglang/srt/models/base_m.py": (
                        "raise RuntimeError('MUST NEVER BE EXECUTED')\n"
                        "class BaseM:\n"
                        "    def __init__(self): pass\n"
                    ),
                    "python/sglang/srt/models/custom_m.py": (
                        "raise RuntimeError('MUST NEVER BE EXECUTED')\n"
                        "from sglang.srt.models.base_m import BaseM\n"
                        "class CustomM(BaseM):\n"
                        "    def __init__(self):\n"
                        "        super().__init__()\n"
                        "EntryClass = [CustomM]\n"
                    ),
                },
            )
            rep1 = analyze_symbol(
                repo,
                "python/sglang/srt/models/base_m.py::BaseM.__init__",
                cache_path=cache_dir / "c.sqlite",
            )
            ext_syms = {(x.path, x.symbol, x.relation) for x in rep1.facts_external}
            self.assertIn(
                (
                    "python/sglang/srt/models/custom_m.py",
                    "CustomM.__init__",
                    "overrides_with_super",
                ),
                ext_syms,
            )
            self.assertTrue(
                any("CustomM" in x.entrypoints for x in rep1.facts_external)
            )
            self.assertEqual(
                [u for u in rep1.unresolved if u.kind == "dynamic_registry"], []
            )

            # Switch to dynamic factory EntryClass -> must surface unresolved(kind="dynamic_registry")
            _write_files(
                repo,
                {
                    "python/sglang/srt/models/custom_m.py": (
                        "from sglang.srt.models.base_m import BaseM\n"
                        "class CustomM(BaseM):\n"
                        "    def __init__(self):\n"
                        "        super().__init__()\n"
                        "def build_entries(): return [CustomM]\n"
                        "EntryClass = build_entries()\n"
                    ),
                },
            )
            rep2 = analyze_symbol(
                repo,
                "python/sglang/srt/models/base_m.py::BaseM.__init__",
                cache_path=cache_dir / "c.sqlite",
            )
            dyn = [u for u in rep2.unresolved if u.kind == "dynamic_registry"]
            self.assertEqual(len(dyn), 1)
            self.assertEqual(dyn[0].path, "python/sglang/srt/models/custom_m.py")
            self.assertEqual(dyn[0].line, 6)
            self.assertIn("build_entries()", dyn[0].raw_expr)
            # Ensure zero cache files written inside target repo
            self.assertFalse(any(p.suffix == ".sqlite" for p in repo.rglob("*")))

    def test_l2_semantics_and_demand_vs_exhaustive_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            cache_dir = Path(tmp) / "cache"
            _write_files(
                repo,
                {
                    "pkg/__init__.py": "",
                    "pkg/base.py": (
                        "class GrandBase:\n"
                        "    def forward(self, x): return x\n"
                        "class BaseLayer:\n"
                        "    def forward(self, x): return x\n"
                        "class AltLayer:\n"
                        "    def forward(self, x): return x\n"
                        "class BaseModel(GrandBase):\n"
                        "    def __init__(self, decoder_layer_type=BaseLayer):\n"
                        "        self.layer_cls = decoder_layer_type\n"
                        "    def forward(self, x): return x\n"
                        "    @property\n"
                        "    def status(self): return 1\n"
                        "    @status.setter\n"
                        "    def status(self, v): pass\n"
                        "    def load_weights(self, w): pass\n"
                    ),
                    "pkg/facade.py": ("from pkg.base import *\n"),
                    "pkg/sub_models.py": (
                        "from pkg.facade import BaseModel, AltLayer\n"
                        "ModelAlias = BaseModel\n"
                        "class InheritModel(BaseModel):\n"
                        "    pass\n"
                        "class TwoHopInherit(InheritModel):\n"
                        "    pass\n"
                        "class OverrideNoSuper(BaseModel):\n"
                        "    def __init__(self):\n"
                        "        super().__init__(decoder_layer_type=AltLayer)\n"
                        "    def forward(self, x): return x + 1\n"
                        "class ChildOfOverride(OverrideNoSuper):\n"
                        "    pass\n"
                        "class SkipSuperModel(BaseModel):\n"
                        "    def forward(self, x):\n"
                        "        return super(BaseModel, self).forward(x)\n"
                        "class Thinker:\n"
                        "    def forward(self, x): return x\n"
                        "class RebindModel(BaseModel):\n"
                        "    def __init__(self):\n"
                        "        self.thinker = Thinker()\n"
                        "        self.forward = self.thinker.forward\n"
                        "class WrapperModel:\n"
                        "    def __init__(self):\n"
                        "        self.model = InheritModel()\n"
                        "    def run(self, x):\n"
                        "        return self.model(x)\n"
                        "class UnrelatedDelegator:\n"
                        "    def load(self, w):\n"
                        "        BaseModel.load_weights(self, w)\n"
                    ),
                    "test/test_models.py": (
                        "from unittest.mock import Mock\n"
                        "from pkg.base import BaseModel\n"
                        "def test_mock_only():\n"
                        "    m = Mock(spec=BaseModel)\n"
                        "    m.load_weights([])\n"
                        "def test_real_new():\n"
                        "    m = BaseModel.__new__(BaseModel)\n"
                        "    m.load_weights([])\n"
                        "def test_unrelated_stride():\n"
                        "    x.stride()\n"
                    ),
                    "pkg/noise_double.py": (
                        "class FakeTensor:\n    def stride(self): return 1\n"
                    ),
                },
            )

            # 1. BaseModel.forward: check all subclass classifications + nn.Module.__call__ + parity
            rep_d = analyze_symbol(
                repo,
                "pkg/base.py::BaseModel.forward",
                adapter="generic",
                cache_path=cache_dir / "c.sqlite",
                exhaustive=False,
            )
            rep_e = analyze_symbol(
                repo,
                "pkg/base.py::BaseModel.forward",
                adapter="generic",
                cache_path=cache_dir / "c.sqlite",
                exhaustive=True,
            )
            self.assertEqual(
                {(x.path, x.symbol, x.relation) for x in rep_d.facts_external},
                {(x.path, x.symbol, x.relation) for x in rep_e.facts_external},
            )
            self.assertEqual(
                {(x.path, x.symbol, x.relation) for x in rep_d.excluded_overrides},
                {(x.path, x.symbol, x.relation) for x in rep_e.excluded_overrides},
            )

            active = {(x.symbol, x.relation) for x in rep_d.facts_external}
            excl = {(x.symbol, x.relation) for x in rep_d.excluded_overrides}
            self.assertIn(("InheritModel", "inherits_unmodified"), active)
            self.assertIn(("TwoHopInherit", "inherits_unmodified"), active)
            self.assertIn(
                ("WrapperModel.run", "calls"), active
            )  # self.model(x) via nn.Module.__call__!
            self.assertIn(("OverrideNoSuper.forward", "overrides_without_super"), excl)
            self.assertIn(
                ("ChildOfOverride", "excluded_via_intermediate_override"), excl
            )
            self.assertIn(("SkipSuperModel.forward", "overrides_skipping_target"), excl)
            self.assertIn(("RebindModel.forward", "rebinds_method"), excl)

            # 2. BaseModel.load_weights: cross-class delegation + Mock(spec=) separated from Cls.__new__
            rep_lw = analyze_symbol(
                repo,
                "pkg/base.py::BaseModel.load_weights",
                adapter="generic",
                cache_path=cache_dir / "c.sqlite",
            )
            self.assertIn(
                ("UnrelatedDelegator.load", "delegates"),
                {(x.symbol, x.relation) for x in rep_lw.facts_external},
            )
            test_rels = {(t.symbol, t.relation) for t in rep_lw.tests_direct}
            self.assertIn(("test_mock_only", "mock_spec_ref"), test_rels)
            self.assertIn(("test_real_new", "direct_call"), test_rels)

            # 3. Default kwarg override blocking: BaseLayer -> OverrideNoSuper explicitly passes AltLayer
            rep_bl = analyze_symbol(
                repo,
                "pkg/base.py::BaseLayer",
                adapter="generic",
                cache_path=cache_dir / "c.sqlite",
            )
            self.assertIn(
                ("OverrideNoSuper.__init__", "overrides_default_param"),
                {(x.symbol, x.relation) for x in rep_bl.excluded_overrides},
            )

            # 4. @property #fget vs #fset distinct resolution
            rep_fg = analyze_symbol(
                repo,
                "pkg/base.py::BaseModel.status#fget",
                adapter="generic",
                cache_path=cache_dir / "c.sqlite",
            )
            rep_fs = analyze_symbol(
                repo,
                "pkg/base.py::BaseModel.status#fset",
                adapter="generic",
                cache_path=cache_dir / "c.sqlite",
            )
            self.assertNotEqual(rep_fg.targets[0].line, rep_fs.targets[0].line)

            # 5. Tier 2 N_unique=1 killed: FakeTensor.stride MUST NOT claim test_unrelated_stride as direct caller!
            rep_st = analyze_symbol(
                repo,
                "pkg/noise_double.py::FakeTensor.stride",
                adapter="generic",
                cache_path=cache_dir / "c.sqlite",
            )
            self.assertEqual(rep_st.facts_external, [])
            self.assertEqual(rep_st.tests_direct, [])


if __name__ == "__main__":
    unittest.main()
