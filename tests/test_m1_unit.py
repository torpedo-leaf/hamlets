"""Closed-fixture M1 unit tests: X1, L2 semantic guardrails, and demand-vs-exhaustive parity."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from hamlets.api import analyze_symbol
from hamlets.cli import main as cli_main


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

    def test_multi_hop_super_mro_propagation_end_to_end(self) -> None:
        """Multi-hop super()/base delegation must propagate along concrete receiver MRO."""
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            cache_dir = Path(tmp) / "cache"
            _write_files(
                repo,
                {
                    "pkg/__init__.py": "",
                    "pkg/mixins.py": (
                        "class GoodMixin:\n"
                        "    def forward(self):\n"
                        "        return super().forward()\n"
                        "\n"
                        "class BadMixin:\n"
                        "    def forward(self):\n"
                        "        return 'stopped'\n"
                    ),
                    "pkg/chain.py": (
                        "from pkg.mixins import BadMixin, GoodMixin\n"
                        "\n"
                        "class Root:\n"
                        "    def forward(self):\n"
                        "        return 'Root'\n"
                        "\n"
                        "class A(Root):\n"
                        "    def forward(self):\n"
                        "        return 'A reached'\n"
                        "\n"
                        "class B(A):\n"
                        "    def forward(self):\n"
                        "        return super().forward()\n"
                        "\n"
                        "class C(B):\n"
                        "    def forward(self):\n"
                        "        return super().forward()\n"
                        "\n"
                        "class D(C):\n"
                        "    pass\n"
                        "\n"
                        "class DirectBaseViaB(B):\n"
                        "    def forward(self):\n"
                        "        return B.forward(self)\n"
                        "\n"
                        "class BNoSuper(A):\n"
                        "    def forward(self):\n"
                        "        return 'B stops'\n"
                        "\n"
                        "class CCallsStoppedB(BNoSuper):\n"
                        "    def forward(self):\n"
                        "        return super().forward()\n"
                        "\n"
                        "class CBlocksOverB(B):\n"
                        "    def forward(self):\n"
                        "        return 'C stops'\n"
                        "\n"
                        "class DTwoArgSuperToB(CBlocksOverB):\n"
                        "    def forward(self):\n"
                        "        return super(CBlocksOverB, self).forward()\n"
                        "\n"
                        "class ESkipsA(B):\n"
                        "    def forward(self):\n"
                        "        return super(A, self).forward()\n"
                        "\n"
                        "class GoodMICall(GoodMixin, B):\n"
                        "    def forward(self):\n"
                        "        return super().forward()\n"
                        "\n"
                        "class GoodMIInherit(GoodMixin, B):\n"
                        "    pass\n"
                        "\n"
                        "class BadMICall(BadMixin, B):\n"
                        "    def forward(self):\n"
                        "        return super().forward()\n"
                        "\n"
                        "class BadMIInherit(BadMixin, B):\n"
                        "    pass\n"
                        "\n"
                        "class DiamondBadMixin(A):\n"
                        "    def forward(self):\n"
                        "        return 'diamond stopped'\n"
                        "\n"
                        "class DiamondBadInherit(B, DiamondBadMixin):\n"
                        "    pass\n"
                    ),
                    "pkg/caller.py": (
                        "from pkg.chain import BadMIInherit, C, D\n"
                        "\n"
                        "def call_c():\n"
                        "    c = C()\n"
                        "    return c.forward()\n"
                        "\n"
                        "def call_d():\n"
                        "    d = D()\n"
                        "    return d.forward()\n"
                        "\n"
                        "def call_bad_mi():\n"
                        "    m = BadMIInherit()\n"
                        "    return m.forward()\n"
                    ),
                },
            )

            cache_file = cache_dir / "c.sqlite"
            rep = analyze_symbol(
                repo,
                "pkg/chain.py::A.forward",
                adapter="generic",
                cache_path=cache_file,
                exhaustive=False,
            )
            rep_exh = analyze_symbol(
                repo,
                "pkg/chain.py::A.forward",
                adapter="generic",
                cache_path=cache_file,
                exhaustive=True,
            )

            self.assertEqual(
                {
                    (x.path, x.symbol, x.relation, x.hops, x.via)
                    for x in rep.facts_external
                },
                {
                    (x.path, x.symbol, x.relation, x.hops, x.via)
                    for x in rep_exh.facts_external
                },
            )
            self.assertEqual(
                {(x.path, x.symbol, x.relation) for x in rep.excluded_overrides},
                {(x.path, x.symbol, x.relation) for x in rep_exh.excluded_overrides},
            )

            facts_by_sym = {x.symbol: x for x in rep.facts_external}
            excl_by_sym = {x.symbol: x for x in rep.excluded_overrides}

            # Direct 1-hop super() vs indirect 2-hop super() distinction
            self.assertIn("B.forward", facts_by_sym)
            self.assertEqual(facts_by_sym["B.forward"].relation, "overrides_with_super")
            self.assertEqual(facts_by_sym["B.forward"].hops, 1)
            self.assertEqual(facts_by_sym["B.forward"].via, "")

            self.assertIn("C.forward", facts_by_sym)
            self.assertNotIn("C.forward", excl_by_sym)
            self.assertEqual(facts_by_sym["C.forward"].relation, "overrides_with_super")
            self.assertEqual(facts_by_sym["C.forward"].status, "confirmed")
            self.assertEqual(facts_by_sym["C.forward"].hops, 2)
            self.assertEqual(facts_by_sym["C.forward"].via, "B")

            # Subclass inheriting C.forward stays active and its callers are recalled
            self.assertIn("D", facts_by_sym)
            self.assertEqual(facts_by_sym["D"].relation, "inherits_unmodified")
            self.assertNotIn("D", excl_by_sym)
            self.assertIn("call_c", facts_by_sym)
            self.assertIn("call_d", facts_by_sym)
            self.assertNotIn("call_bad_mi", facts_by_sym)

            # Direct base call B.forward(self) propagates through B's super()
            self.assertIn("DirectBaseViaB.forward", facts_by_sym)
            self.assertEqual(
                facts_by_sym["DirectBaseViaB.forward"].relation,
                "overrides_with_super",
            )
            self.assertEqual(facts_by_sym["DirectBaseViaB.forward"].hops, 2)
            self.assertEqual(facts_by_sym["DirectBaseViaB.forward"].via, "B")

            # 2-arg super(CBlocksOverB, self) lands on B -> reaches A indirectly
            self.assertIn("DTwoArgSuperToB.forward", facts_by_sym)
            self.assertEqual(
                facts_by_sym["DTwoArgSuperToB.forward"].relation,
                "overrides_with_super",
            )
            self.assertEqual(facts_by_sym["DTwoArgSuperToB.forward"].hops, 2)
            self.assertEqual(facts_by_sym["DTwoArgSuperToB.forward"].via, "B")

            # Broken chain and genuine 2-arg skip stay excluded
            self.assertEqual(
                excl_by_sym["BNoSuper.forward"].relation, "overrides_without_super"
            )
            self.assertEqual(
                excl_by_sym["CCallsStoppedB.forward"].relation,
                "overrides_without_super",
            )
            self.assertEqual(
                excl_by_sym["ESkipsA.forward"].relation, "overrides_skipping_target"
            )

            # Cooperative multiple inheritance follows concrete receiver MRO
            self.assertIn("GoodMICall.forward", facts_by_sym)
            self.assertEqual(facts_by_sym["GoodMICall.forward"].hops, 3)
            self.assertEqual(facts_by_sym["GoodMICall.forward"].via, "GoodMixin -> B")
            self.assertIn("GoodMIInherit", facts_by_sym)
            self.assertNotIn("GoodMIInherit", excl_by_sym)

            self.assertIn("BadMICall.forward", excl_by_sym)
            self.assertNotIn("BadMICall.forward", facts_by_sym)
            self.assertIn("BadMIInherit", excl_by_sym)
            self.assertEqual(
                excl_by_sym["BadMIInherit"].relation,
                "excluded_via_intermediate_override",
            )
            # Diamond MI: B reaches A alone, but on DiamondBadInherit(B, DiamondBadMixin)
            # B's super() resolves to DiamondBadMixin and stops before A.
            self.assertIn("DiamondBadInherit", excl_by_sym)
            self.assertNotIn("DiamondBadInherit", facts_by_sym)
            self.assertEqual(
                excl_by_sym["DiamondBadInherit"].relation,
                "excluded_via_intermediate_override",
            )

            # End-to-end CLI JSON & summary verification
            buf_json = io.StringIO()
            with redirect_stdout(buf_json):
                rc = cli_main(
                    [
                        "impact",
                        "--repo",
                        str(repo),
                        "--symbol",
                        "pkg/chain.py::A.forward",
                        "--adapter",
                        "generic",
                        "--cache",
                        str(cache_file),
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf_json.getvalue())
            ext_json = {x["symbol"]: x for x in payload["facts"]["external_impact"]}
            excl_json = {x["symbol"]: x for x in payload["facts"]["excluded_overrides"]}
            self.assertEqual(ext_json["B.forward"]["hops"], 1)
            self.assertEqual(ext_json["C.forward"]["hops"], 2)
            self.assertEqual(ext_json["C.forward"]["via"], "B")
            self.assertNotIn("C.forward", excl_json)
            self.assertIn("call_c", ext_json)

            buf_summary = io.StringIO()
            with redirect_stdout(buf_summary):
                rc_sum = cli_main(
                    [
                        "impact",
                        "--repo",
                        str(repo),
                        "--symbol",
                        "pkg/chain.py::A.forward",
                        "--adapter",
                        "generic",
                        "--cache",
                        str(cache_file),
                        "--format",
                        "summary",
                    ]
                )
            self.assertEqual(rc_sum, 0)
            # Negative exclusion conclusions carry static_only confidence (not fact)
            for item in rep.excluded_overrides:
                self.assertEqual(item.confidence, "static_only")
            self.assertEqual(facts_by_sym["B.forward"].confidence, "fact")
            self.assertEqual(facts_by_sym["C.forward"].confidence, "fact")

            summary = buf_summary.getvalue()
            self.assertIn("`C.forward` [overrides_with_super]", summary)
            self.assertIn("indirect", summary)
            self.assertIn("[Excluded Overrides (no static call to target)]", summary)
            self.assertNotIn("do NOT invoke target", summary)


if __name__ == "__main__":
    unittest.main()
