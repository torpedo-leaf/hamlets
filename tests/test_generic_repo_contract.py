"""Contract and regression tests for generic (framework-agnostic) analysis layers."""

from __future__ import annotations

import contextlib
import subprocess
import tempfile
import unittest
from pathlib import Path

from hamlets.adapters.base import GenericAdapter
from hamlets.adapters.sglang.adapter import SGLangAdapter
from hamlets.api import analyze_diff, analyze_focus, analyze_symbol
from hamlets.core.cache import BlobAstCache
from hamlets.core.graph import SnapshotGraph
from hamlets.core.index import extract_decl_and_tokens
from hamlets.core.snapshot import SourceSnapshot
from hamlets.render.impact_sections import _build_guard_chain_lines
from hamlets.schema import GuardChainItem


def _init_git_repo(root: Path, files: dict[str, str]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=root, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)


class TestStage1aGenericIndexingAndDispatch(unittest.TestCase):
    def test_top_bindings_overwrite_annassign_augassign_and_scalar_filter(self) -> None:
        src = (
            "ANSWER = 42\n"
            "TAG = 'plain'\n"
            "EntryClass = ModelA\n"
            "X = EntryClass = None\n"
            "Exported: list[type] = [ModelA]\n"
            "Exported += [ModelB]\n"
            "DynExport: list[type] = build_exports()\n"
        )
        decl, _ = extract_decl_and_tokens(src.encode("utf-8"))
        by_name: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
        for tb in decl.top_bindings:
            by_name.setdefault(tb.name, []).append((tb.kind, tb.items))

        self.assertNotIn("ANSWER", by_name)
        self.assertNotIn("TAG", by_name)
        self.assertEqual(
            by_name["EntryClass"],
            [("name", ("ModelA",)), ("dynamic", ())],
        )
        self.assertEqual(
            by_name["Exported"],
            [("list", ("ModelA",)), ("dynamic", ())],
        )
        self.assertEqual(by_name["DynExport"], [("dynamic", ())])

    def test_sglang_registry_invalidates_entry_on_scalar_overwrite_and_augassign(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_git_repo(
                repo,
                {
                    "python/sglang/srt/models/overwritten.py": (
                        "class OldModel:\n    pass\n"
                        "EntryClass = OldModel\n"
                        "EntryClass = None\n"
                    ),
                    "python/sglang/srt/models/annotated.py": (
                        "class AnnModel:\n    pass\n"
                        "EntryClass: list[type] = [AnnModel]\n"
                    ),
                    "python/sglang/srt/models/augmented.py": (
                        "class AugModel:\n    pass\n"
                        "EntryClass = [AugModel]\n"
                        "EntryClass += [AugModel]\n"
                    ),
                    "python/sglang/srt/models/indirect_alias.py": (
                        "class StaleModel:\n    pass\n"
                        "Alias: type = StaleModel\n"
                        "Alias = None\n"
                        "EntryClass = Alias\n"
                    ),
                    "python/sglang/srt/models/alias_order.py": (
                        "class FirstModel:\n    pass\n"
                        "class LaterModel:\n    pass\n"
                        "Alias = FirstModel\n"
                        "EntryClass = Alias\n"
                        "Alias = LaterModel\n"
                    ),
                    "python/sglang/srt/models/alias_cleared_after.py": (
                        "class KeptModel:\n    pass\n"
                        "Alias = KeptModel\n"
                        "EntryClass = Alias\n"
                        "Alias = None\n"
                    ),
                    "python/sglang/srt/models/alias_chain.py": (
                        "class ChainFirst:\n    pass\n"
                        "class ChainLater:\n    pass\n"
                        "A = ChainFirst\n"
                        "B = A\n"
                        "A = ChainLater\n"
                        "EntryClass = B\n"
                    ),
                    "python/sglang/srt/models/cond_alias.py": (
                        "import os\n"
                        "class CondFirst:\n    pass\n"
                        "class CondLater:\n    pass\n"
                        "Alias: type = CondFirst\n"
                        "if os.getenv('FLAG'):\n"
                        "    Alias = CondLater\n"
                        "EntryClass = Alias\n"
                    ),
                },
            )
            with contextlib.closing(BlobAstCache(cache)) as ast_cache:
                snap = SourceSnapshot.from_git_rev(repo, "HEAD", ast_cache)
                graph = SnapshotGraph(snap, SGLangAdapter())
                graph.ensure_full_impact_graph()

                self.assertNotIn("OldModel", graph.arch_to_entries)
                self.assertIn("AnnModel", graph.arch_to_entries)
                self.assertNotIn("AugModel", graph.arch_to_entries)
                self.assertNotIn("StaleModel", graph.arch_to_entries)
                self.assertIn("FirstModel", graph.arch_to_entries)
                self.assertNotIn("LaterModel", graph.arch_to_entries)
                self.assertIn("KeptModel", graph.arch_to_entries)
                self.assertIn("ChainFirst", graph.arch_to_entries)
                self.assertNotIn("ChainLater", graph.arch_to_entries)
                # Conditionality propagates through alias chain to BOTH entries
                self.assertTrue(
                    all(e.is_conditional for e in graph.arch_to_entries["CondFirst"])
                )
                self.assertTrue(
                    all(e.is_conditional for e in graph.arch_to_entries["CondLater"])
                )
                dyn_paths = {
                    u.path
                    for u in graph.registry_unresolved
                    if u.kind == "dynamic_registry"
                }
                self.assertIn("python/sglang/srt/models/overwritten.py", dyn_paths)
                self.assertIn("python/sglang/srt/models/augmented.py", dyn_paths)
                self.assertIn("python/sglang/srt/models/indirect_alias.py", dyn_paths)

    def test_submodule_factory_positive_and_negative_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_git_repo(
                repo,
                {
                    "pkg/models.py": (
                        "import functools\n"
                        "class Block:\n    pass\n"
                        "class DictBlock:\n    pass\n"
                        "class ClearedBlock:\n    pass\n"
                        "class RealLayer:\n    pass\n"
                        "class StageFactsOnly:\n    pass\n"
                        "class AuxOnly:\n    pass\n"
                        "class Config:\n    pass\n"
                        "class Decoder:\n"
                        "    def __init__(self, items):\n        pass\n"
                        "class Host:\n"
                        "    def __init__(self, items):\n"
                        "        self.decoder = Decoder([Block()])\n"
                        "        blocks = [Block()]\n"
                        "        self.mod_layers = nn.ModuleList(blocks)\n"
                        "        stale = [ClearedBlock()]\n"
                        "        stale = []\n"
                        "        self.empty_layers = nn.ModuleList(stale)\n"
                        "        branch_blocks = [ClearedBlock()]\n"
                        "        if items:\n"
                        "            branch_blocks = []\n"
                        "            self.branch_cleared = nn.ModuleList(branch_blocks)\n"
                        "        else:\n"
                        "            branch_other = [DictBlock()]\n"
                        "            self.branch_else = nn.ModuleList(branch_other)\n"
                        "        match_blocks = [Block()]\n"
                        "        match items:\n"
                        "            case 'off':\n"
                        "                match_blocks = []\n"
                        "        self.match_kept = nn.ModuleList(match_blocks)\n"
                        "        try:\n"
                        "            try_blocks = [ClearedBlock()]\n"
                        "        except Exception:\n"
                        "            try_blocks = []\n"
                        "        else:\n"
                        "            try_blocks = []\n"
                        "        self.try_cleared = nn.ModuleList(try_blocks)\n"
                        "        self.mod_dict = nn.ModuleDict({'x': DictBlock()})\n"
                        "        self.job = functools.partial(lambda: Block())\n"
                        "        self.ordered = sorted(items, key=lambda x: Block())\n"
                        "        self.pp = make_layers(\n"
                        "            2,\n"
                        "            lambda idx: RealLayer(),\n"
                        "            stage_facts=lambda idx: StageFactsOnly(),\n"
                        "            builder=lambda: AuxOnly(),\n"
                        "        )\n"
                        "        self.by_kw = make_pp_layers(decoder_layer_type=RealLayer, cfg=Config())\n"
                    ),
                },
            )
            with contextlib.closing(BlobAstCache(cache)) as ast_cache:
                snap = SourceSnapshot.from_git_rev(repo, "HEAD", ast_cache)

                # Generic adapter: accepts Decoder (ctor), ModuleList(blocks), and ModuleDict({...});
                # clears rebound `stale`, rejects partial/sorted/make_layers/stage_facts/builder/Config().
                g_generic = SnapshotGraph(snap, GenericAdapter())
                g_generic.ensure_full_impact_graph()
                self.assertEqual(
                    {
                        h.attr_name
                        for h in g_generic.submod_holders.get(
                            "pkg/models.py::Decoder", ()
                        )
                    },
                    {"decoder"},
                )
                self.assertEqual(
                    {
                        h.attr_name
                        for h in g_generic.submod_holders.get(
                            "pkg/models.py::Block", ()
                        )
                    },
                    {"mod_layers", "match_kept"},
                )
                self.assertEqual(
                    {
                        h.attr_name
                        for h in g_generic.submod_holders.get(
                            "pkg/models.py::DictBlock", ()
                        )
                    },
                    {"mod_dict", "branch_else"},
                )
                self.assertEqual(
                    set(
                        g_generic.submod_holders.get("pkg/models.py::ClearedBlock", ())
                    ),
                    set(),
                )
                self.assertEqual(
                    set(g_generic.submod_holders.get("pkg/models.py::RealLayer", ())),
                    set(),
                )
                self.assertEqual(
                    set(
                        g_generic.submod_holders.get(
                            "pkg/models.py::StageFactsOnly", ()
                        )
                    ),
                    set(),
                )
                self.assertEqual(
                    set(g_generic.submod_holders.get("pkg/models.py::AuxOnly", ())),
                    set(),
                )
                self.assertEqual(
                    set(g_generic.submod_holders.get("pkg/models.py::Config", ())),
                    set(),
                )

                # SGLang adapter: accepts make_layers / make_pp_layers via submodule_factory_names(),
                # still rejects partial, sorted, stage_facts, builder, ClearedBlock, and Config().
                g_sglang = SnapshotGraph(snap, SGLangAdapter())
                g_sglang.ensure_full_impact_graph()
                self.assertEqual(
                    {
                        h.attr_name
                        for h in g_sglang.submod_holders.get(
                            "pkg/models.py::RealLayer", ()
                        )
                    },
                    {"pp", "by_kw"},
                )
                self.assertEqual(
                    {
                        h.attr_name
                        for h in g_sglang.submod_holders.get(
                            "pkg/models.py::DictBlock", ()
                        )
                    },
                    {"mod_dict", "branch_else"},
                )
                self.assertEqual(
                    set(g_sglang.submod_holders.get("pkg/models.py::ClearedBlock", ())),
                    set(),
                )
                self.assertEqual(
                    {
                        h.attr_name
                        for h in g_sglang.submod_holders.get("pkg/models.py::Block", ())
                    },
                    {"mod_layers", "match_kept"},
                )
                self.assertEqual(
                    set(
                        g_sglang.submod_holders.get("pkg/models.py::StageFactsOnly", ())
                    ),
                    set(),
                )
                self.assertEqual(
                    set(g_sglang.submod_holders.get("pkg/models.py::AuxOnly", ())),
                    set(),
                )
                self.assertEqual(
                    set(g_sglang.submod_holders.get("pkg/models.py::Config", ())),
                    set(),
                )

    def test_resolve_model_cls_positive_reporting_and_generic_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_git_repo(
                repo,
                {
                    "python/sglang/srt/models/demo.py": (
                        "class DemoForCausalLM:\n"
                        "    def forward(self):\n"
                        "        return 1\n"
                        "EntryClass = DemoForCausalLM\n"
                    ),
                    "python/sglang/srt/loader.py": (
                        "from sglang.srt.models.demo import DemoForCausalLM\n"
                        "def load(reg, arch):\n"
                        "    _ = DemoForCausalLM\n"
                        "    return reg.resolve_model_cls(arch)\n"
                    ),
                },
            )
            rep_sglang = analyze_symbol(
                repo,
                "python/sglang/srt/models/demo.py::DemoForCausalLM.forward",
                adapter="sglang",
                cache_path=cache,
            )
            dyn = [u for u in rep_sglang.unresolved if u.kind == "dynamic_dispatch"]
            self.assertEqual(len(dyn), 1)
            self.assertEqual(dyn[0].path, "python/sglang/srt/loader.py")
            self.assertEqual(dyn[0].raw_expr, "reg.resolve_model_cls(arch)")

            rep_generic = analyze_symbol(
                repo,
                "python/sglang/srt/models/demo.py::DemoForCausalLM.forward",
                adapter="generic",
                cache_path=cache,
            )
            self.assertFalse(
                any(u.kind == "dynamic_dispatch" for u in rep_generic.unresolved)
            )

    def test_untyped_loop_var_k_reflection_reports_ambiguous_call(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_git_repo(
                repo,
                {
                    "pkg/service.py": ("class Worker:\n    supports_batch = True\n"),
                    "pkg/inspect_workers.py": (
                        "def check(items):\n"
                        "    return [k for k in items if getattr(k, 'supports_batch', False)]\n"
                    ),
                },
            )
            rep = analyze_symbol(
                repo,
                "pkg/service.py::Worker.supports_batch",
                adapter="generic",
                cache_path=cache,
            )
            self.assertFalse(
                any(x.relation == "reflected_attribute" for x in rep.facts_external)
            )
            self.assertTrue(
                any(
                    u.kind == "ambiguous_call"
                    and u.path == "pkg/inspect_workers.py"
                    and "supports_batch" in u.reason
                    for u in rep.unresolved
                )
            )


class TestStage1bGuardContractAndGenericRepo(unittest.TestCase):
    def test_guard_category_priority_fallback_and_deterministic_unknown_ordering(
        self,
    ) -> None:
        items = [
            GuardChainItem(
                path="pkg/a.py",
                line=10,
                symbol="f",
                kind="if",
                category="other_runtime",
                expr="flag_other",
            ),
            GuardChainItem(
                path="pkg/a.py",
                line=20,
                symbol="f",
                kind="if",
                category="zeta_custom",
                expr="flag_zeta",
            ),
            GuardChainItem(
                path="pkg/a.py",
                line=30,
                symbol="f",
                kind="if",
                category="alpha_custom",
                expr="flag_alpha",
            ),
            GuardChainItem(
                path="pkg/a.py",
                line=40,
                symbol="f",
                kind="if",
                category="lock_concurrency",
                expr="self._lock",
            ),
            GuardChainItem(
                path="pkg/a.py",
                line=50,
                symbol="f",
                kind="if",
                category="env_var",
                expr="os.getenv('X')",
            ),
        ]
        # Fallback without category_priority (e.g. legacy JSON or hand-built ImpactReport)
        lines = _build_guard_chain_lines(
            items, "", show_all=True, verbose=True, category_priority=None
        )
        cats = [ln.split("[", 1)[1].split("/", 1)[0] for ln in lines]
        self.assertEqual(
            cats,
            [
                "lock_concurrency",
                "env_var",
                "alpha_custom",
                "zeta_custom",
                "other_runtime",
            ],
        )

        # SGLang adapter priority includes scheduler_dispatch ahead of env_var and other_runtime
        sgl_prio = SGLangAdapter().guard_category_priority()
        self.assertIn("scheduler_dispatch", sgl_prio)
        self.assertLess(sgl_prio.index("scheduler_dispatch"), sgl_prio.index("env_var"))
        self.assertLess(sgl_prio.index("env_var"), sgl_prio.index("other_runtime"))

        # Reflection kind takes precedence over `_lock` substring; getattr checks receiver, not attr name
        gen = GenericAdapter()
        sgl = SGLangAdapter()
        self.assertEqual(
            gen.classify_guard_category("vars(cls).get('use_lock')", "vars_get"),
            "reflected_attr",
        )
        self.assertEqual(
            gen.classify_guard_category("Model.use_lock = True", "class_attr_decl"),
            "reflected_attr",
        )
        self.assertEqual(
            sgl.classify_guard_category("vars(cls).get('use_lock')", "vars_get"),
            "model_capability",
        )
        self.assertEqual(
            sgl.classify_guard_category("Model.use_lock = True", "class_attr_decl"),
            "model_capability",
        )
        self.assertEqual(
            sgl.classify_guard_category("getattr(obj, 'cls_token', None)", "getattr"),
            "other_runtime",
        )
        self.assertEqual(
            sgl.classify_guard_category(
                "getattr(model_cls, 'supports_x', False)", "getattr"
            ),
            "model_capability",
        )
        self.assertEqual(
            sgl.classify_guard_category(
                "getattr(select(default, model_cls), 'flag', False)", "getattr"
            ),
            "model_capability",
        )

    def test_end_to_end_generic_python_repo_without_sglang_conventions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_git_repo(
                repo,
                {
                    "app/engine.py": (
                        "import os\n"
                        "class BaseWorker:\n"
                        "    supports_stream = False\n"
                        "    def run(self, x):\n"
                        "        return x\n"
                        "class FastWorker(BaseWorker):\n"
                        "    supports_stream = True\n"
                        "    def run(self, x):\n"
                        "        return super().run(x) + 1\n"
                    ),
                    "app/router.py": (
                        "import os\n"
                        "from app.engine import BaseWorker, FastWorker\n"
                        "def dispatch(worker_cls, x):\n"
                        "    if vars(worker_cls).get('supports_stream', False):\n"
                        "        return worker_cls().run(x)\n"
                        "    if os.getenv('ENABLE_FAST'):\n"
                        "        return FastWorker().run(x)\n"
                        "    return BaseWorker().run(x)\n"
                    ),
                    "tests/test_router.py": (
                        "from app.router import dispatch\n"
                        "from app.engine import FastWorker\n"
                        "def test_dispatch():\n"
                        "    assert dispatch(FastWorker, 1) == 2\n"
                    ),
                },
            )
            # Single-symbol impact on generic Python repo
            sym_rep = analyze_symbol(
                repo,
                "app/engine.py::BaseWorker.run",
                adapter="generic",
                cache_path=cache,
            )
            self.assertEqual(sym_rep.repo["adapter"], "generic")
            self.assertEqual(
                sym_rep.repo["guard_category_priority"],
                list(GenericAdapter().guard_category_priority()),
            )
            self.assertTrue(
                any(
                    it.path == "app/router.py" and it.symbol == "dispatch"
                    for it in sym_rep.facts_external
                )
            )
            self.assertIn("app/router.py", sym_rep.to_agent_brief(4096))

            # Modify router.py to exercise diff guard chains under generic adapter
            (repo / "app/router.py").write_text(
                "import os\n"
                "from app.engine import FastWorker\n"
                "def dispatch(worker_cls, x, strict=False):\n"
                "    if vars(worker_cls).get('supports_stream', False):\n"
                "        return worker_cls().run(x)\n"
                "    if os.getenv('ENABLE_FAST'):\n"
                "        return FastWorker().run(x)\n"
                "    return x\n",
                encoding="utf-8",
            )
            diff_rep = analyze_diff(
                repo,
                base="HEAD",
                head=None,
                adapter="generic",
                cache_path=cache,
            )
            self.assertEqual(
                diff_rep.repo["guard_category_priority"],
                list(GenericAdapter().guard_category_priority()),
            )
            cats = {g.category for g in diff_rep.guard_chains}
            self.assertIn("reflected_attr", cats)
            self.assertNotIn("model_capability", cats)
            brief = diff_rep.to_agent_brief(4096)
            self.assertIn("reflected_attr", brief)
            self.assertEqual(diff_rep.to_dict()["repo"]["adapter"], "generic")

            # Generic Focus returns clean adapter_drift when selector provided, zero crash
            foc_rep = analyze_focus(
                repo, adapter="generic", arch="FastWorker", cache_path=cache
            )
            self.assertTrue(any(u.kind == "adapter_drift" for u in foc_rep.unresolved))


if __name__ == "__main__":
    unittest.main()
