"""Contract and regression tests for generic (framework-agnostic) analysis layers."""

from __future__ import annotations

import contextlib
import subprocess
import tempfile
import unittest
from pathlib import Path

from hamlets.adapters.base import GenericAdapter
from hamlets.adapters.sglang.adapter import SGLangAdapter
from hamlets.api import analyze_symbol
from hamlets.core.cache import BlobAstCache
from hamlets.core.graph import SnapshotGraph
from hamlets.core.index import extract_decl_and_tokens
from hamlets.core.snapshot import SourceSnapshot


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
                },
            )
            with contextlib.closing(BlobAstCache(cache)) as ast_cache:
                snap = SourceSnapshot.from_git_rev(repo, "HEAD", ast_cache)
                graph = SnapshotGraph(snap, SGLangAdapter())
                graph.ensure_full_impact_graph()

                self.assertNotIn("OldModel", graph.arch_to_entries)
                self.assertIn("AnnModel", graph.arch_to_entries)
                self.assertNotIn("AugModel", graph.arch_to_entries)
                dyn_paths = {
                    u.path
                    for u in graph.registry_unresolved
                    if u.kind == "dynamic_registry"
                }
                self.assertIn("python/sglang/srt/models/overwritten.py", dyn_paths)
                self.assertIn("python/sglang/srt/models/augmented.py", dyn_paths)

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
                        "class RealLayer:\n    pass\n"
                        "class StageFactsOnly:\n    pass\n"
                        "class Config:\n    pass\n"
                        "class Decoder:\n"
                        "    def __init__(self, items):\n        pass\n"
                        "class Host:\n"
                        "    def __init__(self, items):\n"
                        "        self.decoder = Decoder([Block()])\n"
                        "        blocks = [Block()]\n"
                        "        self.mod_layers = nn.ModuleList(blocks)\n"
                        "        self.job = functools.partial(lambda: Block())\n"
                        "        self.ordered = sorted(items, key=lambda x: Block())\n"
                        "        self.pp = make_layers(\n"
                        "            2,\n"
                        "            lambda idx: RealLayer(),\n"
                        "            stage_facts=lambda idx: StageFactsOnly(),\n"
                        "        )\n"
                        "        self.by_kw = make_pp_layers(decoder_layer_type=RealLayer, cfg=Config())\n"
                    ),
                },
            )
            with contextlib.closing(BlobAstCache(cache)) as ast_cache:
                snap = SourceSnapshot.from_git_rev(repo, "HEAD", ast_cache)

                # Generic adapter: accepts Decoder (ctor) and ModuleList(blocks) (container),
                # rejects partial/sorted/make_layers/stage_facts/Config().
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
                    {"mod_layers"},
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
                    set(g_generic.submod_holders.get("pkg/models.py::Config", ())),
                    set(),
                )

                # SGLang adapter: accepts make_layers / make_pp_layers via submodule_factory_names(),
                # still rejects partial, sorted, stage_facts, and Config().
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
                        for h in g_sglang.submod_holders.get("pkg/models.py::Block", ())
                    },
                    {"mod_layers"},
                )
                self.assertEqual(
                    set(
                        g_sglang.submod_holders.get("pkg/models.py::StageFactsOnly", ())
                    ),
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


if __name__ == "__main__":
    unittest.main()
