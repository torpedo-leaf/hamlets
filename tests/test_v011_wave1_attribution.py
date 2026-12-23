"""Diff evidence must retain its provenance through filtering and sampling."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from hamlets.adapters.base import GenericAdapter
from hamlets.adapters.sglang.adapter import SGLangAdapter
from hamlets.api import analyze_diff, analyze_symbol
from hamlets.core.facts import CallSite
from hamlets.render.common import split_unresolved_by_affinity
from hamlets.schema import GuardChainItem, ImpactReport, UnresolvedItem


class TestDiffAttribution(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo"
        self.repo.mkdir()
        self.cache = self.repo.parent / "cache.sqlite"
        self.git("init", "-q")
        self.git("config", "user.name", "Hamlets Test")
        self.git("config", "user.email", "test@hamlets.invalid")

    def git(self, *args: str) -> None:
        subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True)

    def write(self, path: str, content: str) -> None:
        file = self.repo / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")

    def baseline(self) -> None:
        self.git("add", ".")
        self.git("commit", "-qm", "fixture")

    def diff(self, *prefixes: str) -> ImpactReport:
        return analyze_diff(
            self.repo, adapter="generic", cache_path=self.cache, path_prefixes=prefixes
        )

    def test_sole_cross_directory_caller_stays_primary(self) -> None:
        self.write("models/runner.py", "class Runner:\n    def replay(self): pass\n")
        self.write("other/graph.py", "def run(r): r.replay()\n")
        report = analyze_symbol(
            self.repo,
            "models/runner.py::Runner.replay",
            adapter="generic",
            cache_path=self.cache,
        )
        for brief in (report.to_summary(), report.to_agent_brief(1024)):
            self.assertIn("[Unresolved Boundaries] (1)", brief)
            self.assertIn("graph.py:1", brief)
            self.assertNotIn("[Other unresolved", brief)

    def test_quiet_target_counts_dynamic_table_dispatch(self) -> None:
        self.write("runner.py", "class Runner:\n    def replay(self): return 1\n")
        self.write(
            "client.py",
            "from collections import defaultdict\nfrom runner import Runner\n"
            "registry = defaultdict(lambda: Runner)\ndef run(k): return registry[k]()\n",
        )
        self.baseline()
        self.write("runner.py", "class Runner:\n    def replay(self): return 2\n")
        brief = self.diff().to_agent_brief()
        self.assertIn("[dynamic_dispatch]", brief)
        self.assertIn("0 resolved external callers (1 unresolved)", brief)

    def test_same_site_is_local_to_only_one_of_two_modified_targets(self) -> None:
        east = "class East:\n    def finish(self): return 1\n"
        west = (
            "class West:\n    def finish(self): return 1\n"
            "def caller(x):\n    x.finish()\n    x.finish()\n"
        )
        self.write("east/task.py", east)
        self.write("west/job.py", west)
        self.write("east/client.py", "def end(y): y.finish()\n")
        self.baseline()
        self.write("east/task.py", east.replace("return 1", "return 2"))
        self.write("west/job.py", west.replace("return 1", "return 2"))
        report = self.diff()
        gaps = report.to_dict()["unresolved"]
        self.assertEqual(
            {
                (g["target_symbol"], g["count"])
                for g in gaps
                if g["path"] == "west/job.py"
            },
            {("east/task.py::East.finish", 2), ("west/job.py::West.finish", 2)},
        )
        brief = report.to_agent_brief(show_all=True)
        primary, other = brief.split("== Other Unresolved Same-Name Calls")
        for target, local, remote in (
            ("East.finish", "east/client.py", "west/job.py"),
            ("West.finish", "west/job.py", "east/client.py"),
        ):
            self.assertTrue(
                any(target in s and local in s for s in primary.splitlines())
            )
            self.assertTrue(
                any(target in s and remote in s for s in other.splitlines())
            )
        self.assertEqual(brief.count("0 resolved external callers (3 unresolved)"), 2)
        self.assertNotIn("0 external callers", brief)

    def test_getattr_limits_declarations_to_each_receiver_and_mro(self) -> None:
        self.write(
            "typeset.py",
            "class Parent:\n    ready = True\nclass Left(Parent): pass\n"
            "class Right:\n    ready = False\nclass Decoy:\n    ready = False\n"
            "class Fallback:\n    flag = True\n    marker = True\n",
        )
        for name, path in (
            ("Fake", "test/test_fake.py"),
            ("Isolated", "python/sglang/multimodal_gen/other.py"),
        ):
            self.write(path, f"class {name}:\n    flag = True\n    marker = True\n")
        self.baseline()
        self.write(
            "probe.py",
            "from typeset import Left, Right\n"
            "def first(obj: Left): return getattr(obj, 'ready')\n"
            "def second(obj: Right): return getattr(obj, 'ready')\n"
            "def check(model, cls): return getattr(model, 'flag') and vars(cls).get('marker')\n",
        )
        report = analyze_diff(self.repo, adapter="sglang", cache_path=self.cache)
        self.assertEqual(
            {
                (g.symbol, g.inheriting)
                for g in report.guard_chains
                if g.kind == "class_attr_decl"
            },
            {
                ("Parent.ready", True),
                ("Right.ready", True),
                ("Fallback.flag", True),
                ("Fallback.marker", False),
            },
        )

    def test_covariant_getattr_open_bases_and_exact_vars(self) -> None:
        self.write(
            "models.py",
            "from typing import Protocol\nfrom vendor import External\n"
            "class BaseModel: pass\nclass Intermediate(BaseModel): pass\n"
            "class Qwen3(Intermediate): supports_pp = True\n"
            "class Llama(BaseModel): supports_pp = False\n"
            "class P(Protocol): pass\nclass Open(External): pass\n"
            "class Other:\n    supports_pp = True\n    structural = True\n    vendor_flag = True\n"
            "class Root: ready = False\nclass C1(Root): ready = True\n"
            "class Child(C1): ready = False\n"
            + "".join(f"class Extra{i}: ready = False\n" for i in range(20)),
        )
        self.baseline()
        source = (self.repo / "models.py").read_text()
        self.write(
            "models.py",
            source.replace(
                "class BaseModel: pass",
                "class BaseModel:\n    def check(self): return getattr(self, 'supports_pp', False)",
            )
            + "def probe(p: P, ext: Open):\n"
            "    return vars(C1).get('ready') and getattr(p, 'structural') and getattr(ext, 'vendor_flag')\n",
        )
        self.assertEqual(
            {
                (g.symbol, g.inheriting)
                for g in self.diff().guard_chains
                if g.kind == "class_attr_decl"
            },
            {
                ("Qwen3.supports_pp", True),
                ("Llama.supports_pp", True),
                ("Other.structural", True),
                ("Other.vendor_flag", True),
                ("C1.ready", False),
            },
        )

    def test_flag_writers_are_not_dependency_injection_or_substring_hits(self) -> None:
        original = (
            "class Task:\n    id = 1\n"
            "    def check(self):\n        if self.valid: return 1\n"
            "        if Task.id: return 2\n"
        )
        self.write("task.py", original)
        self.baseline()
        self.write("task.py", original.replace("id = 1", "id = 2"))
        self.write(
            "worker.py",
            "class Worker:\n"
            "    def __init__(self, scheduler, token_to_kv_pool_allocator, n, x):\n"
            "        self.scheduler = scheduler\n"
            "        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator\n"
            "        self.flag = True\n        self.cold = not x\n"
            "        self.ready = n > 0\n        self.both = x and n\n"
            "        self.enabled = self.check()\n"
            "        self.configured = server_args.enable_dp_attention\n"
            "        self.choice = True if x else False\n"
            "        self.allocator = SomeClass(x)\n"
            f"        self.long = x and {'n' * 130}\n"
            f"        self.compare = n != {'n' * 130}\n"
            "    def run(self):\n"
            "        if self.long and self.compare and self.choice and self.configured and self.allocator: return 0\n"
            "        if self.scheduler and self.token_to_kv_pool_allocator: return 1\n"
            "        if self.flag and self.ready and self.cold and self.both and self.enabled: return 2\n",
        )
        guards = self.diff().guard_chains
        self.assertEqual({g.expr for g in guards if g.path == "task.py"}, {"Task.id"})
        self.assertEqual(
            {g.expr.split(" = ")[0] for g in guards if g.kind == "attr_write_link"},
            {
                "self.flag",
                "self.ready",
                "self.cold",
                "self.both",
                "self.enabled",
                "self.long",
                "self.compare",
                "self.choice",
                "self.configured",
            },
        )

    def test_migrations_require_direct_references(self) -> None:
        self.write(
            "old.py",
            "def gone(): return 1\nclass Owner:\n    marker = True\n"
            "    def __init__(self): pass\n    def old(self): pass\n",
        )
        self.write("direct.py", "from old import gone\ndef first(): return gone()\n")
        self.write(
            "second.py", "from direct import first\ndef second(): return first()\n"
        )
        self.write("factory.py", "from old import Owner\ndef make(): return Owner()\n")
        self.write("use.py", "from old import Owner\ndef call(x: Owner): x.old()\n")
        self.baseline()
        self.write("old.py", "class Owner: pass\n")
        migrations = self.diff().migrations
        self.assertEqual(
            {(m.old_symbol, m.caller_path, m.state) for m in migrations},
            {
                ("old.py::gone", "direct.py", "stale_reference"),
                ("old.py::Owner.__init__", "factory.py", "stale_reference"),
                ("old.py::Owner.old", "use.py", "stale_reference"),
            },
        )

    def test_path_slice_skips_base_graph_but_keeps_cross_path_move_and_rename(
        self,
    ) -> None:
        self.write("old/api.py", "def moved(): return 1\n")
        self.write("outside/extra.py", "def dropped(): pass\n")
        self.write("other/keep.py", "def keep(): return 1\n")
        client = "from old.api import moved\n\ndef caller():\n    result = moved()\n    return result\n"
        self.write("clients/use.py", client)
        self.baseline()
        (self.repo / "old/api.py").unlink()
        (self.repo / "outside/extra.py").unlink()
        self.write("new/dest.py", "def moved(): return 2\n")
        self.write("other/keep.py", "def keep(): return 2\n")
        self.git("mv", "clients/use.py", "clients/renamed.py")
        self.write("clients/renamed.py", client.replace("old.api", "new.dest"))
        kept = self.diff("other")
        self.assertEqual([t.symbol for t in kept.targets], ["other/keep.py::keep"])
        self.assertEqual(kept.stats["base_phase1_ms"], 0.0)
        self.assertEqual(kept.migrations, [])
        moved = self.diff("old")
        self.assertEqual(
            {(m.new_symbol, m.caller_path, m.state) for m in moved.migrations},
            {("new/dest.py::moved", "clients/renamed.py", "migrated_direct")},
        )

    def test_removed_schema_metadata_and_fields_are_attributed_separately(self) -> None:
        header = (
            "from dataclasses import dataclass, InitVar\nfrom typing import ClassVar\n"
            "@dataclass\nclass Req:\n    kept: int = 0\n"
        )
        self.write(
            "req.py",
            header
            + "    old: int = 1\n    cv: ClassVar[int] = 2\n    iv: InitVar[int] = 3\n"
            "    now_plain: ClassVar[int] = 4\n    also_plain: InitVar[int] = 5\n",
        )
        self.write(
            "tests/test_req.py",
            "from req import Req\nfrom dataclasses import fields as get_type_hints_list, asdict, astuple\n"
            "from typing import get_type_hints as hints\n"
            "def test_fields(): get_type_hints_list(Req)\n"
            "def test_dict(r: Req): asdict(r)\n"
            "def test_tuple(r: Req): astuple(r)\n"
            "def test_slots(): return Req.__struct_fields__\n"
            "def test_names(): return Req._fields\n"
            "def test_types(): hints(Req)\n"
            "def test_annotations(): return Req.__annotations__\n"
            "def test_dataclass(): return Req.__dataclass_fields__\n",
        )
        self.baseline()
        self.write("req.py", header + "    now_plain = 4\n    also_plain = 5\n")
        hits = {
            t.symbol: set(t.target_symbols)
            for t in self.diff().tests_direct
            if t.relation == "schema_reflection"
        }
        for name in ("fields", "dict", "tuple", "slots", "names"):
            self.assertEqual(hits[f"test_{name}"], {"req.py::Req.old"})
        for name in ("types", "annotations", "dataclass"):
            self.assertEqual(
                hits[f"test_{name}"],
                {
                    f"req.py::Req.{a}"
                    for a in ("old", "cv", "iv", "now_plain", "also_plain")
                },
            )

    def test_same_line_direct_and_distinct_schema_hits_survive_diff_union(self) -> None:
        src = (
            "from dataclasses import dataclass\nfrom typing import ClassVar\n"
            "@dataclass\nclass M:\n    a: int = 1\n    b: ClassVar[int] = 1\n"
            "def changed(): return 1\n"
        )
        self.write("m.py", src)
        self.write(
            "test/test_m.py",
            "from dataclasses import fields\nfrom typing import get_type_hints\n"
            "from m import changed, M\n"
            "def test_both(): changed(); fields(M)\n"
            "def test_apis(): fields(M); get_type_hints(M)\n",
        )
        self.baseline()
        self.write("m.py", src.replace("1", "2"))
        hits = self.diff().tests_direct
        self.assertEqual(
            {t.relation for t in hits if t.symbol == "test_both"},
            {"direct_call", "schema_reflection"},
        )
        apis = [t for t in hits if t.symbol == "test_apis"]
        self.assertEqual(len(apis), 2)
        self.assertTrue(
            any(
                "`fields(" in t.detail and t.target_symbols == ("m.py::M.a",)
                for t in apis
            )
        )
        self.assertTrue(
            any(
                "`get_type_hints(" in t.detail and "m.py::M.b" in t.target_symbols
                for t in apis
            )
        )

    def test_homonymous_hubs_and_primary_samples(self) -> None:
        src = "class Hub:\n    def run(self): return _inner()\ndef _inner(): return 1\n"
        for side in ("east", "west"):
            self.write(f"{side}/bridge.py", src)
            test = f"from {side}.bridge import Hub\ndef test_run(): Hub().run()\n"
            self.write(f"test/test_{side}.py", test)
            for i in range(6):
                self.write(f"python/sglang/multimodal_gen/test_{side}_{i}.py", test)
        self.baseline()
        for side in ("east", "west"):
            self.write(f"{side}/bridge.py", src.replace("return 1", "return 2"))
        report = analyze_diff(self.repo, adapter="sglang", cache_path=self.cache)
        groups = {g["hub"]: g for g in report.tests_indirect_grouped}
        self.assertEqual(set(groups), {"east.bridge.Hub", "west.bridge.Hub"})
        for side in ("east", "west"):
            group = groups[f"{side}.bridge.Hub"]
            self.assertEqual(group["count"], 7)
            self.assertEqual(group["samples"][0], f"test/test_{side}.py")
            self.assertEqual(group["subsystems"], {"test": 1, "multimodal_gen_test": 6})

    def test_hub_union_excludes_direct_and_added_before_sampling(self) -> None:
        original = (
            "class Hub:\n    def run(self): return _one() + _two()\n"
            "def _one(): return 1\ndef _two(): return 1\n"
        )
        self.write("bridge.py", original)
        self.write("other.py", "def direct(): return 1\n")
        indirect = "from bridge import Hub\ndef test_run(): Hub().run()\n"
        for i in range(10):
            self.write(f"test/test_{i}.py", indirect)
        self.write("test/test_00.py", indirect + "from other import direct\ndirect()\n")
        self.baseline()
        self.write("bridge.py", original.replace("return 1", "return 2"))
        for i in range(5):
            self.write(f"test/test_0_added_{i}.py", indirect)
        symbol = analyze_symbol(
            self.repo, "bridge.py::_one", adapter="generic", cache_path=self.cache
        )
        self.assertIn("0 direct hits / 0 direct files", symbol.to_agent_brief())
        group = symbol.to_dict()["tests"]["indirect_existing_grouped"][0]
        self.assertEqual(
            set(symbol.tests_indirect_grouped[0]),
            {"hub", "count", "samples", "subsystems"},
        )
        self.assertEqual(set(group), {"hub", "count", "samples", "subsystems"})
        self.assertEqual(group["count"], 16)
        self.assertEqual(len(group["samples"]), 5)
        report = self.diff()
        self.assertIn("0 direct hits / 0 direct files", report.to_summary())
        self.assertIn("Added in diff", report.to_summary())
        self.write("other.py", "def direct(): return 2\n")
        merged = self.diff()
        self.assertEqual({t.path for t in merged.tests_direct}, {"test/test_00.py"})
        self.assertEqual(
            merged.tests_indirect_grouped,
            [
                {
                    "hub": "bridge.Hub",
                    "count": 10,
                    "subsystems": {"test": 10},
                    "samples": [f"test/test_{i}.py" for i in range(5)],
                }
            ],
        )
        self.assertIn("10 candidate test files", merged.to_agent_brief())

    def test_cross_extension_renames_include_python_endpoints(self) -> None:
        self.write("lib.py", "def gone(): return 1\n")
        self.write("client.py", "from lib import gone\ngone()\n")
        self.write("new.txt", "def fresh(): return 2\n")
        self.baseline()
        self.git("mv", "lib.py", "lib.txt")
        deleted = self.diff()
        self.assertEqual(deleted.stats["non_py_files_skipped"], 1)
        self.assertIn(
            ("lib.py::gone", "deleted"),
            {(t.symbol, t.change_kind) for t in deleted.targets},
        )
        self.assertIn("lib.py::gone", {m.old_symbol for m in deleted.migrations})
        self.git("mv", "new.txt", "new.py")
        both = self.diff()
        self.assertEqual(both.stats["non_py_files_skipped"], 2)
        self.assertIn(
            ("new.py::fresh", "added"),
            {(t.symbol, t.change_kind) for t in both.targets},
        )

    def test_non_python_skips_include_renames_and_untracked_files(self) -> None:
        self.write("api.py", "def f(): pass\n")
        self.write("old.txt", "rename me\n")
        self.write("config.toml", "x = 1\n")
        self.baseline()
        self.write("api.py", "def f(): return 1\n")
        self.assertNotIn("non-Python", self.diff().to_agent_brief())
        self.git("mv", "old.txt", "new.txt")
        self.write("config.toml", "x = 2\n")
        self.write("extra.txt", "untracked\n")
        report = self.diff()
        self.assertEqual(report.query["changed_py_files"], 1)
        self.assertEqual(report.stats["non_py_files_skipped"], 3)
        self.assertIn(
            "3 non-Python files skipped", report.to_agent_brief().splitlines()[1]
        )


class TestProjection(unittest.TestCase):
    def test_stdlib_receivers_only_demoted_when_competing(self) -> None:
        def gap(path: str, *receivers: str) -> UnresolvedItem:
            return UnresolvedItem(
                "ambiguous_call",
                path,
                1,
                "unknown",
                call_sites=tuple(
                    CallSite(1, i, f"{r}.connect", (), ())
                    for i, r in enumerate(receivers)
                ),
                target_symbol="db/client.py::Client.connect",
            )

        std = gap("db/io.py", "sqlite3", "socket")
        mixed = gap("db/local.py", "socket", "client")
        nested = gap("db/other.py", "obj.socket")
        self.assertEqual(split_unresolved_by_affinity([std], set()), ([std], []))
        report = ImpactReport(unresolved=[std, mixed, nested])
        primary, other = split_unresolved_by_affinity(report.unresolved, set())
        self.assertEqual(primary, [mixed, nested])
        self.assertEqual(other, [std])
        self.assertIn("sqlite3.connect", report.to_json())

    def test_symbol_guard_header_and_actual_sample_counts(self) -> None:
        guards = [GuardChainItem("a.py", i, "run", "if", f"ok_{i}") for i in range(19)]
        report = ImpactReport(query={"mode": "symbol"}, guard_chains=guards)
        for text in (report.to_summary(), report.to_agent_brief()):
            self.assertIn("Checks] (12/19)", text)
            self.assertEqual(text.count("[other_runtime/if]"), 12)
            self.assertIn("Sampled (guard 12/19)", text)
        limited = report.to_agent_brief(768)
        self.assertIn("Checks] (19 total)", limited)
        self.assertIn(
            f"Sampled guard {limited.count('[other_runtime/if]')}/19", limited
        )
        self.assertEqual(
            report.to_summary(show_all=True).count("[other_runtime/if]"), 19
        )

    def test_legacy_unattributed_calls_keep_query_affinity(self) -> None:
        calls = [
            UnresolvedItem(
                "ambiguous_call",
                path,
                1,
                "unknown",
                call_sites=(CallSite(1, 0, "x.finish", (), ()),),
            )
            for path in ("pkg/local.py", "noise/remote.py")
        ]
        primary, other = split_unresolved_by_affinity(calls, {"pkg/base.py"})
        self.assertEqual((primary, other), (calls[:1], calls[1:]))

    def test_guard_priority_and_honest_sampling_with_and_without_budget(self) -> None:
        controls = [
            "if",
            "early_return_neg",
            "return_bool",
            "with_lock",
            "vars_get",
            "attr_write_link",
            "getattr",
        ]
        guards = [
            GuardChainItem(
                "a.py", i, f"C{i}.ready", "class_attr_decl", f"C{i}.ready = True"
            )
            for i in range(1, 14)
        ]
        report = ImpactReport(query={"mode": "diff"}, guard_chains=guards)
        default = report.to_agent_brief()
        self.assertIn("Checks (3/13)", default)
        self.assertIn("Sampled (guard 3/13)", default)
        guards.extend(
            GuardChainItem("b.py", i, "run", k, k) for i, k in enumerate(controls, 1)
        )
        guards.append(GuardChainItem("a.py", 14, "run", "ifexp", "fallback"))
        text = report.to_summary()
        for kind in controls:
            self.assertLess(text.index(f"/{kind}]"), text.index("/ifexp]"))
            self.assertLess(text.index(f"/{kind}]"), text.index("/class_attr_decl]"))
        guards.extend(
            GuardChainItem("c.py", i, "run", "if", f"ok_{i}") for i in range(20)
        )
        brief = report.to_agent_brief()
        self.assertIn(f"Sampled (guard 12/{len(guards)})", brief)
        self.assertEqual(brief.count("[other_runtime/"), 12)
        full = report.to_agent_brief(show_all=True)
        self.assertEqual(full.count("[other_runtime/"), len(guards))
        self.assertNotIn("Sampled", full)
        limited = report.to_agent_brief(768)
        self.assertLessEqual(len(limited.encode()), 768)
        shown = limited.count("[other_runtime/")
        self.assertIn(f"Sampled guard {shown}/{len(guards)}", limited)

    def test_context_dimensions_do_not_annotate_unrelated_guards(self) -> None:
        adapter = SGLangAdapter()
        ctx = {
            "arch": "Demo",
            "role": "decode",
            "pp_size": "2",
            "spec": "drafted",
            "attn_backend": "fast",
        }
        for adp in (GenericAdapter(), adapter):
            self.assertEqual(
                adp.evaluate_guard_context("self.role_id", "other_runtime", ctx), ""
            )
            self.assertEqual(
                adp.evaluate_guard_context("self.attn_backend", "other_runtime", ctx),
                "unconfirmed_input",
            )
        for expr, expected in (
            ("disaggregation_mode == Mode.DECODE", "known_match"),
            ("disaggregation_mode == Mode.PREFILL", "other_context"),
            ("self.pp_size > 1", "known_match"),
            ("speculative == 'drafted'", "unconfirmed_input"),
            ("req.session_id", "unconfirmed_runtime"),
            ("Demo.supports_feature", "known_match"),
        ):
            category = adapter.classify_guard_category(expr)
            self.assertEqual(
                adapter.evaluate_guard_context(expr, category, ctx), expected
            )
