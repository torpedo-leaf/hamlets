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
            "    def run(self):\n"
            "        if self.scheduler and self.token_to_kv_pool_allocator: return 1\n"
            "        if self.flag and self.ready and self.cold and self.both and self.enabled: return 2\n",
        )
        guards = self.diff().guard_chains
        self.assertEqual({g.expr for g in guards if g.path == "task.py"}, {"Task.id"})
        self.assertEqual(
            {g.expr.split(" = ")[0] for g in guards if g.kind == "attr_write_link"},
            {"self.flag", "self.ready", "self.cold", "self.both", "self.enabled"},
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
