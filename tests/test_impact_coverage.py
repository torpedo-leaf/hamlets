"""Cross-file construction evidence for method impact."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from hamlets.api import analyze_diff, analyze_symbol


class TestImpactCoverage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "src"
        self.repo.mkdir()
        self.opts = dict(adapter="generic", cache_path=Path(tmp.name) / "cache.db")
        self.write(
            "runner.py",
            """class Runner:
    def replay(self): return 1
    def run(self): return self.replay()
class Other:
    def replay(self): return 2
""",
        )

    def write(self, path, src):
        (self.repo / path).write_text(src, encoding="utf-8")

    def commit_base(self):
        for args in (
            ("init", "-q"),
            ("add", "."),
            (
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.invalid",
                "commit",
                "-qm",
                "base",
            ),
        ):
            subprocess.run(["git", *args], cwd=self.repo, check=True)

    def query(self, exhaustive=False):
        return analyze_symbol(
            self.repo, "runner.py::Runner.replay", exhaustive=exhaustive, **self.opts
        )

    def test_cross_file_constructors_are_not_a_prefix(self):
        expected = set()
        for i in range(7):
            path = f"client{i}.py"
            self.write(
                path,
                f"from runner import Runner\nclass Client{i}:\n    def __init__(self): self.r = Runner()\n",
            )
            expected.add(path)
        for exhaustive in (False, True):
            with self.subTest(exhaustive=exhaustive):
                report = self.query(exhaustive)
                hits = [
                    f.path for f in report.facts_external if f.relation == "constructs"
                ]
                self.assertCountEqual(hits, expected)
                self.assertIn("client6.py:3", report.to_summary())
                brief = report.to_agent_brief(600)
                self.assertLessEqual(len(brief.encode()), 600)
                self.assertIn("Runner.run", brief)
                self.assertNotIn("active ", brief)
                shown = brief.count("[constructs]")
                self.assertTrue(0 < shown < len(expected))
                self.assertIn(f"related {shown}/7", brief)
                self.assertIn("--format json", brief)
                for limit in (1, 17, 90, 512, 2048):
                    self.assertLessEqual(
                        len(report.to_agent_brief(limit).encode()), limit
                    )

    def test_class_body_and_frequent_method_calls(self):
        self.write(
            "owner.py",
            "from runner import Runner as Factory\nclass Client:\n    shared = Factory()\n",
        )
        self.write(
            "other.py",
            "from runner import Other as Factory\nclass Client:\n    shared = Factory()\n",
        )
        self.write(
            "test_fake.py",
            "from runner import Runner\nclass Fake:\n    shared = Runner()\n",
        )
        self.write(
            "calls.py",
            "from runner import Runner\ndef f(r: Runner):\n" + "    r.replay()\n" * 3,
        )
        report = self.query()
        self.assertEqual(
            sum(
                x.relation == "calls" and x.path == "calls.py"
                for x in report.facts_external
            ),
            3,
        )
        self.assertEqual(
            [
                (x.path, x.line)
                for x in report.facts_external
                if x.relation == "constructs"
            ],
            [("owner.py", 3)],
        )

    def test_dispatch_is_a_local_gap_not_a_call(self):
        self.write(
            "client.py",
            """from collections import defaultdict
from runner import Runner as Default, Other
table = defaultdict(lambda: Default)
table["npu"] = Other
unrelated = defaultdict(lambda: Other)
class Client:
    def __init__(self, device):
        self.a = table[device](self)
        self.b = unrelated[device](self)
""",
        )
        for exhaustive in (False, True):
            with self.subTest(exhaustive=exhaustive):
                report = self.query(exhaustive)
                gaps = json.loads(report.to_json())["unresolved"]
                self.assertEqual(
                    [(g["kind"], g["path"], g["line"]) for g in gaps],
                    [("dynamic_dispatch", "client.py", 8)],
                )
                self.assertIn("table[device]", gaps[0]["raw_expr"])
                self.assertIn("Runner", gaps[0]["reason"])
                self.assertFalse(
                    any(f.path == "client.py" for f in report.facts_external)
                )
                self.assertIn("client.py:8", report.to_summary())
                self.assertIn("client.py:8", report.to_agent_brief(3072))

    def test_table_shadowing_and_unrelated_consumers(self):
        self.write(
            "client.py",
            """from runner import Runner, Other
backends = {"cuda": Runner, "npu": Other}
def build(key):
    return backends[key]()
def plugin(backends, key):
    return backends[key]()
def local(key):
    backends = {"cpu": Other}
    return backends[key]()
""",
        )
        self.write(
            "unrelated.py",
            "from runner import Other\nbackends = {'cuda': Other}\nx = backends[device]()\n",
        )
        report = self.query()
        self.assertEqual(
            [(u.path, u.line) for u in report.unresolved], [("client.py", 4)]
        )
        self.assertFalse(report.facts_current_context)
        self.assertFalse(any(x.path == "client.py" for x in report.facts_external))

    def test_same_name_receiver_is_not_a_constructor(self):
        self.write(
            "client.py",
            """from runner import Runner
def f(Runner):
    return Runner()
def g():
    return plugin().Runner()
class Client:
    Runner = object
    shared = Runner()
""",
        )
        self.assertFalse(
            any(x.path == "client.py" for x in self.query().facts_external)
        )

    def test_diff_separates_direct_construction_from_platform_choices(self):
        self.write(
            "client.py",
            """from collections import defaultdict
from runner import Runner, Other
table = defaultdict(lambda: Other)
table["cuda"] = Runner
class Client:
    def __init__(self, device):
        self.a = table[device](self)
        self.b = Runner()
""",
        )
        self.commit_base()
        src = (self.repo / "runner.py").read_text()
        self.write("runner.py", src.replace("return 1", "return 3"))
        report = analyze_diff(self.repo, **self.opts)
        self.assertEqual(
            [
                (f.relation, f.line)
                for f in report.facts_external
                if f.path == "client.py"
            ],
            [("constructs", 8)],
        )
        self.assertEqual(
            [(u.kind, u.line) for u in report.unresolved], [("dynamic_dispatch", 7)]
        )
        self.assertIn("client.py:7", report.to_agent_brief(4096))

    def test_call_sites_survive_aggregation_without_binding_the_receiver(self):
        self.write(
            "runner.py",
            """class Runner:
    def replay(self, data, x=None): pass
    def run(self, data, x): self.replay(data, x=x)
class Other:
    def replay(self, data): pass
""",
        )
        self.write(
            "graph.py",
            """from runner import Other
def f(obj, data, x, alternate):
    obj.replay(data)
    obj.replay(data, x=x)
    obj.replay(data if alternate else data[:1], x=x)
    unrelated = Other()
    unrelated.replay(data)
""",
        )
        for mode in (False, True):
            with self.subTest(exhaustive=mode):
                report = self.query(mode)
                self.assertFalse(
                    any(f.path == "graph.py" for f in report.facts_external)
                )
                (gap,) = json.loads(report.to_json())["unresolved"]
                self.assertEqual(
                    (gap["kind"], gap["path"], gap["line"], gap["count"]),
                    ("ambiguous_call", "graph.py", 3, 3),
                )
                sites = gap["call_sites"]
                self.assertEqual([s["line"] for s in sites], [3, 4, 5])
                self.assertEqual(
                    [s["keywords"] for s in sites], [[], [["x", "x"]], [["x", "x"]]]
                )
                self.assertEqual(sites[2]["args"], ["data if alternate else data[:1]"])
                for text in (report.to_summary(), report.to_agent_brief()):
                    self.assertIn("receiver unresolved", text)
                    self.assertIn("obj.replay", text)
                    self.assertIn("L3: 1 pos, no keywords", text)
                    self.assertIn("L4,5: 1 pos, x=x", text)
                    self.assertNotIn("omits", text)
                    self.assertIn("self.replay", text)
                    self.assertIn("x=x", text.split("Unresolved Boundaries")[0])

    def test_same_line_and_unpacking_are_syntax_not_argument_binding(self):
        self.write(
            "client.py",
            """def use(r, xs, kw):
    r.replay(*xs); r.replay(**kw)
""",
        )
        report = self.query()
        (u,) = report.unresolved
        self.assertEqual(u.count, 2)
        self.assertEqual(
            [(s.line, s.col_offset) for s in u.call_sites], [(2, 4), (2, 19)]
        )
        self.assertEqual(u.call_sites[0].args, ("*xs",))
        self.assertEqual(u.call_sites[1].keywords, ((None, "kw"),))
        text = report.to_agent_brief()
        self.assertIn("*xs", text)
        self.assertIn("**kw", text)
        self.assertNotIn("omits", text)

    def test_same_line_calls_share_one_edge_but_keep_separate_arguments(self):
        self.write(
            "runner.py",
            """class Runner:
    def replay(self, x=None): pass
    def f(self, x):
        self.replay(); self.replay(x=x)
""",
        )
        report = self.query()
        (fact,) = report.facts_external
        self.assertEqual((fact.relation, fact.line), ("calls", 4))
        self.assertEqual(
            [site.keywords for site in fact.call_sites], [(), (("x", "x"),)]
        )
        self.assertEqual(
            len(json.loads(report.to_json())["facts"]["external_impact"]), 1
        )
        self.assertIn("L4:23: 0 pos, x=x", report.to_agent_brief())

    def test_many_matches_fold_with_a_count_and_preserve_a_late_difference(self):
        self.write(
            "client.py",
            "def use(r, x):\n" + "    r.replay()\n" * 100 + "    r.replay(x=x)\n",
        )
        report = self.query()
        (gap,) = report.unresolved
        self.assertEqual(gap.count, 101)
        self.assertEqual(len(gap.call_sites), 101)
        brief = report.to_agent_brief()
        self.assertIn("L102: 0 pos, x=x", brief)
        self.assertIn("+96 sites in JSON", brief)
        for size in (256, 512, 1024, 4096):
            self.assertLessEqual(len(report.to_agent_brief(size).encode()), size)

    def test_diff_preserves_distinct_methods_on_the_same_line(self):
        src = """class Runner:
    def replay(self, *args): pass
    def step(self, *args): pass
"""
        self.write("runner.py", src)
        self.write(
            "client.py",
            """from runner import Runner
def use(r: Runner, other, x):
    r.replay(x)
    other.replay(x); other.step(x=x)
""",
        )
        self.commit_base()
        self.write("runner.py", src.replace("*args", "x=None"))
        report = analyze_diff(self.repo, **self.opts)
        self.assertEqual(
            {u.call_sites[0].callee for u in report.unresolved},
            {"other.replay", "other.step"},
        )
        text = report.to_agent_brief()
        self.assertIn("other.replay", text)
        self.assertIn("other.step", text)
        self.assertNotIn("omits", text)

    def test_forwarded_names_do_not_crowd_out_the_last_keyword(self):
        self.write(
            "client.py",
            """def use(r):
    r.replay(graph_key=graph_key, x_3d=x_3d, position_embeddings=position_embeddings,
             rotary_pos_emb_cos=rotary_pos_emb_cos, rotary_pos_emb_sin=rotary_pos_emb_sin,
             output_indices=output_indices)
""",
        )
        report = self.query()
        brief = report.to_agent_brief()
        self.assertIn("output_indices", brief)
        self.assertIn("position_embeddings", brief)
        self.assertNotIn("position_embeddings=position_embeddings", brief)
        (gap,) = report.unresolved
        self.assertEqual(
            gap.call_sites[0].keywords[-1], ("output_indices", "output_indices")
        )

    def test_added_parameter_may_be_supplied_by_position_or_unpacking(self):
        self.write("lib.py", "def compute(a): return a\n")
        self.write(
            "consumer.py",
            """from lib import compute
def use(xs):
    compute(1, 2)
    compute(*xs)
    compute(a=1)
""",
        )
        self.commit_base()
        self.write("lib.py", "def compute(a, b=None): return a\n")
        text = analyze_diff(self.repo, **self.opts).to_agent_brief()
        for n in (3, 4, 5):
            with self.subTest(line=n):
                row = next(
                    row for row in text.splitlines() if f"consumer.py:{n}" in row
                )
                self.assertEqual("omits" in row, n == 5)

    def test_method_dispatch_precedes_owner_construction_and_test_references(self):
        self.write(
            "runner.py",
            """class Runner:
    def replay(self): pass
    def run(self): self.replay()
class Inherited(Runner): pass
class Independent(Runner):
    def replay(self): pass
def invoke(obj):
    obj.replay()
""",
        )
        self.write("factory.py", "from runner import Runner\ninstance = Runner()\n")
        self.write(
            "test_runner.py",
            "from runner import Runner\ndef test_run(): Runner().run()\n",
        )
        report = self.query()
        raw = report.to_json()
        for text in (report.to_summary(), report.to_agent_brief()):
            with self.subTest(header=text.splitlines()[0]):
                self.assertLess(text.index("Runner.run"), text.index("Inherited"))
                self.assertLess(
                    text.index("Inherited"), text.index("Independent.replay")
                )
                self.assertLess(
                    text.index("Independent.replay"), text.index("obj.replay")
                )
                self.assertLess(text.index("obj.replay"), text.index("factory.py:2"))
                self.assertLess(
                    text.index("factory.py:2"), text.index("test_runner.py")
                )
                self.assertIn("Owner construction", text)
        self.assertEqual(raw, report.to_json())

    def test_construction_stays_direct_for_init_even_in_a_mixed_diff(self):
        src = """class Runner:
    def __init__(self): self.state = 1
    def replay(self): return 1
"""
        self.write("runner.py", src)
        self.write("factory.py", "from runner import Runner\ninstance = Runner()\n")
        self.commit_base()
        self.write("runner.py", src.replace("1", "2"))
        direct = analyze_symbol(self.repo, "runner.py::Runner.__init__", **self.opts)
        for text in (direct.to_summary(), direct.to_agent_brief()):
            self.assertIn("factory.py:2", text)
            self.assertNotIn("Owner construction", text)
        report = analyze_diff(self.repo, **self.opts)
        self.assertEqual(
            {x.hops for x in report.facts_external if x.relation == "constructs"},
            {1, 2},
        )
        for text in (report.to_summary(), report.to_agent_brief()):
            active, related = text.split("Owner construction", 1)
            self.assertIn("factory.py:2", active)
            self.assertIn("factory.py:2", related)
            self.assertIn("replay", related)

    def test_widespread_name_matches_do_not_displace_local_dispatch(self):
        self.write(
            "runner.py",
            """class Runner:
    def replay(self): pass
    def run(self): self.replay()
class Independent(Runner):
    def replay(self): pass
def invoke(obj):
    obj.replay()
""",
        )
        for i in range(8):
            self.write(f"bench{i}.py", "def run(graph): graph.replay()\n")
        self.write("client.py", "from runner import Runner\nobj = Runner()\n")
        report = self.query()
        self.assertEqual(len(report.unresolved), 9)
        for text in (report.to_agent_brief(), report.to_summary()):
            self.assertLess(text.index("obj.replay"), text.index("client.py:2"))
            self.assertLess(text.index("client.py:2"), text.index("graph.replay"))
        self.assertIn("same_name 3/8", report.to_agent_brief())
        self.assertIn("bench7.py:1", report.to_summary())

    def test_small_budget_keeps_complete_dispatch_evidence(self):
        self.write(
            "runner.py",
            """class Runner:
    def replay(self): pass
class Inherited(Runner): pass
class Independent(Runner):
    def replay(self): pass
def invoke(obj):
    obj.replay()
""",
        )
        for i in range(12):
            self.write(f"client{i}.py", "from runner import Runner\nobj = Runner()\n")
        report = self.query()
        text = report.to_agent_brief(800)
        self.assertIn("Inherited", text)
        self.assertIn("Independent.replay` [overrides_without_super]", text)
        self.assertIn("receiver unresolved | obj.replay", text)
        self.assertIn(f"related {text.count('[constructs]')}/12", text)
        self.assertLessEqual(len(text.encode()), 800)
