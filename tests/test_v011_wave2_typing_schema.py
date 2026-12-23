"""Receiver recall, exclusion proofs and schema field semantics."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from hamlets.adapters.base import GenericAdapter
from hamlets.core.cache import BlobAstCache
from hamlets.core.diff import analyze_diff
from hamlets.core.diff_symbols import _extract_changed_symbols
from hamlets.core.facts import INDEX_SCHEMA_VERSION
from hamlets.core.git_diff import FileChange
from hamlets.core.graph import SnapshotGraph
from hamlets.core.snapshot import SourceSnapshot
from hamlets.schema import ImpactReport


def _facts(report: ImpactReport):
    return report.facts_current_context + report.facts_external


def _ambiguous(report: ImpactReport):
    return [
        (gap.path, site.line, site.callee)
        for gap in report.unresolved
        if gap.kind == "ambiguous_call"
        for site in gap.call_sites
    ]


class TestTypingAndSchema(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "src"
        self.repo.mkdir()
        self.db = self.repo.parent / "cache.sqlite"

    def graph(self, files: dict[str, str]) -> SnapshotGraph:
        for path, text in files.items():
            full = self.repo / path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(text, encoding="utf-8")
        cache = BlobAstCache(self.db)
        self.addCleanup(cache.close)
        return SnapshotGraph(SourceSnapshot.from_worktree(self.repo, cache))

    def _git(self, *args: str) -> None:
        subprocess.run(
            ["git", *args],
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        )

    def _init_git(self, files: dict[str, str]) -> None:
        self._git("init")
        self._git("config", "user.email", "test@example.com")
        self._git("config", "user.name", "Test")
        self._commit(files, "init")

    def _commit(self, files: dict[str, str], msg: str) -> None:
        for rel, text in files.items():
            full = self.repo / rel
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(text, encoding="utf-8")
        self._git("add", "-A")
        self._git("commit", "-m", msg)

    def diff(self):
        return analyze_diff(
            self.repo,
            base="HEAD~1",
            head="HEAD",
            cache_path=self.db,
            adapter=GenericAdapter(),
        )

    def test_cross_method_members_expand_both_directions_without_composition(self):
        graph = self.graph(
            {
                "queue_impl.py": """class DecodePreallocQueue:
    def add(self, req): pass
class Scheduler:
    def init_disaggregation(self):
        self.disagg_decode_prealloc_queue = DecodePreallocQueue()
        self.forward = self.disagg_decode_prealloc_queue.add
    def schedule(self, req):
        self.disagg_decode_prealloc_queue.add(req)
""",
                "middle.py": "from queue_impl import Scheduler\nclass Mid(Scheduler): pass\n",
                "bridge.py": "from middle import Mid\nclass Bridge(Mid): pass\n",
                "leaf.py": """from bridge import Bridge
class Leaf(Bridge):
    def dispatch(self, req): self.disagg_decode_prealloc_queue.add(req)
""",
                "base.py": "class Base:\n    def send(self, req): self.queue.add(req)\n",
                "injected.py": """from base import Base
from queue_impl import DecodePreallocQueue
class Injected(Base):
    def configure(self): self.queue: DecodePreallocQueue
    def reset(self, obj): self.queue = obj
""",
                "annotated.py": """from typing import Union
from dataclasses import dataclass
from queue_impl import DecodePreallocQueue as Q
class Other: pass
@dataclass
class Annotated:
    first: 'Other | Q | None'
    second: Union[Other, Q]
    def send(self, req):
        self.first.add(req)
        self.second.add(req)
""",
                "noise.py": "def unrelated(x): x.add(1)\n",
            }
        )
        target = "queue_impl.py::DecodePreallocQueue"
        normal = graph.analyze_symbol(target + ".add")
        exhaustive = graph.analyze_symbol(target + ".add", exhaustive=True)
        self.assertEqual(_facts(normal), _facts(exhaustive))
        self.assertEqual(normal.unresolved, exhaustive.unresolved)
        self.assertLess(normal.stats["candidate_body_files"], len(graph.path_to_mod))
        calls = [f for f in _facts(normal) if f.relation == "calls"]
        self.assertCountEqual(
            [f.symbol for f in calls],
            [
                "Scheduler.schedule",
                "Leaf.dispatch",
                "Base.send",
                "Annotated.send",
                "Annotated.send",
            ],
        )
        for fact in calls:
            origin = "class_ann" if fact.symbol == "Annotated.send" else "member_bind"
            self.assertIn(origin, fact.detail)
        for node in graph.classes.values():
            self.assertFalse(node.decl.init_submodules)
            self.assertFalse(node.decl.init_rebinds)
        self.assertNotIn(target, graph.get_rev_compose())

    def test_local_order_covariance_unions_and_positive_only_members(self):
        graph = self.graph(
            {
                "types_impl.py": """from typing import Protocol, Union
from abc import ABC
class BaseFormatDetector: pass
class KimiK3Detector(BaseFormatDetector):
    def finish(self): pass
class Other: pass
class Contract(Protocol): pass
class Abstract(ABC): pass
class Unknown(External): pass
def annotated(obj: BaseFormatDetector): obj.finish(extra=True)
def protocol(obj: Contract): obj.finish()
def abstract(obj: Abstract): obj.finish()
def external(obj: Unknown): obj.finish()
def first(obj: Union[Other, KimiK3Detector]): obj.finish()
def second(obj: Other | KimiK3Detector): obj.finish()
def third():
    obj: 'Union[Other, KimiK3Detector, None]'
    obj.finish()
def later(obj):
    obj.finish()
    obj = Other()
    obj.finish()
def same_line(obj): obj.finish(); obj = Other()
def exact():
    obj = BaseFormatDetector()
    obj.finish()
class Host:
    item: Other
    def prepare(self): self.item = Other()
    def execute(self): self.item.finish()
    def local(self):
        self.another.finish()
        self.another = KimiK3Detector()
"""
            }
        )
        report = graph.analyze_symbol("types_impl.py::KimiK3Detector.finish")
        self.assertEqual(
            [line for _, line, _ in _ambiguous(report)],
            [10, 11, 12, 13, 20, 23, 30, 32],
        )
        self.assertCountEqual(
            [f.symbol for f in _facts(report) if f.relation == "calls"],
            ["first", "second", "third"],
        )

    def test_stdlib_names_are_not_negative_receiver_proofs(self):
        graph = self.graph(
            {
                "target.py": "class Target:\n    def connect(self): pass\n    def finish(self): pass\n",
                "api.py": "from target import Target\nfinish = Target().finish\n",
                "client.py": """import sqlite3
import socket as net
import api
import vendor
import http.client
from socket import socket as sock
sqlite3.connect('db')
net.connect()
http.client.connect()
net.client.connect()
vendor.connect()
sock.connect()
api.finish(1, unrelated=True)
def shadow(sqlite3): sqlite3.connect()
def replace(x):
    net = x
    net.connect()
""",
                "rebound.py": "import socket\nsocket = build()\nsocket.connect()\n",
                "calendar.py": "def connect(): pass\n",
                "local.py": "import calendar\ncalendar.connect()\n",
                "shadow.py": """import socket
def use(xs, mgr, fn):
    for socket in xs: socket.connect()
    with mgr() as socket: socket.connect()
    socket, _ = fn()
    socket.connect()
    try: fn()
    except Exception as socket: socket.connect()
def late():
    socket = get_sock(); socket.connect(); import socket
""",
            }
        )
        self.assertCountEqual(
            _ambiguous(graph.analyze_symbol("target.py::Target.connect")),
            [
                ("client.py", 7, "sqlite3.connect"),
                ("client.py", 8, "net.connect"),
                ("client.py", 9, "http.client.connect"),
                *(("shadow.py", line, "socket.connect") for line in (3, 4, 6, 8, 10)),
                ("client.py", 10, "net.client.connect"),
                ("client.py", 11, "vendor.connect"),
                ("client.py", 12, "sock.connect"),
                ("client.py", 14, "sqlite3.connect"),
                ("client.py", 17, "net.connect"),
                ("rebound.py", 3, "socket.connect"),
                ("local.py", 2, "calendar.connect"),
            ],
        )
        self.assertEqual(
            _ambiguous(graph.analyze_symbol("target.py::Target.finish")),
            [("client.py", 13, "api.finish")],
        )

    def test_open_union_branches_cannot_exclude_a_receiver(self):
        graph = self.graph(
            {
                "types.py": """from typing import Any, Union
class Target:
    def finish(self): pass
class Other: pass
def any_type(x: Any | Other): x.finish()
def quoted(x: 'Any | Other'): x.finish()
def external(x: Union[Other, ext.Missing]): x.finish()
def generic(x: Other | list[int]): x.finish()
def object_type(x: object | Other): x.finish()
def local(x):
    x: 'Union[Other, Unknown]'
    x.finish()
def partial():
    x: Other = External()
    x.finish()
def closed(x: Other | None): x.finish()
def positive(x: Any | Target): x.finish()
"""
            }
        )
        report = graph.analyze_symbol("types.py::Target.finish")
        self.assertEqual(
            [line for _, line, _ in _ambiguous(report)], [5, 6, 7, 8, 9, 12, 15]
        )
        self.assertEqual(
            [f.symbol for f in _facts(report) if f.relation == "calls"], ["positive"]
        )

    def test_closures_and_assignment_completion_order(self):
        graph = self.graph(
            {
                "types.py": """class Target:
    def finish(self): pass
class Other: pass
class Queue:
    def add(self): pass
def outer():
    def inner(): q.add()
    q = Queue()
    inner()
def ann(obj): obj.finish(); obj: Other = Other()
def bare(obj): obj.finish(); obj: Other
def rhs(obj): obj = Other(obj.finish())
def target_rhs(obj): obj = Target(obj.finish())
def after(): obj = Target(); obj.finish()
def multiline(obj):
    obj = Other(
        obj.finish())
def typed_rhs(obj): obj: Other = Other(obj.finish())
class Host:
    def __init__(self): self.x.finish(); self.x = Target(); self.x.finish()
class Container:
    def __init__(self):
        self.x = Target(
            self.x.finish())
        self.x.finish()
"""
            }
        )
        closure = graph.analyze_symbol("types.py::Queue.add")
        self.assertEqual(
            [f.symbol for f in _facts(closure) if f.relation == "calls"],
            ["outer.inner"],
        )
        report = graph.analyze_symbol("types.py::Target.finish")
        self.assertEqual(
            [line for _, line, _ in _ambiguous(report)],
            [10, 11, 12, 13, 17, 18, 20, 24],
        )
        self.assertCountEqual(
            [f.line for f in _facts(report) if f.relation == "calls"], [14, 20, 25]
        )
        self.assertEqual(
            [
                s.col_offset
                for u in report.unresolved
                for s in u.call_sites
                if s.line == 20
            ],
            [24],
        )

    def test_transitive_reexports_use_symbol_specific_frontier(self):
        graph = self.graph(
            {
                "lib.py": "class Queue:\n    def add(self): pass\n",
                "one.py": "from lib import Queue as Q1\n",
                "two.py": "from one import Q1 as Q2\n",
                "host.py": """from two import Q2 as Q
class Host:
    def configure(self): self.work = Q()
    def send(self): self.work.add()
""",
                "noise.py": "from two import unrelated as Q\ndef run(x): x.add()\n",
            }
        )
        demand = graph.analyze_symbol("lib.py::Queue.add")
        full = graph.analyze_symbol("lib.py::Queue.add", exhaustive=True)
        self.assertEqual(_facts(demand), _facts(full))
        self.assertEqual(demand.unresolved, full.unresolved)
        self.assertIn(
            "Host.send", [f.symbol for f in _facts(demand) if f.relation == "calls"]
        )
        self.assertEqual(demand.stats["candidate_body_files"], 4)

    def test_setup_alias_container_callable_callback_and_attr(self):
        graph = self.graph(
            {
                "model.py": """class Sub:
    x = 1
    def finish(self): pass
    def forward(self, x): pass
    def __call__(self, x): pass
class Host:
    sub: Sub
    def go(self, x): self.sub(x)
    def callback(self): return self.sub.finish
""",
                "test_model.py": """from model import Sub
class TestModel:
    def setUp(self):
        tmp = Sub()
        self.sub = tmp
        self.layers = [Sub()]
    @classmethod
    def setUpClass(cls):
        temp = Sub()
        cls.shared = temp
    def test_call(self): self.sub.finish()
    def test_shared(self): self.shared.finish()
    def test_container(self):
        for layer in self.layers: layer.finish()
    def test_callable(self): self.sub(1)
    def test_callback(self): register(self.sub.finish)
    def test_attr(self): return self.sub.x
""",
            }
        )

        def hits(member):
            report = graph.analyze_symbol("model.py::Sub." + member)
            return {
                t.symbol
                for t in report.tests_direct
                if t.symbol.startswith("TestModel.test_")
            }

        self.assertEqual(
            hits("finish"),
            {
                "TestModel.test_call",
                "TestModel.test_shared",
                "TestModel.test_container",
                "TestModel.test_callback",
            },
        )
        self.assertEqual(hits("x"), {"TestModel.test_attr"})
        for method in ("forward", "__call__"):
            self.assertEqual(hits(method), {"TestModel.test_callable"})
            rep = graph.analyze_symbol("model.py::Sub." + method)
            self.assertIn(
                "Host.go", [f.symbol for f in _facts(rep) if f.relation == "calls"]
            )
        rep = graph.analyze_symbol("model.py::Sub.finish")
        self.assertIn(
            "Host.callback",
            [f.symbol for f in _facts(rep) if f.relation == "callback_ref"],
        )

    def test_members_do_not_override_local_construction_or_escape_tests(self):
        graph = self.graph(
            {
                "prod.py": """class Target:
    def finish(self): pass
class Other: pass
class Host:
    def prepare(self): self.item = Target()
    def local(self): self.item = Other(); self.item.finish()
    def explicit(self): self.item = Other.__new__(Other); self.item.finish()
    def real(self): self.item.finish()
    def untouched(self): self.only_in_tests.finish()
""",
                "test_host.py": """from prod import Host, Target
class TestHost(Host):
    def setUp(self): self.only_in_tests = Target()
    def test_it(self): self.only_in_tests.finish()
""",
            }
        )
        report = graph.analyze_symbol("prod.py::Target.finish")
        self.assertEqual(
            [f.symbol for f in _facts(report) if f.relation == "calls"], ["Host.real"]
        )
        self.assertEqual(
            _ambiguous(report), [("prod.py", 9, "self.only_in_tests.finish")]
        )
        self.assertIn("TestHost.test_it", [t.symbol for t in report.tests_direct])

    def test_migration_checks_member_writers_in_head_and_helper_attributes(self):
        self._init_git(
            {
                "lib.py": "class Q:\n    x = 1\n    def finish(self): pass\n",
                "host.py": """from lib import Q
class H:
    def prepare(self): self.q = Q()
    def run(self): self.q.finish()
    def callback(self): return self.q.finish
class Base:
    def invoke(self): self.queue.finish()
""",
                "child.py": """from host import Base, H
from lib import Q
class Child(Base):
    def init(self): self.queue = Q()
class Derived(H):
    def execute(self): self.q.finish()
""",
                "test_q.py": "from lib import Q\ndef helper(): return Q.x\ndef test_it(): return helper()\n",
            }
        )
        self._commit({"lib.py": "class Q: pass\n"}, "remove members")
        self.assertCountEqual(
            [(m.old_symbol, m.caller_symbol, m.state) for m in self.diff().migrations],
            [
                ("lib.py::Q.finish", sym, "stale_reference")
                for sym in ("H.run", "H.callback", "Base.invoke", "Derived.execute")
            ]
            + [("lib.py::Q.x", "helper", "stale_reference")],
        )

    def test_only_deleted_init_counts_owner_construction_in_prod_and_tests(self):
        self._init_git(
            {
                "owner.py": """class Owner:
    attr = 1
    def __init__(self): pass
    def finish(self): pass
""",
                "factory.py": "from owner import Owner\ndef make(): return Owner()\n",
                "test_owner.py": "from owner import Owner\ndef test_make(): return Owner()\n",
            }
        )
        self._commit({"owner.py": "class Owner: pass\n"}, "delete members")
        self.assertCountEqual(
            [(m.old_symbol, m.caller_symbol, m.state) for m in self.diff().migrations],
            [
                ("owner.py::Owner.__init__", name, "stale_reference")
                for name in ("make", "test_make")
            ],
        )

    def test_reflection_follows_only_the_argument_source(self):
        graph = self.graph(
            {
                "model.py": """import msgspec
from dataclasses import fields
class Target(msgspec.Struct):
    a: int
    a = 1
def keyword(x: Target): return msgspec.structs.asdict(struct=x)
def alias(): schema = Target; return fields(schema)
def unrelated(other): a = fields(other); return [Target], a
def shadow(Target): schema = Target; return fields(schema)
def before(schema): fields(schema); schema = Target
def indexed(i):
    models = [Target]
    return fields(models[i])
def loop():
    models = [Target]
    for schema in models: fields(schema)
def wrong_loop(others):
    models = [Target]
    for schema in others: fields(schema)
"""
            }
        )
        report = graph.analyze_symbol("model.py::Target.a")
        self.assertCountEqual(
            [f.symbol for f in _facts(report) if f.relation == "schema_reflection"],
            ["keyword", "alias", "indexed", "loop"],
        )

    def test_reflection_categories_and_container_fallback(self):
        graph = self.graph(
            {
                "model.py": """import dataclasses as dc
import typing
from typing_extensions import ClassVar as CV
from dataclasses import InitVar as IV
@dc.dataclass
class Target:
    data: int
    sentinel = object()
    version: 'CV[int]' = 1
    flag: typing.ClassVar[bool] = False
    option: IV[str]
    seed: 'dc.InitVar'
    def write(self): self.sentinel = None
class Child(Target): sentinel = 2
@dc.dataclass
class Other: data: int
""",
                "client.py": """import dataclasses
from dataclasses import fields as names, asdict, astuple
from typing import get_type_hints as hints
from model import Target, Other
def consumers(obj: Target):
    names(Target)
    asdict(obj)
    astuple(obj)
    Target.__struct_fields__
    Target._fields
    Target.__annotations__
    hints(Target)
    Target.__dataclass_fields__
    Target.sentinel
    getattr(Target, 'sentinel')
def unrelated():
    consume(Target)
    dataclasses.fields(Other)
    names(unknown)
def via_container():
    for cls in [Target]:
        names(cls)
        names(Other)
        names(Other())
""",
            }
        )
        for suffix in (
            "",
            ".data",
            ".sentinel",
            ".version",
            ".flag",
            ".option",
            ".seed",
        ):
            with self.subTest(suffix=suffix):
                facts = _facts(graph.analyze_symbol("model.py::Target" + suffix))
                expected = [11, 12, 13]
                if suffix in ("", ".data"):
                    expected += [6, 7, 8, 9, 10, 22]
                if suffix == ".sentinel":
                    expected = []
                    self.assertTrue(
                        {
                            "attr_ref",
                            "attr_write",
                            "reflected_attribute",
                            "overrides_class_attr",
                        }
                        <= {f.relation for f in facts}
                    )
                self.assertCountEqual(
                    [f.line for f in facts if f.relation == "schema_reflection"],
                    expected,
                )

    def test_schema_layout_ignores_constants_and_detects_transitions(self):
        header = """from typing import ClassVar as CV
import msgspec
class Parent(msgspec.Struct, array_like=True): pass
class Packet(Parent):
"""
        path = "packet.py"
        change = FileChange("M", path, path, [(5, 5)], [(5, 5)])
        field = "    value: int = 1\n"
        tail = "    tail: int = 2\n"
        baseline = self.graph({path: header + field + tail})

        def notes(before, after):
            result = _extract_changed_symbols([change], before.snapshot, after, None)
            return [t.sig_change for t in result.targets if t.granularity == "class"]

        extra = "    _SENTINEL = object()\n    VERSION: CV[int] = 1\n"
        added = self.graph({path: header + extra + field + tail})
        self.assertEqual(notes(baseline, added), [])
        for kind, replacement in (
            ("classvar", "    value: CV[int] = 1\n"),
            ("unannotated", "    value = 1\n"),
        ):
            with self.subTest(kind=kind):
                after = self.graph({path: header + replacement + tail})
                self.assertIn(f"field -> {kind}", notes(baseline, after)[0])
                restored = notes(after, baseline)[0]
                self.assertIn(f"{kind} -> field", restored)
                self.assertIn("non-tail field insertion", restored)
        duplicate = "    value: int\n    value = 1\n"
        before = self.graph({path: header + duplicate + tail})
        after = self.graph({path: header + tail + duplicate})
        self.assertIn("reordered", notes(before, after)[0])

        def attr_notes(before, after):
            result = _extract_changed_symbols([change], before.snapshot, after, None)
            return [
                t.sig_change
                for t in result.targets
                if t.granularity == "class_attr" and t.sig_change
            ]

        for kind, annotation in (("classvar", "CV[int]"), ("initvar", "InitVar[int]")):
            before = self.graph(
                {path: header + f"    value: {annotation} = 1\n" + tail}
            )
            after = self.graph({path: header + "    value = 1\n" + tail})
            self.assertEqual(notes(before, after), [])
            self.assertIn(
                f"annotation removed ({kind} -> unannotated)",
                attr_notes(before, after)[0],
            )
            self.assertEqual(notes(after, before), [])
            self.assertIn(
                f"annotation added (unannotated -> {kind})",
                attr_notes(after, before)[0],
            )

    def test_cold_warm_sqlite_preserves_annotation_and_receiver_metadata(self):
        path = "model.py"
        (self.repo / path).write_text(
            """from typing import ClassVar as CV
class Model:
    flag: 'CV[bool]' = True
    count = 0
    def __init__(self): self.child = Model()
    def run(self):
        obj = Model()
        obj.run()
""",
            encoding="utf-8",
        )
        with closing(BlobAstCache(self.db)) as cache:
            cold = SourceSnapshot.from_worktree(self.repo, cache)
            decl = cold.get_decl(path)
            body = cold.get_bodies({path})
            flag, count = decl.classes[0].class_attrs
            self.assertEqual(
                (flag.is_annotated, flag.annotation_repr), (True, "'CV[bool]'")
            )
            self.assertEqual((count.is_annotated, count.annotation_repr), (False, ""))
            self.assertEqual(INDEX_SCHEMA_VERSION, "v0.1.7-generic")
            self.assertEqual(
                cache.conn.execute(
                    "SELECT DISTINCT schema_ver FROM decl_blobs"
                ).fetchall(),
                [(INDEX_SCHEMA_VERSION,)],
            )
        with closing(BlobAstCache(self.db)) as cache:
            warm = SourceSnapshot.from_worktree(self.repo, cache)
            self.assertEqual(warm.get_decl(path), decl)
            self.assertEqual(warm.stats.cache_hits, 1)
            self.assertEqual(warm.get_bodies({path}), body)

    def test_diff_schema_tests_bind_by_target_not_unannotated_constant_or_homonym(self):
        self._init_git(
            {
                "pkg_a/req.py": """from dataclasses import dataclass
from typing import ClassVar

@dataclass
class Req:
    a: int = 1
    _const = False
    _del_const = 1
    _del_cv: ClassVar[int] = 2
""",
                "pkg_b/req.py": """from dataclasses import dataclass

@dataclass
class Req:
    x: int = 1
    _other_const = False
""",
                "tests/test_req_schema.py": """from dataclasses import fields
from typing import get_type_hints as gth
from pkg_a.req import Req as ReqA
from pkg_b.req import Req as ReqB

def test_a_fields():
    assert fields(ReqA)

def test_a_hints():
    assert gth(ReqA)

def test_b_fields():
    assert fields(ReqB)
""",
            }
        )
        # Co-modify real field + unannotated constant on pkg_a.Req; modify only unannotated constant on pkg_b.Req;
        # delete unannotated _del_const on pkg_a.Req.
        self._commit(
            {
                "pkg_a/req.py": """from dataclasses import dataclass
from typing import ClassVar

@dataclass
class Req:
    a: int = 2
    _const = True
    _del_cv: ClassVar[int] = 2
""",
                "pkg_b/req.py": """from dataclasses import dataclass

@dataclass
class Req:
    x: int = 1
    _other_const = True
""",
            },
            "co-modify field and constants",
        )
        rep = self.diff()
        brief = rep.to_agent_brief()
        # Real field pkg_a/req.py::Req.a gets schema_reflection tests; unannotated constants do NOT.
        refl_hits = [t for t in rep.tests_direct if t.relation == "schema_reflection"]
        all_targets = {sym for t in refl_hits for sym in t.target_symbols}
        self.assertIn("pkg_a/req.py::Req.a", all_targets)
        self.assertNotIn("pkg_a/req.py::Req._const", all_targets)
        self.assertNotIn("pkg_a/req.py::Req._del_const", all_targets)
        self.assertNotIn("pkg_b/req.py::Req._other_const", all_targets)
        self.assertNotIn("[modified] `pkg_a/req.py` :: `Req._const`", brief)
        self.assertNotIn("[modified] `pkg_b/req.py` :: `Req._other_const`", brief)

        # Now delete ONLY ClassVar `_del_cv` on pkg_a.Req: should trigger gth(ReqA) (aliased get_type_hints), NOT fields(ReqA).
        self._commit(
            {
                "pkg_a/req.py": """from dataclasses import dataclass
from typing import ClassVar

@dataclass
class Req:
    a: int = 2
    _const = True
""",
            },
            "delete classvar only",
        )
        rep_cv = self.diff()
        cv_tests = {
            t.symbol for t in rep_cv.tests_direct if t.relation == "schema_reflection"
        }
        self.assertEqual(cv_tests, {"test_a_hints"})

    def test_round2_p1_regressions_closed(self):
        # 1. Deep union annotation must not crash with RecursionError
        deep_union = " | ".join(f"T{i}" for i in range(420))
        g_deep = self.graph(
            {
                "deep.py": f"from __future__ import annotations\ndef f(x: list[{deep_union}]): pass\n"
            }
        )
        self.assertIn("deep.py::f", g_deep.functions)

        # 2. Conditional self.item = Other() must NOT suppress __init__/member_hits;
        #    flow-insensitive local alias & container_iter must NOT act as closed exclusions.
        g = self.graph(
            {
                "defs.py": """class Target:
    def finish(self): pass
class Other:
    def finish(self): pass
""",
                "uses.py": """from defs import Target, Other
class Host:
    def __init__(self): self.item = Target()
    def run_cond(self, flag):
        if flag:
            self.item = Other()
        self.item.finish()
def branch_alias(cond):
    if cond: c = Target
    else: c = Other
    c.finish()
def rebind_alias(get_target):
    c = Other
    c = get_target()
    c.finish()
def shadowed_alias(Other):
    A = Other
    x = A()
    x.finish()
def mixed_container(flag):
    models = [Other, Target if flag else Other]
    for obj in models:
        obj.finish()
""",
            }
        )
        rep = g.analyze_symbol("defs.py::Target.finish", exhaustive=False)
        fact_syms = {(f.path, f.symbol) for f in _facts(rep)}
        amb_lines = {line for p, line, _ in _ambiguous(rep) if p == "uses.py"}
        self.assertIn(("uses.py", "Host.run_cond"), fact_syms)
        self.assertIn(("uses.py", "branch_alias"), fact_syms)
        self.assertGreaterEqual(len(amb_lines), 3)

        # 3. Transitive re-export parity for functions and module-qualified imports (`import two; two.Q2()`)
        g_re = self.graph(
            {
                "lib.py": "class Queue:\n    def add(self): pass\ndef helper(): pass\n",
                "one.py": "from lib import Queue as Q1, helper as h1\n",
                "two.py": "from one import Q1 as Q2, h1 as h2\n",
                "host_mod.py": "import two\nclass H:\n    def cfg(self): self.w = two.Q2()\n    def go(self): self.w.add()\n",
                "host_fn.py": "from two import h2 as h\ndef main(): h()\n",
            }
        )
        for sym in ("lib.py::Queue.add", "lib.py::helper"):
            dem = g_re.analyze_symbol(sym, exhaustive=False)
            exh = g_re.analyze_symbol(sym, exhaustive=True)
            self.assertEqual(
                {(f.path, f.line, f.symbol, f.relation) for f in _facts(dem)},
                {(f.path, f.line, f.symbol, f.relation) for f in _facts(exh)},
            )
            self.assertTrue(_facts(dem))

        # 4. vars(cls) in @classmethod keeps subclass declarations; duplicate class_attr deletion keeps schema attribution;
        #    subclass __init__ and __call__ migrations report stale_reference (not ref_removed).
        self._init_git(
            {
                "hier.py": """from dataclasses import dataclass
from typing import ClassVar

@dataclass
class Req:
    kept: int = 0
    old: int
    old = 1
    cv: ClassVar[int]
    cv = 2

class Base:
    def __init__(self, x): pass
    def __call__(self, x): pass
    @classmethod
    def supports(cls): return vars(cls).get("enabled", False)

class Sub(Base):
    enabled = True

class Holder:
    def init_op(self): self.op = Base(1)
    def run_op(self): self.op(1)

def make_sub(): return Sub(1)
""",
                "prod_refl.py": """from dataclasses import fields
from typing import get_type_hints
from hier import Req
def inspect_both(): return fields(Req), get_type_hints(Req)
""",
            }
        )
        self._commit(
            {
                "hier.py": """from dataclasses import dataclass
from typing import ClassVar

@dataclass
class Req:
    kept: int = 0

class Base:
    @classmethod
    def supports(cls):
        return vars(cls).get("enabled", False)

class Sub(Base):
    enabled = True

class Holder:
    def init_op(self): self.op = Base(1)
    def run_op(self): self.op(1)

def make_sub(): return Sub(1)
"""
            },
            "delete dup attrs, Base.__init__, Base.__call__, touch vars(cls)",
        )
        diff_rep = self.diff()
        self.assertIn(
            "Sub.enabled",
            {g.symbol for g in diff_rep.guard_chains if g.kind == "class_attr_decl"},
        )
        mig_states = {
            (m.old_symbol, m.caller_symbol): m.state for m in diff_rep.migrations
        }
        self.assertEqual(
            mig_states.get(("hier.py::Base.__init__", "make_sub")), "stale_reference"
        )
        self.assertEqual(
            mig_states.get(("hier.py::Base.__call__", "Holder.run_op")),
            "stale_reference",
        )
        prod_details = [
            f.detail
            for f in _facts(diff_rep)
            if f.path == "prod_refl.py" and f.relation == "schema_reflection"
        ]
        self.assertTrue(any("fields" in d for d in prod_details))
        self.assertTrue(any("get_type_hints" in d for d in prod_details))

    def test_round3_final_closure_edges(self):
        # 1. Alias-instantiated ctor, straight-line early-return/lock vs for/try cond_depth
        g = self.graph(
            {
                "defs.py": "class Target:\n    def finish(self): pass\nclass Other:\n    def finish(self): pass\nclass Cls:\n    def finish(self): pass\n",
                "uses.py": """from defs import Target, Other, Cls
class Host:
    def __init__(self): self.item = Target()
    def run_early(self, flag):
        if flag: return
        self.item = Other()
        self.item.finish()
    def run_lock(self):
        with self._lock:
            self.item = Other()
            self.item.finish()
    def run_loop(self, items):
        for _ in items:
            self.item = Other()
        self.item.finish()
    def run_try(self, boom):
        try:
            boom()
            self.item = Other()
        except Exception:
            pass
        self.item.finish()
def branch_ctor(cond):
    if cond: C = Target
    else: C = Other
    x = C()
    x.finish()
def shadowed_ctor(Other):
    Cls = Other
    x = Cls()
    x.finish()
""",
            }
        )
        rep = g.analyze_symbol("defs.py::Target.finish", exhaustive=False)
        fact_syms = {f.symbol for f in _facts(rep)}
        amb_lines = {line for p, line, _ in _ambiguous(rep) if p == "uses.py"}
        self.assertNotIn("Host.run_early", fact_syms)
        self.assertNotIn("Host.run_lock", fact_syms)
        self.assertIn("Host.run_loop", fact_syms)
        self.assertIn("Host.run_try", fact_syms)
        self.assertIn("branch_ctor", fact_syms)
        self.assertTrue(amb_lines)

        # 2. from pkg import two; two.Q2() transitive re-export parity
        g_pkg = self.graph(
            {
                "pkg/__init__.py": "",
                "pkg/lib.py": "class Queue:\n    def add(self): pass\ndef helper(): pass\n",
                "pkg/one.py": "from pkg.lib import Queue as Q1, helper as h1\n",
                "pkg/two.py": "from pkg.one import Q1 as Q2, h1 as h2\n",
                "host_from.py": "from pkg import two\nclass H:\n    def cfg(self): self.w = two.Q2()\n    def go(self): self.w.add()\ndef main(): two.h2()\n",
            }
        )
        for sym in ("pkg/lib.py::Queue.add", "pkg/lib.py::helper"):
            dem = g_pkg.analyze_symbol(sym, exhaustive=False)
            exh = g_pkg.analyze_symbol(sym, exhaustive=True)
            self.assertEqual(
                {(f.path, f.line, f.symbol, f.relation) for f in _facts(dem)},
                {(f.path, f.line, f.symbol, f.relation) for f in _facts(exh)},
            )
            self.assertTrue(_facts(dem))

        # 3. Cleanly migrated __call__ caller keeping Base(1) constructor -> ref_removed (not stale_reference);
        #    same-file exact vars(Base) before covariant vars(cls) still emits Sub.enabled.
        self._init_git(
            {
                "op.py": """class Base:
    def __init__(self, x): pass
    def __call__(self, x): pass
    def run(self, x): pass
    @classmethod
    def supports(cls): return vars(cls).get("enabled", False)
class Sub(Base):
    enabled = True
def exact_first():
    cls = Base(1)
    return vars(cls).get("enabled", False)
def migrated():
    b = Base(1)
    return b(2)
"""
            }
        )
        self._commit(
            {
                "op.py": """class Base:
    def __init__(self, x): pass
    def run(self, x): pass
    @classmethod
    def supports(cls):
        return vars(cls).get("enabled", False)
class Sub(Base):
    enabled = True
def exact_first():
    cls = Base(1)
    return vars(cls).get("enabled", False)
def migrated():
    b = Base(1)
    return b.run(2)
"""
            },
            "remove Base.__call__ and migrate caller",
        )
        drep = self.diff()
        mig_states = {(m.old_symbol, m.caller_symbol): m.state for m in drep.migrations}
        self.assertEqual(
            mig_states.get(("op.py::Base.__call__", "migrated")), "ref_removed"
        )
        self.assertIn(
            "Sub.enabled",
            {g.symbol for g in drep.guard_chains if g.kind == "class_attr_decl"},
        )
