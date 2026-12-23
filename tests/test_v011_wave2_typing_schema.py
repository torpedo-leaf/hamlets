"""Receiver recall, exclusion proofs and schema field semantics."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from hamlets.api import analyze_diff
from hamlets.core.cache import BlobAstCache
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
            (self.repo / path).write_text(text, encoding="utf-8")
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

    def test_exact_stdlib_module_only(self):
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
            }
        )
        self.assertCountEqual(
            _ambiguous(graph.analyze_symbol("target.py::Target.connect")),
            [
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

    def test_cold_warm_sqlite_preserves_annotation_and_receiver_metadata(self):
        path = "model.py"
        (self.repo / path).write_text(
            """from typing import ClassVar as CV
class Model:
    flag: 'CV[bool]' = True
    count = 0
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
        rep = analyze_diff(self.repo, base="HEAD~1", head="HEAD")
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
        rep_cv = analyze_diff(self.repo, base="HEAD~1", head="HEAD")
        cv_tests = {
            t.symbol for t in rep_cv.tests_direct if t.relation == "schema_reflection"
        }
        self.assertEqual(cv_tests, {"test_a_hints"})
