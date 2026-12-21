"""A declaration hit alone cannot establish that a file has no callers."""

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from hamlets.api import analyze_symbol
from hamlets.core.index import extract_file_facts
from hamlets.core.snapshot import BlobAstCache, SourceSnapshot, git_blob_sha1


class TestPartialCache(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.repo = Path(root.name) / "src"
        self.repo.mkdir()
        self.db = self.repo.parent / "cache.db"
        (self.repo / "impl.py").write_text("def lookup(x): return x\n")
        (self.repo / "client.py").write_text(
            "from impl import lookup\n"
            "def use(x): return lookup(x)\n"
            "class Backend:\n"
            "    def call(self, x): return lookup(x)\n"
        )
        (self.repo / "other.py").write_text("def unrelated(): pass\n")

    def calls(self, exhaustive=False):
        report = analyze_symbol(
            self.repo,
            "impl.py::lookup",
            adapter="generic",
            cache_path=self.db,
            exhaustive=exhaustive,
        )
        return sorted(
            (f.path, f.line, f.hops)
            for f in report.facts_external
            if f.relation in ("calls", "callback_ref")
        )

    def test_declarations_only_match_cold_and_warm_queries(self):
        expected = [("client.py", 2, 1), ("client.py", 4, 1)]
        self.assertEqual(self.calls(), expected)
        for mode in (False, True):
            with self.subTest(exhaustive=mode), closing(sqlite3.connect(self.db)) as db:
                db.execute("DELETE FROM body_blobs")
                db.commit()
                self.assertEqual(self.calls(mode), expected)
                with patch(
                    "hamlets.core.snapshot.extract_file_facts", wraps=extract_file_facts
                ) as parse:
                    self.assertEqual(self.calls(mode), expected)
                    parse.assert_not_called()

    def test_read_only_partial_cache_rebuilds_only_requested_missing_blobs(self):
        src = (self.repo / "client.py").read_bytes()
        (self.repo / "copy.py").write_bytes(src)
        cache = BlobAstCache(self.db)
        self.addCleanup(cache.close)
        original = SourceSnapshot.from_worktree(self.repo, cache)
        paths = {"impl.py", "client.py", "copy.py"}
        expected = original.get_bodies(paths)
        with cache.conn:
            cache.conn.execute(
                "DELETE FROM body_blobs WHERE blob_sha <> ?",
                (git_blob_sha1((self.repo / "impl.py").read_bytes()),),
            )
        cache.read_only = True
        cache.conn.execute("PRAGMA query_only=ON")
        with patch(
            "hamlets.core.snapshot.extract_file_facts", wraps=extract_file_facts
        ) as parse:
            snap = SourceSnapshot.from_worktree(self.repo, cache)
            parse.assert_not_called()
            self.assertEqual(snap.get_bodies(paths), expected)
            self.assertEqual(snap.get_bodies(paths), expected)
            parse.assert_called_once_with(src)
        self.assertEqual(
            cache.conn.execute("SELECT COUNT(*) FROM body_blobs").fetchone()[0], 1
        )

    def test_shadowed_calls_do_not_count_as_imported_functions(self):
        (self.repo / "shadow.py").write_text(
            "from impl import lookup\n"
            "from client import use\n"
            "import impl\n"
            "def by_arg(lookup): return lookup(1)\n"
            "def by_local(fn):\n"
            "    lookup = fn\n"
            "    return lookup(2)\n"
            "def by_module(impl): return impl.lookup(3)\n"
            "def indirect(use): return use(4)\n"
            "def real(): return use(5)\n"
            "def callback(lookup): return lookup\n"
            "def imported():\n"
            "    from impl import lookup as direct\n"
            "    return direct(6)\n"
        )
        for mode in (False, True):
            with self.subTest(exhaustive=mode):
                self.assertEqual(
                    self.calls(mode),
                    [
                        ("client.py", 2, 1),
                        ("client.py", 4, 1),
                        ("shadow.py", 10, 2),
                        ("shadow.py", 14, 1),
                    ],
                )

    def test_class_namespace_changes_after_assignment(self):
        (self.repo / "bindings.py").write_text(
            "from impl import lookup\n"
            "class Bindings:\n"
            "    before = lookup(1)\n"
            "    lookup = staticmethod(str)\n"
            "    after = lookup(2)\n"
        )
        self.assertEqual(
            [x for x in self.calls() if x[0] == "bindings.py"], [("bindings.py", 3, 1)]
        )

    def test_qualified_constructors_and_method_receivers_respect_parameters(self):
        (self.repo / "engine.py").write_text(
            "class Engine:\n    def __init__(self): pass\n    def run(self): pass\n"
        )
        (self.repo / "consumer.py").write_text(
            "import engine\n"
            "from engine import Engine\n"
            "def factory(engine): return engine.Engine()\n"
            "def allocate(Engine): return object.__new__(Engine)\n"
            "def method(Engine): return Engine.run(None)\n"
            "def real(): return engine.Engine()\n"
            "def call(): return Engine.run(None)\n"
        )
        for target, relation, lines in [
            ("Engine", "constructs", [6]),
            ("Engine.__init__", "constructs", [6]),
            ("Engine.run", "delegates", [7]),
        ]:
            with self.subTest(target=target):
                rep = analyze_symbol(
                    self.repo,
                    "engine.py::" + target,
                    adapter="generic",
                    cache_path=self.db,
                )
                self.assertEqual(
                    [
                        e.line
                        for e in rep.facts_external
                        if e.path == "consumer.py" and e.relation == relation
                    ],
                    lines,
                )

    def test_uncreatable_default_cache_dir_falls_back_to_memory(self):
        blocker = self.repo.parent / "not_a_dir"
        blocker.write_text("file")
        with patch.dict(os.environ, {"HAMLETS_CACHE_DIR": str(blocker / "nested")}):
            cache = BlobAstCache()
            self.addCleanup(cache.close)
            self.assertTrue(cache.read_only)
            snap = SourceSnapshot.from_worktree(self.repo, cache)
            self.assertIn("impl.py", snap.path_to_sha)
            self.assertIn(snap.path_to_sha["impl.py"], snap.decls)
