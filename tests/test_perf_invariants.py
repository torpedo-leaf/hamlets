"""Regression tests for performance invariants, cache framing, parallel fallback,
multi-symbol batching, HamletsSession promotion, and `hamlets batch` JSONL mode."""

from __future__ import annotations

import io
import json
import sqlite3
import subprocess
import tempfile
import unittest
import zlib
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from hamlets.api import (
    HamletsSession,
    analyze_diff,
    analyze_focus,
    analyze_symbol,
    analyze_symbols,
)
from hamlets.cli import main as cli_main
from hamlets.core.graph import SnapshotGraph
from hamlets.core.index import extract_decl_and_tokens, extract_file_facts
from hamlets.core.snapshot import (
    BlobAstCache,
    SourceSnapshot,
    _dump_tokens,
    _load_tokens,
    git_blob_sha1,
)


def _write(repo: Path, rel: str, content: str) -> None:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


class TestPerfInvariants(unittest.TestCase):
    def test_cold_snapshot_indexes_decls_only_and_defers_bodies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _write(repo, "pkg/a.py", "def target(x):\n    return x + 1\n")
            _write(
                repo,
                "pkg/b.py",
                "from pkg.a import target\ndef caller():\n    return target(1)\n",
            )
            _write(
                repo, "pkg/unrelated.py", "def noise():\n    return sum(range(10))\n"
            )
            db = Path(tmp) / "cache.sqlite"

            cache = BlobAstCache(db)
            try:
                snap = SourceSnapshot.from_worktree(repo, cache)
                self.assertEqual(len(snap.decls), 3)
            finally:
                cache.close()

            with closing(sqlite3.connect(db)) as conn:
                n_decl = conn.execute("SELECT COUNT(*) FROM decl_blobs").fetchone()[0]
                n_body = conn.execute("SELECT COUNT(*) FROM body_blobs").fetchone()[0]
            self.assertEqual(n_decl, 3)
            self.assertEqual(n_body, 0)

            rep = analyze_symbol(
                repo, "pkg/a.py::target", adapter="generic", cache_path=db
            )
            self.assertEqual(
                [(f.path, f.symbol) for f in rep.facts_external],
                [("pkg/b.py", "caller")],
            )
            with closing(sqlite3.connect(db)) as conn:
                n_body_after = conn.execute(
                    "SELECT COUNT(*) FROM body_blobs"
                ).fetchone()[0]
            self.assertEqual(n_body_after, 2)

    def test_lazy_focus_avoids_indexing_unrelated_repo_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _write(
                repo,
                "python/sglang/srt/layers/attention/attention_registry.py",
                (
                    "class MyBackend:\n    pass\n\n"
                    "@register_attention_backend('custom')\n"
                    "def create_custom(runner):\n"
                    "    return MyBackend(runner)\n"
                ),
            )
            for idx in range(25):
                _write(
                    repo,
                    f"python/sglang/srt/unrelated/mod_{idx}.py",
                    f"def fn_{idx}():\n    return {idx}\n",
                )
            db = Path(tmp) / "cache.sqlite"

            rep = analyze_focus(repo, attn_backend="custom", cache_path=db)
            syms = {e.symbol for e in rep.groups["attention_backend"].selected}
            self.assertIn("MyBackend", syms)
            with closing(sqlite3.connect(db)) as conn:
                n_decl = conn.execute("SELECT COUNT(*) FROM decl_blobs").fetchone()[0]
            self.assertEqual(n_decl, 1)

    def test_empty_parent_init_prunes_siblings_while_preserving_bare_import_exhaustive_parity(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _write(repo, "pkg/__init__.py", "")
            _write(
                repo,
                "pkg/target_mod.py",
                "class Target:\n    def run(self):\n        return 1\n",
            )
            _write(
                repo, "pkg/reexp.py", "from pkg.target_mod import Target as Renamed\n"
            )
            _write(repo, "pkg/other_mod.py", "class Other:\n    pass\n")
            _write(
                repo,
                "pkg/use_other.py",
                "from pkg import other_mod\ndef f():\n    return other_mod.Other()\n",
            )
            _write(
                repo,
                "pkg/use_target.py",
                "from pkg import target_mod\ndef g():\n    t = target_mod.Target()\n    return t.run()\n",
            )
            _write(
                repo,
                "bare_caller.py",
                "import pkg\ndef h():\n    x = pkg.reexp.Renamed()\n    return x.run()\n",
            )
            _write(repo, "outer/__init__.py", "")
            _write(repo, "outer/sub/__init__.py", "")
            _write(repo, "outer/sub/core.py", "class S:\n    def go(self): return 1\n")
            _write(
                repo, "outer/sub/reexp.py", "from outer.sub.core import S as AliasS\n"
            )
            _write(
                repo,
                "from_subpkg_caller.py",
                "from outer import sub\ndef k():\n    x = sub.reexp.AliasS()\n    return x.go()\n",
            )
            db = Path(tmp) / "cache.sqlite"

            rep_def = analyze_symbol(
                repo,
                "pkg/target_mod.py::Target.run",
                adapter="generic",
                cache_path=db,
                exhaustive=False,
            )
            rep_exh = analyze_symbol(
                repo,
                "pkg/target_mod.py::Target.run",
                adapter="generic",
                cache_path=db,
                exhaustive=True,
            )
            calls_def = sorted(
                (f.path, f.symbol, f.relation) for f in rep_def.facts_external
            )
            calls_exh = sorted(
                (f.path, f.symbol, f.relation) for f in rep_exh.facts_external
            )
            self.assertEqual(calls_def, calls_exh)
            self.assertIn(("bare_caller.py", "h", "calls"), calls_def)
            self.assertIn(("pkg/use_target.py", "g", "calls"), calls_def)
            # `use_other.py` must NOT be pulled through empty `pkg/__init__.py`
            self.assertLess(
                rep_def.stats["candidate_body_files"],
                rep_exh.stats["candidate_body_files"],
            )

            rep_sub_def = analyze_symbol(
                repo,
                "outer/sub/core.py::S.go",
                adapter="generic",
                cache_path=db,
                exhaustive=False,
            )
            rep_sub_exh = analyze_symbol(
                repo,
                "outer/sub/core.py::S.go",
                adapter="generic",
                cache_path=db,
                exhaustive=True,
            )
            self.assertEqual(
                sorted(
                    (f.path, f.symbol, f.relation) for f in rep_sub_def.facts_external
                ),
                sorted(
                    (f.path, f.symbol, f.relation) for f in rep_sub_exh.facts_external
                ),
            )
            self.assertIn(
                ("from_subpkg_caller.py", "k", "calls"),
                [(f.path, f.symbol, f.relation) for f in rep_sub_def.facts_external],
            )

    def test_framed_token_codec_rejects_corruption_and_newline_literals(self) -> None:
        with self.assertRaises(ValueError):
            _load_tokens(zlib.compress(b"caller"))
        with self.assertRaises(ValueError):
            _load_tokens(zlib.compress(b"HTOK1:2\nonly_one"))
        self.assertEqual(_load_tokens(_dump_tokens(frozenset())), frozenset())

        src = b'def f():\n    return "hello\\n"\n'
        _, toks = extract_decl_and_tokens(src)
        self.assertNotIn("hello\n", toks)
        self.assertNotIn("", toks)
        self.assertEqual(_load_tokens(_dump_tokens(toks)), toks)

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _write(repo, "a.py", "def target(): return 1\n")
            _write(repo, "b.py", "from a import target\ndef use(): return target()\n")
            db = Path(tmp) / "cache.sqlite"
            rep0 = analyze_symbol(
                repo, "a.py::target", adapter="generic", cache_path=db
            )
            self.assertEqual(
                [(f.path, f.symbol) for f in rep0.facts_external], [("b.py", "use")]
            )

            # Poison b.py tokens_blob with bare zlib text; must be rejected and recovered cleanly
            sha_b = git_blob_sha1((repo / "b.py").read_bytes())
            with closing(sqlite3.connect(db)) as conn:
                conn.execute(
                    "UPDATE decl_blobs SET tokens_blob = ? WHERE blob_sha = ?",
                    (zlib.compress(b"use"), sha_b),
                )
                conn.commit()
            rep1 = analyze_symbol(
                repo, "a.py::target", adapter="generic", cache_path=db
            )
            self.assertEqual(
                [(f.path, f.symbol) for f in rep1.facts_external], [("b.py", "use")]
            )

    def test_readonly_fallback_with_load_tokens_false_preserves_tokens(self) -> None:
        raw = b"def my_target(): return 1\n"
        sha = git_blob_sha1(raw)
        cache = BlobAstCache(Path("/nonexistent_ro_hamlets/c.db"))
        try:
            cache.read_only = False
            cache.conn.execute("PRAGMA query_only=ON")
            snap = SourceSnapshot(
                Path("."),
                None,
                {"a.py": sha},
                {sha: raw},
                "M",
                False,
                cache,
                load_tokens=False,
            )
            self.assertIn("my_target", snap.get_tokens("a.py"))
        finally:
            cache.close()

    def test_guard_signal_bfs_order_and_decl_extractor_parity(self) -> None:
        src = (
            b"from __future__ import annotations\n"
            b"import os\n"
            b"__all__ = ['Foo']\n"
            b"Alias = int\n"
            b"class Foo:\n"
            b"    x: int = 1\n"
            b"    def __init__(self, a: Alias = 0):\n"
            b"        self.v = a\n"
            b"    def check(self):\n"
            b"        return 1 if first(self.x) + second(self.y) else 0\n"
        )
        d1, t1 = extract_decl_and_tokens(src)
        d2, b2, t2 = extract_file_facts(src)
        self.assertEqual(d1, d2)
        self.assertEqual(t1, t2)
        check_scope = next(s for s in b2.scopes if s.owner_func == "check")
        self.assertEqual(check_scope.guards[0].helper_calls, ("first", "second"))
        self.assertEqual(check_scope.guards[0].self_attr_reads, ("x", "y"))

    def test_dual_snapshot_reuse_and_lazy_base_graph_in_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init")
            _git(repo, "config", "user.email", "t@example.com")
            _git(repo, "config", "user.name", "t")
            _write(repo, "pkg/a.py", "def keep(x):\n    return x\n")
            _write(
                repo,
                "pkg/b.py",
                "from pkg.a import keep\ndef use():\n    return keep(1)\n",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "init")
            _write(repo, "pkg/a.py", "def keep(x, y=1):\n    return x + y\n")
            db = Path(tmp) / "cache.sqlite"

            rep = analyze_diff(repo, base="HEAD", adapter="generic", cache_path=db)
            # No deleted symbols -> base_graph stays unbuilt (0.0 ms)
            self.assertEqual(rep.stats["base_phase1_ms"], 0.0)
            self.assertEqual(
                [(f.path, f.symbol) for f in rep.facts_external], [("pkg/b.py", "use")]
            )

    def test_parallel_executor_failure_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            for i in range(4):
                _write(repo, f"m{i}.py", f"def f{i}(): return {i}\n")
            db = Path(tmp) / "cache.sqlite"
            with (
                patch("hamlets.core.snapshot._PARALLEL_THRESHOLD", 2),
                patch(
                    "hamlets.core.snapshot._make_parallel_executor",
                    side_effect=PermissionError("no shm"),
                ),
            ):
                cache = BlobAstCache(db)
                try:
                    snap = SourceSnapshot.from_worktree(repo, cache)
                    self.assertEqual(len(snap.decls), 4)
                finally:
                    cache.close()

    def test_multi_symbol_cli_session_promotion_and_batch_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _write(
                repo,
                "python/sglang/srt/layers/attention/attention_registry.py",
                (
                    "class FastAttn:\n    def run(self): return 1\n\n"
                    "@register_attention_backend('fast')\n"
                    "def create_fast(runner):\n"
                    "    return FastAttn()\n"
                ),
            )
            _write(repo, "pkg/core.py", "def alpha(): return 1\ndef beta(): return 2\n")
            _write(
                repo,
                "pkg/use.py",
                "from pkg.core import alpha, beta\ndef call_both(): return alpha() + beta()\n",
            )
            cache_dir = Path(tmp) / "cache"

            # 1. HamletsSession: start lazy for focus, then promote cleanly for impact
            with HamletsSession(repo, cache_path=cache_dir / "s.sqlite") as sess:
                frep = sess.analyze_focus(attn_backend="fast")
                self.assertIn(
                    "FastAttn",
                    {e.symbol for e in frep.groups["attention_backend"].selected},
                )
                ireps = sess.analyze_symbols(
                    ["pkg/core.py::alpha", "pkg/core.py::beta"]
                )
                self.assertEqual(len(ireps), 2)
                self.assertEqual(
                    [(f.path, f.symbol) for f in ireps[0].facts_external],
                    [("pkg/use.py", "call_both")],
                )
                self.assertEqual(
                    [(f.path, f.symbol) for f in ireps[1].facts_external],
                    [("pkg/use.py", "call_both")],
                )

            # 2. Stateless analyze_symbols
            reps = analyze_symbols(
                repo,
                ["pkg/core.py::alpha", "pkg/core.py::beta"],
                adapter="generic",
                cache_path=cache_dir / "s2.sqlite",
            )
            self.assertEqual(len(reps), 2)

            # 3. Default repeatable CLI `--symbol A --symbol B --format json`
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "impact",
                        "--repo",
                        str(repo),
                        "--adapter",
                        "generic",
                        "--symbol",
                        "pkg/core.py::alpha",
                        "--symbol",
                        "pkg/core.py::beta",
                        "--format",
                        "json",
                        "--cache-dir",
                        str(cache_dir),
                    ]
                )
            self.assertEqual(rc, 0)
            multi_json = json.loads(buf.getvalue())
            self.assertEqual(multi_json["mode"], "symbols")
            self.assertEqual(multi_json["count"], 2)
            self.assertEqual(
                multi_json["reports"][0]["targets"][0]["symbol"], "pkg/core.py::alpha"
            )
            self.assertEqual(
                multi_json["reports"][1]["targets"][0]["symbol"], "pkg/core.py::beta"
            )

            # 4. Optional `hamlets batch` stdin JSONL mode (mixed focus + impact + invalid type/line recovery)
            requests = (
                "\n".join(
                    [
                        json.dumps({"id": 1, "cmd": "focus", "attn_backend": "fast"}),
                        json.dumps(
                            {
                                "id": 2,
                                "cmd": "impact",
                                "symbol": "pkg/core.py::alpha",
                                "format": "agent",
                            }
                        ),
                        json.dumps(
                            {
                                "id": 3,
                                "cmd": "impact",
                                "symbols": ["pkg/core.py::alpha", "pkg/core.py::beta"],
                            }
                        ),
                        json.dumps(
                            {
                                "id": 4,
                                "cmd": "impact",
                                "symbol": "pkg/core.py::missing_sym",
                            }
                        ),
                        json.dumps({"id": 5, "cmd": "focus", "overlap": "false"}),
                        json.dumps({"id": 6, "cmd": "focus", "role": 123}),
                        "{not valid json",
                    ]
                )
                + "\n"
            )
            buf_b = io.StringIO()
            with patch("sys.stdin", io.StringIO(requests)), redirect_stdout(buf_b):
                rc_b = cli_main(
                    ["batch", "--repo", str(repo), "--cache-dir", str(cache_dir)]
                )
            self.assertEqual(rc_b, 0)
            lines = [
                json.loads(ln) for ln in buf_b.getvalue().splitlines() if ln.strip()
            ]
            self.assertEqual(len(lines), 7)
            self.assertTrue(lines[0]["ok"] and lines[0]["id"] == 1)
            self.assertTrue(
                lines[1]["ok"]
                and lines[1]["id"] == 2
                and "call_both" in lines[1]["text"]
            )
            self.assertTrue(
                lines[2]["ok"] and lines[2]["id"] == 3 and len(lines[2]["results"]) == 2
            )
            self.assertFalse(lines[3]["ok"] and lines[3]["id"] == 4)
            self.assertFalse(lines[4]["ok"])
            self.assertEqual(lines[4]["id"], 5)
            self.assertFalse(lines[5]["ok"])
            self.assertEqual(lines[5]["id"], 6)
            self.assertFalse(lines[6]["ok"])

    def test_shared_graph_dynamic_all_parity_lazy_subclasses_batch_diff_and_failfast_focus(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init")
            _git(repo, "config", "user.email", "t@example.com")
            _git(repo, "config", "user.name", "t")
            _write(
                repo,
                "dyn.py",
                "__all__ = [k for k in globals()]\nclass Foo:\n    def m1(self): return 1\n    def m2(self): return 2\n",
            )
            _write(repo, "a_star.py", "from dyn import *\nclass C1(Foo):\n    pass\n")
            _write(
                repo, "sub.py", "from dyn import Foo\nclass SubFoo(Foo):\n    pass\n"
            )
            _write(
                repo,
                "z_caller.py",
                "from dyn import *\nclass C2(Foo):\n    pass\ndef use():\n    f = Foo()\n    return f.m1() + f.m2()\n",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "init")
            _write(
                repo,
                "dyn.py",
                "__all__ = [k for k in globals()]\nclass Foo:\n    def m1(self, x=0): return 1 + x\n    def m2(self): return 2\n",
            )
            db = Path(tmp) / "cache.sqlite"

            # 1. Shared SnapshotGraph preserves UnresolvedItem(kind='dynamic_all') across >=2 star-importers & consecutive queries
            reps = analyze_symbols(
                repo,
                ["dyn.py::Foo.m1", "dyn.py::Foo.m2"],
                adapter="generic",
                cache_path=db,
            )
            self.assertIn("dynamic_all", [u.kind for u in reps[0].unresolved])
            self.assertIn("dynamic_all", [u.kind for u in reps[1].unresolved])

            # 2. Lazy SnapshotGraph.get_transitive_subclasses promotes to full hierarchy
            cache = BlobAstCache(db)
            try:
                snap = SourceSnapshot.from_worktree(
                    repo,
                    cache,
                    eager_path_filter=lambda _: {"dyn.py"},
                    load_tokens=False,
                )
                g_lazy = SnapshotGraph(
                    snap, lazy=True, preload_paths={"dyn.py"}, discover_registry=False
                )
                subs = g_lazy.get_transitive_subclasses("dyn.py::Foo")
                self.assertIn("sub.py::SubFoo", subs)
            finally:
                cache.close()

            # 3. GenericAdapter focus loads zero files; non-FocusProvider adapter fails fast before indexing
            with HamletsSession(
                repo, adapter="generic", cache_path=Path(tmp) / "ff.sqlite"
            ) as sess:
                frep_gen = sess.analyze_focus(arch="Foo")
                self.assertEqual(frep_gen.unresolved[0].kind, "adapter_drift")
                self.assertEqual(len(sess._snapshot.decls), 0)
            with HamletsSession(
                repo, adapter="generic", cache_path=Path(tmp) / "ff2.sqlite"
            ) as sess2:
                sess2.adapter = object()  # type: ignore[assignment]
                with self.assertRaises(ValueError):
                    sess2.analyze_focus(arch="Foo")
                self.assertIsNone(sess2._graph)

            # 4. Pinned-revision HamletsSession retains and reuses graph on matching analyze_diff(head=rev)
            with HamletsSession(
                repo, rev="HEAD", adapter="generic", cache_path=Path(tmp) / "pin.sqlite"
            ) as psess:
                r_d1 = psess.analyze_diff(base="HEAD", head="HEAD")
                self.assertIsNotNone(psess._graph)
                g_ref = psess._graph
                r_d2 = psess.analyze_diff(base="HEAD", head="HEAD")
                self.assertIs(psess._graph, g_ref)
                self.assertEqual(len(r_d1.targets), 0)
                self.assertEqual(len(r_d2.targets), 0)

            # 5. hamlets batch `cmd: diff` handles omitted/empty-list/empty-string path_prefixes cleanly
            reqs = (
                "\n".join(
                    [
                        json.dumps({"id": 1, "cmd": "diff", "base": "HEAD"}),
                        json.dumps(
                            {
                                "id": 2,
                                "cmd": "diff",
                                "base": "HEAD",
                                "path_prefixes": [],
                            }
                        ),
                        json.dumps(
                            {
                                "id": 3,
                                "cmd": "diff",
                                "base": "HEAD",
                                "path_prefixes": "",
                            }
                        ),
                    ]
                )
                + "\n"
            )
            buf = io.StringIO()
            with patch("sys.stdin", io.StringIO(reqs)), redirect_stdout(buf):
                rc = cli_main(
                    [
                        "batch",
                        "--repo",
                        str(repo),
                        "--adapter",
                        "generic",
                        "--cache-dir",
                        str(Path(tmp) / "bc"),
                    ]
                )
            self.assertEqual(rc, 0)
            out = [json.loads(ln) for ln in buf.getvalue().splitlines() if ln.strip()]
            self.assertEqual(len(out), 3)
            self.assertTrue(out[0]["ok"] and out[0]["result"]["targets"])
            self.assertTrue(out[1]["ok"] and out[1]["result"]["targets"])
            self.assertTrue(out[2]["ok"] and out[2]["result"]["targets"])


if __name__ == "__main__":
    unittest.main()
