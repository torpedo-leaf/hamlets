"""Regression and contract tests for Hamlets v0.1.0 agent-first upgrades."""

from __future__ import annotations

import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from hamlets import __version__
from hamlets.api import (
    HamletsSession,
    analyze_diff,
    analyze_focus,
    analyze_locate,
    analyze_symbol,
)
from hamlets.cli import main
from hamlets.core.cache import BlobAstCache
from hamlets.core.graph_primitives import SymbolLookupError
from hamlets.core.snapshot import SourceSnapshot


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _init_repo(repo: Path, files: dict[str, str]) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    for rel, content in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    return _git(repo, "rev-parse", "HEAD")


class TestV010AgentFirst(unittest.TestCase):
    def test_cache_self_repairs_corrupt_decl_tokens_and_body_on_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            db = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/mod.py": (
                        "class Worker:\n    def run(self, x):\n        return x + 1\n"
                    )
                },
            )
            # First run populates both decl_blobs and body_blobs.
            with BlobAstCache(db) as c1:
                s1 = SourceSnapshot.from_worktree(repo, c1)
                sha = s1.path_to_sha["pkg/mod.py"]
                bodies1 = s1.get_bodies({"pkg/mod.py"})
                self.assertIn("pkg/mod.py", bodies1)

            # Corrupt decl, tokens, and body rows.
            with closing(sqlite3.connect(db)) as conn:
                conn.execute(
                    "UPDATE decl_blobs SET decl_blob = ?, tokens_blob = ? WHERE blob_sha = ?",
                    (b"corrupt-decl", b"corrupt-tok", sha),
                )
                conn.execute(
                    "UPDATE body_blobs SET body_blob = ? WHERE blob_sha = ?",
                    (b"corrupt-body", sha),
                )
                conn.commit()

            # Second run must recover and overwrite the corrupt rows.
            with BlobAstCache(db) as c2:
                s2 = SourceSnapshot.from_worktree(repo, c2)
                self.assertEqual(s2.get_decl("pkg/mod.py").classes[0].name, "Worker")
                b2 = s2.get_bodies({"pkg/mod.py"})
                self.assertIn("pkg/mod.py", b2)

            # Third run must hit the repaired cache cleanly with zero re-parses.
            with BlobAstCache(db) as c3:
                s3 = SourceSnapshot.from_worktree(repo, c3)
                self.assertEqual(s3.stats.cache_misses, 0)
                self.assertGreaterEqual(s3.stats.cache_hits, 1)
                with patch(
                    "hamlets.core.snapshot.extract_file_facts",
                    side_effect=AssertionError("body should hit repaired cache"),
                ):
                    b3 = s3.get_bodies({"pkg/mod.py"})
                    self.assertIn("pkg/mod.py", b3)

    def test_cache_readonly_fallback_does_not_leak_and_concurrent_processes_succeed(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            db = Path(td) / "cache" / "ast_cache_v2.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/a.py": "def f(x):\n    return x + 1\n",
                    "pkg/b.py": "from pkg.a import f\ndef g():\n    return f(2)\n",
                },
            )
            # Concurrent subprocesses sharing the same SQLite cache must all exit cleanly.
            cmd = [
                sys.executable,
                "-m",
                "hamlets.cli",
                "impact",
                "--repo",
                str(repo),
                "--cache-dir",
                str(db.parent),
                "--symbol",
                "pkg/a.py::f",
                "--format",
                "json",
            ]
            procs = [
                subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                for _ in range(4)
            ]
            for p in procs:
                out, err = p.communicate(timeout=30)
                self.assertEqual(p.returncode, 0, err.decode("utf-8", errors="replace"))
                data = json.loads(out.decode("utf-8"))
                self.assertEqual(data["repo"]["adapter"], "generic")
                self.assertTrue(
                    any(x["symbol"] == "g" for x in data["facts"]["external_impact"])
                )

            # Read-only cache directory must fall back cleanly without raising or leaking.
            ro_dir = Path(td) / "ro_cache"
            ro_dir.mkdir()
            ro_db = ro_dir / "ast_cache_v2.sqlite"
            with BlobAstCache(ro_db) as warm:
                SourceSnapshot.from_worktree(repo, warm)
            os.chmod(ro_db, 0o444)
            os.chmod(ro_dir, 0o555)
            try:
                rep = analyze_symbol(
                    repo, "pkg/a.py::f", adapter="auto", cache_path=ro_db
                )
                self.assertTrue(any(f.symbol == "g" for f in rep.facts_external))
            finally:
                os.chmod(ro_dir, 0o755)
                os.chmod(ro_db, 0o644)

    def test_session_worktree_diff_reflects_mid_session_edits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            db = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/core.py": "def calc(x):\n    return x + 1\n",
                    "pkg/user.py": "from pkg.core import calc\ndef run():\n    return calc(1)\n",
                },
            )
            with HamletsSession(repo, adapter="auto", cache_path=db) as sess:
                r0 = sess.analyze_symbol("pkg/core.py::calc")
                self.assertTrue(any(f.symbol == "run" for f in r0.facts_external))

                # Edit disk after session has already cached an earlier working-tree graph.
                (repo / "pkg/core.py").write_text(
                    "def calc(x, scale=1):\n    return (x + 1) * scale\n\n"
                    "def fresh_helper(y):\n    return y * 2\n",
                    encoding="utf-8",
                )
                (repo / "pkg/user.py").write_text(
                    "from pkg.core import calc, fresh_helper\n"
                    "def run():\n    return calc(1) + fresh_helper(2)\n",
                    encoding="utf-8",
                )

                sess_diff = sess.analyze_diff(base="HEAD")
                fresh_diff = analyze_diff(
                    repo, base="HEAD", adapter="auto", cache_path=db
                )

                sess_syms = sorted(t.symbol for t in sess_diff.targets)
                fresh_syms = sorted(t.symbol for t in fresh_diff.targets)
                self.assertEqual(sess_syms, fresh_syms)
                self.assertIn("pkg/core.py::fresh_helper", sess_syms)

    def test_adapter_auto_detection_uses_root_anchors_and_preserves_lazy_contracts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. Nested fixture paths must NOT misclassify a non-SGLang repo as sglang.
            nested_repo = Path(td) / "nested_repo"
            _init_repo(
                nested_repo,
                {
                    "pkg/app.py": "def run():\n    return 1\n",
                    "tests/fixtures/sglang_minimal/python/sglang/srt/models/mini.py": (
                        "class Mini:\n    pass\nEntryClass = Mini\n"
                    ),
                },
            )
            with HamletsSession(
                nested_repo, adapter="auto", cache_path=Path(td) / "c1.sqlite"
            ) as sess:
                frep = sess.analyze_focus(arch="Mini")
                self.assertEqual(frep.repo["adapter"], "generic")
                self.assertEqual(frep.unresolved[0].kind, "adapter_drift")
                # Generic auto focus must keep zero declaration loading.
                assert sess._snapshot is not None
                self.assertEqual(len(sess._snapshot.decls), 0)

            # 2. Root-anchored SGLang layout selects sglang and preserves lazy Focus.
            sg_repo = Path(td) / "sg_repo"
            _init_repo(
                sg_repo,
                {
                    "python/sglang/srt/layers/attention/attention_registry.py": (
                        "class MiniAttn: pass\n"
                        "@register_attention_backend('mini')\n"
                        "def create_mini(runner):\n"
                        "    return MiniAttn()\n"
                    ),
                    "python/sglang/srt/unrelated.py": "def unused(): return 0\n",
                },
            )
            with HamletsSession(
                sg_repo, adapter="auto", cache_path=Path(td) / "c2.sqlite"
            ) as sess2:
                frep2 = sess2.analyze_focus(attn_backend="mini")
                self.assertEqual(frep2.repo["adapter"], "sglang")
                assert sess2._snapshot is not None
                self.assertEqual(len(sess2._snapshot.decls), 1)

            # 3. Diff auto detection picks generic on generic repo and sglang on sglang repo.
            (nested_repo / "pkg/app.py").write_text("def run():\n    return 2\n")
            drep = analyze_diff(
                nested_repo,
                base="HEAD",
                adapter="auto",
                cache_path=Path(td) / "c3.sqlite",
            )
            self.assertEqual(drep.repo["adapter"], "generic")

    def test_line_resolution_closure_note_hidden_path_and_mro_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            db = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    ".hidden/util.py": "def secret_fn():\n    return 1\n",
                    "pkg/base.py": (
                        "class Base:\n    def run(self):\n        return 1\n"
                    ),
                    "pkg/child.py": (
                        "from external_lib import ExtBase\n"
                        "from pkg.base import Base\n\n"
                        "class CleanChild(Base):\n"
                        "    def local_fn(self):\n"
                        "        def inner():\n"
                        "            return 42\n"
                        "        return inner()\n\n"
                        "class ExternalChild(ExtBase, Base):\n"
                        "    pass\n\n"
                        "class RebindChild(Base):\n"
                        "    def __init__(self, thinker):\n"
                        "        self.thinker = thinker\n"
                        "        self.forward = self.thinker.forward\n"
                    ),
                    "pkg/caller.py": (
                        "from pkg.child import CleanChild\n"
                        "def go():\n"
                        "    return CleanChild().local_fn()\n"
                    ),
                },
            )
            # Leading `.hidden/` path is not mangled by path normalization.
            hidden_rep = analyze_symbol(
                repo, ".hidden/util.py::secret_fn", adapter="auto", cache_path=db
            )
            self.assertEqual(hidden_rep.targets[0].symbol, ".hidden/util.py::secret_fn")

            # Line inside nested function resolves to enclosing queryable method with note.
            line_rep = analyze_symbol(
                repo, "pkg/child.py:7", adapter="auto", cache_path=db
            )
            self.assertEqual(
                line_rep.targets[0].symbol, "pkg/child.py::CleanChild.local_fn"
            )
            self.assertIn("nested function", line_rep.targets[0].fallback_reason)
            self.assertTrue(any(f.symbol == "go" for f in line_rep.facts_external))

            # Line outside any declaration raises no_enclosing_symbol with nearest suggestions.
            with self.assertRaises(SymbolLookupError) as ctx_top:
                analyze_symbol(repo, "pkg/child.py:1", adapter="auto", cache_path=db)
            self.assertEqual(ctx_top.exception.error_code, "no_enclosing_symbol")
            self.assertTrue(ctx_top.exception.suggestions)

            # Missing path prefix suggests full canonical path.
            with self.assertRaises(SymbolLookupError) as ctx_path:
                analyze_symbol(
                    repo, "child.py::CleanChild.local_fn", adapter="auto", cache_path=db
                )
            self.assertEqual(ctx_path.exception.error_code, "path_not_found")
            self.assertIn(
                "pkg/child.py::CleanChild.local_fn", ctx_path.exception.suggestions
            )

            # MRO inherited method points to Base provider without silently rewriting.
            with self.assertRaises(SymbolLookupError) as ctx_mro:
                analyze_symbol(
                    repo, "pkg/child.py::CleanChild.run", adapter="auto", cache_path=db
                )
            self.assertEqual(ctx_mro.exception.error_code, "member_not_found")
            self.assertIn("pkg/base.py::Base.run", ctx_mro.exception.suggestions)
            self.assertIn("inherited from MRO provider", str(ctx_mro.exception))

            # External unresolved base warns about possible shadowing.
            with self.assertRaises(SymbolLookupError) as ctx_ext:
                analyze_symbol(
                    repo,
                    "pkg/child.py::ExternalChild.run",
                    adapter="auto",
                    cache_path=db,
                )
            self.assertIn("ExtBase", str(ctx_ext.exception))
            self.assertIn("may shadow", str(ctx_ext.exception))

            # Instance method rebind surfaces self rebind hint.
            with self.assertRaises(SymbolLookupError) as ctx_rb:
                analyze_symbol(
                    repo,
                    "pkg/child.py::RebindChild.forward",
                    adapter="auto",
                    cache_path=db,
                )
            self.assertIn("rebound on self", str(ctx_rb.exception))
            self.assertIn("self.thinker.forward", str(ctx_rb.exception))

    def test_locate_modes_lazy_indexing_and_impact_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            db = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/a.py": (
                        "class Alpha:\n"
                        "    flag: bool = True\n"
                        "    @property\n"
                        "    def val(self):\n"
                        "        return 1\n"
                        "    @val.setter\n"
                        "    def val(self, v):\n"
                        "        pass\n"
                        "def top_fn(a, b=1):\n"
                        "    return a + b\n"
                    ),
                    "pkg/b.py": "class Beta:\n    def helper(self): return 2\n",
                    "other/c.py": "def top_fn_extra():\n    return 3\n",
                },
            )
            # `--file` only indexes the target file, and every emitted ID round-trips through Impact.
            frep = analyze_locate(repo, file="pkg/a.py", cache_path=db)
            self.assertEqual(frep.stats["indexed_files"], 1)
            syms = [it.symbol for it in frep.items]
            self.assertIn("pkg/a.py::Alpha.val#fget", syms)
            self.assertIn("pkg/a.py::Alpha.val#fset", syms)
            self.assertIn("pkg/a.py::top_fn", syms)
            with HamletsSession(repo, adapter="auto", cache_path=db) as sess:
                for it in frep.items:
                    irep = sess.analyze_symbol(it.symbol)
                    self.assertEqual(irep.targets[0].symbol, it.symbol)
                    self.assertEqual(irep.targets[0].line, it.line)

            # `--at` resolves setter line to `#fset` with decorator-inclusive span.
            at_rep = analyze_locate(repo, at="pkg/a.py:7", cache_path=db)
            self.assertEqual(at_rep.items[0].symbol, "pkg/a.py::Alpha.val#fset")
            self.assertEqual(at_rep.stats["indexed_files"], 1)

            # `--name` supports bounded truncation and `--path` slicing.
            nrep = analyze_locate(repo, name="top_fn", limit=1, cache_path=db)
            self.assertTrue(nrep.truncated)
            self.assertEqual(nrep.total_matches, 2)
            self.assertEqual(len(nrep.items), 1)
            self.assertIn("Truncated (1/2)", nrep.to_summary())

            sliced = analyze_locate(
                repo, name="top_fn", path_prefixes=("other/",), cache_path=db
            )
            self.assertEqual(
                [it.symbol for it in sliced.items], ["other/c.py::top_fn_extra"]
            )

    def test_cli_version_json_errors_batch_partial_and_renderer_fixes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache_dir = Path(td) / "cache"
            base_sha = _init_repo(
                repo,
                {
                    "pkg/mod.py": "def keep(): return 1\ndef gone(): return 2\n",
                    "pkg/use.py": "from pkg.mod import keep, gone\ndef run(): return keep() + gone()\n",
                    "tests/test_ref.py": "from pkg.mod import keep\ndef test_import_only(): assert keep is not None\n",
                },
            )
            # 1. --version reports package version.
            with redirect_stdout(io.StringIO()) as out:
                with self.assertRaises(SystemExit) as ex:
                    main(["--version"])
                self.assertEqual(ex.exception.code, 0)
            self.assertIn(__version__, out.getvalue())

            # 2. Invalid --rev under --format json writes structured JSON to stderr, empty stdout, rc=1.
            with (
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
            ):
                with self.assertRaises(SystemExit) as ex:
                    main(
                        [
                            "impact",
                            "--repo",
                            str(repo),
                            "--cache-dir",
                            str(cache_dir),
                            "--rev",
                            "no_such_rev_12345",
                            "--symbol",
                            "pkg/mod.py::keep",
                            "--format",
                            "json",
                        ]
                    )
                self.assertEqual(ex.exception.code, 1)
            self.assertEqual(out.getvalue(), "")
            err_json = json.loads(err.getvalue())
            self.assertFalse(err_json["ok"])
            self.assertEqual(err_json["error_code"], "git_error")
            self.assertNotIn("Traceback", err.getvalue())

            # 3. SymbolLookupError under --format json emits suggestions to stderr JSON, rc=2.
            with (
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
            ):
                with self.assertRaises(SystemExit) as ex:
                    main(
                        [
                            "impact",
                            "--repo",
                            str(repo),
                            "--cache-dir",
                            str(cache_dir),
                            "--symbol",
                            "mod.py::keep",
                            "--format",
                            "json",
                        ]
                    )
                self.assertEqual(ex.exception.code, 2)
            self.assertEqual(out.getvalue(), "")
            err_json2 = json.loads(err.getvalue())
            self.assertEqual(err_json2["error_code"], "path_not_found")
            self.assertIn("pkg/mod.py::keep", err_json2["suggestions"])

            # 4. Batch: locate, opt-in partial symbols, and clean git error message.
            batch_in = "\n".join(
                [
                    json.dumps({"id": 1, "cmd": "locate", "at": "pkg/mod.py:1"}),
                    json.dumps(
                        {
                            "id": 2,
                            "cmd": "impact",
                            "symbols": [
                                "pkg/mod.py::keep",
                                "pkg/mod.py::missing",
                                "pkg/mod.py::keep",
                            ],
                            "partial": True,
                        }
                    ),
                    json.dumps({"id": 3, "cmd": "diff", "base": "no_such_base_999"}),
                ]
            )
            with (
                patch.object(sys, "stdin", io.StringIO(batch_in)),
                redirect_stdout(io.StringIO()) as out,
            ):
                rc = main(["batch", "--repo", str(repo), "--cache-dir", str(cache_dir)])
                self.assertEqual(rc, 0)
            lines = [json.loads(x) for x in out.getvalue().strip().splitlines()]
            self.assertEqual(len(lines), 3)
            self.assertTrue(lines[0]["ok"])
            self.assertEqual(
                lines[0]["result"]["items"][0]["symbol"], "pkg/mod.py::keep"
            )
            self.assertTrue(lines[1]["ok"])
            self.assertTrue(lines[1]["partial"])
            self.assertEqual(len(lines[1]["items"]), 3)
            self.assertTrue(lines[1]["items"][0]["ok"])
            self.assertFalse(lines[1]["items"][1]["ok"])
            self.assertEqual(lines[1]["items"][1]["error_code"], "symbol_not_found")
            self.assertTrue(lines[1]["items"][2]["ok"])
            self.assertFalse(lines[2]["ok"])
            self.assertEqual(lines[2]["error_code"], "git_error")
            self.assertIn("git command failed", lines[2]["error"])

            # 5. Renderer checks: no `:0`, no `1 hits / 0 files`, and branch diff deleted hint uses base_rev.
            frep = analyze_focus(
                repo, adapter="auto", arch="Foo", cache_path=cache_dir / "f.sqlite"
            )
            ftxt = frep.to_summary()
            self.assertNotIn(":0", ftxt)
            self.assertIn("Not read (unused by active focus groups)", ftxt)

            srep = analyze_symbol(
                repo,
                "pkg/mod.py::keep",
                adapter="auto",
                cache_path=cache_dir / "s.sqlite",
            )
            stxt = srep.to_summary()
            self.assertNotIn("/ 0 files)", stxt)

            # Commit deletion on a diverged branch (`main` advances past merge-base)
            # and verify deleted rev hint uses merge-base SHA (`repo["base_rev"]`), not `main`.
            default_branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
            _git(repo, "checkout", "-b", "feat")
            (repo / "pkg/mod.py").write_text("def keep(): return 1\n", encoding="utf-8")
            (repo / "pkg/use.py").write_text(
                "from pkg.mod import keep\ndef run(): return keep()\n", encoding="utf-8"
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "delete gone on feat")
            _git(repo, "checkout", default_branch)
            (repo / "pkg/other.py").write_text("X = 1\n", encoding="utf-8")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "advance main past merge-base")
            _git(repo, "checkout", "feat")
            drep = analyze_diff(
                repo,
                base=default_branch,
                head="HEAD",
                diff_mode="branch",
                adapter="auto",
                cache_path=cache_dir / "d.sqlite",
            )
            brief = drep.to_agent_brief(max_bytes=320, include_cli_hint=True)
            self.assertIn(f"--rev {base_sha[:12]}", brief)
            self.assertNotIn(f"--rev {default_branch}", brief)

    def test_l2_regressions_fixed_rev_adapter_root_prefix_locate_focus_and_edge_contracts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1. P0-1: Fixed-rev session diff must select effective adapter from base U head
            # even when head deleted the last SGLang anchor file.
            repo1 = Path(td) / "repo_p0"
            base_sha = _init_repo(
                repo1,
                {
                    "python/sglang/srt/models/m.py": "class M: pass\nEntryClass = M\n",
                    "python/sglang/test/test_utils.py": "def helper():\n    return 1\n",
                },
            )
            (repo1 / "python/sglang/srt/models/m.py").unlink()
            (repo1 / "python/sglang/test/test_utils.py").write_text(
                "def helper():\n    return 2\n", encoding="utf-8"
            )
            _git(repo1, "add", "-A")
            _git(repo1, "commit", "-m", "remove last anchor and edit helper")
            head_sha = _git(repo1, "rev-parse", "HEAD")

            with HamletsSession(
                repo1, rev=head_sha, adapter="auto", cache_path=Path(td) / "p0.sqlite"
            ) as sess:
                # Warm head graph first (head alone looks generic).
                sess.analyze_symbol("python/sglang/test/test_utils.py::helper")
                self.assertEqual(sess.adapter.name if sess.adapter else "", "generic")
                sess_diff = sess.analyze_diff(base=base_sha, head=head_sha)
            standalone_diff = analyze_diff(
                repo1,
                base=base_sha,
                head=head_sha,
                adapter="auto",
                cache_path=Path(td) / "p0_s.sqlite",
            )
            self.assertEqual(sess_diff.repo["adapter"], "sglang")
            self.assertEqual(standalone_diff.repo["adapter"], "sglang")
            self.assertEqual(
                sorted(t.symbol for t in sess_diff.targets),
                sorted(t.symbol for t in standalone_diff.targets),
            )
            self.assertIn(
                "python/sglang/test/test_utils.py::helper",
                [t.symbol for t in sess_diff.targets],
            )

            # 2. Non-root `sglang/srt/...` (without `python/` root) stays generic under auto.
            repo2 = Path(td) / "repo_non_root"
            _init_repo(
                repo2,
                {
                    "sglang/srt/models/mini.py": "class Mini:\n    pass\nEntryClass = Mini\n"
                },
            )
            frep2 = analyze_focus(
                repo2, adapter="auto", arch="Mini", cache_path=Path(td) / "p1_1.sqlite"
            )
            self.assertEqual(frep2.repo["adapter"], "generic")

            # 3. P1-2: locate() before analyze_focus() still preloads base Focus seeds.
            fixture_repo = (
                Path(__file__).resolve().parent / "fixtures" / "sglang_minimal"
            )
            with HamletsSession(
                fixture_repo, adapter="auto", cache_path=Path(td) / "p1_2.sqlite"
            ) as sess3:
                sess3.locate(file="python/sglang/srt/models/mini.py")
                frep3 = sess3.analyze_focus(role="decode")
                self.assertIn("scheduler", frep3.groups)
                sched_entries = (
                    frep3.groups["scheduler"].selected
                    + frep3.groups["scheduler"].candidates
                )
                self.assertTrue(sched_entries)
                self.assertTrue(
                    any(
                        "::" in e.via and "scheduler.py:" in e.via
                        for e in sched_entries
                    ),
                    [e.via for e in sched_entries],
                )

            # 4. P1-3, P1-4, P1-10, P2-2: Conditional duplicate class, same-named method+attr,
            # @property nested closure, and non-stdlib `from external_lib import ABC`.
            repo4 = Path(td) / "repo_edge"
            _init_repo(
                repo4,
                {
                    "pkg/base.py": "class Base:\n    def run(self): return 1\n",
                    "pkg/dup.py": (
                        "from external_lib import ABC\n"
                        "from pkg.base import Base\n"
                        "if True:\n"
                        "    class Dup:\n"
                        "        def foo(self): return 1\n"
                        "else:\n"
                        "    class Dup:\n"
                        "        def bar(self): return 2\n"
                        "        ONLY_ELSE = 3\n"
                        "class Collide:\n"
                        "    def run(self): return 1\n"
                        "    run = staticmethod(run)\n"
                        "class PropCls:\n"
                        "    @property\n"
                        "    def val(self):\n"
                        "        def inner():\n"
                        "            return 9\n"
                        "        return inner()\n"
                        "class ExtABC(ABC, Base):\n"
                        "    pass\n"
                    ),
                },
            )
            db4 = Path(td) / "p4.sqlite"
            at_bar = analyze_locate(repo4, at="pkg/dup.py:8", cache_path=db4)
            self.assertEqual(at_bar.items[0].symbol, "pkg/dup.py::Dup")
            self.assertIn("non-canonical", at_bar.items[0].note)
            # Round-trip must succeed without SymbolLookupError.
            rt_bar = analyze_symbol(
                repo4, at_bar.items[0].symbol, adapter="auto", cache_path=db4
            )
            self.assertEqual(rt_bar.targets[0].symbol, "pkg/dup.py::Dup")

            file_rep = analyze_locate(repo4, file="pkg/dup.py", cache_path=db4)
            collide_syms = [
                it for it in file_rep.items if it.symbol == "pkg/dup.py::Collide.run"
            ]
            self.assertEqual(len(collide_syms), 1)
            self.assertEqual(collide_syms[0].granularity, "method")
            self.assertTrue(file_rep.to_json().endswith("\n"))

            at_prop_inner = analyze_locate(repo4, at="pkg/dup.py:17", cache_path=db4)
            self.assertEqual(
                at_prop_inner.items[0].symbol, "pkg/dup.py::PropCls.val#fget"
            )
            self.assertIn("nested function", at_prop_inner.items[0].note)

            with self.assertRaises(SymbolLookupError) as ctx_abc:
                analyze_symbol(
                    repo4, "pkg/dup.py::ExtABC.run", adapter="auto", cache_path=db4
                )
            self.assertIn("ABC", str(ctx_abc.exception))
            self.assertIn("may shadow", str(ctx_abc.exception))

            # 5. P1-5, P1-11, P2: argparse JSON errors, locate --max-bytes 0 / <0, missing repo diff.
            for bad_argv in (
                ["impact", "--format", "json", "--symbol", "run"],
                ["locate", "--format", "json", "--at", "pkg/dup.py:0"],
                ["focus", "--format", "json", "--set", "missing"],
            ):
                with (
                    redirect_stdout(io.StringIO()) as out,
                    redirect_stderr(io.StringIO()) as err,
                ):
                    with self.assertRaises(SystemExit) as ex:
                        main(bad_argv)
                    self.assertEqual(ex.exception.code, 2)
                self.assertEqual(out.getvalue(), "")
                payload = json.loads(err.getvalue())
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["error_code"], "invalid_request")

            # Locate --max-bytes 0 uses adaptive budget (non-empty); negative raises ValueError.
            self.assertTrue(
                file_rep.to_agent_brief(max_bytes=0).startswith("Hamlets Locate")
            )
            with self.assertRaises(ValueError):
                file_rep.to_agent_brief(max_bytes=-5)

            # Missing repo on diff reports `repo_not_found`, matching symbol/focus/locate.
            with (
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
            ):
                with self.assertRaises(SystemExit) as ex:
                    main(
                        [
                            "impact",
                            "--repo",
                            str(Path(td) / "does_not_exist"),
                            "--diff",
                            "--format",
                            "json",
                        ]
                    )
                self.assertEqual(ex.exception.code, 1)
            self.assertEqual(out.getvalue(), "")
            self.assertEqual(json.loads(err.getvalue())["error_code"], "repo_not_found")

            # 6. P1-8: diff --path preserves `.hidden/` and `../` semantics.
            repo5 = Path(td) / "repo_hidden"
            _init_repo(
                repo5,
                {
                    ".hidden/a.py": "def f(): return 1\n",
                    "hidden/b.py": "def g(): return 1\n",
                },
            )
            (repo5 / ".hidden/a.py").write_text("def f(): return 2\n", encoding="utf-8")
            (repo5 / "hidden/b.py").write_text("def g(): return 2\n", encoding="utf-8")
            d_hid = analyze_diff(
                repo5,
                base="HEAD",
                adapter="auto",
                path_prefixes=(".hidden/",),
                cache_path=Path(td) / "p5.sqlite",
            )
            self.assertEqual([t.path for t in d_hid.targets], [".hidden/a.py"])

            # 7. P1-9 & P2: non-SQLite garbage file explicitly closes the failed connection
            # and consecutive busy errors degrade to memory after bounded retries.
            garbage_db = Path(td) / "not_a_db.sqlite"
            garbage_db.write_bytes(b"definitely not a sqlite database header!!")
            closed_handles: list[bool] = []
            orig_connect = sqlite3.connect

            class _TrackedConn:
                def __init__(self, inner: sqlite3.Connection) -> None:
                    self._inner = inner

                def close(self) -> None:
                    closed_handles.append(True)
                    self._inner.close()

                def __getattr__(self, name: str) -> object:
                    return getattr(self._inner, name)

            first_wrapped = False

            def _tracking_connect(*args: object, **kwargs: object) -> object:
                nonlocal first_wrapped
                conn = orig_connect(*args, **kwargs)  # type: ignore[arg-type]
                if not first_wrapped:
                    first_wrapped = True
                    return _TrackedConn(conn)
                return conn

            with patch(
                "hamlets.core.cache.sqlite3.connect", side_effect=_tracking_connect
            ):
                with BlobAstCache(garbage_db) as c_bad:
                    self.assertTrue(c_bad.read_only)
                    self.assertGreaterEqual(len(closed_handles), 1)
                    snap_bad = SourceSnapshot.from_worktree(repo5, c_bad)
                    self.assertIn(".hidden/a.py", snap_bad.path_to_sha)

            # Consecutive SQLITE_BUSY errors degrade after 2 attempts so 3rd write skips SQLite.
            busy_db = Path(td) / "busy.sqlite"
            with BlobAstCache(busy_db) as c_busy:
                busy_exc = sqlite3.OperationalError("database is locked")
                busy_exc.sqlite_errorcode = getattr(sqlite3, "SQLITE_BUSY", 5)  # type: ignore[attr-defined]
                attempts = 0

                class _BusyConn:
                    def __enter__(self) -> _BusyConn:
                        return self

                    def __exit__(self, *args: object) -> None:
                        return None

                    def executemany(self, *args: object, **kwargs: object) -> None:
                        nonlocal attempts
                        attempts += 1
                        raise busy_exc

                    def rollback(self) -> None:
                        return None

                    def close(self) -> None:
                        return None

                orig_conn = c_busy.conn
                c_busy.conn = _BusyConn()  # type: ignore[assignment]
                try:
                    self.assertFalse(
                        c_busy.store_decl_batch_encoded([("a", b"1", b"2")])
                    )
                    self.assertFalse(
                        c_busy.store_decl_batch_encoded([("b", b"1", b"2")])
                    )
                    self.assertFalse(
                        c_busy.store_decl_batch_encoded([("c", b"1", b"2")])
                    )
                    self.assertEqual(attempts, 2)
                finally:
                    c_busy.conn = orig_conn

    def test_r2_fixes_setter_invalidation_non_preload_locate_linear_and_cross_kind(
        self,
    ) -> None:
        from hamlets.adapters.sglang import SGLangAdapter

        with tempfile.TemporaryDirectory() as td:
            # 1. Replacing session.adapter via setter invalidates stale graph & honors new extra_model_dirs,
            # and resetting `sess.adapter = None` restores original `_adapter_spec` cleanly.
            repo_set = Path(td) / "repo_set"
            set_base = _init_repo(
                repo_set,
                {
                    "python/sglang/srt/models/core.py": "class Core: pass\nEntryClass = Core\n",
                    "plugins/m.py": "class PlugM:\n    def run(self): return 1\nEntryClass = PlugM\n",
                },
            )
            (repo_set / "plugins/m.py").write_text(
                "class PlugM:\n    def run(self): return 2\nEntryClass = PlugM\n",
                encoding="utf-8",
            )
            _git(repo_set, "add", "-A")
            _git(repo_set, "commit", "-m", "edit plugin model")
            set_head = _git(repo_set, "rev-parse", "HEAD")
            with HamletsSession(
                repo_set,
                rev=set_head,
                adapter="auto",
                cache_path=Path(td) / "set.sqlite",
            ) as sess:
                sess.analyze_symbol("plugins/m.py::PlugM.run")
                sess.adapter = SGLangAdapter(extra_model_dirs=("plugins",))
                diff_after_set = sess.analyze_diff(base=set_base, head=set_head)
                self.assertTrue(
                    any(
                        f.relation == "registry_entry" and f.symbol == "PlugM"
                        for f in diff_after_set.facts_external
                    )
                )
                custom_adp = SGLangAdapter(extra_model_dirs=("plugins",))
                custom_adp.name = "custom_sglang"
                sess.adapter = custom_adp
                sess.adapter = None
                rep_reset = sess.analyze_symbol("plugins/m.py::PlugM.run")
                self.assertEqual(rep_reset.repo["adapter"], "sglang")

            # 2. Large class locate does not call linear `class_defines_method` quadratically.
            repo_big = Path(td) / "repo_big"
            methods_src = "\n".join(
                f"    def m_{i}(self):\n        return {i}" for i in range(120)
            )
            _init_repo(
                repo_big,
                {"pkg/big.py": f"class Big:\n{methods_src}\n"},
            )
            with patch(
                "hamlets.core.graph.SnapshotGraph.class_defines_method",
                side_effect=AssertionError("locate must not call O(n) lookup in loop"),
            ):
                big_file = analyze_locate(
                    repo_big, file="pkg/big.py", cache_path=Path(td) / "big.sqlite"
                )
                big_name = analyze_locate(
                    repo_big,
                    name="m_119",
                    limit=5,
                    cache_path=Path(td) / "big.sqlite",
                )
            self.assertEqual(len(big_file.items), 121)
            self.assertEqual(big_name.items[0].symbol, "pkg/big.py::Big.m_119")

            # 4. Non-preload FocusProvider still discovers registry after locate(), even when
            # analyze_focus receives a custom selector (include_models=False).
            class _NoPreloadCustomFocus(SGLangAdapter):
                focus_preload_paths = None  # type: ignore[assignment]

                def analyze_focus(self, graph: object, request: object) -> object:
                    from hamlets.adapters.base import FocusRequest

                    assert isinstance(request, FocusRequest)
                    conf = dict(request.confirmed)
                    if "custom_model" in conf and "arch" not in conf:
                        conf["arch"] = conf["custom_model"]
                    return super().analyze_focus(
                        graph,  # type: ignore[arg-type]
                        FocusRequest(
                            confirmed=conf,
                            desired=request.desired,
                            model_config_path=request.model_config_path,
                        ),
                    )

            fixture_repo = (
                Path(__file__).resolve().parent / "fixtures" / "sglang_minimal"
            )
            with HamletsSession(
                fixture_repo, adapter="generic", cache_path=Path(td) / "np.sqlite"
            ) as sess_np:
                sess_np.adapter = _NoPreloadCustomFocus()  # type: ignore[assignment]
                sess_np.locate(file="python/sglang/srt/models/mini.py")
                frep_np = sess_np.analyze_focus(confirmed={"custom_model": "MiniModel"})
                self.assertTrue(
                    any(
                        e.symbol == "MiniModel"
                        for e in frep_np.groups["model"].selected
                    )
                )

            # 5. Cross-kind conditional collisions (`class Build` vs `def Build`, `@property x` vs `def x`)
            # and `from typing import Counter` non-marker shadowing warning.
            repo_col = Path(td) / "repo_col"
            _init_repo(
                repo_col,
                {
                    "pkg/base.py": "class Base:\n    def update(self): return 1\n",
                    "pkg/col.py": (
                        "from typing import Counter\n"
                        "from pkg.base import Base\n"
                        "if True:\n"
                        "    class Build:\n"
                        "        pass\n"
                        "else:\n"
                        "    def Build():\n"
                        "        return 1\n"
                        "class PropDup:\n"
                        "    if True:\n"
                        "        @property\n"
                        "        def x(self): return 1\n"
                        "    else:\n"
                        "        def x(self): return 2\n"
                        "class CounterChild(Counter, Base):\n"
                        "    pass\n"
                    ),
                },
            )
            db_col = Path(td) / "col.sqlite"
            # File outline & name search must round-trip cleanly with exact granularity & line.
            f_col = analyze_locate(repo_col, file="pkg/col.py", cache_path=db_col)
            with HamletsSession(repo_col, adapter="auto", cache_path=db_col) as s_col:
                for it in f_col.items:
                    ir = s_col.analyze_symbol(it.symbol)
                    self.assertEqual(ir.targets[0].symbol, it.symbol)
                    self.assertEqual(ir.targets[0].granularity, it.granularity)
                    self.assertEqual(ir.targets[0].line, it.line)

            at_fn_build = analyze_locate(repo_col, at="pkg/col.py:7", cache_path=db_col)
            self.assertEqual(at_fn_build.items[0].symbol, "pkg/col.py::Build")
            self.assertEqual(at_fn_build.items[0].granularity, "class")
            at_plain_x = analyze_locate(repo_col, at="pkg/col.py:14", cache_path=db_col)
            self.assertEqual(at_plain_x.items[0].symbol, "pkg/col.py::PropDup.x#fget")

            with self.assertRaises(SymbolLookupError) as ctx_cnt:
                analyze_symbol(
                    repo_col,
                    "pkg/col.py::CounterChild.update",
                    adapter="auto",
                    cache_path=db_col,
                )
            self.assertIn("Counter", str(ctx_cnt.exception))
            self.assertIn("may shadow", str(ctx_cnt.exception))

            # 6. Repeated `--format json --format summary` uses last-flag-wins (plain text error).
            with (
                redirect_stdout(io.StringIO()) as out,
                redirect_stderr(io.StringIO()) as err,
            ):
                with self.assertRaises(SystemExit) as ex:
                    main(
                        [
                            "locate",
                            "--repo",
                            str(repo_col),
                            "--cache-dir",
                            str(Path(td) / "c_fmt"),
                            "--format",
                            "json",
                            "--format",
                            "summary",
                            "--file",
                            "missing.py",
                        ]
                    )
                self.assertEqual(ex.exception.code, 2)
            self.assertEqual(out.getvalue(), "")
            self.assertFalse(err.getvalue().lstrip().startswith("{"))

    def test_offline_git_env_and_mro_display_dedup(self) -> None:
        """Verify offline read-only Git runner env and deduplicated MRO display across all entrypoints."""
        from hamlets.core.graph import SnapshotGraph
        from hamlets.core.snapshot import SnapshotGitError, offline_git_env

        # 1. Offline Git env enforces no-lazy-fetch, no-optional-locks, no-terminal-prompt
        env = offline_git_env()
        self.assertEqual(env["GIT_NO_LAZY_FETCH"], "1")
        self.assertEqual(env["GIT_OPTIONAL_LOCKS"], "0")
        self.assertEqual(env["GIT_TERMINAL_PROMPT"], "0")

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            _init_repo(
                repo,
                {
                    "pkg/__init__.py": "",
                    "pkg/mlx.py": (
                        "class OverlapMixin:\n"
                        "    def run_step(self):\n"
                        "        return 1\n"
                    ),
                    "pkg/scheduler.py": (
                        "def is_mps():\n"
                        "    return False\n"
                        "if is_mps():\n"
                        "    from pkg.mlx import OverlapMixin\n"
                        "else:\n"
                        "    class OverlapMixin:\n"
                        "        pass\n"
                        "class Scheduler(OverlapMixin):\n"
                        "    def loop(self):\n"
                        "        return self.run_step()\n"
                    ),
                },
            )
            db = Path(td) / "cache.sqlite"

            # 2. Missing git blob raises SnapshotGitError with offline/partial-clone guidance
            cache = BlobAstCache(db)
            try:
                snap = SourceSnapshot.from_git_rev(repo, "HEAD", cache)
                with self.assertRaises(SnapshotGitError) as ctx_miss:
                    snap._read_git_blobs_batch(["0" * 40])
                self.assertIn("partial or shallow clone", str(ctx_miss.exception))

                # 3. Internal MRO retains both conditional same-name class_ids (soundness),
                #    while display MRO deduplicates repeated short names cleanly.
                graph = SnapshotGraph(snap)
                raw_mro = graph.get_mro("pkg/scheduler.py::Scheduler")
                self.assertIn("pkg/mlx.py::OverlapMixin", raw_mro)
                self.assertIn("pkg/scheduler.py::OverlapMixin", raw_mro)
                self.assertEqual(
                    graph.get_mro_names("pkg/scheduler.py::Scheduler"),
                    ("Scheduler", "OverlapMixin"),
                )
            finally:
                cache.close()

            # 4. Impact on external conditional mixin still finds Scheduler (no soundness loss),
            #    and locate / impact --symbol / impact --diff all emit deduplicated display MRO.
            rep_mlx = analyze_symbol(
                repo, "pkg/mlx.py::OverlapMixin.run_step", cache_path=db
            )
            self.assertTrue(
                any(
                    "Scheduler" in f.symbol and f.relation == "inherits_unmodified"
                    for f in rep_mlx.facts_external
                )
            )

            rep_sym = analyze_symbol(
                repo, "pkg/scheduler.py::Scheduler.loop", cache_path=db
            )
            self.assertEqual(rep_sym.targets[0].mro, ("Scheduler", "OverlapMixin"))

            rep_loc = analyze_locate(repo, at="pkg/scheduler.py:9", cache_path=db)
            self.assertEqual(rep_loc.items[0].mro, ("Scheduler", "OverlapMixin"))

            (repo / "pkg/scheduler.py").write_text(
                "def is_mps():\n"
                "    return False\n"
                "if is_mps():\n"
                "    from pkg.mlx import OverlapMixin\n"
                "else:\n"
                "    class OverlapMixin:\n"
                "        pass\n"
                "class Scheduler(OverlapMixin):\n"
                "    def loop(self):\n"
                "        return self.run_step() + 1\n",
                encoding="utf-8",
            )
            rep_diff = analyze_diff(repo, base="HEAD", cache_path=db)
            self.assertEqual(rep_diff.targets[0].mro, ("Scheduler", "OverlapMixin"))

            # 5. Offline missing base blob in `_annotate_added_since_base` must report
            #    `base_annotation_error` rather than falsely claiming `added_since_base=True`
            from hamlets.core.snapshot import run_git as real_run_git

            def _fake_missing_blob(repo_arg, args, **kwargs):
                if list(args[:2]) == ["cat-file", "-p"]:
                    return subprocess.CompletedProcess(
                        ["git", *args],
                        128,
                        stdout=b"",
                        stderr=b"fatal: unable to read object (lazy fetching disabled)",
                    )
                return real_run_git(repo_arg, args, **kwargs)

            with patch("hamlets.api.run_git", side_effect=_fake_missing_blob):
                rep_missing_base = analyze_symbol(
                    repo,
                    "pkg/scheduler.py::Scheduler.loop",
                    base="HEAD",
                    cache_path=db,
                )
            self.assertNotIn("added_since_base", rep_missing_base.query)
            self.assertEqual(
                rep_missing_base.query["base_annotation_error"]["type"],
                "SnapshotGitError",
            )


if __name__ == "__main__":
    unittest.main()
