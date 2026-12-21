"""Deterministic M2 L0 unit tests (`X2` full counterexample matrix + cross-method guard chains).

Covers:
1. Pure `R100` zero-hunk file rename + method deletion + all 5 migration states
   (`caller_deleted`, `ref_removed`, `migrated_direct`, `migrated_via_reexport`, `stale_reference`).
2. Low-similarity `D+A` file move (breaking git rename threshold).
3. Surviving-file move with valid module re-export vs broken class-attribute access.
4. Untracked worktree `.py` file inclusion.
5. `@property` `#fget` vs `#fset` diff isolation + decorator-only line edit.
6. `--diff-mode exact` vs `--diff-mode branch` (`merge-base`) on diverged branches.
7. Cross-method guard chain: unique-writer `self._flag` vs multi-writer `unresolved`,
   and `vars(cls).get` (non-inheriting) vs `getattr(cls, ...)` (inheriting).
8. Diff-added tests strictly separated into `tests_added_in_diff`.
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from hamlets.api import analyze_diff


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(repo: Path) -> None:
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Hamlets Test")
    _git(repo, "config", "user.email", "test@hamlets.invalid")


def _write(repo: Path, rel: str, content: str) -> None:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


class TestM2DiffAndGuards(unittest.TestCase):
    def test_x2_r100_rename_and_five_migration_states(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            cache = root / "cache.sqlite"
            repo.mkdir()
            _init_git_repo(repo)

            # Base commit: pkg/legacy.py defines helper_a and LegacyCls.old_method
            _write(repo, "pkg/__init__.py", "from pkg.legacy import helper_a\n")
            _write(
                repo,
                "pkg/legacy.py",
                "def helper_a(x):\n"
                "    return x + 1\n\n"
                "class LegacyCls:\n"
                "    @staticmethod\n"
                "    def old_method(v):\n"
                "        return v * 2\n",
            )
            _write(
                repo,
                "pkg/caller_direct.py",
                "from pkg.legacy import helper_a\n\ndef f():\n    return helper_a(1)\n",
            )
            _write(
                repo,
                "pkg/caller_reexport.py",
                "from pkg import helper_a\n\ndef f():\n    return helper_a(2)\n",
            )
            _write(
                repo,
                "pkg/caller_stale.py",
                "from pkg.legacy import helper_a\n\ndef f():\n    return helper_a(3)\n",
            )
            _write(
                repo,
                "pkg/caller_removed.py",
                "from pkg.legacy import helper_a\n\ndef f():\n    return helper_a(4)\n",
            )
            _write(
                repo,
                "pkg/caller_deleted.py",
                "from pkg.legacy import helper_a\n\ndef f():\n    return helper_a(5)\n",
            )
            _write(
                repo,
                "pkg/caller_stale_method.py",
                "from pkg.legacy import LegacyCls\n\ndef g():\n    return LegacyCls.old_method(9)\n",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "base")
            base_sha = _git(repo, "rev-parse", "HEAD")

            # Head commit:
            # 1) Pure R100 rename of pkg/legacy.py -> pkg/modern.py (we test R100 separately below;
            #    here we do R<100 + delete old_method from LegacyCls, AND update pkg/__init__.py re-export)
            _git(repo, "mv", "pkg/legacy.py", "pkg/modern.py")
            _write(
                repo,
                "pkg/modern.py",
                "def helper_a(x):\n    return x + 1\n\nclass LegacyCls:\n    pass\n",
            )
            _write(repo, "pkg/__init__.py", "from pkg.modern import helper_a\n")
            _write(
                repo,
                "pkg/caller_direct.py",
                "from pkg.modern import helper_a\n\ndef f():\n    return helper_a(1)\n",
            )
            # caller_reexport unchanged -> still imports from pkg (__init__.py re-exports from pkg.modern!)
            # caller_stale unchanged -> still imports from pkg.legacy (deleted/renamed!)
            _write(repo, "pkg/caller_removed.py", "def f():\n    return 4\n")
            _git(repo, "rm", "pkg/caller_deleted.py")
            # caller_stale_method updated module import to pkg.modern, but LegacyCls.old_method was deleted!
            _write(
                repo,
                "pkg/caller_stale_method.py",
                "from pkg.modern import LegacyCls\n\ndef g():\n    return LegacyCls.old_method(9)\n",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "head")
            head_sha = _git(repo, "rev-parse", "HEAD")

            rep = analyze_diff(
                repo, base=base_sha, head=head_sha, adapter="generic", cache_path=cache
            )
            by_caller = {
                (m.caller_path, m.old_symbol.split("::")[-1]): m.state
                for m in rep.migrations
            }

            self.assertEqual(
                by_caller.get(("pkg/caller_direct.py", "helper_a")), "migrated_direct"
            )
            self.assertEqual(
                by_caller.get(("pkg/caller_reexport.py", "helper_a")),
                "migrated_via_reexport",
            )
            self.assertEqual(
                by_caller.get(("pkg/caller_stale.py", "helper_a")), "stale_reference"
            )
            self.assertEqual(
                by_caller.get(("pkg/caller_removed.py", "helper_a")), "ref_removed"
            )
            self.assertEqual(
                by_caller.get(("pkg/caller_deleted.py", "helper_a")), "caller_deleted"
            )
            self.assertEqual(
                by_caller.get(("pkg/caller_stale_method.py", "LegacyCls.old_method")),
                "stale_reference",
            )

    def test_x2_pure_r100_zero_hunk_and_low_sim_da_move_and_untracked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            cache = root / "cache.sqlite"
            repo.mkdir()
            _init_git_repo(repo)

            _write(repo, "pkg/__init__.py", "")
            _write(repo, "pkg/pure_old.py", "def keep_me():\n    return 42\n")
            _write(repo, "pkg/da_old.py", "def moved_fn(x):\n    return x\n")
            _write(
                repo,
                "pkg/use_pure.py",
                "from pkg.pure_old import keep_me\n\ndef r():\n    return keep_me()\n",
            )
            _write(
                repo,
                "pkg/use_da.py",
                "from pkg.da_old import moved_fn\n\ndef r():\n    return moved_fn(1)\n",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "base")

            # Pure R100 rename (zero hunks!)
            _git(repo, "mv", "pkg/pure_old.py", "pkg/pure_new.py")
            # Low-similarity D+A move (rewrite body completely so git -M does NOT pair as rename)
            _git(repo, "rm", "pkg/da_old.py")
            _write(
                repo,
                "pkg/da_new.py",
                '"""Completely rewritten module with long docstring to break git rename similarity."""\n'
                "CONST_1 = 100\nCONST_2 = 200\nCONST_3 = 300\nCONST_4 = 400\n"
                "def moved_fn(val: int, scale: int = 1) -> int:\n"
                "    acc = CONST_1 + CONST_2 + CONST_3 + CONST_4\n"
                "    return val * scale + acc - acc\n",
            )
            # Untracked new file in worktree (NOT git-added!)
            _write(repo, "pkg/untracked_mod.py", "def brand_new():\n    return 'hi'\n")
            # Untracked new test file -> must go into tests_added_in_diff!
            _write(
                repo,
                "tests/test_new_feature.py",
                "from pkg.pure_new import keep_me\n\ndef test_ok():\n    assert keep_me() == 42\n",
            )

            rep = analyze_diff(
                repo, base="HEAD", head=None, adapter="generic", cache_path=cache
            )
            target_syms = {t.symbol for t in rep.targets}
            self.assertIn("pkg/pure_new.py::keep_me", target_syms)
            self.assertIn("pkg/da_new.py::moved_fn", target_syms)
            self.assertIn("pkg/untracked_mod.py::brand_new", target_syms)

            m_map = {m.caller_path: m for m in rep.migrations}
            self.assertEqual(m_map["pkg/use_pure.py"].state, "stale_reference")
            self.assertEqual(
                m_map["pkg/use_pure.py"].new_symbol, "pkg/pure_new.py::keep_me"
            )
            self.assertEqual(m_map["pkg/use_da.py"].state, "stale_reference")
            self.assertEqual(
                m_map["pkg/use_da.py"].new_symbol, "pkg/da_new.py::moved_fn"
            )

            added_test_paths = {t.path for t in rep.tests_added_in_diff}
            existing_test_paths = {t.path for t in rep.tests_direct}
            self.assertIn("tests/test_new_feature.py", added_test_paths)
            self.assertNotIn("tests/test_new_feature.py", existing_test_paths)

    def test_x2_surviving_file_move_reexport_vs_broken_class_attr(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            cache = root / "cache.sqlite"
            repo.mkdir()
            _init_git_repo(repo)

            _write(repo, "pkg/__init__.py", "")
            _write(
                repo,
                "pkg/model.py",
                "def top_fn():\n    return 1\n\n"
                "class Model:\n"
                "    @staticmethod\n"
                "    def remap(name):\n"
                "        return name\n",
            )
            _write(
                repo,
                "pkg/c_reexp.py",
                "from pkg.model import top_fn\n\ndef u():\n    return top_fn()\n",
            )
            _write(
                repo,
                "pkg/c_broken.py",
                "from pkg.model import Model\n\ndef u():\n    return Model.remap('a')\n",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "base")

            # Move BOTH top_fn and Model.remap into pkg/names.py; re-export BOTH at module level in pkg/model.py
            # top_fn stays valid via module re-export; Model.remap is BROKEN because it's no longer on class Model!
            _write(
                repo,
                "pkg/names.py",
                "def top_fn():\n    return 1\n\ndef remap(name):\n    return name\n",
            )
            _write(
                repo,
                "pkg/model.py",
                "from pkg.names import remap, top_fn\n\nclass Model:\n    pass\n",
            )

            rep = analyze_diff(
                repo, base="HEAD", head=None, adapter="generic", cache_path=cache
            )
            m_map = {m.caller_path: m.state for m in rep.migrations}
            self.assertEqual(m_map.get("pkg/c_reexp.py"), "migrated_via_reexport")
            self.assertEqual(m_map.get("pkg/c_broken.py"), "stale_reference")

    def test_x2_property_fget_fset_decorator_span_and_exact_vs_branch_mode(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            cache = root / "cache.sqlite"
            repo.mkdir()
            _init_git_repo(repo)

            _write(
                repo,
                "pkg/prop_mod.py",
                "def dec(fn):\n    return fn\n\n"
                "@dec\n"
                "def decorated_fn():\n    return 1\n\n"
                "class Box:\n"
                "    @property\n"
                "    def val(self):\n"
                "        return self._v\n\n"
                "    @val.setter\n"
                "    def val(self, v):\n"
                "        self._v = v\n",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "common_base")

            # Create feature branch before main advances
            _git(repo, "checkout", "-b", "feat")
            _write(
                repo,
                "pkg/prop_mod.py",
                "def dec(fn):\n    return fn\n\n"
                "@dec  # edited decorator line only\n"
                "def decorated_fn():\n    return 1\n\n"
                "class Box:\n"
                "    @property\n"
                "    def val(self):\n"
                "        return self._v\n\n"
                "    @val.setter\n"
                "    def val(self, v):\n"
                "        self._v = int(v)\n",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "feat_commit")
            feat_sha = _git(repo, "rev-parse", "HEAD")

            # Advance main with an unrelated file so exact vs branch differs
            _git(repo, "checkout", "main")
            _write(repo, "pkg/main_only.py", "def only_on_main():\n    return 99\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "main_adv")
            main_sha = _git(repo, "rev-parse", "HEAD")

            rep_branch = analyze_diff(
                repo,
                base=main_sha,
                head=feat_sha,
                diff_mode="branch",
                adapter="generic",
                cache_path=cache,
            )
            branch_syms = {t.symbol for t in rep_branch.targets}
            # Decorator-only edit hits decorated_fn; setter edit hits Box.val#fset and NOT Box.val#fget
            self.assertIn("pkg/prop_mod.py::decorated_fn", branch_syms)
            self.assertIn("pkg/prop_mod.py::Box.val#fset", branch_syms)
            self.assertNotIn("pkg/prop_mod.py::Box.val#fget", branch_syms)
            # In branch mode, main_only.py is NOT reported as deleted!
            self.assertNotIn("pkg/main_only.py::only_on_main", branch_syms)

            rep_exact = analyze_diff(
                repo,
                base=main_sha,
                head=feat_sha,
                diff_mode="exact",
                adapter="generic",
                cache_path=cache,
            )
            exact_syms = {t.symbol for t in rep_exact.targets}
            # In exact mode, main_only.py IS reported as deleted between main_sha and feat_sha
            self.assertIn("pkg/main_only.py::only_on_main", exact_syms)

    def test_cross_method_guard_chain_unique_vs_multi_writer_and_vars_vs_getattr(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "repo"
            cache = root / "cache.sqlite"
            repo.mkdir()
            _init_git_repo(repo)

            _write(repo, "pkg/__init__.py", "")
            _write(
                repo,
                "pkg/models.py",
                "class BaseM:\n    flag_vars = True\n    flag_getattr = True\n\nclass SubM(BaseM):\n    pass\n",
            )
            _write(
                repo,
                "pkg/check.py",
                "def check_vars(cls):\n    return vars(cls).get('flag_vars') is True\n\ndef check_getattr(cls):\n    return bool(getattr(cls, 'flag_getattr', False))\n",
            )
            _write(repo, "pkg/mgr.py", "class Mgr:\n    pass\n")
            _git(repo, "add", ".")
            _git(repo, "commit", "-m", "base")

            _write(
                repo,
                "pkg/mgr.py",
                "from pkg.check import check_vars, check_getattr\n\n"
                "class Mgr:\n"
                "    def init_flags(self, cls):\n"
                "        self._unique_ok = self._resolve_ok(cls)\n"
                "        self._multi = True\n\n"
                "    def mutate_multi(self):\n"
                "        self._multi = False\n\n"
                "    def _resolve_ok(self, cls):\n"
                "        return check_vars(cls) and check_getattr(cls)\n\n"
                "    def _can_run(self, req):\n"
                "        if req.session_id is not None:\n"
                "            return False\n"
                "        return self._unique_ok and self._multi\n\n"
                "    def dispatch(self, req, items):\n"
                "        return [x for x in items if x] if self._can_run(req) else []\n",
            )

            rep = analyze_diff(
                repo, base="HEAD", head=None, adapter="sglang", cache_path=cache
            )
            kinds = {(g.kind, g.inheriting) for g in rep.guard_chains}
            # Must follow IfExp -> _can_run -> unique writer self._unique_ok -> _resolve_ok -> check_vars / check_getattr
            self.assertIn(("ifexp", None), kinds)
            self.assertIn(("attr_write_link", None), kinds)
            self.assertIn(("vars_get", False), kinds)
            self.assertIn(("getattr", True), kinds)
            # Class attribute declaration linked back to BaseM
            decl_syms = {
                g.symbol for g in rep.guard_chains if g.kind == "class_attr_decl"
            }
            self.assertIn("BaseM.flag_vars", decl_syms)
            self.assertIn("BaseM.flag_getattr", decl_syms)
            # Multi-writer `self._multi` MUST stay unresolved!
            self.assertTrue(
                any(
                    u.kind == "multi_writer_attr" and "_multi" in u.reason
                    for u in rep.unresolved
                ),
                f"Expected multi_writer_attr unresolved for _multi, got: {rep.unresolved}",
            )


if __name__ == "__main__":
    unittest.main()
