"""Regression tests for AST soundness, cache safety, adapter drift, and git diff config isolation."""

from __future__ import annotations

import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from hamlets.api import analyze_diff, analyze_focus, analyze_symbol
from hamlets.core.index import extract_file_facts
from hamlets.core.snapshot import BlobAstCache, SourceSnapshot, _dump_blob
from hamlets.render.common import is_runtime_gated, subsystem_affinity


def _write(repo: Path, rel: str, content: str) -> None:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


class TestSoundnessAndSecurity(unittest.TestCase):
    def test_nested_functions_decorators_defaults_match_trystar_cls_and_heterogeneous_containers(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _write(
                repo,
                "pkg/core.py",
                (
                    "class Layer:\n"
                    "    def forward(self, x):\n"
                    "        return x\n"
                    "    @classmethod\n"
                    "    def helper(cls):\n"
                    "        return 1\n"
                    "    @classmethod\n"
                    "    def entry(cls):\n"
                    "        return cls.helper()\n"
                    "    @classmethod\n"
                    "    def rebind_cls(cls, other):\n"
                    "        cls = other\n"
                    "        return cls.helper()\n"
                    "    @classmethod\n"
                    "    def nested_shadow_cls(cls):\n"
                    "        def inner(cls):\n"
                    "            return cls.helper()\n"
                    "        return inner(cls)\n"
                    "    def non_classmethod_param(self, cls):\n"
                    "        return cls.helper()\n\n"
                    "class LayerB:\n"
                    "    def forward(self, x):\n"
                    "        return x\n\n"
                    "def hook(x=None):\n"
                    "    return x\n\n"
                    "def deco(fn):\n"
                    "    return fn\n"
                ),
            )
            _write(
                repo,
                "pkg/use.py",
                (
                    "from pkg.core import Layer, LayerB, hook, deco\n\n"
                    "class Stack:\n"
                    "    def __init__(self):\n"
                    "        layers = [Layer(), LayerB()]\n"
                    "        self.layers = layers\n"
                    "    def run(self, x):\n"
                    "        for layer in self.layers:\n"
                    "            x = layer(x)\n"
                    "        return x\n\n"
                    "class Runner:\n"
                    "    def inspect_typed(self, cls: Layer):\n"
                    "        return cls.helper()\n\n"
                    "def outer(layer: Layer):\n"
                    "    def inner():\n"
                    "        return layer.forward(1)\n"
                    "    return inner()\n\n"
                    "def shadowed_closure(hook):\n"
                    "    def inner():\n"
                    "        return hook()\n"
                    "    return inner()\n\n"
                    "@deco(hook())\n"
                    "def with_default(val=hook()):\n"
                    "    match val:\n"
                    "        case 1:\n"
                    "            hook(1)\n"
                    "        case _:\n"
                    "            try:\n"
                    "                raise ExceptionGroup('g', [ValueError()])\n"
                    "            except* ValueError:\n"
                    "                hook(2)\n"
                ),
            )
            cache = repo.parent / "c.sqlite"

            # 1. Nested closure + heterogeneous container loop iteration hit both Layer.forward and LayerB.forward
            rep_fwd = analyze_symbol(
                repo, "pkg/core.py::Layer.forward", adapter="generic", cache_path=cache
            )
            fwd_hits = {
                (e.path, e.symbol, e.line)
                for e in rep_fwd.facts_external
                if e.relation == "calls"
            }
            self.assertTrue(any(sym == "Stack.run" for _, sym, _ in fwd_hits), fwd_hits)
            self.assertTrue(
                any(sym == "outer.inner" for _, sym, _ in fwd_hits), fwd_hits
            )

            rep_fwd_b = analyze_symbol(
                repo, "pkg/core.py::LayerB.forward", adapter="generic", cache_path=cache
            )
            fwd_b_hits = {
                (e.path, e.symbol)
                for e in rep_fwd_b.facts_external
                if e.relation == "calls"
            }
            self.assertIn(("pkg/use.py", "Stack.run"), fwd_b_hits)

            # 2. @classmethod cls.helper() hits, non-@classmethod untyped `cls` does NOT falsely bind,
            #    and typed `cls: Layer` inside another class IS NOT hijacked by Runner.
            rep_cls = analyze_symbol(
                repo, "pkg/core.py::Layer.helper", adapter="generic", cache_path=cache
            )
            cls_hits = {(e.symbol, e.relation) for e in rep_cls.facts_external}
            self.assertIn(("Layer.entry", "calls"), cls_hits)
            self.assertIn(("Runner.inspect_typed", "calls"), cls_hits)
            self.assertNotIn(("Layer.non_classmethod_param", "calls"), cls_hits)
            self.assertNotIn(("Layer.rebind_cls", "calls"), cls_hits)
            self.assertNotIn(("Layer.nested_shadow_cls.inner", "calls"), cls_hits)

            # 3. Decorator call, default-arg call, match/case call, and except* call; shadowed closure excluded
            rep_hook = analyze_symbol(
                repo, "pkg/core.py::hook", adapter="generic", cache_path=cache
            )
            hook_syms = [
                e.symbol
                for e in rep_hook.facts_external
                if e.path == "pkg/use.py" and e.relation == "calls"
            ]
            self.assertEqual(len(hook_syms), 4, hook_syms)
            self.assertNotIn("shadowed_closure.inner", hook_syms)

    def test_getattr_and_vars_reflection_receiver_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _write(
                repo,
                "pkg/models.py",
                (
                    "class Target:\n"
                    "    flag = True\n\n"
                    "class Unrelated:\n"
                    "    flag = False\n\n"
                    "def check(u: Unrelated, t: Target, worker):\n"
                    "    a = getattr(u, 'flag', False)\n"
                    "    b = getattr(t, 'flag', False)\n"
                    "    c = vars().get('flag', False)\n"
                    "    d = getattr(worker, 'flag', False)\n"
                    "    return a or b or c or d\n"
                ),
            )
            _write(
                repo,
                "pkg/runner.py",
                (
                    "class ModelRunner:\n"
                    "    def inspect(self, cls):\n"
                    "        return vars(cls).get('flag', False)\n"
                ),
            )
            rep = analyze_symbol(
                repo,
                "pkg/models.py::Target.flag",
                adapter="generic",
                cache_path=repo.parent / "c.sqlite",
            )
            refl = {
                (e.path, e.line)
                for e in rep.facts_external
                if e.relation == "reflected_attribute"
            }
            self.assertIn(("pkg/models.py", 9), refl)
            self.assertNotIn(("pkg/models.py", 8), refl)
            self.assertNotIn(("pkg/models.py", 10), refl)
            self.assertNotIn(("pkg/models.py", 11), refl)
            # Non-@classmethod `def inspect(self, cls)` must NOT hijack `cls` to ModelRunner and drop vars(cls).get
            self.assertIn(("pkg/runner.py", 3), refl)

    def test_cache_rejects_corrupt_payload_and_handles_surrogate_literals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            db = Path(tmp) / "cache.sqlite"
            _write(repo, "a.py", "def f(x):\n    return getattr(x, '\\ud800', None)\n")
            d, b, _ = extract_file_facts((repo / "a.py").read_bytes())
            # Must not raise UnicodeEncodeError on lone surrogates
            self.assertIsInstance(_dump_blob(b), bytes)

            cache = BlobAstCache(db)
            try:
                snap = SourceSnapshot.from_worktree(repo, cache)
                sha = snap.path_to_sha["a.py"]
            finally:
                cache.close()

            with closing(sqlite3.connect(db)) as conn:
                conn.execute(
                    "UPDATE decl_blobs SET decl_blob = ? WHERE blob_sha = ?",
                    (b"\x80\x04\x95poison", sha),
                )
                conn.execute(
                    "UPDATE body_blobs SET body_blob = ? WHERE blob_sha = ?",
                    (b"\x80\x04\x95poison", sha),
                )
                conn.commit()

            cache2 = BlobAstCache(db)
            try:
                snap2 = SourceSnapshot.from_worktree(repo, cache2)
                self.assertEqual(snap2.get_decl("a.py").functions[0].name, "f")
            finally:
                cache2.close()

    def test_focus_evaluator_sound_control_flow_state_merging_and_shadowing(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _write(
                repo,
                "python/sglang/srt/layers/attention/attention_registry.py",
                (
                    "class FastBackend: pass\n"
                    "class FallbackBackend: pass\n"
                    "class LoopBackend: pass\n"
                    "class MatchBackend: pass\n"
                    "class WithFallback: pass\n\n"
                    "@register_attention_backend('try_assign')\n"
                    "def create_try_assign(runner):\n"
                    "    try:\n"
                    "        use_fast = True\n"
                    "    except ImportError:\n"
                    "        use_fast = False\n"
                    "    if use_fast:\n"
                    "        return FastBackend(runner)\n"
                    "    return FallbackBackend(runner)\n\n"
                    "@register_attention_backend('try_pass')\n"
                    "def create_try_pass(runner):\n"
                    "    try:\n"
                    "        return FastBackend(runner)\n"
                    "    except ImportError:\n"
                    "        pass\n"
                    "    return FallbackBackend(runner)\n\n"
                    "@register_attention_backend('loop_match_with')\n"
                    "def create_loop_match_with(runner):\n"
                    "    found = False\n"
                    "    for mode in runner.modes:\n"
                    "        if mode == 'a':\n"
                    "            found = True\n"
                    "            return LoopBackend(runner)\n"
                    "    if found:\n"
                    "        return FastBackend(runner)\n"
                    "    with get_ctx() as flag:\n"
                    "        if not flag:\n"
                    "            return WithFallback(runner)\n"
                    "    match runner.kind:\n"
                    "        case 'x':\n"
                    "            return MatchBackend(runner)\n"
                    "    return FallbackBackend(runner)\n\n"
                    "@register_attention_backend('dead_finally_and_loop_exit')\n"
                    "def create_dead_finally_and_loop_exit(runner):\n"
                    "    if runner.enable_dead:\n"
                    "        try:\n"
                    "            return FastBackend(runner)\n"
                    "        finally:\n"
                    "            return WithFallback(runner)\n"
                    "    for _ in runner.items:\n"
                    "        return LoopBackend(runner)\n"
                    "    return FallbackBackend(runner)\n\n"
                    "@register_attention_backend('restore_and_finally_env')\n"
                    "def create_restore_and_finally_env(runner):\n"
                    "    flag = True\n"
                    "    try:\n"
                    "        flag = False\n"
                    "        runner.maybe_fail()\n"
                    "        flag = True\n"
                    "    except RuntimeError:\n"
                    "        if flag:\n"
                    "            return FastBackend(runner)\n"
                    "        return FallbackBackend(runner)\n"
                    "    x = 0\n"
                    "    try:\n"
                    "        x = 1\n"
                    "        return LoopBackend(runner)\n"
                    "    finally:\n"
                    "        if x == 0:\n"
                    "            return MatchBackend(runner)\n"
                    "        return WithFallback(runner)\n"
                ),
            )
            cache = repo.parent / "c.sqlite"

            # 1. try/except conflicting assignments must keep both branches as candidates (never fold FallbackBackend)
            rep1 = analyze_focus(
                repo, adapter="sglang", attn_backend="try_assign", cache_path=cache
            )
            g1 = rep1.groups["attention_backend"]
            self.assertEqual(
                {e.symbol for e in g1.candidates}, {"FastBackend", "FallbackBackend"}
            )
            self.assertEqual(g1.folded_branches, [])

            # 2. try return + except pass must leave FallbackBackend as candidate (NOT confirmed selected)
            rep2 = analyze_focus(
                repo, adapter="sglang", attn_backend="try_pass", cache_path=cache
            )
            g2 = rep2.groups["attention_backend"]
            self.assertEqual(
                g2.selected,
                [e for e in g2.selected if e.relation == "attention_factory"],
            )
            self.assertEqual(
                {e.symbol for e in g2.candidates}, {"FastBackend", "FallbackBackend"}
            )

            # 3. Reachable for/match/with shadowing: even with confirmed mode='a' and flag=True,
            #    loop target `mode`, mutated `found`, `with ... as flag`, and `match` must not falsely fold branches.
            rep3 = analyze_focus(
                repo,
                adapter="sglang",
                attn_backend="loop_match_with",
                confirmed={"mode": "a", "flag": True},
                cache_path=cache,
            )
            g3 = rep3.groups["attention_backend"]
            cand_syms = {e.symbol for e in g3.candidates}
            self.assertTrue(
                {
                    "LoopBackend",
                    "FastBackend",
                    "WithFallback",
                    "MatchBackend",
                    "FallbackBackend",
                }
                <= cand_syms,
                cand_syms,
            )

            # 4. Dead folded try/finally must stay folded; loop early return must downgrade fallthrough to candidate.
            rep4 = analyze_focus(
                repo,
                adapter="sglang",
                attn_backend="dead_finally_and_loop_exit",
                confirmed={"runner.enable_dead": False},
                cache_path=cache,
            )
            g4 = rep4.groups["attention_backend"]
            self.assertNotIn(
                "WithFallback", {e.symbol for e in g4.selected + g4.candidates}
            )
            self.assertNotIn("FallbackBackend", {e.symbol for e in g4.selected})
            self.assertTrue(
                {"LoopBackend", "FallbackBackend"} <= {e.symbol for e in g4.candidates}
            )

            # 5. Restored variable before exception & finally after terminating try must not falsely fold branches.
            rep5 = analyze_focus(
                repo,
                adapter="sglang",
                attn_backend="restore_and_finally_env",
                cache_path=cache,
            )
            g5 = rep5.groups["attention_backend"]
            self.assertTrue(
                {
                    "FastBackend",
                    "FallbackBackend",
                    "LoopBackend",
                    "MatchBackend",
                    "WithFallback",
                }
                <= {e.symbol for e in g5.candidates},
                {e.symbol for e in g5.candidates},
            )

    def test_sglang_adapter_emits_adapter_drift_on_all_missing_subsystems(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _write(repo, "empty.py", "x = 1\n")
            rep = analyze_focus(
                repo,
                adapter="sglang",
                arch="Qwen3ForCausalLM",
                role="prefill",
                attn_backend="triton",
                spec="EAGLE3",
                cache_path=repo.parent / "c.sqlite",
            )
            drifts = [u for u in rep.unresolved if u.kind == "adapter_drift"]
            self.assertEqual(len(drifts), 4, drifts)

    def test_subsystem_affinity_strips_shared_prefix_and_runtime_gate_is_precise(
        self,
    ) -> None:
        # Cross-subsystem files under python/sglang/srt/ must have 0 affinity, not 2.
        self.assertEqual(
            subsystem_affinity(
                "python/sglang/srt/models/llama.py",
                {"python/sglang/srt/mem_cache/radix_cache.py"},
            ),
            0,
        )
        self.assertEqual(
            subsystem_affinity(
                "python/sglang/srt/mem_cache/sub/helper.py",
                {"python/sglang/srt/mem_cache/radix_cache.py"},
            ),
            2,
        )
        # Normal UPPER_SNAKE_CASE constants must NOT be misclassified as [runtime-gated].
        self.assertFalse(is_runtime_gated("spec == FROZEN_KV_MTP"))
        self.assertFalse(is_runtime_gated("dtype == FP8_E4M3"))
        self.assertTrue(is_runtime_gated("envs.SGLANG_ENABLE_PP_SPEC.get()"))

    def test_invalid_base_rev_does_not_report_added_since_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _write(repo, "mod.py", "def f(): return 1\n")
            rep = analyze_symbol(
                repo,
                "mod.py::f",
                base="nonexistent_ref",
                adapter="generic",
                cache_path=repo.parent / "c.sqlite",
            )
            self.assertNotIn("added_since_base", rep.query)

    def test_git_diff_handles_noprefix_and_mnemonic_prefix_configs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init", "-q")
            _git(repo, "config", "user.email", "test@example.com")
            _git(repo, "config", "user.name", "Test")
            _git(repo, "config", "diff.noprefix", "true")
            _git(repo, "config", "diff.mnemonicPrefix", "true")
            _write(repo, "a/mod.py", "def target():\n    return 1\n")
            _write(
                repo,
                "use.py",
                "from a.mod import target\ndef call():\n    return target()\n",
            )
            _git(repo, "add", ".")
            _git(repo, "commit", "-q", "-m", "init")
            _write(repo, "a/mod.py", "def target():\n    return 2\n")

            rep = analyze_diff(
                repo,
                base="HEAD",
                adapter="generic",
                cache_path=repo.parent / "c.sqlite",
            )
            target_syms = {t.symbol for t in rep.targets}
            self.assertIn("a/mod.py::target", target_syms)
            self.assertTrue(
                any(
                    f.path == "use.py" and f.relation == "calls"
                    for f in rep.facts_external
                )
            )


if __name__ == "__main__":
    unittest.main()
