"""Unit tests for Hamlets v0.0.9 agent-first triage, recall, guard, and focus tree upgrades."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from hamlets.api import analyze_diff, analyze_focus, analyze_symbol
from hamlets.core.index import GuardFrame
from hamlets.render import clip_boundary, format_guards, normalize_guard_expr


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _init_repo(repo: Path, files: dict[str, str]) -> None:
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


class TestV009AgentUX(unittest.TestCase):
    def test_cascade_elif_guard_preserves_current_positive_condition_and_normalizes(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/target.py": "def evict_cache(req):\n    return 1\n",
                    "pkg/caller.py": (
                        "from pkg.target import evict_cache\n"
                        "def schedule(req, chunk_tokens_limit, chunk_fit_budget, has_chunked_req):\n"
                        "    if chunk_tokens_limit is not None and chunk_fit_budget > 0 and req.priority > 10:\n"
                        "        return 0\n"
                        "    elif not (not has_chunked_req) and req.is_ready:\n"
                        "        return evict_cache(req)\n"
                        "    elif not has_chunked_req:\n"
                        "        return evict_cache(req)\n"
                    ),
                },
            )
            rep = analyze_symbol(
                repo, "pkg/target.py::evict_cache", adapter="generic", cache_path=cache
            )
            summary = rep.to_summary()
            verbose = rep.to_summary(verbose=True)
            data = json.loads(rep.to_json())

            # JSON preserves full lossless GuardFrame list
            ext = data["facts"]["external_impact"]
            self.assertEqual(len(ext), 2)
            self.assertTrue(
                all("guards" in item and len(item["guards"]) >= 2 for item in ext)
            )

            # Default summary puts each elif's own positive condition first, no `&&`, no mid-word clip
            self.assertIn("not has_chunked_req", summary)
            self.assertIn("has_chunked_req and req.is_ready", summary)
            self.assertNotIn("&&", summary)
            self.assertIn("+2 prior elifs", summary)

            # Verbose expands prior negated branches using `and` / `not`
            self.assertIn("chunk_tokens_limit", verbose)
            self.assertNotIn("&&", verbose)

            # Helper checks: boundary clipping never splits identifiers
            clipped = clip_boundary(
                "alpha_long_name and beta_long_name and gamma_very_long_identifier", 38
            )
            self.assertFalse(clipped.endswith("beta_l..."))
            self.assertEqual(
                normalize_guard_expr("not (x is not None) && not (not flag)"),
                "x is None and flag",
            )
            rt = format_guards(
                (
                    GuardFrame(
                        "positive", "SGLANG_ENABLE_FAST_PATH and is_blackwell", 10
                    ),
                )
            )
            self.assertIn("[runtime-gated]", rt)

    def test_optional_default_param_folds_homogeneous_constructs_and_surfaces_anomalies(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            files = {
                "pkg/req.py": (
                    "class Req:\n"
                    "    def __init__(self, a, b, c=1, d=2, e=3, f=4, g=5, h=6, i=7, j=8):\n"
                    "        self.a = a\n"
                ),
                # 1 explicit kw, 1 **kwargs, 1 positional reaching new param index
                "pkg/attn_explicit.py": "from pkg.req import Req\ndef make(): return Req(1, 2, new_opt=True)\n",
                "pkg/attn_star.py": "from pkg.req import Req\ndef make(kw): return Req(1, 2, **kw)\n",
                "pkg/attn_pos.py": "from pkg.req import Req\ndef make(): return Req(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)\n",
            }
            for idx in range(5):
                files[f"pkg/prod_{idx}.py"] = (
                    "from pkg.req import Req\n"
                    f"def build_{idx}():\n"
                    "    return Req(a=1, b=2, c=3, d=4, e=5, f=6, g=7, h=8, i=9, j=10)\n"
                )
            for idx in range(3):
                files[f"benchmark/bench_{idx}.py"] = (
                    "from pkg.req import Req\n"
                    f"def bench_{idx}():\n"
                    "    return Req(a=1, b=2, c=3, d=4, e=5, f=6, g=7, h=8, i=9, j=10)\n"
                )
            _init_repo(repo, files)
            # Append trailing optional default param `new_opt=None` at pos 10
            (repo / "pkg/req.py").write_text(
                "class Req:\n"
                "    def __init__(self, a, b, c=1, d=2, e=3, f=4, g=5, h=6, i=7, j=8, new_opt=None):\n"
                "        self.a = a\n",
                encoding="utf-8",
            )
            rep = analyze_diff(repo, base="HEAD", adapter="generic", cache_path=cache)
            t0 = next(t for t in rep.targets if t.symbol.endswith("Req.__init__"))
            self.assertIsNotNone(t0.sig_diff)
            assert t0.sig_diff is not None
            self.assertTrue(t0.sig_diff.is_optional_only)
            self.assertEqual(t0.sig_diff.added_optional[0].pos_index, 10)

            text = rep.to_summary()
            self.assertIn("[sig +optional]", text)
            self.assertIn("folded 8 constructs (5 prod, 3 test/bench", text)
            self.assertIn("attn_explicit.py", text)
            self.assertIn("attn_star.py", text)
            self.assertIn("attn_pos.py", text)
            # Homogeneous sites are folded out of default output
            self.assertNotIn("prod_0.py", text)
            self.assertNotIn("bench_0.py", text)
            # `--all` expands all folded sites
            expanded = rep.to_summary(show_all=True)
            self.assertIn("prod_0.py", expanded)
            self.assertIn("bench_0.py", expanded)

            # Negative control: inserting param in the middle reorders existing params -> NOT optional-only
            (repo / "pkg/req.py").write_text(
                "class Req:\n"
                "    def __init__(self, a, inserted=None, b=0, c=1, d=2, e=3, f=4, g=5, h=6, i=7, j=8):\n"
                "        self.a = a\n",
                encoding="utf-8",
            )
            rep_mid = analyze_diff(
                repo, base="HEAD", adapter="generic", cache_path=cache
            )
            t_mid = next(
                t for t in rep_mid.targets if t.symbol.endswith("Req.__init__")
            )
            assert t_mid.sig_diff is not None
            self.assertFalse(t_mid.sig_diff.is_optional_only)
            self.assertIn("b", t_mid.sig_diff.reordered)

    def test_schema_class_attr_addition_and_reorder_triggers_reflection_recall(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/io_struct.py": (
                        "from dataclasses import dataclass\n"
                        "import msgspec\n\n"
                        "@dataclass\n"
                        "class GenerateReqInput:\n"
                        "    text: str = ''\n\n"
                        "class PackedPacket(msgspec.Struct, array_like=True):\n"
                        "    a: int = 0\n"
                        "    b: int = 1\n"
                    ),
                    "pkg/serializer.py": (
                        "from pkg.io_struct import PackedPacket\n"
                        "def dump_schema():\n"
                        "    return PackedPacket.__struct_fields__\n"
                    ),
                    "test/test_io_parity.py": (
                        "import dataclasses\n"
                        "from pkg.io_struct import GenerateReqInput\n"
                        "def test_parity():\n"
                        "    names = [f.name for f in dataclasses.fields(GenerateReqInput)]\n"
                        "    assert 'text' in names\n"
                    ),
                },
            )
            # Add a new field to @dataclass and reorder fields in msgspec.Struct(array_like=True)
            (repo / "pkg/io_struct.py").write_text(
                "from dataclasses import dataclass\n"
                "import msgspec\n\n"
                "@dataclass\n"
                "class GenerateReqInput:\n"
                "    text: str = ''\n"
                "    extra_flag: bool = False\n\n"
                "class PackedPacket(msgspec.Struct, array_like=True):\n"
                "    b: int = 1\n"
                "    a: int = 0\n",
                encoding="utf-8",
            )
            rep = analyze_diff(repo, base="HEAD", adapter="generic", cache_path=cache)
            summary = rep.to_summary()
            self.assertTrue(
                any(
                    f.relation == "schema_reflection" and "serializer.py" in f.path
                    for f in rep.facts_external
                )
            )
            self.assertTrue(
                any(
                    t.relation == "schema_reflection" and "test_io_parity.py" in t.path
                    for t in rep.tests_direct
                )
            )
            self.assertIn("serializer.py", summary)
            self.assertIn("test_io_parity.py", summary)
            self.assertIn("reordered msgspec.Struct(array_like=True) fields", summary)

    def test_ambiguous_calls_prioritize_same_subsystem_over_alphabetical_noise(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            files = {
                "srt/mem_cache/radix.py": "class RadixCache:\n    def evict(self):\n        return 1\n",
                "srt/mem_cache/retract.py": "def abort_req(cache):\n    return cache.evict()\n",
            }
            # Alphabetically earlier cross-subsystem noise files
            for i in range(6):
                files[f"srt/aaa_noise/mod_{i}.py"] = (
                    f"def f_{i}(obj):\n    return obj.evict()\n"
                )
            _init_repo(repo, files)
            rep = analyze_symbol(
                repo,
                "srt/mem_cache/radix.py::RadixCache.evict",
                adapter="generic",
                cache_path=cache,
            )
            brief = rep.to_agent_brief()
            # Same-subsystem polymorphic call stays in primary Unresolved Boundaries
            self.assertIn("Unresolved Boundaries", brief)
            primary_sec = brief.split("[Other unresolved same-name calls]", 1)[0]
            self.assertIn("retract.py", primary_sec)
            # Cross-subsystem noise is sampled with subsystem distribution ledger
            self.assertIn("aaa_noise", brief)

    def test_added_in_diff_internal_isolation_and_symbol_base_hint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/sched.py": "def step(x):\n    return x + 1\n",
                    "pkg/caller.py": "from pkg.sched import step\ndef run(): return step(1)\n",
                },
            )
            (repo / "pkg/sched.py").write_text(
                "def _new_helper(x):\n    return x * 2\n\n"
                "def step(x):\n    return _new_helper(x) + 1\n",
                encoding="utf-8",
            )
            diff_rep = analyze_diff(
                repo, base="HEAD", adapter="generic", cache_path=cache
            )
            diff_txt = diff_rep.to_summary()
            # Diff-internal added helper is isolated in L2, while `step` external caller is in L1
            l1_part, l2_part = diff_txt.split("== L2 ·", 1)
            self.assertIn("caller.py", l1_part)
            self.assertNotIn("_new_helper", l1_part)
            self.assertIn("added_in_diff · internal only", l2_part)
            self.assertIn("_new_helper", l2_part)

            # Querying the new helper directly with `--base HEAD` flags `added_in_diff`
            sym_rep = analyze_symbol(
                repo,
                "pkg/sched.py::_new_helper",
                base="HEAD",
                adapter="generic",
                cache_path=cache,
            )
            sym_txt = sym_rep.to_summary()
            self.assertTrue(sym_rep.query.get("added_since_base"))
            self.assertIn("Status: added_in_diff", sym_txt)
            self.assertIn("hamlets impact --diff", sym_txt)

    def test_mega_diff_zoom_out_preserves_all_l1_targets_and_path_filter_slices(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            files: dict[str, str] = {}
            for i in range(13):
                sub = "sub_a" if i < 6 else "sub_b"
                files[f"srt/{sub}/m{i}.py"] = f"def fn_{i}(x):\n    return x + {i}\n"
                files[f"srt/consumers/c{i}.py"] = (
                    f"from srt.{sub}.m{i} import fn_{i}\n"
                    + "\n".join(
                        f"def use_{i}_{j}(): return fn_{i}({j})" for j in range(4)
                    )
                    + "\n"
                )
            _init_repo(repo, files)
            for i in range(13):
                sub = "sub_a" if i < 6 else "sub_b"
                (repo / f"srt/{sub}/m{i}.py").write_text(
                    f"def fn_{i}(x):\n    return x + {i + 100}\n", encoding="utf-8"
                )

            rep = analyze_diff(repo, base="HEAD", adapter="generic", cache_path=cache)
            overview = rep.to_summary()
            # Automatically zooms out to overview and preserves ALL 13 L1 targets (breadth preserved)
            self.assertIn("view=overview", overview)
            for i in range(13):
                self.assertIn(f"fn_{i}", overview)

            # `--path srt/sub_a` narrows targets to sub_a while still finding external callers in consumers/
            sliced = analyze_diff(
                repo,
                base="HEAD",
                adapter="generic",
                cache_path=cache,
                path_prefixes=("srt/sub_a",),
            )
            sliced_txt = sliced.to_summary()
            self.assertIn("fn_0", sliced_txt)
            self.assertIn("c0.py", sliced_txt)
            self.assertNotIn("fn_12", sliced_txt)

    def test_focus_tree_dedups_chain_fixes_submodule_label_and_marks_runtime_gated(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            files = {
                "python/sglang/srt/models/__init__.py": "",
                "python/sglang/srt/models/demo_gate.py": "class DemoGate:\n    pass\n",
                "python/sglang/srt/models/demo_model.py": (
                    "from sglang.srt.models.demo_gate import DemoGate\n"
                    "class AiterMoE:\n"
                    "    pass\n"
                    "class DemoMoE:\n"
                    "    def __init__(self, config):\n"
                    "        self.gate = DemoGate()\n"
                    "        if _is_gfx95():\n"
                    "            self.impl = AiterMoE()\n"
                    "class DemoLayer:\n"
                    "    def __init__(self, config):\n"
                    "        self.moe = DemoMoE(config)\n"
                    "class DemoModel:\n"
                    "    def __init__(self, config):\n"
                    "        self.layer = DemoLayer(config)\n"
                    "class DemoForCausalLM:\n"
                    "    def __init__(self, config):\n"
                    "        self.model = DemoModel(config)\n"
                    "EntryClass = DemoForCausalLM\n"
                ),
            }
            _init_repo(repo, files)
            rep = analyze_focus(repo, arch="DemoForCausalLM", cache_path=cache)
            summary = rep.to_summary()
            verbose = rep.to_summary(verbose=True)

            # No repeated `@rev` per entry and no repeated `chain:` in compact summary
            self.assertNotIn("chain:", summary)
            self.assertIn("chain:", verbose)
            self.assertIn("base: python/sglang/srt/models/", summary)
            # Single-model cross-file submodule `DemoGate` is `constructs_submodule`, NOT `shared_submodule`
            m = rep.groups["model"]
            gate_entries = [
                e
                for e in (m.selected + m.shared_dependencies)
                if e.symbol == "DemoGate"
            ]
            self.assertEqual(len(gate_entries), 1)
            self.assertEqual(gate_entries[0].relation, "constructs_submodule")
            self.assertNotIn("Reused via", gate_entries[0].detail)
            # Runtime hardware check is grouped under `[Runtime-Gated Candidates]`
            self.assertIn("Runtime-Gated Candidates", summary)
            self.assertIn("AiterMoE", summary)

    def test_mro_inherited_array_like_struct_non_tail_field_insertion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/base_struct.py": (
                        "import msgspec\n"
                        "class BaseReq(msgspec.Struct, tag=True, kw_only=True, array_like=True):\n"
                        "    rid: str = ''\n"
                    ),
                    "pkg/io_struct.py": (
                        "from pkg.base_struct import BaseReq\n"
                        "class TokenizedReq(BaseReq):\n"
                        "    a: int = 0\n"
                        "    b: int = 1\n"
                    ),
                    "pkg/consumer.py": (
                        "from pkg.io_struct import TokenizedReq\n"
                        "def fields_of():\n"
                        "    return TokenizedReq.__struct_fields__\n"
                    ),
                },
            )
            # Non-tail insertion between `a` and `b`
            (repo / "pkg/io_struct.py").write_text(
                "from pkg.base_struct import BaseReq\n"
                "class TokenizedReq(BaseReq):\n"
                "    a: int = 0\n"
                "    inserted_mid: int = 99\n"
                "    b: int = 1\n",
                encoding="utf-8",
            )
            rep = analyze_diff(repo, base="HEAD", adapter="generic", cache_path=cache)
            summary = rep.to_summary()
            self.assertIn(
                "non-tail field insertion in msgspec.Struct(array_like=True) (inserted_mid)",
                summary,
            )
            self.assertIn("consumer.py", summary)

            # Negative control: tail append must NOT trigger non-tail insertion warning
            (repo / "pkg/io_struct.py").write_text(
                "from pkg.base_struct import BaseReq\n"
                "class TokenizedReq(BaseReq):\n"
                "    a: int = 0\n"
                "    b: int = 1\n"
                "    appended_tail: int = 2\n",
                encoding="utf-8",
            )
            rep_tail = analyze_diff(
                repo, base="HEAD", adapter="generic", cache_path=cache
            )
            self.assertNotIn("non-tail field insertion", rep_tail.to_summary())

            # Zero Python prod callers (e.g. only cross-language/test consumers): non-tail insertion must STILL stay in L1
            (repo / "pkg/consumer.py").write_text(
                "def unrelated():\n    return 0\n", encoding="utf-8"
            )
            (repo / "pkg/io_struct.py").write_text(
                "from pkg.base_struct import BaseReq\n"
                "class TokenizedReq(BaseReq):\n"
                "    a: int = 0\n"
                "    inserted_mid: int = 99\n"
                "    b: int = 1\n",
                encoding="utf-8",
            )
            rep_no_prod = analyze_diff(
                repo,
                base="HEAD",
                adapter="generic",
                cache_path=cache,
                path_prefixes=("pkg/io_struct.py",),
            )
            txt_no_prod = rep_no_prod.to_summary()
            l1_only = txt_no_prod.split("== L2 ·", 1)[0]
            self.assertIn(
                "non-tail field insertion in msgspec.Struct(array_like=True) (inserted_mid)",
                l1_only,
            )

    def test_walrus_in_elif_and_chain_captures_left_short_circuit_positive_guards(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/split.py": "def ttl_branch_split_extend_len(req):\n    return 1\n",
                    "pkg/policy.py": (
                        "from pkg.split import ttl_branch_split_extend_len\n"
                        "def admit(req, chunk_tokens_limit, chunk_fit_tokens, has_chunked_req):\n"
                        "    if chunk_tokens_limit is not None and chunk_fit_tokens > chunk_tokens_limit:\n"
                        "        return 0\n"
                        "    elif (\n"
                        "        chunk_tokens_limit is not None\n"
                        "        and not has_chunked_req\n"
                        "        and (branch_len := ttl_branch_split_extend_len(req)) is not None\n"
                        "    ):\n"
                        "        return branch_len\n"
                    ),
                },
            )
            rep = analyze_symbol(
                repo,
                "pkg/split.py::ttl_branch_split_extend_len",
                adapter="generic",
                cache_path=cache,
            )
            summary = rep.to_summary()
            self.assertIn("not has_chunked_req", summary)
            self.assertIn("chunk_tokens_limit is not None", summary)
            self.assertIn("+1 prior elif", summary)

    def test_added_base_private_method_with_subclass_still_shows_added_in_diff(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/base_cache.py": "class BaseCache:\n    def evict(self):\n        return 1\n",
                    "pkg/sub_cache.py": "from pkg.base_cache import BaseCache\nclass SubCache(BaseCache):\n    pass\n",
                },
            )
            (repo / "pkg/base_cache.py").write_text(
                "class BaseCache:\n"
                "    def _branch_helper(self):\n"
                "        return 0\n"
                "    def evict(self):\n"
                "        return self._branch_helper()\n",
                encoding="utf-8",
            )
            rep = analyze_symbol(
                repo,
                "pkg/base_cache.py::BaseCache._branch_helper",
                base="HEAD",
                adapter="generic",
                cache_path=cache,
            )
            summary = rep.to_summary()
            # SubCache inherits `_branch_helper` unmodified, which must NOT suppress `Status: added_in_diff`
            self.assertTrue(
                any(f.relation == "inherits_unmodified" for f in rep.facts_external)
            )
            self.assertIn("Status: added_in_diff", summary)

    def test_added_test_file_dedup_path_slice_ratio_and_mid_insert_l1_safe_folding(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            files = {
                "pkg/req.py": "class Req:\n    def __init__(self, a, b, c=1, d=2):\n        self.a = a\n",
                "pkg/other.py": "def unrelated():\n    return 1\n",
                "pkg/pos_bad.py": "from pkg.req import Req\ndef mk(): return Req(1, 2, 3)\n",
                "pkg/star_bad.py": "from pkg.req import Req\ndef mk(kw): return Req(1, **kw)\n",
            }
            for i in range(4):
                files[f"pkg/safe_{i}.py"] = (
                    f"from pkg.req import Req\ndef mk_{i}(): return Req(1, 2, c=10, d=20)\n"
                )
            files["test/test_multi.py"] = "def test_old():\n    assert True\n"
            _init_repo(repo, files)

            # Mid-insert `mid=None` at pos 2 (shifts `c`, `d`), touch `pkg/other.py`, add 2 tests to same test file
            (repo / "pkg/req.py").write_text(
                "class Req:\n    def __init__(self, a, b, mid=None, c=1, d=2):\n        self.a = a\n",
                encoding="utf-8",
            )
            (repo / "pkg/other.py").write_text(
                "def unrelated():\n    return 2\n", encoding="utf-8"
            )
            (repo / "test/test_multi.py").write_text(
                "def test_old():\n    assert True\n"
                "def test_new_one():\n    assert True\n"
                "def test_new_two():\n    assert True\n",
                encoding="utf-8",
            )
            rep = analyze_diff(
                repo,
                base="HEAD",
                adapter="generic",
                cache_path=cache,
                path_prefixes=("pkg/req.py",),
            )
            summary = rep.to_summary()
            # Path slice shows `1/3 files` (1 matched out of 3 changed py files)
            self.assertIn("in 1/3 files", summary)
            # Mid-inserted param stays in L1 with explicit shift warning, safe pos<=2 folded, pos>2 & **kw surfaced
            self.assertIn("[inserted at pos 2; shifts 2 params]", summary)
            self.assertIn(
                "folded 4 constructs (4 prod, 0 test/bench; all pos<=2", summary
            )
            self.assertIn("pos_bad.py", summary)
            self.assertIn("reaches pos 2", summary)
            self.assertIn("star_bad.py", summary)
            self.assertNotIn("safe_0.py", summary)
            # Added test file path deduplicated (never repeated twice)
            self.assertEqual(summary.count("test/test_multi.py"), 1)


if __name__ == "__main__":
    unittest.main()
