"""Deterministic v0.0.6 unit regressions locking all 4 blind-eval projection & scope invariants."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from hamlets.api import analyze_symbol
from hamlets.schema import (
    EvidenceItem,
    ImpactReport,
    MigrationItem,
    TargetInfo,
    UnresolvedItem,
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _init_repo(repo: Path, files: dict[str, str]) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Hamlets Test")
    for rel, content in files.items():
        fp = repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")
    return _git(repo, "rev-parse", "HEAD")


class TestV006ProjectionAndScopeInvariants(unittest.TestCase):
    def test_cross_file_subclasses_outrank_same_file_self_calls(self) -> None:
        """Regression for blind-01: repetitive same-file `self.*` calls must never crowd out cross-file subclasses."""
        rep = ImpactReport(
            targets=[
                TargetInfo(
                    "pkg/base.py::BaseBackend.compress",
                    "pkg/base.py",
                    10,
                    50,
                    "method",
                    change_kind="modified",
                )
            ],
            facts_external=[
                *[
                    EvidenceItem(
                        path="pkg/base.py",
                        line=100 + i,
                        symbol="BaseBackend._helper",
                        relation="calls",
                        status="confirmed",
                        confidence="fact",
                        detail="self.compress() via self",
                        target_symbol="pkg/base.py::BaseBackend.compress",
                    )
                    for i in range(12)
                ],
                EvidenceItem(
                    path="pkg/sub_a.py",
                    line=20,
                    symbol="SubBackendA",
                    relation="inherits_unmodified",
                    status="confirmed",
                    confidence="fact",
                    detail="inherits BaseBackend.compress unmodified (1-hop MRO)",
                    target_symbol="pkg/base.py::BaseBackend.compress",
                ),
                EvidenceItem(
                    path="pkg/sub_b.py",
                    line=30,
                    symbol="SubBackendB",
                    relation="inherits_unmodified",
                    status="confirmed",
                    confidence="fact",
                    detail="inherits BaseBackend.compress unmodified (1-hop MRO)",
                    target_symbol="pkg/base.py::BaseBackend.compress",
                ),
            ],
        )
        brief = rep.to_agent_brief(1200)
        self.assertIn("SubBackendA", brief)
        self.assertIn("SubBackendB", brief)
        self.assertLess(brief.index("SubBackendA"), brief.index("BaseBackend._helper"))
        self.assertIn("[calls x12]", brief)

    def test_per_target_added_kwargs_never_leaks_to_unrelated_targets(self) -> None:
        """Regression for blind-10: `added param` on Target A must NEVER stamp `[omits ...]` on Target B's callers,
        nor parse `removed param` names as added kwargs."""
        rep = ImpactReport(
            targets=[
                TargetInfo(
                    "pkg/a.py::ClsA.from_counts",
                    "pkg/a.py",
                    10,
                    20,
                    "method",
                    change_kind="modified",
                    sig_change="added param: lifetimes=None; removed param: new_bands, hosted",
                ),
                TargetInfo(
                    "pkg/b.py::arena_of",
                    "pkg/b.py",
                    1,
                    5,
                    "function",
                    change_kind="modified",
                ),
            ],
            facts_external=[
                EvidenceItem(
                    path="pkg/caller_a.py",
                    line=42,
                    symbol="use_a",
                    relation="calls",
                    status="confirmed",
                    confidence="fact",
                    detail="ClsA.from_counts()",
                    target_symbol="pkg/a.py::ClsA.from_counts",
                ),
                EvidenceItem(
                    path="pkg/caller_b.py",
                    line=88,
                    symbol="use_b",
                    relation="calls",
                    status="confirmed",
                    confidence="fact",
                    detail="calls `arena_of(...)`",
                    target_symbol="pkg/b.py::arena_of",
                ),
            ],
        )
        brief = rep.to_agent_brief(3072)
        lines = {ln for ln in brief.splitlines() if "caller_" in ln}
        line_a = next(ln for ln in lines if "caller_a.py" in ln)
        line_b = next(ln for ln in lines if "caller_b.py" in ln)
        self.assertIn("[omits `lifetimes`]", line_a)
        self.assertNotIn("hosted", line_a)
        self.assertNotIn("omits", line_b)

    def test_migrations_prioritize_prod_and_aggregate_test_stale_refs(self) -> None:
        """Regression for blind-10: large test stale_reference counts must aggregate cleanly without crowding out prod."""
        test_migs = [
            MigrationItem(
                old_symbol="pkg/old.py::RemovedCls",
                new_symbol="",
                caller_path=f"test/unit/test_case_{i}.py",
                caller_line=10,
                caller_symbol="RemovedCls",
                state="stale_reference",
                detail="import no longer resolves",
            )
            for i in range(25)
        ]
        prod_mig = MigrationItem(
            old_symbol="pkg/base.py::_store_dtype_for",
            new_symbol="pkg/token_major.py::_store_dtype_for",
            caller_path="pkg/mha.py",
            caller_line=84,
            caller_symbol="MHAView._bind",
            state="migrated_direct",
            detail="migrated directly",
        )
        rep = ImpactReport(
            targets=[
                TargetInfo(
                    "pkg/base.py::_store_dtype_for",
                    "pkg/base.py",
                    1,
                    5,
                    "function",
                    change_kind="deleted",
                )
            ],
            migrations=[*test_migs, prod_mig],
        )
        brief = rep.to_agent_brief(2048)
        self.assertIn("pkg/mha.py:84", brief)
        self.assertIn("[test/stale_reference] 25 test file(s) affected:", brief)
        self.assertNotIn("(26)", brief)
        self.assertIn("(1 prod)", brief)

    def test_multi_writer_suppressed_in_brief_and_method_ctor_rollup_and_mm_isolation(
        self,
    ) -> None:
        """Regression for blind-04 & blind-05:
        1) multi_writer_attr kept in JSON report but suppressed from compact agent brief;
        2) modifying a polymorphic method surfaces cross-file constructor of its owning class;
        3) multimodal_gen resolve_model_cls & ambiguous_call never leak into srt queries."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "python/sglang/srt/layers/quantization/cfg.py": (
                        "class CustomQuantConfig:\n"
                        "    def get_quant_method(self, layer):\n"
                        "        return None\n"
                    ),
                    "python/sglang/srt/model_loader/loader.py": (
                        "from sglang.srt.layers.quantization.cfg import CustomQuantConfig\n"
                        "def build_quant():\n"
                        "    return CustomQuantConfig()\n"
                    ),
                    "python/sglang/multimodal_gen/runtime/loader/enc.py": (
                        "def load_enc(reg, qcfg):\n"
                        "    reg.resolve_model_cls()\n"
                        "    return qcfg.get_quant_method(None)\n"
                    ),
                },
            )
            rep = analyze_symbol(
                repo,
                "python/sglang/srt/layers/quantization/cfg.py::CustomQuantConfig.get_quant_method",
                adapter="sglang",
                cache_path=cache,
            )
            # Class-level constructor rollup finds loader.py::build_quant
            ext = {(x.path, x.symbol, x.relation) for x in rep.facts_external}
            self.assertIn(
                (
                    "python/sglang/srt/model_loader/loader.py",
                    "build_quant",
                    "constructs",
                ),
                ext,
            )
            # Zero multimodal_gen leakage into srt Unresolved Boundaries
            self.assertFalse(any("multimodal_gen" in u.path for u in rep.unresolved))

            # Verify multi_writer_attr is omitted from compact agent brief while other unresolved stay
            rep.unresolved.append(
                UnresolvedItem(
                    "multi_writer_attr",
                    "pkg/a.py",
                    10,
                    "`self.needs_plan` written in 3 methods",
                )
            )
            brief = rep.to_agent_brief(3072)
            self.assertNotIn("multi_writer_attr", brief)


if __name__ == "__main__":
    unittest.main()
