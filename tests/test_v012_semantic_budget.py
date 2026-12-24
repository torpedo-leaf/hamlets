"""Tests for v0.1.2 semantic triage, sound builtin demotion, and L1/guard budget alignment."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from hamlets.adapters.base import GenericAdapter
from hamlets.core.cache import BlobAstCache
from hamlets.core.diff import analyze_diff
from hamlets.core.graph import SnapshotGraph
from hamlets.core.snapshot import SourceSnapshot
from hamlets.render.common import split_unresolved_by_affinity
from hamlets.schema import (
    EvidenceItem,
    GuardChainItem,
    ImpactReport,
    TargetInfo,
    UnresolvedItem,
)
from hamlets.schema import TestHit as _TestHit


def _init_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        fp = repo / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "base"],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _ambiguous(report: ImpactReport) -> list[tuple[str, int, str]]:
    return [
        (gap.path, site.line, site.callee)
        for gap in report.unresolved
        if gap.kind == "ambiguous_call"
        for site in gap.call_sites
    ]


class TestV012SemanticBudget(unittest.TestCase):
    def test_added_schema_fields_surface_owner_constructions_without_cross_target_loss(
        self,
    ) -> None:
        """1A + L2-F2/F5: Multiple added dataclass fields each retain hops=1 Owner
        constructions in L1, while ClassVar/KW_ONLY/init=False/TypedDict stay excluded."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/managers/io_struct.py": (
                        "from dataclasses import KW_ONLY, dataclass, field\n"
                        "from typing import ClassVar, TypedDict\n\n"
                        "@dataclass\n"
                        "class AbortReq:\n"
                        "    rid: str\n"
                        "    tag: ClassVar[str] = 'v1'\n\n"
                        "@dataclass(init=False)\n"
                        "class CustomInit:\n"
                        "    a: int = 0\n\n"
                        "class Payload(TypedDict):\n"
                        "    k: str\n\n"
                        "class PlainObj:\n"
                        "    x: int = 1\n"
                    ),
                    "pkg/managers/scheduler.py": (
                        "from pkg.managers.io_struct import AbortReq, CustomInit, Payload, PlainObj\n\n"
                        "def retry_abort(rid):\n"
                        "    return AbortReq(rid=rid)\n\n"
                        "def make_others():\n"
                        "    return CustomInit(), Payload(k='a'), PlainObj()\n"
                    ),
                    "pkg/aaa_other/client.py": (
                        "from pkg.managers.io_struct import AbortReq\n\n"
                        "def send_abort(rid):\n"
                        "    return AbortReq(rid=rid, exact_rid=True, reason='ok')\n"
                    ),
                },
            )
            (repo / "pkg/managers/io_struct.py").write_text(
                "from dataclasses import KW_ONLY, dataclass, field\n"
                "from typing import ClassVar, TypedDict\n\n"
                "@dataclass\n"
                "class AbortReq:\n"
                "    rid: str\n"
                "    exact_rid: bool = False\n"
                "    reason: str = ''\n"
                "    _: KW_ONLY\n"
                "    cache: int = field(init=False, default=0)\n"
                "    tag: ClassVar[str] = 'v1'\n"
                "    meta: ClassVar[int] = 2\n\n"
                "@dataclass(init=False)\n"
                "class CustomInit:\n"
                "    a: int = 0\n"
                "    b: int = 1\n\n"
                "class Payload(TypedDict):\n"
                "    k: str\n"
                "    extra: int\n\n"
                "class PlainObj:\n"
                "    x: int = 1\n"
                "    y: int = 2\n",
                encoding="utf-8",
            )
            rep = analyze_diff(
                repo, base="HEAD", adapter=GenericAdapter(), cache_path=cache
            )
            brief = rep.to_agent_brief()
            l1_part, l2_part = brief.split("== L2 ·", 1)

            # Both added initable fields stay in L1 (never lost via cross-target collapsing);
            # same-subsystem scheduler.py ranks ahead of alphabetically earlier aaa_other/client.py
            for fld in ("AbortReq.exact_rid", "AbortReq.reason"):
                self.assertIn(fld, l1_part)
                self.assertNotIn(fld, l2_part)
            self.assertIn("scheduler.py:4", l1_part)
            self.assertIn("[omits `exact_rid`]", l1_part)
            self.assertIn("[omits `reason`]", l1_part)
            self.assertLess(
                l1_part.index("scheduler.py:4"), l1_part.index("aaa_other/client.py:4")
            )

            # Non-initable fields (KW_ONLY, init=False, ClassVar, @dataclass(init=False), TypedDict, plain)
            # do not emit constructor contracts in L1
            for non_init in (
                "AbortReq._",
                "AbortReq.cache",
                "AbortReq.meta",
                "CustomInit.b",
                "Payload.extra",
                "PlainObj.y",
            ):
                self.assertNotIn(non_init, l1_part)
            self.assertNotIn("make_others", l1_part)

    def test_deleted_schema_field_does_not_emit_false_ref_removed_for_tests(
        self,
    ) -> None:
        """L2-F3: Deleting a schema field must not mark test constructor calls as ref_removed."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/req.py": (
                        "from dataclasses import dataclass\n\n"
                        "@dataclass\n"
                        "class Req:\n"
                        "    rid: str\n"
                        "    legacy: int = 0\n"
                    ),
                    "tests/test_req.py": (
                        "from pkg.req import Req\n\n"
                        "def test_old():\n"
                        "    return Req(rid='1', legacy=2)\n\n"
                        "def test_clean():\n"
                        "    return Req(rid='2')\n"
                    ),
                },
            )
            (repo / "pkg/req.py").write_text(
                "from dataclasses import dataclass\n\n"
                "@dataclass\n"
                "class Req:\n"
                "    rid: str\n",
                encoding="utf-8",
            )
            rep = analyze_diff(
                repo, base="HEAD", adapter=GenericAdapter(), cache_path=cache
            )
            self.assertFalse(
                any(m.state == "ref_removed" for m in rep.migrations),
                rep.migrations,
            )

    def test_concrete_builtin_types_demoted_in_ranking_without_dropping_sound_recall(
        self,
    ) -> None:
        """1C + L2-F1: Builtin unbound calls stay in report.unresolved (preserving soundness
        even under comprehension/for shadowing) but are demoted to secondary ranking."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            files = {
                "pkg/sub/target.py": "class Req:\n    def __getitem__(self, key):\n        return key\n",
                "pkg/sub/clean.py": (
                    "def read_items(d, xs, t):\n"
                    "    a = dict.__getitem__(d, 'k')\n"
                    "    b = list.__getitem__(xs, 0)\n"
                    "    c = tuple.__getitem__(t, 0)\n"
                    "    return a, b, c\n"
                ),
                "pkg/sub/comp_shadow.py": (
                    "def use(types, obj):\n"
                    "    return [dict.__getitem__(obj, 0) for dict in types]\n"
                ),
                "pkg/sub/real_ambig.py": "def use(obj):\n    return obj.__getitem__('k')\n",
            }
            for rel, content in files.items():
                fp = repo / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
            with BlobAstCache(cache) as db:
                graph = SnapshotGraph(SourceSnapshot.from_worktree(repo, db))
                rep = graph.analyze_symbol("pkg/sub/target.py::Req.__getitem__")

            # Soundness: core unresolved retains all three files (zero silent drops)
            amb_paths = {p for p, _, _ in _ambiguous(rep)}
            self.assertEqual(
                amb_paths,
                {
                    "pkg/sub/clean.py",
                    "pkg/sub/comp_shadow.py",
                    "pkg/sub/real_ambig.py",
                },
            )

            # Ranking: concrete builtin attr calls (`dict.__getitem__`) are demoted,
            # while same-subsystem untyped `obj.__getitem__` remains in primary.
            primary, other = split_unresolved_by_affinity(
                rep.unresolved, {"pkg/sub/target.py"}
            )
            self.assertEqual({u.path for u in primary}, {"pkg/sub/real_ambig.py"})
            self.assertEqual(
                {u.path for u in other},
                {"pkg/sub/clean.py", "pkg/sub/comp_shadow.py"},
            )

            # Shadowed built-in variable calling a NON-builtin method (`slice.advance()`)
            # MUST remain in primary (never demoted).
            adv_files = {
                "pkg/sched/kv.py": "class KVSlice:\n    def advance(self):\n        return 1\n",
                "pkg/sched/scheduler.py": (
                    "def step(active_slices):\n"
                    "    for slice in active_slices:\n"
                    "        slice.advance()\n"
                ),
            }
            for rel, content in adv_files.items():
                fp = repo / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
            with BlobAstCache(Path(td) / "cache_adv.sqlite") as db2:
                g2 = SnapshotGraph(SourceSnapshot.from_worktree(repo, db2))
                r2 = g2.analyze_symbol("pkg/sched/kv.py::KVSlice.advance")
            p2, o2 = split_unresolved_by_affinity(r2.unresolved, {"pkg/sched/kv.py"})
            self.assertEqual({u.path for u in p2}, {"pkg/sched/scheduler.py"})
            self.assertEqual(o2, [])

    def test_dataclass_ast_init_checks_and_custom_init_subclass_isolation(
        self,
    ) -> None:
        """L2-Neon F2/F3: Comments, sibling decorators, string defaults `'init=False'`,
        long >80-char `field(..., init=False)`, aliased `KW_ONLY as KO`, and subclasses
        overriding `__init__` are all handled accurately."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/models.py": (
                        "from dataclasses import KW_ONLY as KO, dataclass, field\n\n"
                        "def register(**kw):\n"
                        "    return lambda c: c\n\n"
                        "@register(init=False)\n"
                        "@dataclass\n"
                        "# comment mentioning init=False\n"
                        "class BaseReq:\n"
                        "    rid: str\n\n"
                        "class CustomSub(BaseReq):\n"
                        "    def __init__(self, payload):\n"
                        "        self.rid = payload['rid']\n"
                    ),
                    "pkg/caller.py": (
                        "from pkg.models import BaseReq, CustomSub\n\n"
                        "def make_base():\n"
                        "    return BaseReq(rid='1')\n\n"
                        "def make_sub():\n"
                        "    return CustomSub(payload={'rid': '1'})\n"
                    ),
                },
            )
            (repo / "pkg/models.py").write_text(
                "from dataclasses import KW_ONLY as KO, dataclass, field\n\n"
                "def register(**kw):\n"
                "    return lambda c: c\n\n"
                "@register(init=False)\n"
                "@dataclass\n"
                "# comment mentioning init=False\n"
                "class BaseReq:\n"
                "    rid: str\n"
                "    mode_hint: str = 'init=False'\n"
                "    _: KO\n"
                "    long_hidden: dict[str, int] = field(default_factory=dict, repr=False, metadata={'description': 'internal cache value'}, init=False)\n\n"
                "class CustomSub(BaseReq):\n"
                "    def __init__(self, payload):\n"
                "        self.rid = payload['rid']\n",
                encoding="utf-8",
            )
            rep = analyze_diff(
                repo, base="HEAD", adapter=GenericAdapter(), cache_path=cache
            )
            brief = rep.to_agent_brief()
            ctor_pairs = {
                (f.target_symbol, f.symbol)
                for f in (rep.facts_current_context + rep.facts_external)
                if f.relation == "constructs"
            }
            # Only BaseReq.mode_hint -> make_base gets a constructor contract;
            # CustomSub (__init__ override), aliased KW_ONLY (`_`), and >80-char field(init=False) do not.
            self.assertEqual(
                ctor_pairs, {("pkg/models.py::BaseReq.mode_hint", "make_base")}
            )
            self.assertIn("[omits `mode_hint`]", brief)
            self.assertNotIn("make_sub", brief)
            self.assertNotIn("[omits `_`]", brief)
            self.assertNotIn("[omits `long_hidden`]", brief)

    def test_reflection_dedup_preserves_distinct_dynamic_dispatch_and_dynamic_all(
        self,
    ) -> None:
        """1C + L2-F4: Non-call ambiguous reflections dedup across targets, while
        target-specific dynamic_dispatch / dynamic_all stay distinct per target."""
        t1 = TargetInfo(
            path="pkg/a.py",
            line=10,
            end_line=20,
            symbol="pkg/a.py::Cls.m1",
            granularity="method",
            change_kind="modified",
        )
        t2 = TargetInfo(
            path="pkg/a.py",
            line=25,
            end_line=35,
            symbol="pkg/a.py::Cls.m2",
            granularity="method",
            change_kind="modified",
        )
        raw_expr = "getattr(self.mm_processor, 'supports_video', False)"
        unresolved = [
            UnresolvedItem(
                kind="ambiguous_call",
                path="pkg/b.py",
                line=100,
                reason=f"Unresolved reflection `{raw_expr}` accesses `supports_video` on untyped receiver `self.mm_processor`.",
                raw_expr=raw_expr,
                target_symbol=t1.symbol,
            ),
            UnresolvedItem(
                kind="ambiguous_call",
                path="pkg/b.py",
                line=100,
                reason=f"Unresolved reflection `{raw_expr}` accesses `supports_video` on untyped receiver `self.mm_processor`.",
                raw_expr=raw_expr,
                target_symbol=t2.symbol,
            ),
            UnresolvedItem(
                kind="dynamic_dispatch",
                path="pkg/c.py",
                line=50,
                reason="Dynamic table dispatch to Cls.m1",
                raw_expr="table[k]",
                target_symbol=t1.symbol,
            ),
            UnresolvedItem(
                kind="dynamic_dispatch",
                path="pkg/c.py",
                line=50,
                reason="Dynamic table dispatch to Cls.m2",
                raw_expr="table[k]",
                target_symbol=t2.symbol,
            ),
            UnresolvedItem(
                kind="dynamic_all",
                path="pkg/star.py",
                line=1,
                reason="star-import of `m1`",
                target_symbol=t1.symbol,
            ),
            UnresolvedItem(
                kind="dynamic_all",
                path="pkg/star.py",
                line=1,
                reason="star-import of `m2`",
                target_symbol=t2.symbol,
            ),
        ]
        rep = ImpactReport(
            query={"mode": "diff", "changed_py_files": 1},
            targets=[t1, t2],
            unresolved=unresolved,
        )
        brief = rep.to_agent_brief(show_all=True)
        # Reflection deduped once, while both dynamic_dispatch and both dynamic_all survive
        self.assertEqual(brief.count("b.py:100"), 1)
        self.assertEqual(brief.count("c.py:50"), 2)
        self.assertEqual(brief.count("star.py:1"), 2)
        self.assertEqual(brief.count("(2 unresolved)"), 2)

    def test_in_diff_and_inherits_only_targets_do_not_crowd_out_real_external_callers(
        self,
    ) -> None:
        """2A + L2-F7/F8: Only real external/structural L1 targets count toward zoom-out
        and rank in tier 0 ahead of inherits_unmodified-only targets."""
        targets: list[TargetInfo] = []
        facts: list[EvidenceItem] = []

        # 1 real external-caller function (alphabetically later than InheritBase)
        real_sym = "pkg/z_core.py::ext_fn"
        targets.append(
            TargetInfo(
                path="pkg/z_core.py",
                line=10,
                end_line=15,
                symbol=real_sym,
                granularity="function",
                change_kind="modified",
            )
        )
        for j in range(5):
            facts.append(
                EvidenceItem(
                    path=f"pkg/caller_{j}.py",
                    line=20,
                    symbol=f"use_{j}",
                    relation="calls",
                    status="confirmed",
                    confidence="fact",
                    hops=1,
                    detail="calls `ext_fn(...)`",
                    target_symbol=real_sym,
                )
            )

        # 14 modified methods with only inherits_unmodified or in-diff refs
        for k in range(14):
            sym = f"pkg/a_base.py::Base.m_{k}"
            targets.append(
                TargetInfo(
                    path="pkg/a_base.py",
                    line=10 + k * 5,
                    end_line=13 + k * 5,
                    symbol=sym,
                    granularity="method",
                    change_kind="modified",
                )
            )
            facts.append(
                EvidenceItem(
                    path=f"pkg/sub_{k}.py",
                    line=5,
                    symbol=f"Sub{k}",
                    relation="inherits_unmodified",
                    status="confirmed",
                    confidence="fact",
                    hops=1,
                    detail="inherits `Base.m`",
                    target_symbol=sym,
                )
            )

        rep = ImpactReport(
            query={"mode": "diff", "changed_py_files": 2},
            targets=targets,
            facts_external=facts,
        )
        brief = rep.to_agent_brief()
        self.assertNotIn("view=overview", brief)
        # Real external caller ranks ahead of inherits_unmodified targets even under tight budget
        self.assertLess(brief.index("z_core.py"), brief.index("a_base.py"))
        budgeted = rep.to_agent_brief(max_bytes=2048)
        self.assertIn("caller_0.py", budgeted)

    def test_excluded_overrides_preserve_target_symbol_in_diff_report(self) -> None:
        """L2-F8: diff.py writes back resolved target_symbol onto excluded_overrides."""
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            cache = Path(td) / "cache.sqlite"
            _init_repo(
                repo,
                {
                    "pkg/base.py": "class Base:\n    def run(self):\n        return 1\n",
                    "pkg/sub.py": (
                        "from pkg.base import Base\n\n"
                        "class Sub(Base):\n"
                        "    def run(self):\n"
                        "        return 2\n"
                    ),
                },
            )
            (repo / "pkg/base.py").write_text(
                "class Base:\n    def run(self):\n        return 3\n",
                encoding="utf-8",
            )
            rep = analyze_diff(
                repo, base="HEAD", adapter=GenericAdapter(), cache_path=cache
            )
            self.assertTrue(rep.excluded_overrides)
            self.assertEqual(
                {e.target_symbol for e in rep.excluded_overrides},
                {"pkg/base.py::Base.run"},
            )

    def test_guard_chains_prioritize_domain_and_cross_method_over_local_other_runtime(
        self,
    ) -> None:
        """2B: Domain guards and cross-method links rank ahead of local other_runtime ifs."""
        guards = [
            GuardChainItem(
                path="pkg/local.py",
                line=10 + i,
                symbol="Parser.step",
                kind="early_return_neg",
                category="other_runtime",
                expr=f"not flush_{i}",
            )
            for i in range(15)
        ] + [
            GuardChainItem(
                path="pkg/sched.py",
                line=42,
                symbol="Scheduler.run",
                kind="if",
                category="disagg_role",
                expr="self.disagg_mode == 'decode'",
            ),
            GuardChainItem(
                path="pkg/helper.py",
                line=88,
                symbol="Helper.check",
                kind="if",
                category="other_runtime",
                expr="ready_flag",
                via="Scheduler.run -> Helper.check",
            ),
            GuardChainItem(
                path="pkg/sched.py",
                line=15,
                symbol="Scheduler.__init__",
                kind="attr_write_link",
                category="other_runtime",
                expr="self.ok = compute_ok()",
                via="unique writer for `Scheduler.run`",
            ),
        ]
        rep = ImpactReport(query={"mode": "diff"}, guard_chains=guards)
        brief = rep.to_agent_brief()
        self.assertIn("[disagg_role/if]", brief)
        self.assertIn("Helper.check", brief)
        self.assertIn("[other_runtime/attr_write_link]", brief)
        self.assertLess(brief.index("[disagg_role/if]"), brief.index("not flush_"))
        self.assertLess(brief.index("Helper.check"), brief.index("not flush_"))

    def test_direct_test_header_separates_import_only_keeps_migration_direct_and_sorts_nav(
        self,
    ) -> None:
        """1B + 2C + L2-F6: L3 counts separate pure import_ref from direct & migration hits;
        L2 Owner construction prioritizes same-subsystem sites ahead of alphabetical noise."""
        t = TargetInfo(
            path="pkg/managers/io_struct.py",
            line=10,
            end_line=20,
            symbol="pkg/managers/io_struct.py::Req.helper",
            granularity="method",
            change_kind="modified",
        )
        nav_facts = [
            EvidenceItem(
                path=f"pkg/aaa_other/f{i}.py",
                line=10 + i,
                symbol=f"make_{i}",
                relation="constructs",
                status="confirmed",
                confidence="fact",
                hops=2,
                detail="instantiates `Req(...)` (owner of `helper`)",
                target_symbol=t.symbol,
            )
            for i in range(8)
        ] + [
            EvidenceItem(
                path="pkg/managers/scheduler.py",
                line=99,
                symbol="Scheduler.build",
                relation="constructs",
                status="confirmed",
                confidence="fact",
                hops=2,
                detail="instantiates `Req(...)` (owner of `helper`)",
                target_symbol=t.symbol,
            )
        ]
        tests = [
            _TestHit(
                path="test/unit/managers/test_req.py",
                line=12,
                symbol="test_helper",
                relation="direct_call",
                hops=1,
            ),
            _TestHit(
                path="test/unit/managers/test_deleted.py",
                line=20,
                symbol="test_gone",
                relation="import_ref",
                hops=1,
                detail="migration status: stale_reference",
            ),
            _TestHit(
                path="test/unit/other/test_import_1.py",
                line=1,
                symbol="Req",
                relation="import_ref",
                hops=1,
                detail="imports `Req`",
            ),
            _TestHit(
                path="test/unit/other/test_import_2.py",
                line=1,
                symbol="Req",
                relation="import_ref",
                hops=1,
                detail="imports `Req`",
            ),
        ]
        rep = ImpactReport(
            query={"mode": "diff", "changed_py_files": 1},
            targets=[t],
            facts_external=nav_facts,
            tests_direct=tests,
        )
        brief = rep.to_agent_brief()
        # 1 direct_call + 1 migration stale_reference => 2 direct hits / 2 direct files, 2 import-only
        self.assertIn("2 direct hits / 2 direct files, 2 import-only", brief)
        self.assertIn("managers/scheduler.py:99", brief)
        self.assertLess(
            brief.index("managers/scheduler.py:99"),
            brief.index("aaa_other/f0.py:10"),
        )


if __name__ == "__main__":
    unittest.main()
