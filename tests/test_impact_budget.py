"""An explicit byte limit and the default relevance filters serve different purposes."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

from hamlets.cli import main
from hamlets.core.index import CallSite
from hamlets.schema import (
    EvidenceItem,
    GuardChainItem,
    ImpactReport,
    TargetInfo,
    UnresolvedItem,
)


class ImpactBudgetTest(unittest.TestCase):
    def test_cli_default_retains_distinct_callers_beyond_legacy_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder) / "src"
            repo.mkdir()
            (repo / "engine.py").write_text(
                "class Engine:\n    def launch(self): pass\n"
            )
            (repo / "workers.py").write_text(
                "from engine import Engine\n"
                + "".join(
                    f"def worker_{i:03}(engine: Engine): engine.launch()\n"
                    for i in range(110)
                )
            )
            args = [
                "impact",
                "--repo",
                str(repo),
                "--adapter",
                "generic",
                "--cache-dir",
                folder,
                "--symbol",
                "engine.py::Engine.launch",
                "--format",
                "agent",
            ]

            def run(*extra):
                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(main([*args, *extra]), 0)
                return output.getvalue()

            full = run()
            self.assertGreater(len(full.encode()), 10_000)
            self.assertEqual(full.count("[calls]"), 110)
            self.assertIn("worker_109", full)
            self.assertNotIn("<=4096B", full)
            self.assertEqual(run("--max-bytes", "0"), run("--max-bytes", "4096"))
            limited = run("--max-bytes", "1024")
            self.assertLessEqual(len(limited.encode()), 1024)
            self.assertIn(f"active {limited.count('[calls]')}/110", limited)

    def test_default_preserves_late_targets_overrides_and_unresolved_evidence(self):
        report = ImpactReport(
            targets=[
                TargetInfo(f"impl.py::Engine.m{i}", "impl.py", i, i, "method")
                for i in range(1, 35)
            ],
            excluded_overrides=[
                EvidenceItem(
                    "other.py",
                    i,
                    f"Other.m{i}",
                    "overrides_without_super",
                    "excluded",
                    "fact",
                )
                for i in range(1, 20)
            ],
            unresolved=[
                UnresolvedItem("dynamic_dispatch", "registry.py", i, f"choice_{i}")
                for i in range(1, 20)
            ],
            guard_chains=[
                GuardChainItem(
                    "impl.py", i, f"Engine.m{i}", "if", f"flag_{i}", "request_field"
                )
                for i in range(1, 20)
            ],
        )
        before = report.to_json()
        text = report.to_agent_brief()
        for label in ("Engine.m34", "Other.m19", "choice_19", "flag_19"):
            self.assertIn(label, text)
        self.assertNotIn("Truncated", text)
        self.assertEqual(report.to_agent_brief(0), report.to_agent_brief(4096))
        self.assertEqual(before, report.to_json())

    def test_default_folds_repetition_without_hiding_late_argument_patterns(self):
        sites = tuple(
            CallSite(i, 4, "obj.run", (), ((f"option_{i}", "value"),))
            for i in range(1, 10)
        )
        report = ImpactReport(
            unresolved=[
                UnresolvedItem(
                    "ambiguous_call",
                    "calls.py",
                    1,
                    "receiver unresolved",
                    count=9,
                    call_sites=sites,
                )
            ]
        )
        text = report.to_agent_brief()
        self.assertIn("option_9=value", text)
        self.assertNotIn("+6 sites", text)

    def test_repeated_constructors_share_a_row_only_for_matching_evidence(self):
        facts = [
            EvidenceItem(
                "worker.py",
                line,
                "Worker.build",
                "constructs",
                "confirmed",
                "fact",
                detail="instantiates Layer",
                passed_kwargs=kwargs,
            )
            for line, kwargs in (
                (12, ("bias",)),
                (18, ("bias",)),
                (21, ("quant_config",)),
            )
        ]
        report = ImpactReport(facts_external=facts)
        brief = report.to_agent_brief()
        self.assertIn("worker.py:12,18", brief)
        self.assertIn("worker.py:21", brief)
        self.assertEqual(brief.count("[constructs]"), 2)
        self.assertEqual(report.to_agent_brief(4096).count("[constructs]"), 3)
        self.assertEqual([x.line for x in report.facts_external], [12, 18, 21])

    def test_sampled_navigation_keeps_explicit_drilldown_hint(self):
        report = ImpactReport(
            facts_external=[
                EvidenceItem(
                    f"factory{i}.py",
                    1,
                    "make",
                    "constructs",
                    "confirmed",
                    "fact",
                    hops=2,
                )
                for i in range(20)
            ]
        )
        self.assertIn("Sampled", report.to_agent_brief())
        self.assertIn(
            "hamlets impact --symbol", report.to_agent_brief(include_cli_hint=True)
        )

    def test_same_name_samples_do_not_compete_with_primary_gaps(self):
        primary = [
            UnresolvedItem("dynamic_dispatch", "registry.py", i, f"choice_{i}")
            for i in range(1, 9)
        ]
        other = [
            UnresolvedItem(
                "ambiguous_call",
                f"file_{i}.py",
                1,
                "unknown",
                call_sites=(CallSite(1, 0, "obj.run", (), ()),),
            )
            for i in range(10)
        ]
        report = ImpactReport(unresolved=primary + other)
        text = report.to_agent_brief()
        self.assertIn("choice_8", text)
        self.assertIn("Other unresolved same-name calls", text)
        self.assertIn("same_name 3/10", text)
        self.assertIn("same_name 0/10", report.to_agent_brief(4096))

    def test_local_constructors_group_by_caller_like_external_ones(self):
        report = ImpactReport(
            targets=[
                TargetInfo("engine.py::Engine.__init__", "engine.py", 1, 2, "method")
            ],
            facts_external=[
                EvidenceItem(
                    "engine.py", line, caller, "constructs", "confirmed", "fact"
                )
                for line, caller in ((8, "local"), (9, "local"), (12, "another"))
            ],
        )
        text = report.to_agent_brief()
        self.assertIn("engine.py:8,9", text)
        self.assertIn("engine.py:12", text)
        self.assertEqual(text.count("[constructs]"), 2)
        self.assertEqual(report.to_agent_brief(4096).count("[constructs]"), 3)

    def test_constructor_patterns_keep_all_coordinates_and_keyword_names(self):
        target = TargetInfo("layer.py::Layer.__init__", "layer.py", 1, 8, "method")

        def make(path, line, keywords, unpack=False):
            return EvidenceItem(
                path,
                line,
                "Block.__init__",
                "constructs",
                "confirmed",
                "fact",
                detail="instantiates Layer",
                target_symbol=target.symbol,
                passed_kwargs=keywords,
                has_star_kwargs=unpack,
            )

        items = [
            make("a.py", 7, ("bias",)),
            make("a.py", 8, ("bias",)),
            make("b.py", 12, ("bias",)),
            make("c.py", 13, ("quant_config",)),
            make("d.py", 14, ("bias",), True),
        ]
        report = ImpactReport(targets=[target], facts_external=items)
        before = report.to_json()
        text = report.to_agent_brief()
        self.assertEqual(text.count("instantiates Layer"), 3)
        for site in ("a.py:7,8", "b.py:12", "c.py:13", "d.py:14"):
            self.assertIn(site, text)
        self.assertIn("keywords: bias, **", text)
        self.assertIn("keywords: quant_config", text)
        self.assertEqual(report.to_agent_brief(4096).count("instantiates Layer"), 5)
        self.assertEqual(report.to_json(), before)

    def test_constructor_groups_do_not_mix_context_or_different_targets(self):
        a = EvidenceItem(
            "a.py",
            1,
            "build",
            "constructs",
            "confirmed",
            "fact",
            detail="constructs candidate",
            target_symbol="layer.py::Layer.__init__",
        )
        b = replace(a, path="b.py")
        c = replace(a, path="c.py", target_symbol="other.py::Layer.__init__")
        report = ImpactReport(facts_current_context=[a], facts_external=[b, c])
        self.assertEqual(report.to_agent_brief().count("constructs candidate"), 3)
