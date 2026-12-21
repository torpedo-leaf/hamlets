"""CLI recovery, input attribution and optional byte budgets."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from hamlets.api import analyze_focus
from hamlets.cli import main
from hamlets.schema import FocusEntry, FocusGroup, FocusReport, UnconfirmedCondition


class TestFocusUsage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "src"
        self.registry = (
            self.repo / "python/sglang/srt/layers/attention/attention_registry.py"
        )
        self.registry.parent.mkdir(parents=True)
        self.cache = self.repo.parent / "cache.db"

    def test_backend_class_hits_are_lexical_clues_only(self):
        self.registry.write_text("""
@register_attention_backend("alpha")
def create_one(runner):
    if runner.fast:
        return FastBackend(runner)
    return SlowBackend(runner)

@register_attention_backend("also_alpha")
def create_two(runner):
    return FastBackend(runner)

@register_attention_backend("other")
def create_three(runner):
    def nested():
        return FastBackend(runner)
    return StillAnother(runner)
""")
        report = analyze_focus(
            self.repo, attn_backend="FastBackend", cache_path=self.cache
        )
        group = report.groups["attention_backend"]
        self.assertFalse(group.selected or group.candidates)
        self.assertEqual(report.unresolved[0].kind, "dynamic_registry")
        self.assertEqual(report.deployment["confirmed"]["attn_backend"], "FastBackend")
        for text in (report.to_summary(), report.to_agent_brief()):
            self.assertIn("--attn-backend", text)
            self.assertIn("alpha", text)
            self.assertIn("also_alpha", text)
            self.assertNotIn("create_three", text)
            self.assertIn("attention_registry.py:5", text)
        unknown = analyze_focus(self.repo, attn_backend="Fast", cache_path=self.cache)
        self.assertNotIn("alpha", unknown.to_agent_brief())

    def test_default_focus_preserves_groups_and_folds_only_identical_conditions(self):
        model = FocusGroup("model", "Model")
        model.selected = [
            FocusEntry(
                path="models.py",
                line=i,
                symbol="Model" + str(i),
                relation="registry_entry",
                status="selected",
                confidence="fact",
            )
            for i in range(1, 121)
        ]
        model.unconfirmed_conditions = [
            UnconfirmedCondition("cfg.ready", "models.py", i, owner)
            for i, owner in [(121, "A"), (123, "A"), (124, "B")]
        ]
        report = FocusReport(groups={"model": model})
        before = report.to_json()
        full = report.to_agent_brief()
        self.assertIn("Model120", full)
        self.assertIn("models.py:121,123", full)
        self.assertIn("models.py:124", full)
        self.assertNotIn("Truncated", full)
        self.assertEqual(
            report.to_agent_brief(0), report.to_agent_brief(report.adaptive_budget())
        )
        self.assertIn("Truncated", report.to_agent_brief(0))
        self.assertEqual(before, report.to_json())

    def test_role_usage_is_located_and_does_not_promote_a_hint(self):
        from hamlets.adapters import SGLangAdapter

        adp = SGLangAdapter()
        exprs = ["scheduler.disaggregation_mode"]
        usage = {"role": {"reads": {"scheduler": exprs}}}
        report = FocusReport(
            deployment={
                "confirmed": {"role": "prefill"},
                "desired": {"role": "decode"},
                "input_usage": {"confirmed": usage, "desired": {"role": {"reads": {}}}},
                "input_labels": {
                    "scheduler:role": adp.input_display_label("role", exprs)
                },
            },
            groups={
                "scheduler": FocusGroup("scheduler", "Scheduler Event Loop Dispatch")
            },
        )
        for text in (report.to_summary(), report.to_agent_brief()):
            self.assertIn("PD worker role", text)
            self.assertIn("prefill", text)
            self.assertIn("Desired (ranking only) Not read", text)
            self.assertNotIn("PD worker role: decode", text)

    def test_usage_errors_are_actionable_before_reading_any_repository(self):
        cases = [
            (["focus", "FastBackend"], ("--arch", "--attn-backend", "registered")),
            (["impact", "engine.py:run"], ("--symbol", "::", "--diff")),
            (["impact", "--symbol", "run"], ("--symbol", "::")),
            (["focus", "--set", "missing"], ("--set", "expr=value")),
            (["focus", "--desired", "=yes"], ("--desired", "expr=value")),
            (["impact", "--diff", "--context", "role"], ("--context", "key=value")),
        ]
        for args, hints in cases:
            with (
                self.subTest(args=args),
                redirect_stderr(io.StringIO()) as stderr,
                redirect_stdout(io.StringIO()) as stdout,
                patch("hamlets.cli.analyze_symbol") as analyze,
            ):
                with self.assertRaises(SystemExit) as err:
                    main(args)
                self.assertEqual(err.exception.code, 2)
                analyze.assert_not_called()
                self.assertEqual(stdout.getvalue(), "")
                for hint in hints:
                    self.assertIn(hint, stderr.getvalue())

    def test_missing_qualifier_lists_local_candidates_without_choosing(self):
        (self.repo / "engine.py").write_text(
            "class Plain:\n    def start(self): pass\nclass Ray:\n    def start(self): pass\n"
        )
        args = [
            "impact",
            "--repo",
            str(self.repo),
            "--cache-dir",
            str(self.cache.parent),
            "--adapter",
            "generic",
            "--symbol",
            "engine.py::start",
            "--format",
            "json",
        ]
        with (
            redirect_stderr(io.StringIO()) as stderr,
            redirect_stdout(io.StringIO()) as stdout,
        ):
            with self.assertRaises(SystemExit) as err:
                main(args)
        self.assertEqual(err.exception.code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("engine.py::Plain.start", stderr.getvalue())
        self.assertIn("engine.py::Ray.start", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())
        with patch("hamlets.cli.analyze_symbol", side_effect=KeyError("internal")):
            with self.assertRaisesRegex(KeyError, "internal"):
                main(args)

    def test_focus_cli_default_and_adaptive_are_distinct(self):
        report = FocusReport(groups={"model": FocusGroup("model", "Model")})
        for extra, cap in (
            ([], None),
            (["--max-bytes", "0"], 0),
            (["--max-bytes", "1024"], 1024),
        ):
            with (
                self.subTest(cap=cap),
                patch("hamlets.cli.analyze_focus", return_value=report),
                redirect_stdout(io.StringIO()) as output,
            ):
                main(["focus", "--arch", "Child", "--format", "agent", *extra])
                self.assertEqual(output.getvalue(), report.to_agent_brief(cap))
