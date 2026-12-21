"""Thin CLI wrapper over Hamlets stateless library API."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from hamlets.api import (
    HamletsSession,
    analyze_diff,
    analyze_focus,
    analyze_symbol,
    analyze_symbols,
)
from hamlets.core.cache import default_cache_path
from hamlets.core.eval_values import parse_typed_value
from hamlets.core.graph_primitives import SymbolLookupError
from hamlets.requests import DiffQuery, FocusQuery, ImpactQuery
from hamlets.schema import SCHEMA_VERSION


def _parse_tri_bool(value: str) -> bool:
    low = value.strip().lower()
    if low in ("true", "1", "yes", "on"):
        return True
    if low in ("false", "0", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean true/false, got: {value}")


def _pair(value: str, syntax: str) -> tuple[str, str]:
    key, sep, raw = value.partition("=")
    if not sep or not key.strip():
        raise argparse.ArgumentTypeError(f"expected {syntax} with a nonempty name")
    return key.strip(), raw.strip()


def _binding(value: str) -> tuple[str, object]:
    key, raw = _pair(value, "expr=value")
    return key, parse_typed_value(raw)


def _context(value: str) -> tuple[str, str]:
    return _pair(value, "key=value")


def _symbol(value: str) -> str:
    path, _, name = value.partition("::")
    if not path.strip() or not name.strip() or "::" in name:
        raise argparse.ArgumentTypeError(
            "expected path.py::Class.method or module::function"
        )
    return value


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="hamlets",
        description="Offline pure-AST focus and impact analysis for Python inference frameworks.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    imp = sub.add_parser(
        "impact",
        usage="%(prog)s (--symbol path.py::Class.method | --diff) [options]",
        help="Analyze reverse static impact of a symbol or Git diff.",
    )
    imp.add_argument(
        "--repo", default=".", help="Path to target repository (read-only)"
    )
    mode_grp = imp.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument(
        "--symbol",
        action="append",
        type=_symbol,
        default=None,
        help="Target symbol: `<path_or_module>::<QualName>` (repeatable to batch in one process)",
    )
    mode_grp.add_argument(
        "--diff",
        action="store_true",
        help="Analyze impact of a Git diff (`--base`..`--head` or working tree)",
    )
    imp.add_argument(
        "--rev",
        default=None,
        help="Git revision for `--symbol` mode (default: working tree)",
    )
    imp.add_argument(
        "--base",
        default=None,
        help="Base Git revision (`--diff` default: HEAD; optional in `--symbol` to flag added_in_diff)",
    )
    imp.add_argument(
        "--head",
        default=None,
        help="Head Git revision for `--diff` mode (default: working tree)",
    )
    imp.add_argument(
        "--diff-mode",
        choices=["exact", "branch"],
        default="exact",
        help="Diff base semantics: `exact` (base..head) or `branch` (merge-base..head)",
    )
    imp.add_argument(
        "--path",
        dest="path_prefixes",
        action="append",
        default=[],
        help="Filter queried `--diff` targets by path/subsystem prefix (full repo still scanned for callers)",
    )
    imp.add_argument("--adapter", choices=["sglang", "generic"], default="sglang")
    imp.add_argument(
        "--extra-model-dir",
        action="append",
        default=[],
        help="Additional non-recursive model dir for fork registries",
    )
    imp.add_argument(
        "--context",
        type=_context,
        action="append",
        default=[],
        help="Deployment context for grouping/sorting only (e.g. arch=Qwen3ForCausalLM)",
    )
    imp.add_argument("--max-hops", type=int, default=4)
    imp.add_argument(
        "--max-targets",
        type=int,
        default=None,
        help="Optional cap on queried diff targets (default: unlimited)",
    )
    imp.add_argument(
        "--format", choices=["summary", "json", "agent"], default="summary"
    )
    imp.add_argument(
        "--all",
        dest="show_all",
        action="store_true",
        help="Expand folded optional-param constructs, internal diff symbols, tests, and same-name calls",
    )
    imp.add_argument(
        "--verbose",
        action="store_true",
        help="Expand prior-branch guard negations and full call-site groups",
    )
    imp.add_argument(
        "--max-bytes",
        type=int,
        help="Optional UTF-8 byte cap for `--format agent` (default: no cap; 0: adaptive 4–16 KiB)",
    )
    imp.add_argument(
        "--cli-hint",
        action="store_true",
        help="Include `hamlets impact --symbol` drill-down command in truncated agent briefs (for hybrid/tool sessions)",
    )
    imp.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override external SQLite cache directory",
    )
    imp.add_argument(
        "--exhaustive",
        action="store_true",
        help="Load all BodyFacts instead of demand-driven frontier (verification mode)",
    )

    foc = sub.add_parser(
        "focus",
        help="Analyze deployment-scoped static entrypoints and branch conditions.",
    )
    foc.add_argument(
        "--repo", default=".", help="Path to target repository (read-only)"
    )
    foc.add_argument("--rev", default=None, help="Git revision (default: working tree)")
    foc.add_argument("--adapter", choices=["sglang", "generic"], default="sglang")
    foc.add_argument(
        "--extra-model-dir",
        action="append",
        default=[],
        help="Additional non-recursive model dir for fork registries",
    )
    foc.add_argument(
        "--extra-attn-registry",
        action="append",
        default=[],
        help="Additional attention backend registry file",
    )
    foc.add_argument(
        "--arch",
        default=None,
        help="Confirmed model architecture name (e.g. Qwen3ForCausalLM)",
    )
    foc.add_argument(
        "--model-config",
        type=Path,
        default=None,
        help="Local HF config.json to read `architectures`",
    )
    foc.add_argument(
        "--role",
        choices=["null", "prefill", "decode"],
        default=None,
        help="PD worker role in a disaggregated deployment. A prefill computation alone does not imply --role prefill.",
    )
    foc.add_argument(
        "--pp-size",
        type=int,
        default=None,
        help="Pipeline-parallel size. Alone selects event loops, otherwise constrains requested groups",
    )
    foc.add_argument(
        "--overlap",
        type=_parse_tri_bool,
        default=None,
        help="Confirmed overlap schedule state (true|false)",
    )
    foc.add_argument(
        "--role-switch",
        type=_parse_tri_bool,
        default=None,
        help="Confirmed PD role switch state (true|false)",
    )
    foc.add_argument(
        "--attn-backend",
        default=None,
        help="Name registered by @register_attention_backend (e.g. triton, flashinfer)",
    )
    foc.add_argument(
        "--spec", default=None, help="Confirmed speculative algorithm (e.g. EAGLE3)"
    )
    foc.add_argument(
        "--set",
        type=_binding,
        dest="confirmed_sets",
        action="append",
        default=[],
        help="Bind `expr=value` for static evaluation. JSON deployment.input_usage lists lookups by group",
    )
    foc.add_argument(
        "--desired",
        type=_binding,
        dest="desired_sets",
        action="append",
        default=[],
        help="Desired/unconfirmed binding `key=value` (ranking only, never prunes)",
    )
    foc.add_argument(
        "--show-folded",
        action="store_true",
        help="Expand branches excluded by confirmed inputs",
    )
    foc.add_argument(
        "--verbose",
        action="store_true",
        help="Expand full ancestor chains and unclipped condition expressions",
    )
    foc.add_argument(
        "--format", choices=["summary", "json", "agent"], default="summary"
    )
    foc.add_argument(
        "--max-bytes",
        type=int,
        help="Optional UTF-8 byte cap for `--format agent` (default: no cap; 0: adaptive 4–6 KiB)",
    )
    foc.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override external SQLite cache directory",
    )

    bat = sub.add_parser(
        "batch",
        help="Run mixed focus/impact/diff JSONL queries from stdin against one shared in-memory session.",
    )
    bat.add_argument(
        "--repo", default=".", help="Path to target repository (read-only)"
    )
    bat.add_argument(
        "--rev",
        default=None,
        help="Git revision for session snapshot (default: working tree)",
    )
    bat.add_argument("--adapter", choices=["sglang", "generic"], default="sglang")
    bat.add_argument(
        "--extra-model-dir",
        action="append",
        default=[],
        help="Additional non-recursive model dir for fork registries",
    )
    bat.add_argument(
        "--extra-attn-registry",
        action="append",
        default=[],
        help="Additional attention backend registry file",
    )
    bat.add_argument(
        "--format",
        choices=["json", "agent", "summary"],
        default="json",
        help="Default output format per request",
    )
    bat.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override external SQLite cache directory",
    )
    return ap


def _render_impact_report(
    report: Any,
    *,
    fmt: str,
    max_bytes: int | None,
    include_cli_hint: bool,
    show_all: bool,
    verbose: bool,
) -> str:
    if fmt == "json":
        return report.to_json()
    if fmt == "agent":
        return report.to_agent_brief(
            max_bytes=max_bytes,
            include_cli_hint=include_cli_hint,
            show_all=show_all,
            verbose=verbose,
        )
    return report.to_summary(show_all=show_all, verbose=verbose)


def _render_focus_report(
    report: Any, *, fmt: str, max_bytes: int | None, show_folded: bool, verbose: bool
) -> str:
    if fmt == "json":
        return report.to_json()
    if fmt == "agent":
        return report.to_agent_brief(
            max_bytes=max_bytes,
            show_folded=show_folded,
            verbose=verbose,
        )
    return report.to_summary(show_folded=show_folded, verbose=verbose)


def _run_batch_jsonl(args: argparse.Namespace) -> int:
    cache_path = default_cache_path(args.cache_dir) if args.cache_dir else None
    with HamletsSession(
        args.repo,
        rev=args.rev,
        adapter=args.adapter,
        extra_model_dirs=tuple(args.extra_model_dir),
        extra_attn_registries=tuple(args.extra_attn_registry),
        cache_path=cache_path,
        lazy=True,
    ) as sess:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req_id: Any = None
            try:
                req = json.loads(line)
                if not isinstance(req, dict):
                    raise ValueError("Batch request must be a JSON object")
                req_id = req.get("id")
                cmd = req.get("cmd")
                if cmd == "focus":
                    focus_q = FocusQuery.from_payload(req, args.format)
                    focus_rep = sess.analyze_focus(**focus_q.session_kwargs())
                    if focus_q.format == "json":
                        resp: dict[str, Any] = {
                            "ok": True,
                            "result": focus_rep.to_dict(),
                        }
                    else:
                        text = _render_focus_report(
                            focus_rep,
                            fmt=focus_q.format,
                            max_bytes=focus_q.max_bytes,
                            show_folded=focus_q.show_folded,
                            verbose=focus_q.verbose,
                        )
                        resp = {"ok": True, "format": focus_q.format, "text": text}
                elif cmd == "impact":
                    impact_q = ImpactQuery.from_payload(req, args.format)
                    if impact_q.symbols is not None:
                        reps = sess.analyze_symbols(
                            impact_q.symbols,
                            base=impact_q.base,
                            context=impact_q.context,
                            max_hops=impact_q.max_hops,
                            exhaustive=impact_q.exhaustive,
                        )
                        if impact_q.format == "json":
                            resp = {"ok": True, "results": [r.to_dict() for r in reps]}
                        else:
                            texts = [
                                _render_impact_report(
                                    r,
                                    fmt=impact_q.format,
                                    max_bytes=impact_q.max_bytes,
                                    include_cli_hint=impact_q.cli_hint,
                                    show_all=impact_q.show_all,
                                    verbose=impact_q.verbose,
                                )
                                for r in reps
                            ]
                            resp = {
                                "ok": True,
                                "format": impact_q.format,
                                "texts": texts,
                            }
                    else:
                        assert impact_q.symbol is not None
                        impact_rep = sess.analyze_symbol(
                            impact_q.symbol,
                            base=impact_q.base,
                            context=impact_q.context,
                            max_hops=impact_q.max_hops,
                            exhaustive=impact_q.exhaustive,
                        )
                        if impact_q.format == "json":
                            resp = {"ok": True, "result": impact_rep.to_dict()}
                        else:
                            text = _render_impact_report(
                                impact_rep,
                                fmt=impact_q.format,
                                max_bytes=impact_q.max_bytes,
                                include_cli_hint=impact_q.cli_hint,
                                show_all=impact_q.show_all,
                                verbose=impact_q.verbose,
                            )
                            resp = {"ok": True, "format": impact_q.format, "text": text}
                elif cmd == "diff":
                    diff_q = DiffQuery.from_payload(req, args.format)
                    diff_rep = sess.analyze_diff(
                        base=diff_q.base,
                        head=diff_q.head,
                        diff_mode=diff_q.diff_mode,
                        context=diff_q.context,
                        max_hops=diff_q.max_hops,
                        exhaustive=diff_q.exhaustive,
                        max_targets=diff_q.max_targets,
                        path_prefixes=diff_q.path_prefixes,
                    )
                    if diff_q.format == "json":
                        resp = {"ok": True, "result": diff_rep.to_dict()}
                    else:
                        text = _render_impact_report(
                            diff_rep,
                            fmt=diff_q.format,
                            max_bytes=diff_q.max_bytes,
                            include_cli_hint=diff_q.cli_hint,
                            show_all=diff_q.show_all,
                            verbose=diff_q.verbose,
                        )
                        resp = {"ok": True, "format": diff_q.format, "text": text}
                else:
                    raise ValueError(
                        f"Unknown batch cmd: {cmd!r} (expected 'focus', 'impact', or 'diff')"
                    )
            except (
                json.JSONDecodeError,
                ValueError,
                KeyError,
                TypeError,
                SymbolLookupError,
                subprocess.CalledProcessError,
            ) as exc:
                resp = {"ok": False, "error": str(exc.args[0] if exc.args else exc)}
            if req_id is not None:
                resp["id"] = req_id
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args, extra = ap.parse_known_args(argv)
    if extra:
        hint = ""
        if args.command == "focus" and not extra[0].startswith("-"):
            hint = ". Use --arch MODEL_ARCH or --attn-backend NAME (registered factory name)"
        ap.error(f"unrecognized arguments: {' '.join(extra)}{hint}")
    if args.command == "impact":
        cache_path = default_cache_path(args.cache_dir) if args.cache_dir else None
        if args.diff:
            diff_q = DiffQuery.from_namespace(args)
            diff_report = analyze_diff(
                args.repo,
                base=diff_q.base,
                head=diff_q.head,
                diff_mode=diff_q.diff_mode,
                adapter=args.adapter,
                extra_model_dirs=tuple(args.extra_model_dir),
                context=diff_q.context,
                max_hops=diff_q.max_hops,
                cache_path=cache_path,
                exhaustive=diff_q.exhaustive,
                max_targets=diff_q.max_targets,
                path_prefixes=diff_q.path_prefixes,
            )
            sys.stdout.write(
                _render_impact_report(
                    diff_report,
                    fmt=diff_q.format,
                    max_bytes=diff_q.max_bytes,
                    include_cli_hint=diff_q.cli_hint,
                    show_all=diff_q.show_all,
                    verbose=diff_q.verbose,
                )
            )
            return 0
        impact_q = ImpactQuery.from_namespace(args)
        if impact_q.symbol is not None:
            try:
                impact_report = analyze_symbol(
                    args.repo,
                    impact_q.symbol,
                    rev=args.rev,
                    base=impact_q.base,
                    adapter=args.adapter,
                    extra_model_dirs=tuple(args.extra_model_dir),
                    context=impact_q.context,
                    max_hops=impact_q.max_hops,
                    cache_path=cache_path,
                    exhaustive=impact_q.exhaustive,
                )
            except SymbolLookupError as exc:
                ap.error(str(exc.args[0]))
            sys.stdout.write(
                _render_impact_report(
                    impact_report,
                    fmt=impact_q.format,
                    max_bytes=impact_q.max_bytes,
                    include_cli_hint=impact_q.cli_hint,
                    show_all=impact_q.show_all,
                    verbose=impact_q.verbose,
                )
            )
            return 0
        try:
            reports = analyze_symbols(
                args.repo,
                impact_q.symbols or (),
                rev=args.rev,
                base=impact_q.base,
                adapter=args.adapter,
                extra_model_dirs=tuple(args.extra_model_dir),
                context=impact_q.context,
                max_hops=impact_q.max_hops,
                cache_path=cache_path,
                exhaustive=impact_q.exhaustive,
            )
        except SymbolLookupError as exc:
            ap.error(str(exc.args[0]))
        if impact_q.format == "json":
            payload = {
                "schema_version": SCHEMA_VERSION,
                "mode": "symbols",
                "count": len(reports),
                "reports": [r.to_dict() for r in reports],
            }
            sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        else:
            rendered = [
                _render_impact_report(
                    r,
                    fmt=impact_q.format,
                    max_bytes=impact_q.max_bytes,
                    include_cli_hint=impact_q.cli_hint,
                    show_all=impact_q.show_all,
                    verbose=impact_q.verbose,
                ).rstrip("\n")
                for r in reports
            ]
            sys.stdout.write("\n\n---\n\n".join(rendered) + "\n")
        return 0
    if args.command == "focus":
        cache_path = default_cache_path(args.cache_dir) if args.cache_dir else None
        focus_q = FocusQuery.from_namespace(args)
        focus_report = analyze_focus(
            args.repo,
            rev=args.rev,
            adapter=args.adapter,
            extra_model_dirs=tuple(args.extra_model_dir),
            extra_attn_registries=tuple(args.extra_attn_registry),
            **focus_q.session_kwargs(),
            cache_path=cache_path,
        )
        sys.stdout.write(
            _render_focus_report(
                focus_report,
                fmt=focus_q.format,
                max_bytes=focus_q.max_bytes,
                show_folded=focus_q.show_folded,
                verbose=focus_q.verbose,
            )
        )
        return 0
    if args.command == "batch":
        return _run_batch_jsonl(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
