"""Thin CLI wrapper over Hamlets stateless library API."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, NoReturn

from hamlets import __version__
from hamlets.api import (
    HamletsSession,
    analyze_diff,
    analyze_focus,
    analyze_locate,
    analyze_symbol,
    analyze_symbols,
)
from hamlets.core.cache import default_cache_path
from hamlets.core.eval_values import parse_typed_value
from hamlets.core.graph import SnapshotGraph
from hamlets.core.graph_primitives import SymbolLookupError
from hamlets.core.snapshot import SnapshotGitError
from hamlets.requests import DiffQuery, FocusQuery, ImpactQuery, LocateQuery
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
    if SnapshotGraph.parse_path_line_spec(value) is not None:
        return value
    path, _, name = value.partition("::")
    if not path.strip() or not name.strip() or "::" in name:
        raise argparse.ArgumentTypeError(
            "expected path.py::Class.method, module::function, or path.py:line"
        )
    return value


def _at_spec(value: str) -> str:
    if SnapshotGraph.parse_path_line_spec(value) is None:
        raise argparse.ArgumentTypeError(
            "expected <path_or_module>:<positive_line> (e.g. pkg/mod.py:42)"
        )
    return value


class _HamletsArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that emits structured JSON errors to stderr when `--format json` is active."""

    def __init__(self, *args: Any, json_errors: bool = False, **kwargs: Any) -> None:
        self._json_errors = json_errors
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> NoReturn:
        if self._json_errors:
            payload = {
                "ok": False,
                "error_code": "invalid_request",
                "error": message,
            }
            sys.stderr.write(json.dumps(payload, ensure_ascii=False) + "\n")
            raise SystemExit(2)
        super().error(message)


def _wants_json_errors(argv: list[str] | None) -> bool:
    tokens = sys.argv[1:] if argv is None else list(argv)
    last_fmt: str | None = None
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            break
        if tok.startswith("--format="):
            last_fmt = tok.split("=", 1)[1]
        elif tok == "--format" and idx + 1 < len(tokens):
            last_fmt = tokens[idx + 1]
            idx += 1
        idx += 1
    return last_fmt == "json"


def build_parser(*, json_errors: bool = False) -> argparse.ArgumentParser:
    ap = _HamletsArgumentParser(
        prog="hamlets",
        description="Offline pure-AST focus and impact analysis for Python inference frameworks.",
        json_errors=json_errors,
    )
    ap.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    imp = sub.add_parser(
        "impact",
        usage="%(prog)s (--symbol path.py::Class.method | --symbol path.py:line | --diff) [options]",
        help="Analyze reverse static impact of a symbol or Git diff.",
        json_errors=json_errors,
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
        help="Target symbol: `<path_or_module>::<QualName>` or `<path>:<line>` (repeatable to batch)",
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
    imp.add_argument("--adapter", choices=["auto", "sglang", "generic"], default="auto")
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
        json_errors=json_errors,
    )
    foc.add_argument(
        "--repo", default=".", help="Path to target repository (read-only)"
    )
    foc.add_argument("--rev", default=None, help="Git revision (default: working tree)")
    foc.add_argument("--adapter", choices=["auto", "sglang", "generic"], default="auto")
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
        json_errors=json_errors,
    )
    bat.add_argument(
        "--repo", default=".", help="Path to target repository (read-only)"
    )
    bat.add_argument(
        "--rev",
        default=None,
        help="Git revision for session snapshot (default: working tree)",
    )
    bat.add_argument("--adapter", choices=["auto", "sglang", "generic"], default="auto")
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

    loc = sub.add_parser(
        "locate",
        usage="%(prog)s (--at path.py:line | --file path.py | --name pattern) [options]",
        help="Locate queryable symbol IDs by line, file outline, or name pattern.",
        json_errors=json_errors,
    )
    loc.add_argument(
        "--repo", default=".", help="Path to target repository (read-only)"
    )
    loc.add_argument("--rev", default=None, help="Git revision (default: working tree)")
    loc.add_argument("--adapter", choices=["auto", "sglang", "generic"], default="auto")
    loc.add_argument(
        "--extra-model-dir",
        action="append",
        default=[],
        help="Additional non-recursive model dir for fork registries",
    )
    loc_grp = loc.add_mutually_exclusive_group(required=True)
    loc_grp.add_argument(
        "--at",
        type=_at_spec,
        default=None,
        help="Resolve `<path_or_module>:<line>` to its innermost queryable symbol",
    )
    loc_grp.add_argument(
        "--file",
        default=None,
        help="Outline queryable classes, methods, functions, and class attrs in a file",
    )
    loc_grp.add_argument(
        "--name",
        default=None,
        help="Search queryable declarations across the repository by name or suffix",
    )
    loc.add_argument(
        "--path",
        dest="path_prefixes",
        action="append",
        default=[],
        help="Filter `--name` search results by path/subsystem prefix",
    )
    loc.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Maximum number of matches returned by `--name` (default: 30)",
    )
    loc.add_argument(
        "--format", choices=["summary", "json", "agent"], default="summary"
    )
    loc.add_argument(
        "--max-bytes",
        type=int,
        help="Optional UTF-8 byte cap for `--format agent`",
    )
    loc.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override external SQLite cache directory",
    )
    return ap


def _render_locate_report(report: Any, *, fmt: str, max_bytes: int | None) -> str:
    if fmt == "json":
        return report.to_json()
    if fmt == "agent":
        return report.to_agent_brief(max_bytes=max_bytes)
    return report.to_summary()


def _format_called_process_error(exc: subprocess.CalledProcessError) -> str:
    raw = exc.stderr if exc.stderr else exc.output
    detail = ""
    if isinstance(raw, bytes):
        detail = raw.decode("utf-8", errors="replace").strip()
    elif isinstance(raw, str):
        detail = raw.strip()
    if detail:
        first_line = detail.splitlines()[0].strip()
        return f"git command failed (exit {exc.returncode}): {first_line}"
    return f"git command failed (exit {exc.returncode})"


def _error_payload(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, SymbolLookupError):
        payload: dict[str, Any] = {
            "ok": False,
            "error_code": exc.error_code,
            "error": str(exc),
        }
        if exc.suggestions:
            payload["suggestions"] = list(exc.suggestions)
        return payload
    if isinstance(exc, json.JSONDecodeError):
        return {"ok": False, "error_code": "invalid_json", "error": str(exc)}
    if isinstance(exc, (ValueError, TypeError)):
        return {
            "ok": False,
            "error_code": "invalid_request",
            "error": str(exc.args[0] if exc.args else exc),
        }
    if isinstance(exc, FileNotFoundError):
        return {"ok": False, "error_code": "repo_not_found", "error": str(exc)}
    if isinstance(exc, SnapshotGitError):
        return {"ok": False, "error_code": "git_error", "error": str(exc)}
    if isinstance(exc, subprocess.CalledProcessError):
        return {
            "ok": False,
            "error_code": "git_error",
            "error": _format_called_process_error(exc),
        }
    return {
        "ok": False,
        "error_code": "error",
        "error": str(exc.args[0] if exc.args else exc),
    }


def _emit_cli_error(
    ap: argparse.ArgumentParser,
    exc: BaseException,
    *,
    fmt: str,
    exit_code: int,
) -> NoReturn:
    payload = _error_payload(exc)
    if fmt == "json":
        sys.stderr.write(json.dumps(payload, ensure_ascii=False) + "\n")
        raise SystemExit(exit_code)
    if exit_code == 2:
        if isinstance(ap, _HamletsArgumentParser):
            argparse.ArgumentParser.error(ap, str(payload["error"]))
        ap.error(str(payload["error"]))
    sys.stderr.write(f"hamlets: error: {payload['error']}\n")
    raise SystemExit(exit_code)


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
                        if impact_q.partial:
                            items: list[dict[str, Any]] = []
                            for sym in impact_q.symbols:
                                try:
                                    one = sess.analyze_symbol(
                                        sym,
                                        base=impact_q.base,
                                        context=impact_q.context,
                                        max_hops=impact_q.max_hops,
                                        exhaustive=impact_q.exhaustive,
                                    )
                                except (SymbolLookupError, ValueError) as item_exc:
                                    err_item = _error_payload(item_exc)
                                    err_item["symbol"] = sym
                                    items.append(err_item)
                                else:
                                    if impact_q.format == "json":
                                        items.append(
                                            {
                                                "symbol": sym,
                                                "ok": True,
                                                "result": one.to_dict(),
                                            }
                                        )
                                    else:
                                        items.append(
                                            {
                                                "symbol": sym,
                                                "ok": True,
                                                "text": _render_impact_report(
                                                    one,
                                                    fmt=impact_q.format,
                                                    max_bytes=impact_q.max_bytes,
                                                    include_cli_hint=impact_q.cli_hint,
                                                    show_all=impact_q.show_all,
                                                    verbose=impact_q.verbose,
                                                ),
                                            }
                                        )
                            resp = {
                                "ok": True,
                                "partial": True,
                                "format": impact_q.format,
                                "items": items,
                            }
                        else:
                            reps = sess.analyze_symbols(
                                impact_q.symbols,
                                base=impact_q.base,
                                context=impact_q.context,
                                max_hops=impact_q.max_hops,
                                exhaustive=impact_q.exhaustive,
                            )
                            if impact_q.format == "json":
                                resp = {
                                    "ok": True,
                                    "results": [r.to_dict() for r in reps],
                                }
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
                elif cmd == "locate":
                    loc_q = LocateQuery.from_payload(req, args.format)
                    loc_rep = sess.locate(
                        at=loc_q.at,
                        file=loc_q.file,
                        name=loc_q.name,
                        path_prefixes=loc_q.path_prefixes,
                        limit=loc_q.limit,
                    )
                    if loc_q.format == "json":
                        resp = {"ok": True, "result": loc_rep.to_dict()}
                    else:
                        text = _render_locate_report(
                            loc_rep,
                            fmt=loc_q.format,
                            max_bytes=loc_q.max_bytes,
                        )
                        resp = {"ok": True, "format": loc_q.format, "text": text}
                else:
                    raise ValueError(
                        f"Unknown batch cmd: {cmd!r} (expected 'focus', 'impact', 'diff', or 'locate')"
                    )
            except (
                json.JSONDecodeError,
                ValueError,
                TypeError,
                SymbolLookupError,
                FileNotFoundError,
                SnapshotGitError,
                subprocess.CalledProcessError,
            ) as exc:
                resp = _error_payload(exc)
            if req_id is not None:
                resp["id"] = req_id
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = build_parser(json_errors=_wants_json_errors(argv))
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
            try:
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
            except (SymbolLookupError, ValueError) as exc:
                _emit_cli_error(ap, exc, fmt=diff_q.format, exit_code=2)
            except (
                FileNotFoundError,
                SnapshotGitError,
                subprocess.CalledProcessError,
            ) as exc:
                _emit_cli_error(ap, exc, fmt=diff_q.format, exit_code=1)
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
            except (SymbolLookupError, ValueError) as exc:
                _emit_cli_error(ap, exc, fmt=impact_q.format, exit_code=2)
            except (
                FileNotFoundError,
                SnapshotGitError,
                subprocess.CalledProcessError,
            ) as exc:
                _emit_cli_error(ap, exc, fmt=impact_q.format, exit_code=1)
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
        except (SymbolLookupError, ValueError) as exc:
            _emit_cli_error(ap, exc, fmt=impact_q.format, exit_code=2)
        except (
            FileNotFoundError,
            SnapshotGitError,
            subprocess.CalledProcessError,
        ) as exc:
            _emit_cli_error(ap, exc, fmt=impact_q.format, exit_code=1)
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
        try:
            focus_report = analyze_focus(
                args.repo,
                rev=args.rev,
                adapter=args.adapter,
                extra_model_dirs=tuple(args.extra_model_dir),
                extra_attn_registries=tuple(args.extra_attn_registry),
                **focus_q.session_kwargs(),
                cache_path=cache_path,
            )
        except (SymbolLookupError, ValueError) as exc:
            _emit_cli_error(ap, exc, fmt=focus_q.format, exit_code=2)
        except (
            FileNotFoundError,
            SnapshotGitError,
            subprocess.CalledProcessError,
        ) as exc:
            _emit_cli_error(ap, exc, fmt=focus_q.format, exit_code=1)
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
    if args.command == "locate":
        cache_path = default_cache_path(args.cache_dir) if args.cache_dir else None
        try:
            loc_q = LocateQuery.from_namespace(args)
            loc_report = analyze_locate(
                args.repo,
                at=loc_q.at,
                file=loc_q.file,
                name=loc_q.name,
                rev=args.rev,
                adapter=args.adapter,
                extra_model_dirs=tuple(args.extra_model_dir),
                path_prefixes=loc_q.path_prefixes,
                limit=loc_q.limit,
                cache_path=cache_path,
            )
            rendered_loc = _render_locate_report(
                loc_report,
                fmt=loc_q.format,
                max_bytes=loc_q.max_bytes,
            )
        except (SymbolLookupError, ValueError) as exc:
            _emit_cli_error(ap, exc, fmt=args.format, exit_code=2)
        except (
            FileNotFoundError,
            SnapshotGitError,
            subprocess.CalledProcessError,
        ) as exc:
            _emit_cli_error(ap, exc, fmt=args.format, exit_code=1)
        sys.stdout.write(rendered_loc)
        return 0
    if args.command == "batch":
        return _run_batch_jsonl(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
