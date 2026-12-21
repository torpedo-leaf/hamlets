"""Thin CLI wrapper over Hamlets stateless library API."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from hamlets.api import HamletsSession, analyze_diff, analyze_focus, analyze_symbol, analyze_symbols
from hamlets.core.eval import parse_typed_value
from hamlets.core.graph import SymbolLookupError
from hamlets.core.snapshot import default_cache_path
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
        raise argparse.ArgumentTypeError("expected path.py::Class.method or module::function")
    return value


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="hamlets",
        description="Offline pure-AST focus and impact analysis for Python inference frameworks.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    imp = sub.add_parser(
        "impact", usage="%(prog)s (--symbol path.py::Class.method | --diff) [options]",
        help="Analyze reverse static impact of a symbol or Git diff.",
    )
    imp.add_argument("--repo", default=".", help="Path to target repository (read-only)")
    mode_grp = imp.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument(
        "--symbol",
        action="append",
        type=_symbol,
        default=None,
        help="Target symbol: `<path_or_module>::<QualName>` (repeatable to batch in one process)",
    )
    mode_grp.add_argument("--diff", action="store_true", help="Analyze impact of a Git diff (`--base`..`--head` or working tree)")
    imp.add_argument("--rev", default=None, help="Git revision for `--symbol` mode (default: working tree)")
    imp.add_argument("--base", default=None, help="Base Git revision (`--diff` default: HEAD; optional in `--symbol` to flag added_in_diff)")
    imp.add_argument("--head", default=None, help="Head Git revision for `--diff` mode (default: working tree)")
    imp.add_argument("--diff-mode", choices=["exact", "branch"], default="exact", help="Diff base semantics: `exact` (base..head) or `branch` (merge-base..head)")
    imp.add_argument("--path", dest="path_prefixes", action="append", default=[], help="Filter queried `--diff` targets by path/subsystem prefix (full repo still scanned for callers)")
    imp.add_argument("--adapter", choices=["sglang", "generic"], default="sglang")
    imp.add_argument("--extra-model-dir", action="append", default=[], help="Additional non-recursive model dir for fork registries")
    imp.add_argument("--context", type=_context, action="append", default=[], help="Deployment context for grouping/sorting only (e.g. arch=Qwen3ForCausalLM)")
    imp.add_argument("--max-hops", type=int, default=4)
    imp.add_argument("--max-targets", type=int, default=None, help="Optional cap on queried diff targets (default: unlimited)")
    imp.add_argument("--format", choices=["summary", "json", "agent"], default="summary")
    imp.add_argument("--all", dest="show_all", action="store_true", help="Expand folded optional-param constructs, internal diff symbols, tests, and same-name calls")
    imp.add_argument("--verbose", action="store_true", help="Expand prior-branch guard negations and full call-site groups")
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
    imp.add_argument("--cache-dir", type=Path, default=None, help="Override external SQLite cache directory")
    imp.add_argument("--exhaustive", action="store_true", help="Load all BodyFacts instead of demand-driven frontier (verification mode)")

    foc = sub.add_parser("focus", help="Analyze deployment-scoped static entrypoints and branch conditions.")
    foc.add_argument("--repo", default=".", help="Path to target repository (read-only)")
    foc.add_argument("--rev", default=None, help="Git revision (default: working tree)")
    foc.add_argument("--adapter", choices=["sglang", "generic"], default="sglang")
    foc.add_argument("--extra-model-dir", action="append", default=[], help="Additional non-recursive model dir for fork registries")
    foc.add_argument("--extra-attn-registry", action="append", default=[], help="Additional attention backend registry file")
    foc.add_argument("--arch", default=None, help="Confirmed model architecture name (e.g. Qwen3ForCausalLM)")
    foc.add_argument("--model-config", type=Path, default=None, help="Local HF config.json to read `architectures`")
    foc.add_argument("--role", choices=["null", "prefill", "decode"], default=None, help="PD worker role in a disaggregated deployment. A prefill computation alone does not imply --role prefill.")
    foc.add_argument("--pp-size", type=int, default=None, help="Pipeline-parallel size. Alone selects event loops, otherwise constrains requested groups")
    foc.add_argument("--overlap", type=_parse_tri_bool, default=None, help="Confirmed overlap schedule state (true|false)")
    foc.add_argument("--role-switch", type=_parse_tri_bool, default=None, help="Confirmed PD role switch state (true|false)")
    foc.add_argument("--attn-backend", default=None, help="Name registered by @register_attention_backend (e.g. triton, flashinfer)")
    foc.add_argument("--spec", default=None, help="Confirmed speculative algorithm (e.g. EAGLE3)")
    foc.add_argument("--set", type=_binding, dest="confirmed_sets", action="append", default=[], help="Bind `expr=value` for static evaluation. JSON deployment.input_usage lists lookups by group")
    foc.add_argument("--desired", type=_binding, dest="desired_sets", action="append", default=[], help="Desired/unconfirmed binding `key=value` (ranking only, never prunes)")
    foc.add_argument("--show-folded", action="store_true", help="Expand branches excluded by confirmed inputs")
    foc.add_argument("--verbose", action="store_true", help="Expand full ancestor chains and unclipped condition expressions")
    foc.add_argument("--format", choices=["summary", "json", "agent"], default="summary")
    foc.add_argument("--max-bytes", type=int, help="Optional UTF-8 byte cap for `--format agent` (default: no cap; 0: adaptive 4–6 KiB)")
    foc.add_argument("--cache-dir", type=Path, default=None, help="Override external SQLite cache directory")

    bat = sub.add_parser(
        "batch",
        help="Run mixed focus/impact/diff JSONL queries from stdin against one shared in-memory session.",
    )
    bat.add_argument("--repo", default=".", help="Path to target repository (read-only)")
    bat.add_argument("--rev", default=None, help="Git revision for session snapshot (default: working tree)")
    bat.add_argument("--adapter", choices=["sglang", "generic"], default="sglang")
    bat.add_argument("--extra-model-dir", action="append", default=[], help="Additional non-recursive model dir for fork registries")
    bat.add_argument("--extra-attn-registry", action="append", default=[], help="Additional attention backend registry file")
    bat.add_argument("--format", choices=["json", "agent", "summary"], default="json", help="Default output format per request")
    bat.add_argument("--cache-dir", type=Path, default=None, help="Override external SQLite cache directory")
    return ap


def _render_impact_report(report: Any, *, fmt: str, max_bytes: int | None, include_cli_hint: bool, show_all: bool, verbose: bool) -> str:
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


def _render_focus_report(report: Any, *, fmt: str, max_bytes: int | None, show_folded: bool, verbose: bool) -> str:
    if fmt == "json":
        return report.to_json()
    if fmt == "agent":
        return report.to_agent_brief(
            max_bytes=max_bytes,
            show_folded=show_folded,
            verbose=verbose,
        )
    return report.to_summary(show_folded=show_folded, verbose=verbose)


def _opt_str(val: Any, name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"`{name}` must be a string")
    return val


def _opt_bool(val: Any, name: str, *, default: bool | None = None) -> bool | None:
    if val is None:
        return default
    if not isinstance(val, bool):
        raise ValueError(f"`{name}` must be a JSON boolean (true/false)")
    return val


def _opt_int(val: Any, name: str, *, default: int | None = None) -> int | None:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"`{name}` must be an integer")
    return val


def _opt_dict(val: Any, name: str) -> dict[str, Any] | None:
    if val is None:
        return None
    if not isinstance(val, dict):
        raise ValueError(f"`{name}` must be a JSON object")
    return val


def _opt_str_dict(val: Any, name: str) -> dict[str, str] | None:
    d = _opt_dict(val, name)
    if d is None:
        return None
    return {str(k): str(v) for k, v in d.items()}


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
                fmt = _opt_str(req.get("format"), "format") or args.format
                if fmt not in ("json", "agent", "summary"):
                    raise ValueError(f"Unsupported format: {fmt}")
                max_bytes = _opt_int(req.get("max_bytes"), "max_bytes")

                if cmd == "focus":
                    rep = sess.analyze_focus(
                        arch=_opt_str(req.get("arch"), "arch"),
                        model_config=_opt_str(req.get("model_config"), "model_config"),
                        role=_opt_str(req.get("role"), "role"),
                        pp_size=_opt_int(req.get("pp_size"), "pp_size"),
                        overlap=_opt_bool(req.get("overlap"), "overlap"),
                        role_switch=_opt_bool(req.get("role_switch"), "role_switch"),
                        attn_backend=_opt_str(req.get("attn_backend"), "attn_backend"),
                        spec=_opt_str(req.get("spec"), "spec"),
                        confirmed=_opt_dict(req.get("set") if "set" in req else req.get("confirmed"), "set"),
                        desired=_opt_dict(req.get("desired"), "desired"),
                    )
                    if fmt == "json":
                        resp: dict[str, Any] = {"ok": True, "result": rep.to_dict()}
                    else:
                        text = _render_focus_report(
                            rep,
                            fmt=fmt,
                            max_bytes=max_bytes,
                            show_folded=bool(_opt_bool(req.get("show_folded"), "show_folded", default=False)),
                            verbose=bool(_opt_bool(req.get("verbose"), "verbose", default=False)),
                        )
                        resp = {"ok": True, "format": fmt, "text": text}
                elif cmd == "impact":
                    raw_syms = req.get("symbols")
                    raw_sym = req.get("symbol")
                    if raw_syms is not None and raw_sym is not None:
                        raise ValueError("Specify either `symbol` or `symbols`, not both")
                    ctx = _opt_str_dict(req.get("context"), "context")
                    max_hops = _opt_int(req.get("max_hops"), "max_hops", default=4)
                    assert max_hops is not None
                    exhaustive = bool(_opt_bool(req.get("exhaustive"), "exhaustive", default=False))
                    cli_hint = bool(_opt_bool(req.get("cli_hint"), "cli_hint", default=False))
                    show_all = bool(_opt_bool(req.get("show_all"), "show_all", default=False))
                    verbose = bool(_opt_bool(req.get("verbose"), "verbose", default=False))
                    base_rev = _opt_str(req.get("base"), "base")
                    if raw_syms is not None:
                        if not isinstance(raw_syms, list) or not raw_syms or not all(isinstance(s, str) for s in raw_syms):
                            raise ValueError("`symbols` must be a non-empty list of strings")
                        reps = sess.analyze_symbols(
                            raw_syms,
                            base=base_rev,
                            context=ctx,
                            max_hops=max_hops,
                            exhaustive=exhaustive,
                        )
                        if fmt == "json":
                            resp = {"ok": True, "results": [r.to_dict() for r in reps]}
                        else:
                            texts = [
                                _render_impact_report(
                                    r,
                                    fmt=fmt,
                                    max_bytes=max_bytes,
                                    include_cli_hint=cli_hint,
                                    show_all=show_all,
                                    verbose=verbose,
                                )
                                for r in reps
                            ]
                            resp = {"ok": True, "format": fmt, "texts": texts}
                    elif isinstance(raw_sym, str) and raw_sym:
                        rep = sess.analyze_symbol(
                            raw_sym,
                            base=base_rev,
                            context=ctx,
                            max_hops=max_hops,
                            exhaustive=exhaustive,
                        )
                        if fmt == "json":
                            resp = {"ok": True, "result": rep.to_dict()}
                        else:
                            text = _render_impact_report(
                                rep,
                                fmt=fmt,
                                max_bytes=max_bytes,
                                include_cli_hint=cli_hint,
                                show_all=show_all,
                                verbose=verbose,
                            )
                            resp = {"ok": True, "format": fmt, "text": text}
                    else:
                        raise ValueError("`impact` request requires `symbol` or `symbols`")
                elif cmd == "diff":
                    raw_prefs = req.get("path_prefixes")
                    if raw_prefs is None:
                        prefs: tuple[str, ...] = ()
                    elif isinstance(raw_prefs, str):
                        prefs = (raw_prefs.strip(),) if raw_prefs.strip() else ()
                    elif isinstance(raw_prefs, list) and all(isinstance(p, str) for p in raw_prefs):
                        prefs = tuple(p.strip() for p in raw_prefs if p.strip())
                    else:
                        raise ValueError("`path_prefixes` must be a list of strings")
                    max_hops = _opt_int(req.get("max_hops"), "max_hops", default=4)
                    assert max_hops is not None
                    rep = sess.analyze_diff(
                        base=_opt_str(req.get("base"), "base") or "HEAD",
                        head=_opt_str(req.get("head"), "head"),
                        diff_mode=_opt_str(req.get("diff_mode"), "diff_mode") or "exact",
                        context=_opt_str_dict(req.get("context"), "context"),
                        max_hops=max_hops,
                        exhaustive=bool(_opt_bool(req.get("exhaustive"), "exhaustive", default=False)),
                        max_targets=_opt_int(req.get("max_targets"), "max_targets"),
                        path_prefixes=prefs,
                    )
                    if fmt == "json":
                        resp = {"ok": True, "result": rep.to_dict()}
                    else:
                        text = _render_impact_report(
                            rep,
                            fmt=fmt,
                            max_bytes=max_bytes,
                            include_cli_hint=bool(_opt_bool(req.get("cli_hint"), "cli_hint", default=False)),
                            show_all=bool(_opt_bool(req.get("show_all"), "show_all", default=False)),
                            verbose=bool(_opt_bool(req.get("verbose"), "verbose", default=False)),
                        )
                        resp = {"ok": True, "format": fmt, "text": text}
                else:
                    raise ValueError(f"Unknown batch cmd: {cmd!r} (expected 'focus', 'impact', or 'diff')")
            except (json.JSONDecodeError, ValueError, KeyError, TypeError, SymbolLookupError, subprocess.CalledProcessError) as exc:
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
            report = analyze_diff(
                args.repo,
                base=args.base or "HEAD",
                head=args.head,
                diff_mode=args.diff_mode,
                adapter=args.adapter,
                extra_model_dirs=tuple(args.extra_model_dir),
                context=dict(args.context),
                max_hops=args.max_hops,
                cache_path=cache_path,
                exhaustive=args.exhaustive,
                max_targets=args.max_targets,
                path_prefixes=tuple(args.path_prefixes),
            )
        else:
            symbols = args.symbol or []
            if len(symbols) == 1:
                try:
                    report = analyze_symbol(
                        args.repo,
                        symbols[0],
                        rev=args.rev,
                        base=args.base,
                        adapter=args.adapter,
                        extra_model_dirs=tuple(args.extra_model_dir),
                        context=dict(args.context),
                        max_hops=args.max_hops,
                        cache_path=cache_path,
                        exhaustive=args.exhaustive,
                    )
                except SymbolLookupError as exc:
                    ap.error(str(exc.args[0]))
            else:
                try:
                    reports = analyze_symbols(
                        args.repo,
                        symbols,
                        rev=args.rev,
                        base=args.base,
                        adapter=args.adapter,
                        extra_model_dirs=tuple(args.extra_model_dir),
                        context=dict(args.context),
                        max_hops=args.max_hops,
                        cache_path=cache_path,
                        exhaustive=args.exhaustive,
                    )
                except SymbolLookupError as exc:
                    ap.error(str(exc.args[0]))
                if args.format == "json":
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
                            fmt=args.format,
                            max_bytes=args.max_bytes,
                            include_cli_hint=args.cli_hint,
                            show_all=args.show_all,
                            verbose=args.verbose,
                        ).rstrip("\n")
                        for r in reports
                    ]
                    sys.stdout.write("\n\n---\n\n".join(rendered) + "\n")
                return 0
        sys.stdout.write(
            _render_impact_report(
                report,
                fmt=args.format,
                max_bytes=args.max_bytes,
                include_cli_hint=args.cli_hint,
                show_all=args.show_all,
                verbose=args.verbose,
            )
        )
        return 0
    if args.command == "focus":
        cache_path = default_cache_path(args.cache_dir) if args.cache_dir else None
        report = analyze_focus(
            args.repo,
            rev=args.rev,
            adapter=args.adapter,
            extra_model_dirs=tuple(args.extra_model_dir),
            extra_attn_registries=tuple(args.extra_attn_registry),
            arch=args.arch,
            model_config=args.model_config,
            role=args.role,
            pp_size=args.pp_size,
            overlap=args.overlap,
            role_switch=args.role_switch,
            attn_backend=args.attn_backend,
            spec=args.spec,
            confirmed=dict(args.confirmed_sets),
            desired=dict(args.desired_sets),
            cache_path=cache_path,
        )
        sys.stdout.write(
            _render_focus_report(
                report,
                fmt=args.format,
                max_bytes=args.max_bytes,
                show_folded=args.show_folded,
                verbose=args.verbose,
            )
        )
        return 0
    if args.command == "batch":
        return _run_batch_jsonl(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
