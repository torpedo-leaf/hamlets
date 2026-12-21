"""Thin CLI wrapper over Hamlets stateless library API."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from hamlets.api import analyze_diff, analyze_focus, analyze_symbol
from hamlets.core.eval import parse_typed_value
from hamlets.core.graph import SymbolLookupError
from hamlets.core.snapshot import default_cache_path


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
    mode_grp.add_argument("--symbol", type=_symbol, default=None, help="Target symbol: `<path_or_module>::<QualName>`")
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
    return ap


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
            try:
                report = analyze_symbol(
                    args.repo,
                    args.symbol,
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
            sys.stdout.write(report.to_json())
        elif args.format == "agent":
            sys.stdout.write(
                report.to_agent_brief(
                    max_bytes=args.max_bytes,
                    include_cli_hint=args.cli_hint,
                    show_all=args.show_all,
                    verbose=args.verbose,
                )
            )
        else:
            sys.stdout.write(report.to_summary(show_all=args.show_all, verbose=args.verbose))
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
        if args.format == "json":
            sys.stdout.write(report.to_json())
        elif args.format == "agent":
            sys.stdout.write(
                report.to_agent_brief(
                    max_bytes=args.max_bytes,
                    show_folded=args.show_folded,
                    verbose=args.verbose,
                )
            )
        else:
            sys.stdout.write(report.to_summary(show_folded=args.show_folded, verbose=args.verbose))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
