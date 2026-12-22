"""Typed request models shared by JSONL and library-facing command adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _opt_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"`{name}` must be a string")
    return value


def _opt_bool(value: Any, name: str, *, default: bool | None = None) -> bool | None:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"`{name}` must be a JSON boolean (true/false)")
    return value


def _opt_int(value: Any, name: str, *, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"`{name}` must be an integer")
    return value


def _opt_dict(value: Any, name: str) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"`{name}` must be a JSON object")
    return value


def _opt_str_dict(value: Any, name: str) -> dict[str, str] | None:
    mapping = _opt_dict(value, name)
    if mapping is None:
        return None
    return {str(key): str(item) for key, item in mapping.items()}


@dataclass(frozen=True, slots=True)
class FocusQuery:
    arch: str | None
    model_config: str | None
    role: str | None
    pp_size: int | None
    overlap: bool | None
    role_switch: bool | None
    attn_backend: str | None
    spec: str | None
    confirmed: dict[str, Any] | None
    desired: dict[str, Any] | None
    format: str
    max_bytes: int | None
    show_folded: bool
    verbose: bool

    @classmethod
    def from_payload(cls, payload: dict[str, Any], default_format: str) -> FocusQuery:
        fmt = _opt_str(payload.get("format"), "format") or default_format
        if fmt not in ("json", "agent", "summary"):
            raise ValueError(f"Unsupported format: {fmt}")
        return cls(
            arch=_opt_str(payload.get("arch"), "arch"),
            model_config=_opt_str(payload.get("model_config"), "model_config"),
            role=_opt_str(payload.get("role"), "role"),
            pp_size=_opt_int(payload.get("pp_size"), "pp_size"),
            overlap=_opt_bool(payload.get("overlap"), "overlap"),
            role_switch=_opt_bool(payload.get("role_switch"), "role_switch"),
            attn_backend=_opt_str(payload.get("attn_backend"), "attn_backend"),
            spec=_opt_str(payload.get("spec"), "spec"),
            confirmed=_opt_dict(
                payload.get("set") if "set" in payload else payload.get("confirmed"),
                "set",
            ),
            desired=_opt_dict(payload.get("desired"), "desired"),
            format=fmt,
            max_bytes=_opt_int(payload.get("max_bytes"), "max_bytes"),
            show_folded=bool(
                _opt_bool(payload.get("show_folded"), "show_folded", default=False)
            ),
            verbose=bool(_opt_bool(payload.get("verbose"), "verbose", default=False)),
        )

    @classmethod
    def from_namespace(cls, args: Any) -> FocusQuery:
        return cls(
            arch=args.arch,
            model_config=str(args.model_config) if args.model_config else None,
            role=args.role,
            pp_size=args.pp_size,
            overlap=args.overlap,
            role_switch=args.role_switch,
            attn_backend=args.attn_backend,
            spec=args.spec,
            confirmed=dict(args.confirmed_sets),
            desired=dict(args.desired_sets),
            format=args.format,
            max_bytes=args.max_bytes,
            show_folded=args.show_folded,
            verbose=args.verbose,
        )

    def session_kwargs(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "model_config": self.model_config,
            "role": self.role,
            "pp_size": self.pp_size,
            "overlap": self.overlap,
            "role_switch": self.role_switch,
            "attn_backend": self.attn_backend,
            "spec": self.spec,
            "confirmed": self.confirmed,
            "desired": self.desired,
        }


@dataclass(frozen=True, slots=True)
class ImpactQuery:
    symbol: str | None
    symbols: tuple[str, ...] | None
    base: str | None
    context: dict[str, str] | None
    max_hops: int
    exhaustive: bool
    cli_hint: bool
    show_all: bool
    verbose: bool
    format: str
    max_bytes: int | None
    partial: bool = False

    @classmethod
    def from_payload(cls, payload: dict[str, Any], default_format: str) -> ImpactQuery:
        raw_symbols = payload.get("symbols")
        raw_symbol = payload.get("symbol")
        if raw_symbols is not None and raw_symbol is not None:
            raise ValueError("Specify either `symbol` or `symbols`, not both")
        symbols: tuple[str, ...] | None = None
        symbol: str | None = None
        if raw_symbols is not None:
            if (
                not isinstance(raw_symbols, list)
                or not raw_symbols
                or not all(isinstance(x, str) for x in raw_symbols)
            ):
                raise ValueError("`symbols` must be a non-empty list of strings")
            symbols = tuple(raw_symbols)
        elif isinstance(raw_symbol, str) and raw_symbol:
            symbol = raw_symbol
        else:
            raise ValueError("`impact` request requires `symbol` or `symbols`")
        fmt = _opt_str(payload.get("format"), "format") or default_format
        if fmt not in ("json", "agent", "summary"):
            raise ValueError(f"Unsupported format: {fmt}")
        max_hops = _opt_int(payload.get("max_hops"), "max_hops", default=4)
        assert max_hops is not None
        return cls(
            symbol=symbol,
            symbols=symbols,
            base=_opt_str(payload.get("base"), "base"),
            context=_opt_str_dict(payload.get("context"), "context"),
            max_hops=max_hops,
            exhaustive=bool(
                _opt_bool(payload.get("exhaustive"), "exhaustive", default=False)
            ),
            cli_hint=bool(
                _opt_bool(payload.get("cli_hint"), "cli_hint", default=False)
            ),
            show_all=bool(
                _opt_bool(payload.get("show_all"), "show_all", default=False)
            ),
            verbose=bool(_opt_bool(payload.get("verbose"), "verbose", default=False)),
            format=fmt,
            max_bytes=_opt_int(payload.get("max_bytes"), "max_bytes"),
            partial=bool(_opt_bool(payload.get("partial"), "partial", default=False)),
        )

    @classmethod
    def from_namespace(cls, args: Any) -> ImpactQuery:
        symbols = tuple(args.symbol or ())
        return cls(
            symbol=symbols[0] if len(symbols) == 1 else None,
            symbols=symbols if len(symbols) > 1 else None,
            base=args.base,
            context=dict(args.context),
            max_hops=args.max_hops,
            exhaustive=args.exhaustive,
            cli_hint=args.cli_hint,
            show_all=args.show_all,
            verbose=args.verbose,
            format=args.format,
            max_bytes=args.max_bytes,
        )


@dataclass(frozen=True, slots=True)
class DiffQuery:
    base: str
    head: str | None
    diff_mode: str
    context: dict[str, str] | None
    max_hops: int
    exhaustive: bool
    max_targets: int | None
    path_prefixes: tuple[str, ...]
    format: str
    max_bytes: int | None
    cli_hint: bool
    show_all: bool
    verbose: bool

    @classmethod
    def from_payload(cls, payload: dict[str, Any], default_format: str) -> DiffQuery:
        raw_prefixes = payload.get("path_prefixes")
        if raw_prefixes is None:
            prefixes: tuple[str, ...] = ()
        elif isinstance(raw_prefixes, str):
            prefixes = (raw_prefixes.strip(),) if raw_prefixes.strip() else ()
        elif isinstance(raw_prefixes, list) and all(
            isinstance(x, str) for x in raw_prefixes
        ):
            prefixes = tuple(x.strip() for x in raw_prefixes if x.strip())
        else:
            raise ValueError("`path_prefixes` must be a list of strings")
        fmt = _opt_str(payload.get("format"), "format") or default_format
        if fmt not in ("json", "agent", "summary"):
            raise ValueError(f"Unsupported format: {fmt}")
        max_hops = _opt_int(payload.get("max_hops"), "max_hops", default=4)
        assert max_hops is not None
        return cls(
            base=_opt_str(payload.get("base"), "base") or "HEAD",
            head=_opt_str(payload.get("head"), "head"),
            diff_mode=_opt_str(payload.get("diff_mode"), "diff_mode") or "exact",
            context=_opt_str_dict(payload.get("context"), "context"),
            max_hops=max_hops,
            exhaustive=bool(
                _opt_bool(payload.get("exhaustive"), "exhaustive", default=False)
            ),
            max_targets=_opt_int(payload.get("max_targets"), "max_targets"),
            path_prefixes=prefixes,
            format=fmt,
            max_bytes=_opt_int(payload.get("max_bytes"), "max_bytes"),
            cli_hint=bool(
                _opt_bool(payload.get("cli_hint"), "cli_hint", default=False)
            ),
            show_all=bool(
                _opt_bool(payload.get("show_all"), "show_all", default=False)
            ),
            verbose=bool(_opt_bool(payload.get("verbose"), "verbose", default=False)),
        )

    @classmethod
    def from_namespace(cls, args: Any) -> DiffQuery:
        return cls(
            base=args.base or "HEAD",
            head=args.head,
            diff_mode=args.diff_mode,
            context=dict(args.context),
            max_hops=args.max_hops,
            exhaustive=args.exhaustive,
            max_targets=args.max_targets,
            path_prefixes=tuple(args.path_prefixes),
            format=args.format,
            max_bytes=args.max_bytes,
            cli_hint=args.cli_hint,
            show_all=args.show_all,
            verbose=args.verbose,
        )


@dataclass(frozen=True, slots=True)
class LocateQuery:
    at: str | None
    file: str | None
    name: str | None
    path_prefixes: tuple[str, ...]
    limit: int
    format: str
    max_bytes: int | None

    @classmethod
    def from_payload(cls, payload: dict[str, Any], default_format: str) -> LocateQuery:
        at = _opt_str(payload.get("at"), "at")
        file = _opt_str(payload.get("file"), "file")
        name = _opt_str(payload.get("name"), "name")
        if sum(1 for v in (at, file, name) if v is not None) != 1:
            raise ValueError(
                "`locate` request requires exactly one of `at`, `file`, or `name`"
            )
        raw_prefixes = payload.get("path_prefixes")
        if raw_prefixes is None:
            prefixes: tuple[str, ...] = ()
        elif isinstance(raw_prefixes, str):
            prefixes = (raw_prefixes.strip(),) if raw_prefixes.strip() else ()
        elif isinstance(raw_prefixes, list) and all(
            isinstance(x, str) for x in raw_prefixes
        ):
            prefixes = tuple(x.strip() for x in raw_prefixes if x.strip())
        else:
            raise ValueError("`path_prefixes` must be a list of strings")
        fmt = _opt_str(payload.get("format"), "format") or default_format
        if fmt not in ("json", "agent", "summary"):
            raise ValueError(f"Unsupported format: {fmt}")
        limit = _opt_int(payload.get("limit"), "limit", default=30)
        assert limit is not None
        if limit <= 0:
            raise ValueError("`limit` must be a positive integer")
        max_bytes = _opt_int(payload.get("max_bytes"), "max_bytes")
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("`max_bytes` must be non-negative")
        return cls(
            at=at,
            file=file,
            name=name,
            path_prefixes=prefixes,
            limit=limit,
            format=fmt,
            max_bytes=max_bytes,
        )

    @classmethod
    def from_namespace(cls, args: Any) -> LocateQuery:
        if args.limit <= 0:
            raise ValueError("`--limit` must be a positive integer")
        if args.max_bytes is not None and args.max_bytes < 0:
            raise ValueError("`--max-bytes` must be non-negative")
        return cls(
            at=args.at,
            file=args.file,
            name=args.name,
            path_prefixes=tuple(args.path_prefixes),
            limit=args.limit,
            format=args.format,
            max_bytes=args.max_bytes,
        )
