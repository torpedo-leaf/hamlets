# Changelog

All notable changes to Hamlets are documented in this file.

## 0.1.0 (2026-12-22)

### Agent-First Discovery & Symbol Resolution
- Added `hamlets locate` (`--at <path>:<line>`, `--file <path>`, `--name <pattern>`, plus `batch` `cmd: "locate"` and Python `analyze_locate`) with minimal lazy declaration loading and canonical ID round-trip parity with `impact`.
- Added direct `<path>:<line>` resolution to `hamlets impact --symbol`, resolving to the innermost queryable declaration and surfacing explicit notes when lines fall inside nested closures or conditional duplicates.
- Enriched `SymbolLookupError` with structured `error_code` and `suggestions`, including suffix path matches, same-file class/symbol suggestions, `__init__` rebind hints, and MRO base provider hints (with external-base shadowing warnings, without silently rewriting subclass queries).
- Fixed relative path normalization so `.hidden/` and `../` paths are no longer mangled by `.lstrip("./")`.

### Zero-Misconfig Defaults, Concurrency & Session Consistency
- Added `--adapter auto` (now the CLI default, also supported in Python API): detects SGLang from root-relative snapshot anchors (`python/sglang/srt/...`, or explicit extra dirs/registries) and falls back to `generic` everywhere else while preserving lazy Focus and Generic zero-declaration contracts.
- Propagated multi-hop `super()`, 2-arg `super(Anchor, self)`, direct base delegation, and cooperative mixin reachability along each concrete subclass MRO in `impact_hierarchy.py`, distinguishing direct (`hops=1`) from indirect (`hops>=2`, `via`) calls and retaining downstream callers of indirect subclasses.
- Hardened SGLang speculative alias derivation (`SpeculativeAlgorithm.from_string` + set/dict `_RESERVED_ALIASES`), enforced strictly offline lock-free Git reads (`GIT_NO_LAZY_FETCH=1`, `GIT_OPTIONAL_LOCKS=0`, `GIT_TERMINAL_PROMPT=0`) across all Git call sites, and deduplicated display MRO class names while preserving internal conditional class IDs.
- Fixed `HamletsSession.analyze_diff` working-tree snapshot consistency: working-tree diffs now always snapshot current disk state (reusing unchanged blobs by SHA) rather than reusing a pre-edit working-tree graph.
- Hardened SQLite `BlobAstCache` for multi-process agent concurrency: bounded connect timeout, `PRAGMA wal_checkpoint(PASSIVE)`, safe cleanup of partially initialized connections, removal of `immutable=1` on live shared caches, and verified self-repair of corrupted decl/token/body rows on reopen.

### CLI, Batch & Renderer Polish
- Added `hamlets --version`.
- Replaced raw tracebacks for expected Git/repo/lookup errors with concise diagnostics (`stderr` JSON error envelopes under `--format json` with `stdout` kept clean; exit codes `2` for usage/lookup and `1` for repo/Git errors).
- Fixed `batch` error reporting for `CalledProcessError` and added opt-in `"partial": true` per-symbol recovery for `symbols` queries.
- Qualified static-only exclusion and confirmation headers (`[Excluded Overrides (no static call to target)]`, `[Confirmed (Static)]`, `[Overridden (No Static Base Call)]`) and separated positive AST observations (`confidence="fact"`) from static-scope exclusions (`confidence="static_only"`).
- Fixed renderer anomalies: empty-path `:0` unresolved items, `(N hits / 0 files)` test header mismatch, clearer `Not read (unused by active focus groups)` wording, branch-aware `--rev <base_rev>` hints for deleted symbols, and agent-friendly Focus truncation guidance.
- Added [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md).

## 0.0.9 (2026-12-21)

- Initial public open-source release with stateless offline AST `focus`, `impact` (single symbol, multi-symbol, dual-snapshot Git diff), `batch` JSONL sessions, strict 4-layer architecture (`api/cli/schema`, `core/`, `adapters/`, `render/`), zero-`pickle` content-addressed SQLite cache, and AST-derived SGLang adapter.
