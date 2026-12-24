# Changelog

All notable changes to Hamlets are documented in this file.

## 0.1.2 (2026-12-24)

### Schema Field Constructor Contracts & Test Recall Hygiene
- Treated initable fields on synthesized schema classes (`@dataclass`, `msgspec.Struct`, `NamedTuple`) as `hops=1` constructor contracts—surfacing external `Owner(...)` construction/rebuild sites with `[omits \`field\`]` hints and subsystem-affinity ranking, while excluding `ClassVar`/`InitVar`, `KW_ONLY` (including import aliases), `field(init=False)`, `@dataclass(init=False)`, `TypedDict`, and subclasses overriding `__init__`/`__new__`.
- Preserved per-target `hops=1` constructor attribution in `_collapse_cross_target_sites` and filtered constructor test hits on deleted schema attributes in `diff_migrations.py`.
- Stopped promoting `hops > 1` owner constructions into `direct_tests` and separated pure `import_ref` files from direct/migration test counts in L3 headers (`X direct hits / Y direct files, Z import-only`).

### L1/Guard Budget Alignment & Sound Built-In Ranking
- Counted only L1 targets with true external production or structural impact toward `view=overview` zoom-out, ranked external callers ahead of `inherits_unmodified`-only targets, and wrote back resolved `target_symbol` onto `excluded_overrides` in diff aggregation.
- Prioritized domain-classified, cross-method (`via`), lock, and reflection guards ahead of local `other_runtime` control flow in `Guard Chains`, and sorted L2 `Owner construction` by cached subsystem affinity.
- Demoted concrete built-in attribute calls (e.g. `dict.__getitem__`, verified via `hasattr` on `builtins`) in `split_unresolved_by_affinity` without dropping sound recall or shadowed non-built-in variable calls, and deduplicated non-call ambiguous reflection unresolved items across diff targets while preserving target-specific `dynamic_dispatch`/`dynamic_all`/`unresolved_mro` diagnostics.

## 0.1.1 (2026-12-24)

### Sound Cross-Method Typing & Unresolved Attribution
- Added class-level `self.<attr>` type binding aggregation across class body `AnnAssign`, `__init__`, `setUp`/`setUpClass`, and transitive holder subclasses (with exhaustive/demand-driven parity, `nn.Module` / `forward` / `__call__` / callback wiring, and test-writer isolation from production classes).
- Separated positive AST recall from negative exclusion proofs: fixed `Union[A, B]` / `A | B` first-branch truncation, statement-end line/col ordering for local hints, conditional local ctor/new tagging (`cond_ctor`/`cond_new`), covariant base/Protocol exclusion guards, and transitive re-export alias closure (`from pkg import mod` and module-qualified imports).
- Replaced unsound stdlib receiver hard-pruning with ranking-only demotion in `split_unresolved_by_affinity` (preserving the multi-file affinity gate and retaining all incompatible call sites for breaking signature changes), and attributed unresolved calls per target.

### Guard Chains, Migrations & Schema Reflection
- Reworked Guard Chains to separate diff-changed vs pre-existing guards, fix `g_rank` ordering, bound `class_attr_decl` fan-out, match whole-token attribute names, and include resolved origins in reflection dedup keys.
- Extended `ClassAttrDecl` with annotation / `ClassVar` / `InitVar` metadata (`INDEX_SCHEMA_VERSION = "v0.1.7-generic"`, body codec `end-pos-v2`) across all 4 `schema_reflection` paths, separating deleted field vs `ClassVar`/`InitVar` attribution and matching target-bound `TestHit` entries.
- Hardened `diff_migrations.py` (`hops == 1` filtering, symmetric `Owner()` constructor exclusion, `allow_class_ref=False` callable guards, subclass `class_ann_holders` and `member_bind` head checks, `--path` pre-filtering of deleted symbols).

### Renderer & Cache Hardening
- Unified L3 headers and indirect-hub merge counts across renderers, qualified quiet targets with unresolved / `dynamic_dispatch` hints, and surfaced skipped non-Python file counts.
- Guarded deep union `ast.unparse` against `RecursionError` and tracked dedicated conditional depth (`cond_depth`) in `index.py` with automatic cache codec invalidation.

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
