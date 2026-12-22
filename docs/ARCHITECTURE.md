# Hamlets Architecture

Hamlets is a stateless, offline, pure-AST static analysis engine built **SGLang-first** (`focus` ships with the SGLang adapter; `impact` supports both SGLang and arbitrary Python repositories via `--adapter generic`). Both `focus` and `impact` operate on the same read-only source snapshot and two-phase AST index.

```text
  cli.py / api.py
       │
       ├──► adapters/sglang/ (RepoConventions + FocusProvider: model, scheduler, attention, speculative)
       │        │   composes core primitives (Library-over-Framework)
       │        ▼
       ├──► core/ (100% framework-agnostic Python analysis engine)
       │        snapshot.py + cache.py -> facts.py / index.py -> graph.py -> impact.py / diff.py / eval.py
       │
       └──► render/ (pure formatting, path folding, UTF-8 byte budgeting)
                │
                ▼
            schema.py (pure report dataclasses & JSON serialization)
```

## Module Layout

| Module | Responsibility |
| --- | --- |
| `hamlets/api.py` | Stateless Python entrypoints (`analyze_focus`, `analyze_locate`, `analyze_symbol`, `analyze_symbols`, `analyze_diff`) and reusable `HamletsSession` wiring snapshots, auto/explicit adapters, and core analyzers. |
| `hamlets/cli.py` | Thin `argparse` CLI wrapper (`hamlets focus`, `hamlets impact`, `hamlets locate`, `hamlets batch`). |
| `hamlets/requests.py` | Typed JSONL request models shared by Focus, Impact, Diff, and Locate commands. |
| `hamlets/schema.py` | Pure versioned report dataclasses (`FocusReport`, `ImpactReport`, `LocateReport`, `EvidenceItem`, `UnresolvedItem`, `GuardChainItem`, `MigrationItem`, `TestHit`) and JSON serialization. |
| `hamlets/core/snapshot.py` | Immutable `SourceSnapshot` for a Git revision or working tree, including untracked `.py` files. |
| `hamlets/core/cache.py` | External SQLite `BlobAstCache`, content-addressed by Git blob SHA, with whitelisted JSON + `zlib` encoding and no `pickle`. |
| `hamlets/core/facts.py` | Immutable AST fact records and cache schema version shared by extraction, resolution, caching, and reports. |
| `hamlets/core/index.py` | Single-pass pure-AST extractor producing declarations, lexical tokens, call sites, guard frames, nested closure scopes, decorators/defaults, `match`/`except*`, and container-iteration bindings. |
| `hamlets/core/eval_values.py` | Conservative value domain (`TriState`, `TriVal`, enum symbols, and static comparisons) used by the evaluator. |
| `hamlets/core/ast_support.py` | Read-only AST source, alias, MRO attribute, and model-config helpers shared by adapters. |
| `hamlets/core/graph.py` | Self-contained `SnapshotGraph`: Phase 1 indexing, module/import/re-export resolution, C3 MRO & schema classification, local/class/container type inference, cached `get_rev_compose`, and demand-driven candidate frontier. |
| `hamlets/core/graph_primitives.py` | Stateless graph records (`ClassNode`, `FuncNode`, `SubmoduleHolder`, `AliasRecord`, `FixtureInfo`), symbol ID helpers, module path normalization, C3 merge, schema classification, and `SymbolLookupError`. |
| `hamlets/core/impact.py` | Shared `ImpactRun` state and single-symbol reverse impact orchestrator. |
| `hamlets/core/locate.py` | Lightweight read-only declaration discovery (`locate_at`, `locate_file`, `locate_name`) backed by lazy `SnapshotGraph` indexing. |
| `hamlets/core/impact_optional.py` | Optional-parameter fold safety triage (shared with `render/impact_diff.py`). |
| `hamlets/core/impact_hierarchy.py` | 6-state MRO override and inheritance classification. |
| `hamlets/core/impact_scan.py` | Demand-driven candidate body scanning, pytest fixture resolution, and bounded 2-hop function caller expansion. |
| `hamlets/core/impact_rollup.py` | Post-scan impact stages: target guard chains, reverse entrypoint rollup, context partitioning, unresolved scoping, and indirect test hubs. |
| `hamlets/core/diff.py` | Dual-snapshot Git diff orchestrator (`exact` and `branch` merge-base modes) aggregating symbol impacts, migrations, guard chains, and tests. |
| `hamlets/core/git_diff.py` | Git revision resolution and config-isolated unified-diff parsing. |
| `hamlets/core/diff_symbols.py` | Hunk-to-symbol mapping (`ChangedScope`, `ChangedSymbolsResult`) and structured parameter signature diffs. |
| `hamlets/core/diff_migrations.py` | 5-state delete/move/rename migration classifier across base and head snapshots. |
| `hamlets/core/diff_guards.py` | Cross-method guard chains, same-class `self._attr` write flows, and reflected attribute checks. |
| `hamlets/core/eval.py` | Framework-agnostic conservative Kleene three-valued (`TRUE / FALSE / UNKNOWN`) expression evaluator (`TriStateEvaluator`). |
| `hamlets/core/eval_walk.py` | Statement-level AST walker (`_WalkFrame`, `_FunctionEvaluator`, `BranchEvent`) handling `if`/`try`/`with`/`for`/`while`/`match` control flow conservatively. |
| `hamlets/adapters/base.py` | Adapter seams (`RepoConventions` and `FocusProvider` protocols) plus `GenericAdapter`. |
| `hamlets/adapters/sglang/` | SGLang adapter package: repository conventions (`adapter.py`), AST-derived `SpeculativeAlgorithm` profile (`spec_profile.py`), and 4-subsystem Focus analyzers (`focus_model.py`, `focus_scheduler.py`, `focus_attention.py`, `focus_spec.py`, `focus.py`), emitting `adapter_drift` when expected upstream anchors are missing. |
| `hamlets/render/` | Pure presentation layer (`common.py`, `focus.py`, `locate.py`, `impact.py`, `impact_sections.py`, `impact_symbol.py`, `impact_diff.py`): shared-prefix tree folding, positive-first guard formatting, and optional UTF-8 byte budgeting. |
| `hamlets/render/budget.py` | UTF-8 truncation and fair section packing shared by Focus and Impact renderers. |

## Core Design Invariants

### 1. Read-Only Snapshots & Safe Content-Addressed Cache

- Target repositories are never modified, imported, or executed.
- `SourceSnapshot` captures either a pinned Git commit (`git ls-tree` + `git cat-file`) or the current working tree (including local edits, deletions, and untracked `.py` files).
- Parsed `DeclSkeleton`, `BodyFacts`, and token sets are cached outside the target repo in SQLite (`ast_cache_v2.sqlite`) keyed by Git blob SHA and index schema version, serialized with a whitelisted JSON + `zlib` codec (zero `pickle` deserialization). Corrupt or incompatible cache blobs are safely ignored, re-parsed, and overwritten on recovery.
- If the cache directory is read-only or uncreatable, Hamlets falls back cleanly to plain read-only SQLite (never `immutable=1` on a live shared cache) or in-memory parsing without failing, and uses `PRAGMA wal_checkpoint(PASSIVE)` to avoid blocking concurrent processes.

### 2. Two-Phase AST Indexing & Soundness Coverage

- **Phase 1 (declarations & tokens)**: captures module definitions, imports, `__all__`, aliases, class bases, method/function signatures, submodule/container bindings, and lightweight identifier tokens stored with header/count framing. On cold cache misses, Phase 1 indexes declarations and tokens only (using parallel workers on large batches) without eagerly extracting `BodyFacts` for unqueried files; `focus` loads only its relevant seed modules and transitive dependencies lazily.
- **Phase 2 (bodies on demand)**: loads `BodyFacts` only for files in the reverse candidate frontier, parsing and caching missing `body_blobs` on demand when a declaration-only cache entry is queried.
- Nested functions/closures inherit enclosing type hints and local imports; decorators, default arguments, `match/case`, `except*`, `@classmethod` `cls`, and `for layer in self.layers: layer(x)` iterations are preserved without silent drops. Unit tests assert parity between demand-driven resolution and `--exhaustive` mode.

### 3. Focus Mode: Conservative Three-Valued Partial Evaluation

- Expressions evaluate to `TriState.TRUE`, `TriState.FALSE`, or `TriState.UNKNOWN`.
- Unspecified inputs remain `UNKNOWN` and keep all reachable branches visible with their guard conditions and source coordinates.
- `--set` binds confirmed values that can prune contradicted branches (recoverable via `--show-folded`). `--desired` ranks candidates without pruning.
- `try/except`, `with`, `for`/`while`, and `match/case` blocks are traversed conservatively rather than skipped; dynamic factories, runtime probes, and missing adapter hooks emit explicit `UnresolvedItem` (`dynamic_registry`, `adapter_drift`) / `[runtime-gated]` markers.
- Input lookups are tracked per subsystem group (`deployment.input_usage` in JSON).

### 4. Impact Mode & Dual-Snapshot Diff

- **Full-repo recall, context-only ranking**: `--context` partitions and ranks results into current context vs. external impact, never pruning callers or tests.
- **Method-level override precision**: distinguishes `inherits_unmodified`, `overrides_with_super`, `overrides_without_super`, `overrides_skipping_target`, and `rebinds_method`.
- **Dual-snapshot diff**: runs `git diff` with `-c diff.noprefix=false -c diff.mnemonicPrefix=false -c core.quotepath=false`, tracks deleted/moved/renamed symbols across 5 migration states, links cross-method guard chains, and separates newly added tests from pre-existing tests.
- **Schema reflection recall**: when `dataclass` or `msgspec.Struct` class attributes are added, removed, or reordered, Impact recalls consumers reflecting on the owner class (`dataclasses.fields(Cls)`, `__struct_fields__`, etc.).

### 5. Adapter Seam & Enforced Zero-Coupling Boundary

- **Library-over-Framework**: `hamlets/core/`, `hamlets/render/`, and `hamlets/schema.py` contain zero framework-specific imports or hardcoded SGLang identifiers—enforced automatically by `tests/test_architecture_boundaries.py`.
- **Two real seams**: `RepoConventions` covers repository-level conventions shared between `GenericAdapter` and `SGLangAdapter` (including `submodule_factory_names`, `match_dynamic_dispatch`, `classify_guard_category`, and `guard_category_priority`, which is serialized into `report.repo["guard_category_priority"]` for pure-data rendering); `FocusProvider` lets each framework adapter compose `SnapshotGraph` and `TriStateEvaluator` directly instead of forcing every future framework into a rigid core callback template.
- Adding another inference framework (e.g., vLLM) means implementing a new subpackage under `hamlets/adapters/<framework>/` on top of the existing `core/` primitives.
