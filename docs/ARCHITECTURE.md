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
| `hamlets/api.py` | Stateless Python entrypoints (`analyze_focus`, `analyze_symbol`, `analyze_diff`) wiring snapshots, adapters, and core analyzers. |
| `hamlets/cli.py` | Thin `argparse` CLI wrapper (`hamlets focus`, `hamlets impact`). |
| `hamlets/requests.py` | Typed JSONL request models shared by Focus, Impact, and Diff batch commands. |
| `hamlets/schema.py` | Pure versioned report dataclasses (`FocusReport`, `ImpactReport`, `EvidenceItem`, `UnresolvedItem`, `GuardChainItem`, `MigrationItem`, `TestHit`) and JSON serialization. |
| `hamlets/core/snapshot.py` | Immutable `SourceSnapshot` for a Git revision or working tree, including untracked `.py` files. |
| `hamlets/core/cache.py` | External SQLite `BlobAstCache`, content-addressed by Git blob SHA, with whitelisted JSON + `zlib` encoding and no `pickle`. |
| `hamlets/core/facts.py` | Immutable AST fact records and cache schema version shared by extraction, resolution, caching, and reports. |
| `hamlets/core/index.py` | Single-pass pure-AST extractor producing declarations, lexical tokens, call sites, guard frames, nested closure scopes, decorators/defaults, `match`/`except*`, and container-iteration bindings. |
| `hamlets/core/eval_values.py` | Conservative value domain (`TriState`, `TriVal`, enum symbols, and static comparisons) used by the evaluator. |
| `hamlets/core/ast_support.py` | Read-only AST source, alias, MRO attribute, and model-config helpers shared by adapters. |
| `hamlets/core/graph.py` | `SnapshotGraph`: module/import/re-export resolution, C3 MRO lookup, local/class/container type inference, cached reverse composition index (`get_rev_compose`), and demand-driven candidate frontier. |
| `hamlets/core/graph_primitives.py` | Stateless graph records, module path normalization, C3 merge, schema classification, and graph lookup errors. |
| `hamlets/core/graph_hierarchy.py` | Typed SnapshotGraph helpers for class-base resolution, MRO, schema-class classification, subclass traversal, and registry lifecycle. |
| `hamlets/core/graph_resolution.py` | Typed SnapshotGraph helpers for module exports, import aliases, dotted names, and target symbol specs. |
| `hamlets/core/graph_types.py` | Typed SnapshotGraph helpers for local receiver, annotation, fixture, and container type resolution. |
| `hamlets/core/graph_candidates.py` | Typed SnapshotGraph helpers for token frontiers, reverse import closures, and candidate file selection. |
| `hamlets/core/impact.py` | Single-symbol reverse impact orchestrator composing hierarchy, body scan, 2-hop expansion, guard chains, entrypoint rollup, and indirect test hubs. |
| `hamlets/core/impact_state.py` | Shared internal `ImpactRun` state and fact/test accumulator passed across impact stages. |
| `hamlets/core/impact_optional.py` | Optional-parameter fold safety triage. |
| `hamlets/core/impact_hierarchy.py` | MRO override and inheritance classification. |
| `hamlets/core/impact_scan.py` | Demand-driven candidate body scanning, pytest fixture resolution, and bounded 2-hop function caller expansion. |
| `hamlets/core/impact_guards.py` | Target guard-chain extraction. |
| `hamlets/core/impact_rollup.py` | Reverse entrypoint rollup, context partitioning, and unresolved scoping. |
| `hamlets/core/impact_tests.py` | Indirect test hub collection. |
| `hamlets/core/diff.py` | Dual-snapshot Git diff orchestrator (`exact` and `branch` merge-base modes) aggregating symbol impacts, migrations, guard chains, and tests. |
| `hamlets/core/git_diff.py` | Git revision resolution and config-isolated unified-diff parsing. |
| `hamlets/core/diff_symbols.py` | Hunk-to-symbol mapping and structured parameter signature diffs. |
| `hamlets/core/diff_migrations.py` | 5-state delete/move/rename migration classifier across base and head snapshots. |
| `hamlets/core/diff_guards.py` | Cross-method guard chains, same-class `self._attr` write flows, and reflected attribute checks. |
| `hamlets/core/eval.py` | Framework-agnostic conservative Kleene three-valued (`TRUE / FALSE / UNKNOWN`) expression evaluator (`TriStateEvaluator`). |
| `hamlets/core/eval_walk.py` | Statement-level AST walker (`_FunctionEvaluator`, `BranchEvent`) handling `if`/`try`/`with`/`for`/`while`/`match` control flow conservatively. |
| `hamlets/adapters/base.py` | Adapter seams (`RepoConventions` and `FocusProvider` protocols) plus `GenericAdapter`. |
| `hamlets/adapters/sglang/` | SGLang adapter package: repository conventions (`adapter.py`) and 4-subsystem Focus analyzers (`focus_model.py`, `focus_scheduler.py`, `focus_attention.py`, `focus_spec.py`, `focus.py`), emitting `adapter_drift` when expected upstream anchors are missing. |
| `hamlets/render/` | Pure presentation layer (`common.py`, `focus.py`, `impact.py`, `impact_sections.py`, `impact_symbol.py`, `impact_diff.py`): shared-prefix tree folding, positive-first guard formatting, and optional UTF-8 byte budgeting. |
| `hamlets/render/budget.py` | UTF-8 truncation and fair section packing shared by Focus and Impact renderers. |

## Core Design Invariants

### 1. Read-Only Snapshots & Safe Content-Addressed Cache

- Target repositories are never modified, imported, or executed.
- `SourceSnapshot` captures either a pinned Git commit (`git ls-tree` + `git cat-file`) or the current working tree (including local edits, deletions, and untracked `.py` files).
- Parsed `DeclSkeleton`, `BodyFacts`, and token sets are cached outside the target repo in SQLite (`ast_cache_v2.sqlite`) keyed by Git blob SHA and index schema version, serialized with a whitelisted JSON + `zlib` codec (zero `pickle` deserialization). Corrupt or incompatible cache blobs are safely ignored and re-parsed.
- If the cache directory is read-only or uncreatable, Hamlets falls back cleanly to in-memory parsing without failing.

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
- **Two real seams**: `RepoConventions` covers repository-level conventions shared between `GenericAdapter` and `SGLangAdapter`; `FocusProvider` lets each framework adapter compose `SnapshotGraph` and `TriStateEvaluator` directly instead of forcing every future framework into a rigid core callback template.
- Adding another inference framework (e.g., vLLM) means implementing a new subpackage under `hamlets/adapters/<framework>/` on top of the existing `core/` primitives.
