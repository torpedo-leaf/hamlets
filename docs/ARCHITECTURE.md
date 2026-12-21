# Hamlets Architecture

Hamlets is a stateless, offline, pure-AST static analysis engine for Python inference codebases. Both `focus` and `impact` read from the same immutable source snapshot and two-phase AST index, while keeping their search scopes independent.

```text
  focus(deployment) ──► Framework entrypoints + confirmed inputs ─┐
                                                                  ├─► Shared SnapshotGraph & AST Cache ─► FocusReport / ImpactReport
  impact(symbol|diff) ─► Full-repo candidate frontier ────────────┘          (read-only, zero execution)
```

## Module Layout

| Module | Responsibility |
| --- | --- |
| `hamlets/api.py` | Stateless Python entrypoints: `analyze_focus`, `analyze_symbol`, `analyze_diff`. |
| `hamlets/cli.py` | Thin `argparse` CLI wrapper (`hamlets focus`, `hamlets impact`). |
| `hamlets/schema.py` | Versioned report dataclasses (`FocusReport`, `ImpactReport`, `EvidenceItem`, `UnresolvedItem`, `GuardChainItem`, `MigrationItem`, `TestHit`) and JSON serialization. |
| `hamlets/core/snapshot.py` | Immutable `SourceSnapshot` (Git revision or working tree including untracked `.py` files) and external SQLite `BlobAstCache` keyed by content SHA. |
| `hamlets/core/index.py` | Single-pass pure-AST extractor producing lightweight `DeclSkeleton`, on-demand `BodyFacts`, call-site argument specs, guard frames, and lexical token sets. |
| `hamlets/core/resolve.py` | `SnapshotGraph`: module/import/re-export resolution, C3 MRO lookup, demand-driven reverse frontier, inheritance/override classification, schema reflection recall, and test separation. |
| `hamlets/core/diff.py` | Dual-snapshot Git diff engine (`exact` and `branch` merge-base modes), hunk-to-symbol mapping, signature diffs, cross-method guard chains, and 5-state delete/move/rename migration tracking. |
| `hamlets/core/focus.py` | Conservative three-valued (`TRUE / FALSE / UNKNOWN`) static partial evaluator over model registries, class hierarchies, scheduler dispatch, attention backend factories, and speculative workers. |
| `hamlets/core/present.py` | Summary and agent-brief renderers: shared-prefix tree folding, optional-parameter construct folding, positive-first guard formatting, and optional UTF-8 byte budgeting. |
| `hamlets/adapters/sglang.py` | Thin declarative SGLang adapter encapsulating `EntryClass` discovery, `@register_attention_backend` factories, scheduler dispatch hooks, and speculative worker hooks. |

## Core Design Invariants

### 1. Read-Only Snapshots & External Content-Addressed Cache

- Target repositories are never modified, imported, or executed.
- `SourceSnapshot` captures either a pinned Git commit (`git ls-tree` + `git cat-file`) or the current working tree (including local edits, deletions, and untracked `.py` files).
- Parsed `DeclSkeleton`, `BodyFacts`, and token sets are cached outside the target repo in SQLite keyed by Git blob SHA and index version. If the cache directory is read-only or uncreatable, Hamlets falls back cleanly to in-memory parsing without failing.
- If a warm cache contains declarations without bodies for a queried file, `SourceSnapshot` lazily re-parses the missing blob on demand.

### 2. Two-Phase AST Indexing & Coverage Parity

- **Phase 1 (declarations)**: scans module definitions, imports, `__all__`, aliases, class bases, method/function signatures, and lightweight identifier tokens.
- **Phase 2 (bodies on demand)**: only parses or loads `BodyFacts` for files in the reverse candidate frontier (subclasses, importers, alias chains, and token hits).
- Lexical tokens accelerate candidate retrieval, never silently drop provable edges (e.g., `self.model(...)` invoking `forward` or `import *` re-exports). Unit tests assert parity between demand-driven resolution and `--exhaustive` mode.

### 3. Focus Mode: Conservative Three-Valued Partial Evaluation

- Expressions evaluate to `TriState.TRUE`, `TriState.FALSE`, or `TriState.UNKNOWN`.
- Unspecified inputs remain `UNKNOWN` and keep all reachable branches visible with their guard conditions and source coordinates.
- `--set` binds confirmed values that can prune contradicted branches (recoverable via `--show-folded`). `--desired` ranks candidates without pruning.
- Dynamic factories, non-constant expressions, or runtime environment probes stop at the exact call site and emit explicit `UnresolvedItem` / `[runtime-gated]` markers rather than guessing.
- Input lookups are tracked per subsystem group (`deployment.input_usage` in JSON) so callers can see which provided flags were actually read versus unused during static evaluation.

### 4. Impact Mode & Dual-Snapshot Diff

- **Full-repo recall, context-only ranking**: `--context` partitions and ranks results into current context vs. external impact, but never prunes callers or tests outside the given context.
- **Method-level override precision**: distinguishes `inherits_unmodified`, `overrides_with_super`, `overrides_without_super`, `overrides_skipping_target`, and `rebinds_method` instead of treating class inheritance as automatic method invocation.
- **Call-site preservation**: retains per-call-site line/byte offsets, positional argument counts, keyword names, and `*args`/`**kwargs` expansion flags before presentation folding.
- **Dual-snapshot diff**: analyzes base and head snapshots independently, tracks deleted/moved/renamed symbols into explicit migration states (`migrated_direct`, `migrated_via_reexport`, `stale_reference`, etc.), links cross-method guard chains, and keeps tests added in the diff separate from pre-existing tests.
- **Schema reflection recall**: when `dataclass` or `msgspec.Struct` class attributes are added, removed, or reordered, Impact also recalls consumers reflecting on the owner class (e.g., `dataclasses.fields(Cls)`, `__struct_fields__`).

### 5. Adapter Boundary

- Generic Python analysis lives under `hamlets/core/` and never imports framework-specific code.
- Framework conventions (SGLang non-recursive `EntryClass` discovery isolated from `multimodal_gen`, `@register_attention_backend`, scheduler and speculative worker hooks) live in `hamlets/adapters/sglang.py`.
- Passing `--adapter generic` disables SGLang-specific hooks for general Python repositories.
