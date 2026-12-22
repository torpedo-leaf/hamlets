# Hamlets Guide for Coding Agents

Hamlets is a stateless, offline, read-only static navigation tool for Python repositories (with built-in SGLang Focus support). Use it on demand to slice deployment paths, locate queryable symbols, and map reverse blast radius before or after editing code.

> Static analysis is a navigation aid, not proof of runtime coverage. Always confirm final edits against source code and executable tests.

---

## Choosing the Right Command

| Situation | Command |
| --- | --- |
| You have a stack trace / diff line `path.py:142` and need its impact | `hamlets impact --repo . --symbol path.py:142 --format agent` |
| You only know a file, line, or partial symbol name | `hamlets locate --repo . (--at path.py:142 \| --file path.py \| --name ClassName)` |
| You need to see which SGLang code runs for a deployment | `hamlets focus --repo "$SGLANG" --arch ... --attn-backend ... --format agent` |
| You finished editing and want blast radius, migrations, guards, and tests | `hamlets impact --repo . --diff --format agent` |
| You are reviewing a feature branch against `main` | `hamlets impact --repo . --diff --base main --head HEAD --diff-mode branch --format agent` |
| You need 3+ mixed queries against the same repo snapshot | `hamlets batch --repo .` (JSONL on stdin, exits on EOF) |

### Adapter Auto-Detection

The CLI defaults to `--adapter auto`:
- Repositories matching SGLang's root layout (`python/sglang/srt/...` or `sglang/srt/...`, or passing `--extra-model-dir` / `--extra-attn-registry`) automatically use the `sglang` adapter.
- All other Python repositories automatically fall back to `generic`.
- Pass `--adapter sglang` or `--adapter generic` to override explicitly.

---

## Controlling Context Budget

- **`--format agent`** emits compact Markdown suitable for LLM context windows (unbounded by default).
- **`--max-bytes 0`** applies an adaptive UTF-8 budget (4–6 KiB for `focus`, 4–16 KiB for `impact`).
- **`--max-bytes 4096`** enforces a strict UTF-8 byte cap while packing sections fairly.
- For large diffs, slice queried targets with `--path <subsystem_prefix>` (callers are still resolved across the entire repository).
- Avoid switching to `--format json` purely because a brief was truncated; narrow selectors, raise `--max-bytes`, or drill down on a single symbol instead.

---

## Error Recovery & Machine-Readable Diagnostics

- Under `--format json`, operational errors (`SymbolLookupError`, invalid requests, missing repo, Git errors) write **one JSON object to `stderr`** and leave `stdout` empty:
  ```json
  {
    "ok": false,
    "error_code": "path_not_found",
    "error": "Module/path not found in snapshot: api.py. Did you mean: hamlets/api.py::analyze_symbol",
    "suggestions": ["hamlets/api.py::analyze_symbol"]
  }
  ```
- Exit codes: `2` for usage/lookup errors (`path_not_found`, `class_not_found`, `member_not_found`, `symbol_not_found`, `no_enclosing_symbol`, `invalid_request`), `1` for repository or Git runtime errors (`repo_not_found`, `git_error`).
- When querying a method inherited from a base class (`Child.method`), Hamlets does **not** silently rewrite the query (because querying `Base.method` covers all subclasses); instead it reports the MRO provider in `error` and `suggestions`.

---

## Batch JSONL Protocol (`hamlets batch`)

`hamlets batch --repo <path>` keeps one in-memory `HamletsSession` open until EOF on `stdin`, reusing the snapshot and declaration graph across queries.

> **Session snapshot semantics**:
> - `locate`, `focus`, and `impact` operate on the session's `--rev` (or initial working tree).
> - `diff` with `head` omitted always takes a fresh working-tree snapshot (reusing unchanged blobs by Git SHA) so mid-session disk edits never drift from Git hunks.
> - Pass explicit `"head": "<rev>"` when you want a fixed-revision diff.

### Supported Commands

```jsonl
{"id": 1, "cmd": "locate", "at": "hamlets/api.py:220", "format": "json"}
{"id": 2, "cmd": "locate", "file": "hamlets/api.py"}
{"id": 3, "cmd": "locate", "name": "analyze_diff", "limit": 10, "path_prefixes": ["hamlets/"]}
{"id": 4, "cmd": "focus", "arch": "Qwen3ForCausalLM", "attn_backend": "flashinfer", "format": "agent"}
{"id": 5, "cmd": "impact", "symbol": "hamlets/api.py::HamletsSession.analyze_symbol", "format": "agent"}
{"id": 6, "cmd": "impact", "symbols": ["hamlets/api.py::analyze_symbol", "hamlets/api.py::missing"], "partial": true}
{"id": 7, "cmd": "diff", "base": "HEAD", "format": "agent"}
```

- Set `"partial": true` on multi-symbol `impact` requests to get positional per-symbol outcomes (`items: [{"symbol": ..., "ok": true|false, ...}]`) instead of failing the entire line on one missing symbol.

---

## Minimal `AGENTS.md` / `CLAUDE.md` Snippet

Drop this compact snippet into your repository's agent instructions to enable on-demand usage without forcing Hamlets on trivial tasks:

```markdown
- Use `hamlets locate --repo . (--at path:line | --file path | --name query)` to find canonical symbol IDs without reading whole files.
- Use `hamlets focus --repo . ... --format agent` (on SGLang repos) to trace a deployment to its implementations and unconfirmed conditions.
- Use `hamlets impact --repo . (--symbol path::QualName | --symbol path:line | --diff) --format agent` to trace reverse callers, overrides, guard chains, and related tests.
```
