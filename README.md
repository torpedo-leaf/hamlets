<div align="center">

# Hamlets

*One codebase. Many Hamlets.*

**Offline, pure-AST focus and impact analysis for SGLang and Python inference codebases.**

[![CI](https://img.shields.io/github/actions/workflow/status/torpedo-leaf/hamlets/ci.yml?style=flat-square&label=CI)](https://github.com/torpedo-leaf/hamlets/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-2ea44f?style=flat-square)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)

English · [简体中文](README.zh-CN.md)

[Real Output](#real-output-on-sglang) · [Comparison](#comparison-with-text-search-and-runtime-tracing) · [Usage](#installation-and-usage) · [Agent Integration](#coding-agent-integration) · [Agent Guide](docs/AGENT_GUIDE.md) · [Architecture](docs/ARCHITECTURE.md)

</div>

---

A single inference repository serves dozens of models, attention backends, scheduler loops, and parallelism modes at once. Debugging a deployment means slicing **down** to the exact code it uses; editing shared code means tracing **out** to every other model and call site that depends on it.

Hamlets gives developers and coding agents both views on the same read-only source snapshot—with **zero dependencies**, **no code execution**, and **no GPU or model weights**.

| Mode | Question | Direction |
| --- | --- | --- |
| **`hamlets locate`** | *"What canonical symbol is at this line, file, or partial name?"* | `path:line` / file / name → queryable `<path>::<QualName>`, span, signature, MRO |
| **`hamlets focus`** | *"What code does this deployment actually run, and under what conditions?"* | Deployment config → entrypoints, shared bases, branches, unconfirmed conditions |
| **`hamlets impact`** | *"If I touch this symbol or diff, who else depends on it?"* | Symbol (`path::QualName` or `path:line`) or Git diff → callers, overrides, call-site args, guard chains, tests |

## Real Output on SGLang

Real output on [SGLang](https://github.com/sgl-project/sglang) (`4629df29`), completely offline and read-only.

### 1. Focus: Deployment Slice and Branch Conditions

```sh
hamlets focus --repo "$SGLANG" --rev 4629df29 \
  --arch Qwen3ForCausalLM \
  --attn-backend flashinfer
```

```text
Hamlets Focus 0.0.9 | rev=4629df29925d | adapter=sglang | base: python/sglang/srt/
Selectors: {'arch': 'Qwen3ForCausalLM', 'attn_backend': 'flashinfer'}

=== Model Entry & Shared Reuse ===
[Confirmed (Static)] (4)
  - `Qwen3ForCausalLM`  `models/qwen3.py:775`  [registry_entry] | when: arch == 'Qwen3ForCausalLM'
  EntryClass[Qwen3ForCausalLM]
    models/qwen3.py::Qwen3ForCausalLM
      - `Qwen3Model`  `models/qwen3.py:722`  [constructs_submodule]
      self.model = Qwen3Model(...):Qwen3Model
        - `Qwen3DecoderLayer`  `models/qwen3.py:537`  [kwarg_layer_override]
        decoder_layer_type=Qwen3DecoderLayer
          - `Qwen3Attention`  `models/qwen3.py:192`  [constructs_submodule]
[Aliases] (1)
  - `Qwen3MLP -> Qwen2MLP`  `models/qwen3.py:53`
[Overridden (No Static Base Call)] (1)
  - `Qwen2Model.forward`  `models/qwen2.py:433`  [overrides_without_super]
[Shared Dependencies] (2)
  EntryClass[Qwen3ForCausalLM]
    models/qwen3.py::Qwen3ForCausalLM
      self.model = Qwen3Model(...):Qwen3Model
        - `Qwen2Model.__init__`  `models/qwen2.py:359`  [inherits_super_init]
        decoder_layer_type=Qwen3DecoderLayer
          - `Qwen2MLP`  `models/qwen2.py:79`  [shared_submodule]

=== Attention Backend Factory ===
[Confirmed (Static)] (1)
  @register_attention_backend('flashinfer')
    - `create_flashinfer_backend`  `layers/attention/attention_registry.py:135`  [attention_factory, input] | when: attn_backend == 'flashinfer'
[Conditional Branches] (1)
  when `runner.use_mla_backend`:
    - `FlashInferMLAAttnBackend`  `layers/attention/flashinfer_mla_backend.py:224`  [attention_backend]
[Runtime-Gated Candidates] (2)
  [runtime-gated] `not runner.use_mla_backend and envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.get()`:
    - `BeamSharedContextFlashInferAttnBackend`  `beam_search/shared_context_backend.py:43`  [attention_backend]
  [runtime-gated] `not runner.use_mla_backend and not (envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.get())`:
    - `FlashInferAttnBackend`  `layers/attention/flashinfer_backend.py:357`  [attention_backend]
[Unconfirmed Conditions] (2)
  - `runner.use_mla_backend` @ `layers/attention/attention_registry.py:136` (create_flashinfer_backend)
  - [runtime-gated] `envs.SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION.get()` @ `beam_search/shared_context_backend.py:38` (flashinfer_backend_cls)
```

> Notice what happens in one query: `Qwen3Model` reuses `Qwen2Model.__init__` (with `decoder_layer_type=Qwen3DecoderLayer`) and `Qwen2MLP`, overrides `Qwen2Model.forward` without `super()`, and keeps `runner.use_mla_backend` and the runtime env gate explicit.

### 2. Impact: Reverse Callers, Overrides, and Dynamic Boundaries

Now suppose you plan to edit `Qwen2Model.forward` while working on `Qwen3`:

```sh
hamlets impact --repo "$SGLANG" --rev 4629df29 \
  --symbol python/sglang/srt/models/qwen2.py::Qwen2Model.forward \
  --context arch=Qwen3ForCausalLM
```

```text
Hamlets 0.0.9 | rev=4629df29925d | adapter=sglang | context=arch=Qwen3ForCausalLM | base: python/sglang/srt/models/
Target: `qwen2.py:433-474` :: `Qwen2Model.forward` (method)
  MRO: `Qwen2Model`

[External Impact] (5)
  - `mimo.py:91` :: `MiMoForCausalLM.forward` [calls] -> entry: MiMoForCausalLM, MiMoV2ASRForCausalLM (`self.model(...)` invokes `MiMoModel.forward` via nn.Module.__call__) | 4 pos, no keywords
  - `qwen2_classification.py:63` :: `Qwen2ForSequenceClassification.forward` [calls] (`self.model(...)` invokes `Qwen2Model.forward` via nn.Module.__call__) | 4 pos, no keywords
  - `qwen2_rm.py:65` :: `Qwen2ForRewardModel.forward` [calls] (`self.model(...)` invokes `Qwen2Model.forward` via nn.Module.__call__) | 4 pos, no keywords
  - `qwen2.py:574` :: `Qwen2ForCausalLM.forward` [calls] -> entry: Qwen2ForRewardModel, Qwen2VLForConditionalGeneration (`self.model(...)` invokes `Qwen2Model.forward` via nn.Module.__call__) | 4 pos, pp_proxy_tensors=pp_proxy_tensors
  - `mimo.py:20` :: `MiMoModel` [inherits_unmodified] -> entry: MiMoForCausalLM, MiMoV2ASRForCausalLM (inherits Qwen2Model.forward unmodified (1-hop MRO))

[Excluded Overrides (no static call to target)] (3)
  - `jet_nemotron.py:503` :: `JetNemotronModel.forward` [overrides_without_super]
  - `qwen3.py:738` :: `Qwen3Model.forward` [overrides_without_super]
  - `qwen3_vl.py:1167` :: `Qwen3LLMModel.forward` [overrides_without_super]

[Unresolved Boundaries] (1)
  - `llava.py:674` [dynamic_dispatch]: Dynamic ModelRegistry.resolve_model_cls call in candidate scope cannot be statically resolved.
```

> `mimo.py:91` calls `self.model(...)` without ever writing the token `forward`—invisible to `rg forward`—yet Hamlets traces it through `nn.Module.__call__` and MRO inheritance, separates `Qwen3Model.forward` into **Excluded Overrides**, and surfaces dynamic dispatch at `llava.py:674`.

<details>
<summary>Compare with querying <code>Qwen2Model.__init__</code> (where Qwen3, MiMo, and JetNemotron all pass through)</summary>

```sh
hamlets impact --repo "$SGLANG" --rev 4629df29 \
  --symbol python/sglang/srt/models/qwen2.py::Qwen2Model.__init__ \
  --context arch=Qwen3ForCausalLM
```

```text
[Current Context Impact] (3)
  - `qwen3.py:730` :: `Qwen3Model.__init__` [overrides_with_super] -> entry: Qwen3ForCausalLM, Qwen3Model
  - `qwen3.py:808` :: `Qwen3ForCausalLM.__init__` [constructs] -> entry: Qwen3ForCausalLM, Qwen3Model | 1 pos, quant_config=quant_config, prefix=…
  - `qwen2.py:537` :: `Qwen2ForCausalLM.__init__` [constructs] -> entry: Qwen2ForSequenceClassification, Qwen2ForCausalLM | 1 pos, quant_config=quant_config, prefix=…

[External Impact] (10)
  - `jet_nemotron.py:533` :: `JetNemotronForCausalLM.__init__` [constructs] -> entry: JetNemotronForCausalLM, JetVLMForConditionalGeneration | 1 pos, quant_config=quant_config, prefix=…, decoder_layer_type=JetNemotronDecoderLayer
  - `mimo.py:27` :: `MiMoModel.__init__` [overrides_with_super] -> entry: MiMoForCausalLM, MiMoV2ASRForCausalLM
  - `mimo.py:64` :: `MiMoForCausalLM.__init__` [constructs] -> entry: MiMoForCausalLM, MiMoV2ASRForCausalLM | 1 pos, quant_config=quant_config, prefix=…
  - `qwen2_5_vl.py:680` :: `Qwen2_5_VLForConditionalGeneration.__init__` [constructs] | 2 pos, prefix=… [guard: not self.config.encoder_only]
  ...
  - `jet_nemotron.py:499` :: `JetNemotronModel` [inherits_unmodified] -> entry: JetNemotronForCausalLM, JetVLMForConditionalGeneration

[Excluded Overrides (no static call to target)] (1)
  - `qwen3_vl.py:1130` :: `Qwen3LLMModel.__init__` [overrides_without_super]
```

</details>

## Comparison with Text Search and Runtime Tracing

| | `rg` / Text Search | Runtime Tracing | **Hamlets** |
| --- | --- | --- | --- |
| Needs GPU / weights / env setup | No | Yes | **No** (100% offline pure AST) |
| Sees `self.model(...)` / MRO / `super()` / re-exports | Misses or noisy | Only executed path | **Yes** (whole-repo static resolution) |
| Handles partial deployment configs | No | Must pick concrete flags | **Yes** (`True / False / Unknown` three-valued eval) |
| Tracks diff migrations, guard chains & schema reflection | No | No | **Yes** (dual-snapshot Git diff) |
| Makes dynamic boundaries explicit | No | Unexecuted branches hidden | **Yes** (`Unresolved Boundaries`, `[runtime-gated]`) |

## Installation and Usage

### Installation

Requires **Python 3.11+** (standard library only, zero third-party packages).

```sh
git clone https://github.com/torpedo-leaf/hamlets.git
cd hamlets
pip install -e .
```

Or run directly from a checkout without installing:

```sh
python3 -m hamlets.cli --help
```

### Locate Mode

Find canonical, impact-ready symbol IDs from a stack trace line, file path, or partial name without reading whole files:

```sh
# Resolve a file:line coordinate to its innermost queryable declaration
hamlets locate --repo . --at hamlets/api.py:220

# Outline all queryable classes, methods, functions, and class attrs in one file
hamlets locate --repo . --file hamlets/api.py

# Search declarations across the repository (bounded, optional subsystem slice)
hamlets locate --repo . --name analyze_diff --path hamlets/ --limit 20
```

### Focus Mode

Trace model registration, inheritance, layer factories, scheduler event loops, attention backend factories, and speculative workers:

```sh
# Full deployment slice (omitted dimensions stay Unknown)
hamlets focus --repo "$SGLANG" --rev 4629df29 \
  --arch Qwen3ForCausalLM \
  --role decode \
  --pp-size 1 \
  --overlap false \
  --role-switch false \
  --attn-backend flashinfer \
  --spec EAGLE3

# Bind confirmed static expressions and inspect branches pruned by them
hamlets focus --repo "$SGLANG" \
  --attn-backend flashinfer \
  --set runner.use_mla_backend=true \
  --show-folded
```

- `--model-config /path/to/config.json` reads `architectures` from a local Hugging Face config.
- `--role prefill|decode|null` selects disaggregated PD worker role (not the prefill compute phase alone).
- `--set expr=value` binds confirmed static values; `--desired key=value` ranks candidates without pruning.
- Passing an attention implementation class name instead of a registered factory name keeps the lookup unresolved and hints matching `@register_attention_backend` factories.

### Impact Mode

Trace a single symbol or a full Git diff (including untracked `.py` files, cross-method guard chains, 5-state delete/move/rename migrations, and `dataclass` / `msgspec.Struct` schema reflection):

```sh
# Batch multiple symbols in one process (reuses one snapshot & graph)
hamlets impact --repo "$SGLANG" \
  --symbol python/sglang/srt/models/qwen2.py::Qwen2Model.__init__ \
  --symbol python/sglang/srt/models/qwen2.py::Qwen2Model.forward \
  --format agent

# Working-tree diff (HEAD -> working tree)
hamlets impact --repo "$SGLANG" --diff --format agent

# Branch diff (merge-base..HEAD) scoped to changed targets under a subsystem
# (callers are still resolved across the entire repository)
hamlets impact --repo "$SGLANG" --diff \
  --base main --head HEAD --diff-mode branch \
  --path python/sglang/srt/managers/ \
  --format agent

# Resolve impact directly from a file:line coordinate (e.g. from a traceback or diff)
hamlets impact --repo . --symbol hamlets/api.py:370 --format agent

# Any Python repository (CLI defaults to `--adapter auto`; pass `--adapter generic` or `sglang` to override)
hamlets impact --repo /path/to/repo --diff
```

- `--context key=value` only groups and ranks output; it **never** filters out external callers or tests.
- `--symbol` accepts `<path_or_module>::<QualName>` or `<path>:<line>`, and is repeatable to batch multiple symbol queries against one in-memory snapshot and graph; for mixed `locate` / `focus` / `impact` / `diff` sessions, `hamlets batch --repo "$SGLANG"` accepts newline-delimited JSON requests on stdin (with opt-in `"partial": true` per-symbol recovery) and exits on EOF.
- In `--symbol` mode, passing `--base HEAD` flags newly added symbols with zero external callers (`added_in_diff`) so a new helper isn't mistaken for a zero-impact edit.

### Output Formats

Both `focus` and `impact` support three formats:

| Format | Flag | Purpose |
| --- | --- | --- |
| **Summary** | `--format summary` *(default)* | Human-readable tree & grouped terminal output |
| **Agent** | `--format agent` | Compact Markdown brief for coding agents (unbounded by default; `--max-bytes 4096` for strict UTF-8 cap, `--max-bytes 0` for adaptive budget) |
| **JSON** | `--format json` | Complete structured evidence, per-call-site `call_sites`, `deployment.input_usage`, guard chains, and unresolved items |

Pass `--all` / `--verbose` to expand folded optional-parameter constructs, prior-branch guard negations, and full ancestor chains.

## Coding Agent Integration

Add three short lines to your repository's `AGENTS.md` or `CLAUDE.md` so agents call Hamlets on demand without forcing it on every task (see [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md) for JSON error contracts, context budgets, and the `batch` JSONL protocol):

```markdown
- Use `hamlets locate --repo . (--at path:line | --file path | --name query)` to find canonical symbol IDs without reading whole files.
- Use `hamlets focus --repo . ... --format agent` (on SGLang repos) to trace a deployment to its implementations and unconfirmed conditions.
- Use `hamlets impact --repo . (--symbol path::QualName | --symbol path:line | --diff) --format agent` to trace callers, overrides, call-site arguments, guard chains, and tests.
```

<details>
<summary>Python Library API</summary>

```python
from hamlets import HamletsSession, analyze_diff, analyze_focus, analyze_symbol, analyze_symbols

focus_report = analyze_focus(
    "/path/to/sglang",
    arch="Qwen3ForCausalLM",
    role="decode",
    attn_backend="triton",
)
print(focus_report.to_summary())

impact_report = analyze_symbol(
    "/path/to/sglang",
    "python/sglang/srt/models/qwen2.py::Qwen2Model.__init__",
    context={"arch": "Qwen3ForCausalLM"},
)
print(impact_report.to_agent_brief(max_bytes=4096))

# Reuse one snapshot & graph across multiple queries
with HamletsSession("/path/to/sglang") as sess:
    frep = sess.analyze_focus(arch="Qwen3ForCausalLM", attn_backend="flashinfer")
    ireps = sess.analyze_symbols([
        "python/sglang/srt/models/qwen2.py::Qwen2Model.__init__",
        "python/sglang/srt/models/qwen2.py::Qwen2Model.forward",
    ])

diff_report = analyze_diff("/path/to/sglang", base="HEAD")
print(diff_report.to_json())
```

</details>

## Architecture and Testing

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for how read-only snapshots, external SQLite blob-SHA caching, demand-driven AST resolution, three-valued partial evaluation, and the SGLang adapter fit together.

```sh
# Offline unit tests (no external repo or dependencies needed)
python3 -m unittest discover -s tests -p "test_*.py" -v

# Optional real SGLang snapshot integration tests
HAMLETS_SGLANG_REPO=/path/to/sglang python3 -m unittest discover -s tests -p "test_*_sglang.py" -v
```

## License

Licensed under the [Apache License 2.0](LICENSE).
