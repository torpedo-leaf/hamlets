<div align="center">

# Hamlets

*One codebase. Many Hamlets.*

**面向 SGLang 与 Python 推理代码库的离线纯 AST 部署切片（Focus）与影响面（Impact）分析工具。**

[![CI](https://img.shields.io/github/actions/workflow/status/torpedo-leaf/hamlets/ci.yml?style=flat-square&label=CI)](https://github.com/torpedo-leaf/hamlets/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0-2ea44f?style=flat-square)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)

[English](README.md) · 简体中文

[真实输出](#sglang-真实输出) · [能力对比](#与文本检索及运行时追踪的对比) · [安装与用法](#安装与用法) · [Agent 集成](#coding-agent-集成) · [Agent 指南](docs/AGENT_GUIDE.md) · [架构说明](docs/ARCHITECTURE.md)

</div>

---

同一份推理框架源码同时承载着数十种模型、Attention 后端、调度循环与并行模式。排障时，你需要**向下切片**，看清当前部署到底走哪几段实现；改动共享代码时，你又需要**向外反查**，看清还有哪些模型、后端和调用点依赖这处实现。

Hamlets 让开发者和 Coding Agent 在同一份只读源码快照上自由切换这两种视角——**零外部依赖**、**不执行目标代码**、**无需 GPU 或模型权重**。

| 模式 | 回答的问题 | 方向 |
| --- | --- | --- |
| **`hamlets locate`** | “这一行、这个文件或局部名称对应哪个规范符号？” | `path:line` / 文件 / 名称 → 可查 `<path>::<QualName>`、行范围、签名与 MRO |
| **`hamlets focus`** | “这套部署到底走到哪些实现？还有哪些条件未确认？” | 部署配置 → 注册入口、共享父类、分支条件与未确认前提 |
| **`hamlets impact`** | “改动这个符号或这段 Diff，还会影响谁？” | 符号（`path::QualName` 或 `path:line`）/ Git Diff → 调用方、覆写关系、调用点实参、Guard 链与候选测试 |

## SGLang 真实输出

以下为在公开 [SGLang](https://github.com/sgl-project/sglang) 提交 `4629df29` 上完全离线、只读运行得到的真实输出。

### 1. Focus：部署切片与分支条件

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

> 一次查询同时看清：`Qwen3Model` 复用了 `Qwen2Model.__init__`（显式传入 `decoder_layer_type=Qwen3DecoderLayer`）与 `Qwen2MLP`，独立覆写了 `Qwen2Model.forward`，并将 `runner.use_mla_backend` 和运行时环境变量开关显式列出。

### 2. Impact：全仓调用方、覆写分离与动态边界

准备改动 `Qwen2Model.forward` 时，从全仓反查真正受影响的调用方：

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

> `mimo.py:91` 写的是 `self.model(...)`，源码里甚至没有出现 `forward`（`rg forward` 根本搜不到），Hamlets 通过 `nn.Module.__call__` 与 MRO 继承将其准确召回，同时把独立覆写的 `Qwen3Model.forward` 干净归入 **Excluded Overrides**，并明确标出 `llava.py:674` 的动态派发边界。

<details>
<summary>对比查询 <code>Qwen2Model.__init__</code>（Qwen3、MiMo 与 JetNemotron 均会经过父类构造）</summary>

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

## 与文本检索及运行时追踪的对比

| | `rg` / 文本检索 | 运行时追踪 / Debugger | **Hamlets** |
| --- | --- | --- | --- |
| 需要 GPU / 权重 / 运行环境 | 否 | 是 | **否**（100% 离线纯 AST） |
| 识别 `self.model(...)` / MRO / `super()` / 重导出 | 易漏或噪声大 | 仅覆盖已执行路径 | **是**（全仓静态关系解析） |
| 支持残缺部署配置 | 否 | 必须补齐具体参数 | **是**（`True / False / Unknown` 三值求值） |
| 追踪 Diff 迁移、Guard 链与字段反射 | 否 | 否 | **是**（双快照 Git Diff 分析） |
| 显式标注动态派发边界 | 否 | 未执行分支不可见 | **是**（`Unresolved Boundaries`、`[runtime-gated]`） |

## 安装与用法

### 安装方式

需要 **Python 3.11+**（仅依赖标准库，零第三方依赖）。

```sh
git clone https://github.com/torpedo-leaf/hamlets.git
cd hamlets
pip install -e .
```

也可以不安装直接运行：

```sh
python3 -m hamlets.cli --help
```

### Locate 模式

无需通读整文件，直接从堆栈行号、文件路径或局部名称定位可直接喂给 `impact` 的规范符号 ID：

```sh
# 按文件行号定位最内层可查询声明
hamlets locate --repo . --at hamlets/api.py:220

# 列出单个文件内的所有类、方法、函数与类属性
hamlets locate --repo . --file hamlets/api.py

# 按名称/后缀在全仓检索可查询声明（有界返回，支持 --path 子系统过滤）
hamlets locate --repo . --name analyze_diff --path hamlets/ --limit 20
```

### Focus 模式

追踪模型注册、继承与层工厂、调度事件循环、Attention 后端工厂与投机 Worker：

```sh
# 组合多个部署维度（未给维度保持 Unknown）
hamlets focus --repo "$SGLANG" --rev 4629df29 \
  --arch Qwen3ForCausalLM \
  --role decode \
  --pp-size 1 \
  --overlap false \
  --role-switch false \
  --attn-backend flashinfer \
  --spec EAGLE3

# 绑定已确认的静态表达式，并展开被排除的分支
hamlets focus --repo "$SGLANG" \
  --attn-backend flashinfer \
  --set runner.use_mla_backend=true \
  --show-folded
```

- `--model-config /path/to/config.json` 可直接读取本地 Hugging Face 配置中的 `architectures`。
- `--role prefill|decode|null` 指分离部署中的 PD Worker 角色，不等同于普通的 Prefill 计算阶段。
- `--set expr=value` 绑定已确认静态值；`--desired key=value` 仅影响排序，不裁剪候选分支。
- 若将 Attention 实现类名误传给 `--attn-backend`，Focus 会保留原查询未命中状态，并提示匹配该类的 `@register_attention_backend` 工厂名与位置。

### Impact 模式

反查单个符号或整段 Git Diff（含未跟踪的 `.py` 文件、跨方法 Guard 链、5 态删改/移动/重命名迁移与 `dataclass` / `msgspec.Struct` 字段反射）：

```sh
# 单进程批量反查多个符号（复用同一份快照与符号图）
hamlets impact --repo "$SGLANG" \
  --symbol python/sglang/srt/models/qwen2.py::Qwen2Model.__init__ \
  --symbol python/sglang/srt/models/qwen2.py::Qwen2Model.forward \
  --format agent

# 分析当前工作树差异（HEAD -> 工作树）
hamlets impact --repo "$SGLANG" --diff --format agent

# 分支差异（merge-base..HEAD），按路径过滤改动目标
# （调用方依然从全仓完整召回）
hamlets impact --repo "$SGLANG" --diff \
  --base main --head HEAD --diff-mode branch \
  --path python/sglang/srt/managers/ \
  --format agent

# 直接按 file:line 坐标反查影响（例如堆栈或 diff 行号）
hamlets impact --repo . --symbol hamlets/api.py:370 --format agent

# 任意 Python 仓库（CLI 默认 `--adapter auto` 自动探测，可显式传 `--adapter generic|sglang` 覆盖）
hamlets impact --repo /path/to/repo --diff
```

- `--context key=value` 只影响分组与排序，**绝不**隐藏外部调用方或测试。
- `--symbol` 支持 `<path_or_module>::<QualName>` 或 `<path>:<line>`，且可重复传入以单进程批量反查；若需在一次会话内混查 `locate` / `focus` / `impact` / `diff`，可使用 `hamlets batch --repo "$SGLANG"` 从 stdin 逐行输入 JSONL 请求（支持显式 `"partial": true` 按项容错，EOF 即退出，零常驻进程）。
- 在 `--symbol` 模式下传入 `--base HEAD`，若查到的是本次新增且外部调用为 0 的符号，会显式标出 `added_in_diff`，避免误判为“无影响改动”。

### 输出格式

`focus` 与 `impact` 均支持三种输出格式：

| 格式 | 参数 | 用途 |
| --- | --- | --- |
| **Summary** | `--format summary` *（默认）* | 适合终端阅读的树形与分组摘要 |
| **Agent** | `--format agent` | 面向 Coding Agent 的紧凑 Markdown 简报（默认不设字节上限；`--max-bytes 4096` 严格截断，`--max-bytes 0` 使用自适应预算） |
| **JSON** | `--format json` | 完整结构化证据，含逐处 `call_sites` 实参、`deployment.input_usage`、Guard 链与未解析边界 |

传入 `--all` / `--verbose` 可展开被折叠的可选参数构造点、前序分支否定条件与完整祖先链。

## Coding Agent 集成

在目标仓库的 `AGENTS.md` 或 `CLAUDE.md` 里加上三句话，即可让 Agent 按需调用 Hamlets，而无需强行绑定到每个任务（完整的 JSON 错误契约、上下文预算与 `batch` JSONL 协议详见 [docs/AGENT_GUIDE.md](docs/AGENT_GUIDE.md)）：

```markdown
- Use `hamlets locate --repo . (--at path:line | --file path | --name query)` to find canonical symbol IDs without reading whole files.
- Use `hamlets focus --repo . ... --format agent` (on SGLang repos) to trace a deployment to its implementations and unconfirmed conditions.
- Use `hamlets impact --repo . (--symbol path::QualName | --symbol path:line | --diff) --format agent` to trace callers, overrides, call-site arguments, guard chains, and tests.
```

<details>
<summary>Python 接口示例</summary>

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

# 同进程复用快照与符号图执行多次连查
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

## 架构与测试

内部设计（只读快照、外部 SQLite blob-SHA 缓存、按需 AST 解析、三值求值与 SGLang 适配层边界）详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

```sh
# 离线单元测试（无需外部仓库或第三方依赖）
python3 -m unittest discover -s tests -p "test_*.py" -v

# 可选：针对本地 SGLang 仓库运行实仓集成测试
HAMLETS_SGLANG_REPO=/path/to/sglang python3 -m unittest discover -s tests -p "test_*_sglang.py" -v
```

## 开源协议

基于 [Apache License 2.0](LICENSE) 开源。
