<div align="center">

# 🐙 octopuses · LLM Skeleton

**从一行张量计算，到一条可追溯的训练流程。**

纯 PyTorch 实现的 Decoder-only Transformer 实验工程<br>
中文字符级建模 · GQA · RoPE · KV Cache · 全参数训练 · 手写 LoRA

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2%20tested-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-0EA5A4.svg)](LICENSE)
[![Developer](https://img.shields.io/badge/Developer-Jan-7C3AED)](CONTRIBUTING.md)

[快速开始](#快速开始) · [数据格式与训练实操](docs/training-data-quickstart.md) · [训练与微调参数](docs/training-parameters.md) · [模型架构](#模型架构) · [训练与推理](#训练与推理) · [文档导航](#文档导航) · [参与贡献](#参与贡献)

</div>

---

> **这是学习、研究与工程验证项目，不是开箱即用的成熟聊天模型。**
> 构造模型时权重随机初始化；仓库提供生成合成样例的代码，不附带真实语料、预训练权重或历史实验产物。
> 可以在 CPU 上验证数据准备、训练、恢复、推理和评估流程；流程跑通不代表模型通过质量验收。

## 项目亮点

| 能力 | 实现与边界 |
| :--- | :--- |
| **可读的模型实现** | RMSNorm、RoPE、GQA、SwiGLU、因果掩码与残差连接；关键计算附中文注释 |
| **轻量依赖** | 模型与训练核心只依赖 PyTorch，不依赖 `transformers` 或 `peft` |
| **两种训练路径** | 正文全参数预训练；只监督答案与 EOS 的问答 SFT，可混入正文回放 |
| **参数高效实验** | 手写 LoRA 注入、适配器保存/加载与权重合并；随机数据演示不代表模型能力 |
| **可核验的数据流程** | 清洗、精确去重、按关联组切分、仅训练集拟合词表、SHA-256 清单 |
| **可恢复的训练任务** | 保存 AdamW、采样顺序、随机状态与计数；严格核对数据、代码和运行环境 |
| **离线推理与评估** | 贪心或采样、CPU KV 缓存、自动单轮问答模板、同词表字符频率基线 |

## 快速开始

首次使用时，克隆 [octopuses-vip/octopuses-llm](https://github.com/octopuses-vip/octopuses-llm) 并进入项目目录。已有源码可跳过这一步。

```bash
# 开发者：Jan。获取项目源码。
git clone https://github.com/octopuses-vip/octopuses-llm.git
cd octopuses-llm
```

在项目根目录激活独立的 Python 环境，然后运行：

```bash
# 开发者：Jan。安装运行依赖，无需下载模型或数据。
python -m pip install -r requirements.txt

# 开发者：Jan。运行使用合成夹具的单元测试与结构冒烟检查。
python -m unittest discover -s tests -v
python smoke_test.py
```

参考环境：**Python 3.12.11 / PyTorch 2.2.2**。
`requirements.txt` 声明 `torch>=2.0`，不表示该范围内所有环境都经过验证。

**不需要准备数据就能跑一次训练与微调。** 在同一个 Bash 终端中执行；各输出目录须尚不存在。

```bash
# 开发者：Jan。仅使用仓库内的合成示例，在新目录准备数据并做小预算训练。
RUN="output/demo-$(date +%Y%m%d-%H%M%S)"
python make_demo_data.py --output "$RUN/data"
python pretrain.py --config configs/mini.json --data "$RUN/data/text" \
  --output "$RUN/pretrain" --target-tokens 1024 --device cpu --cpu-threads 2

# 开发者：Jan。只按问答训练集扩词表，微调两步，再加载新导出做推理。
python expand_vocab.py --model "$RUN/pretrain/best" --data "$RUN/data/qa" \
  --format qa --output "$RUN/expanded"
python sft.py --model "$RUN/expanded" --data "$RUN/data/qa" --output "$RUN/sft" \
  --steps 2 --batch-size 4 --eval-every 1 --device cpu --cpu-threads 2
python infer.py --model "$RUN/sft/best" --question '请计算2+3，只输出数字。' \
  --max-new-tokens 16 --cpu-threads 2 --json
```

小样例只演示接口和数据流，输出可能为空或不正确。使用自有数据请看[训练快速开始](docs/training-data-quickstart.md)，
配置、轮数换算、继续训练与断点恢复请看[训练与微调参数说明](docs/training-parameters.md)。

<details>
<summary><strong>想先看最小训练循环？</strong></summary>

```bash
# 开发者：Jan。可选：随机数据上的 5 步 LoRA 演示，不保存训练产物。
python train.py
```

这不是正式 SFT 任务，不会读取你的语料，也不会获得可用的聊天能力。
真实问答训练请使用 `sft.py`，详见[开发指南](docs/development-guide.md)。

</details>

## 模型架构

```mermaid
flowchart LR
    A[字符 Token IDs] --> B[Token Embedding]
    B --> C[Decoder Layer × N]
    C --> D[RMSNorm]
    D --> E[LM Head]
    E --> F[下一字符 Logits]
    G[RoPE · 因果 / PAD 掩码] --> C
    H[逐层 KV Cache] <--> C
```

每层依次执行：**RMSNorm → GQA → 残差连接 → RMSNorm → SwiGLU → 残差连接**。
嵌入与输出头可共享权重；分词器为字符级实现，不是 BPE。

| 示例配置 | 隐藏维度 | 层数 | Q / KV 头数 | FFN 中间维度 | 上下文 |
| :--- | ---: | ---: | :---: | ---: | ---: |
| [`mini.json`](configs/mini.json) | 128 | 4 | 4 / 2 | 352 | 256 |
| [`small-zh-v1.json`](configs/small-zh-v1.json) | 256 | 6 | 8 / 2 | 704 | 256 |

**词表大小由训练集决定，因此参数量不是固定值。** 修改层数或注意力头数可以定义新架构，
但不能仅修改配置就扩展已有权重；当前没有跨架构权重迁移入口。
Q 头数须能被 KV 头数整除，隐藏维度须能被 Q 头数整除，RoPE 单头维度须为偶数。

## 训练与推理

### 训练与微调参数速查

正文预训练和问答 SFT 都是**全参数训练**，但参数设置位置不同；`train.py` 只是随机数据 LoRA 演示。

| 你要控制什么 | 正文训练 `pretrain.py` | 问答微调 `sft.py` |
| :--- | :--- | :--- |
| 数据与输出 | `--data`、`--output`，输出须是新目录 | `--data`、`--output`，输出须是新目录 |
| 初始模型 | `--config` 从零；加 `--init-model` 从兼容导出开启新任务 | `--model` 指定已有导出 |
| 总训练量 | `--target-tokens`：累计有效目标预算 | `--steps`：优化器更新次数，默认 `120` |
| 学习率 | JSON `training.learning_rate`，默认 `0.0003`；预热加余弦衰减 | `--lr`，默认 `0.0002`；固定学习率 |
| 批量 | JSON `micro_batch_size=2`、`grad_accum_steps=4` | `--batch-size`，默认 `8`；无可调梯度累积参数 |
| 验证间隔 | JSON `eval_every_tokens=100000` | `--eval-every`，默认 `15` 步 |
| 恢复原任务 | `--resume` 加载原任务 `latest.pt`；预算不得改变 | 不支持；从 `best/` 再微调是新任务、新 AdamW |
| 设备 | `cpu`、`mps`，新任务默认 CPU | `cpu`、`mps`，默认 CPU |
| CPU 线程数 | `--cpu-threads`；新任务未传时沿用 PyTorch 设置，恢复时沿用断点 | `--cpu-threads`，默认 `4` |

两者都没有 `--epochs`。完整参数表、结构配置、暂停/恢复、扩词表与正文回放的命令，见
[训练与微调参数说明](docs/training-parameters.md)。数据格式与清单准备见[训练快速开始](docs/training-data-quickstart.md)。

### 1 · 准备你有权使用的正文

公开仓库不包含 `data/raw.jsonl`。自行准备 UTF-8 JSONL，每行一个对象：

```json
{"id":"demo-001","group":"original-001","source":"self-authored-example","license":"仅用于格式演示，请替换为实际许可","text":"清晨，我打开窗户，听见院子里传来鸟鸣。"}
```

以上只是**格式示例**，不是正式授权凭据。至少需要 **3 个独立关联组**；同源章节、转载、
改版和已知近重复应归入同组。脚本会精确去重，但不自动识别所有近重复，也不替代权利审核。

```bash
# 开发者：Jan。输出目录须尚不存在；词表仅从训练切分拟合。
python prepare_data.py --input data/raw.jsonl \
  --output output/my-corpus --vocab-size 4096 --seed 42
```

### 2 · 从零开始一次开发训练

```bash
# 开发者：Jan。这是开发实验，不是绕过正式语料门槛的发布流程。
python pretrain.py --config configs/small-zh-v1.json \
  --data output/my-corpus --output output/my-pretrain \
  --target-tokens 120000 --device cpu --cpu-threads 4
```

输出包括 `run.json`、`metrics.jsonl`、恢复断点 `latest.pt`，以及训练后验证选出的 `best/`。
完整预算、分段暂停和断点恢复的含义见[开发指南](docs/development-guide.md#训练任务与断点)。

### 3 · 加载导出模型，离线生成

```bash
# 开发者：Jan。正文续写默认输出“提示 + 续写”。
python infer.py --model output/my-pretrain/best \
  --prompt '清晨，窗外起了风。' --max-new-tokens 48 --cpu-threads 4

# 开发者：Jan。仅适合已做相同模板问答微调的模型；自动加模板，默认只打印答案。
python infer.py --model output/my-sft/best \
  --question '你是谁？' --max-new-tokens 24 --cpu-threads 4
```

第二条命令需要先自行完成问答 SFT；`output/my-sft/best` **不随仓库提供**。
`--question` 只是格式包装，不会让纯正文模型自动获得问答能力。

| 推理选项 | 行为 |
| :--- | :--- |
| `--prompt` | 原样续写；空字符串从 BOS 开始，不自动加角色标记 |
| `--question` | 非空单行问题，包装为 `用户：{问题}\n助手：`；不保留多轮历史 |
| `--continuation-only` / `--json` | 仅输出新增文本，或输出包含 token ID 与状态的 JSON；二者互斥 |
| `--sample --seed 42` | 开启带种子的采样；默认不采样，使用贪心解码 |
| `--device cpu` / `--device mps` | 默认 CPU；MPS 路径为兼容性关闭 KV 缓存，每步重算前缀 |

`--prompt` 与 `--question` 必须且只能选一个。BOS、模板及新增 token 都计入上下文预算；
超长输入报错，不自动截断；生成 EOS 即停止。

### 4 · 对照基线评估

```bash
# 开发者：Jan。默认使用验证集；报告写入新文件，不覆盖旧记录。
python evaluate.py --model output/my-pretrain/best --data output/my-corpus \
  --split val --run output/my-pretrain/run.json \
  --report output/my-pretrain/evaluation-val.json --cpu-threads 4
```

评估使用同词表、同窗口及相同有效目标，与**仅在训练集拟合的加一平滑字符频率基线**比较。
NLL/PPL 下降不等于对话可用；正式测试与模型发布另有[验收流程](docs/formal-release.md)。

### 手动传参与训练预算

**正文训练参数分两处传：命令行控制任务，JSON 控制模型与优化设置。**
以下示例适用于本仓库的 CPU 路径。可运行 `python pretrain.py --help` 核对可用选项。
新建训练、从导出继续学习、断点恢复是三种不同用法。

#### A · 哪些参数放命令行，哪些写 JSON？

| 位置 | 参数 | 用途 |
| :--- | :--- | :--- |
| 命令行 | `--config` | 新任务使用的 JSON 配置文件 |
| 命令行 | `--data`、`--output` | 处理后的数据目录、尚不存在的新输出目录 |
| 命令行 | `--target-tokens` | 整个新任务的有效预测目标预算 |
| 命令行 | `--device`、`--cpu-threads` | 设备与 CPU 线程数 |
| 命令行 | `--init-model` | 从兼容的模型导出初始化新任务 |
| 命令行 | `--resume`、`--pause-at-tokens` | 恢复原任务、指定累计暂停点 |
| JSON `model` | `hidden_size`、`num_hidden_layers` 等 | 网络宽度、层数、注意力头和上下文长度 |
| JSON `training` | `learning_rate`、`micro_batch_size`、`grad_accum_steps` 等 | 学习率、批量、累积、验证和日志间隔 |

**不要给 `pretrain.py` 传 `--lr`、`--batch-size` 或 `--epochs`，它没有这些选项。**
`sft.py` 则通过 `--lr`、`--batch-size`、`--steps` 设置问答微调，不读取这里的 `training` 配置。

#### B · 准备一份独立配置

从 [`configs/mini.json`](configs/mini.json) 另存为 `configs/my-pretrain.json`，按需修改。
本地 JSON 默认不提交。`vocab_size`、PAD/EOS ID 由数据词表确定。
内存不足时先减小 `micro_batch_size`，需要保持近似有效批量时可增加 `grad_accum_steps`。
完整 JSON 字段、训练选项和限制见[参数说明](docs/training-parameters.md)。

#### C · 训练轮数怎样换算？

下面复用快速开始生成的正文数据，从新权重训练约三轮，不改变已有任务。请在同一终端运行：

```bash
# 开发者：Jan。根据本次切分的真实清单计算目标预算，不写死语料规模。
DATA="$RUN/data/text"
TOKENS_PER_EPOCH=$(python -c \
  'import json, sys; from pathlib import Path; print(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["splits"]["train"]["target_tokens"])' \
  "$DATA/manifest.json")
python pretrain.py --config configs/mini.json --data "$DATA" \
  --output "$RUN/three-epochs" --target-tokens "$((TOKENS_PER_EPOCH * 3))" \
  --device cpu --cpu-threads 2
```

计数包括正文字符和 EOS，不包括 BOS/PAD；训练在完整梯度累积步骤结束时停止，可能略超预算。
若计划三轮、先暂停在一轮，在新任务命令中额外加入 `--pause-at-tokens "$TOKENS_PER_EPOCH"`。

#### D · 从已有模型继续学习或断点恢复

- **继续训练**：用 `--init-model` 指向可信的兼容导出，提供新预算和新输出目录。
  这将开启新任务和新 AdamW。模型结构、词表大小和完整字符 ID 必须匹配。
- **恢复原任务**：确认原进程已停止，保留原源码、原数据和原 Python/PyTorch 环境。
  `--resume` 接受原训练目录或其中的 `latest.pt`，详见[分段恢复示例](docs/development-guide.md#训练任务与断点)。
- 恢复权重、AdamW、采样顺序、随机状态与计数；设备和 CPU 线程数不传时沿用断点记录。
- **不要同时传 `--config`、`--output` 或 `--init-model`，也不能改变原来的总预算。**
- 已完成一轮预算的任务不会因恢复而自动变成三轮；想再训练，应从导出开启新任务。
- 断点在初始状态、验证点和计划停止点保存，不是每一步保存；意外中断可能丢失最近尚未保存的进度。
- `best/` 是推理导出，不能替代 `latest.pt` 恢复原优化器；仅修改参与校验的源码注释也可能导致恢复校验失败。

## 核心代码导航

| 模块 | 文件 |
| :--- | :--- |
| 架构与前向计算 | [`config.py`](config.py) · [`model.py`](model.py) |
| 分词与训练样本 | [`tokenizer.py`](tokenizer.py) · [`dataset.py`](dataset.py) · [`prepare_data.py`](prepare_data.py) |
| 训练与适配器 | [`pretrain.py`](pretrain.py) · [`sft.py`](sft.py) · [`lora.py`](lora.py) · [`train.py`](train.py) |
| 推理与评估 | [`generate.py`](generate.py) · [`infer.py`](infer.py) · [`evaluate.py`](evaluate.py) |
| 词表扩展与问答准备 | [`expand_vocab.py`](expand_vocab.py) · [`qa_data.py`](qa_data.py) · [`make_demo_data.py`](make_demo_data.py) |
| 公开源码清单与导出 | [`export_source.py`](export_source.py) · [发布前检查](docs/open-source.md) |
| 正式语料与发布检查 | [`formal_batch_preflight.py`](formal_batch_preflight.py) · [`formal_corpus.py`](formal_corpus.py) · [`formal_release.py`](formal_release.py) · [`release_audit.py`](release_audit.py) |
| 回归与结构检查 | [`tests/`](tests/) · [`smoke_test.py`](smoke_test.py) |

## 实验边界

本仓库用于验证训练和推理流程。小样例上的损失下降不代表模型具备泛化能力，
继续训练也可能损害已学能力。正式模型需另行完成语料审核、独立盲评和发布验收。

> **维护提示：仅改注释也会改变源码 SHA-256。** 本项目的训练断点校验源码字节，
> 旧任务应使用原始源码和原运行环境恢复；不要修改断点内的哈希来绕过检查。

## 文档导航

| 文档 | 适合什么时候阅读 |
| :--- | :--- |
| [数据格式与训练快速开始](docs/training-data-quickstart.md) | 正文/问答 JSONL 格式、训练/微调最短实操、自有 QA 清单生成 |
| [训练与微调参数说明](docs/training-parameters.md) | 全部 CLI 与 JSON 参数、默认值、模型结构、预算/轮次换算及分步命令 |
| [开发指南](docs/development-guide.md) | 数据格式、有效目标、暂停/恢复、继续预训练、扩词表和问答 SFT |
| [正式语料接收](docs/formal-corpus-intake.md) | 授权、隐私、分组、冻结指纹与正式试训门槛 |
| [验收与离线发布](docs/formal-release.md) | 候选冻结、独立盲评、泄漏复核与交付包 |
| [GitHub 开源清单](docs/open-source.md) | 源码公开范围、提交前审查及人工发布步骤 |
| [贡献指南](CONTRIBUTING.md) / [安全说明](SECURITY.md) | 提交改进、报告问题或安全风险 |

## 参与贡献

欢迎改进注释、测试、文档与实现。函数级说明保留**开发者：Jan**，关键计算解释其目的、形状和边界；
提交逻辑修改时请补充回归测试，并先阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。
请勿提交私人会话、训练正文、授权凭据、盲题、密钥或未经审核的权重。

## 许可证与公开范围

**Copyright © 2026 octopuses · 开发者：Jan · [MIT License](LICENSE)**

MIT 适用于本项目原创软件和配套文档，允许商业使用、修改和再分发，须保留版权及许可声明；
软件按“原样”提供，不作保证。第三方依赖、数据及权重不因同处工作区而自动获得 MIT 授权，
详见 [NOTICE.md](NOTICE.md)。

`data/`、`dataset*/`、`output/`、模型权重和私人凭据默认不提交。准备公开源码时，
请按[开源清单](docs/open-source.md)导出独立目录，不要打包整个工作区。

---

<div align="center">
<sub>让实现可读，让实验可追溯，让结论与证据匹配。</sub>
</div>
