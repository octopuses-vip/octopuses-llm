# 训练与微调参数说明

[← 返回 README](../README.md) · [数据格式与训练快速开始](training-data-quickstart.md) · [开发指南](development-guide.md)

开发者：Jan

本文按当前 [`pretrain.py`](../pretrain.py)、[`sft.py`](../sft.py) 和
[`config.py`](../config.py) 说明参数、默认值和使用方式。
**正文训练的超参数主要写在 JSON 配置里；问答微调的超参数直接通过命令行设置。**
所有命令从项目根目录运行。示例用于开发和流程验证，不代表推荐的正式训练预算或模型质量。

## 1. 先选对入口

| 目标 | 入口 | 更新范围 | 是否继承旧优化器 |
| :--- | :--- | :--- | :--- |
| 从零学习正文 | `pretrain.py --config ...` | 全参数 | 否，随机初始化、新建 AdamW |
| 从已有模型继续学习正文 | `pretrain.py --init-model ...` | 全参数 | 否，从导出开启新任务 |
| 恢复暂停的正文训练 | `pretrain.py --resume ...` | 全参数 | 是，恢复原任务状态 |
| 用单轮问答数据微调 | `sft.py --model ...` | 全参数 | 否，从导出开启新任务 |
| 查看 LoRA 原理演示 | `train.py` | 优化器只更新 LoRA 参数 | 否，内置随机数据演示 |

**实际问答微调入口是 `sft.py`，不是 `train.py`。** `train.py` 不加载已有模型或真实训练集，
只运行内置随机数据的五步演示，不自动保存模型。当前两个实际训练入口都不是 LoRA 训练器。

## 2. 正文训练的命令行参数

以下参数传给 `pretrain.py`：

| 参数 | 默认值／要求 | 作用与用法 |
| :--- | :--- | :--- |
| `--config` | 新任务必填 | 包含 `model` 和可选 `training` 对象的 JSON，例如 `configs/mini.json` |
| `--data` | 始终必填 | 处理后的正文数据目录，不是原始 JSONL 文件 |
| `--output` | 新任务必填 | 新任务输出目录，必须不存在 |
| `--target-tokens` | 新任务必填，正整数 | 整个任务累计有效预测目标预算，也决定完整学习率调度 |
| `--init-model` | 默认不设置 | 从模型导出目录加载权重；仍须提供新任务的配置、数据、输出和预算 |
| `--resume` | 默认不设置 | 原任务目录或其 `latest.pt`；恢复权重、AdamW、采样、RNG 和计数 |
| `--pause-at-tokens` | 默认不提前暂停 | 达到该累计有效目标数后，在完整优化步结束时暂停 |
| `--device` | 新任务默认 `cpu` | 只支持 `cpu`、`mps`；恢复时默认沿用断点设备 |
| `--cpu-threads` | 新任务沿用 PyTorch 当前设置 | 正整数；恢复时默认沿用断点记录的线程数 |
| `-h` / `--help` | — | 查看命令帮助，不启动训练 |

有效预测目标是**正文字符及每篇的 EOS**，不计 BOS 和 PAD；本项目使用字符级分词器。
长文按上下文窗口切分，不跨文档拼接。预算不是原始文件字节数，也不是数据条数。

### 暂停与恢复的限制

- `--pause-at-tokens` 必须大于已训练量、小于 `--target-tokens`，不是“本次额外再训练多少”。
- 每次更新使用完整梯度累积组，实际停止量可能略超过暂停点或总预算。
- `--resume` 不能同时使用 `--config`、`--output`、`--init-model`。
- 恢复时不得改变原来的 `--target-tokens`；重复传入时只能与原预算相同。
- 恢复严格核对源码、数据、设备、CPU 线程数及 Python/PyTorch 版本。MPS 不承诺逐位一致。
- 已完成总预算的任务不会因为 `--resume` 自动延长；需要新任务时使用 `--init-model`。
- `best/` 是推理导出，不包含旧优化器；不能代替 `latest.pt` 恢复原任务。

## 3. 正文训练的 JSON 超参数

这些字段写在配置文件的 **`training` 对象**里，不是 `pretrain.py` 的命令行选项。
未填写字段使用下表默认值；恢复原任务时沿用断点中的完整设置。

| 字段 | 未配置时的默认值 | 作用 |
| :--- | :--- | :--- |
| `seed` | `42` | 模型初始化与训练采样等随机种子 |
| `micro_batch_size` | `2` | 每个微批次包含的训练窗口数 |
| `grad_accum_steps` | `4` | 累积多少个微批次后更新一次参数 |
| `learning_rate` | `0.0003` | 学习率峰值 |
| `min_lr_ratio` | `0.1` | 最低学习率与峰值的比例 |
| `warmup_ratio` | `0.03` | 总有效目标预算中用于线性预热的比例 |
| `weight_decay` | `0.01` | AdamW 权重衰减 |
| `grad_clip` | `1.0` | 梯度整体范数裁剪阈值 |
| `eval_every_tokens` | `100000` | 每跨过该有效目标间隔，执行一次验证 |
| `log_every_steps` | `100` | 常规训练日志的优化步间隔；验证及停止点也会记录 |

数值限制：批量、累积次数、验证和日志间隔须为正整数；`seed` 为 `[0, 2**63)` 内整数；
学习率和梯度裁剪须为有限正数；权重衰减非负；`min_lr_ratio` 在 `[0, 1]` 内，
`warmup_ratio` 在 `[0, 1)` 内。未知的 `training` 字段会被拒绝，不会默默忽略。

### 3.1 批量与学习率怎么理解

默认设置下，一次参数更新通常处理：

```text
micro_batch_size × grad_accum_steps = 2 × 4 = 8 个窗口
```

轮末保留不足整批的样本，所以不保证每次恰好 8 个窗口。不同窗口长度也不一定相同。
损失按整个累积组的**有效预测目标总数**归一化，而不是简单平均各微批的平均损失。

学习率按本步完成后的累计有效目标计数调度：

```text
线性预热 → 余弦衰减 → learning_rate × min_lr_ratio
```

`warmup_ratio=0` 表示不预热。完整更新可能越过预热点或预算，因此日志中不一定恰好出现峰值。
恢复原任务不会重复预热。

### 3.2 完整配置示例

可将以下内容保存为新的配置文件，例如 `configs/my-pretrain.json`，再替换命令里的 `--config`。
这是 mini 架构加上全部训练默认值，JSON 不支持注释；`developer` 是顶层说明字段，不放入 `training`。

```json
{
  "developer": "Jan",
  "model": {
    "hidden_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 352,
    "max_position_embeddings": 256
  },
  "training": {
    "seed": 42,
    "micro_batch_size": 2,
    "grad_accum_steps": 4,
    "learning_rate": 0.0003,
    "min_lr_ratio": 0.1,
    "warmup_ratio": 0.03,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "eval_every_tokens": 100000,
    "log_every_steps": 100
  }
}
```

### 3.3 模型结构字段

这些字段写在 **`model` 对象**里。下表是 `SkeletonConfig` 类默认值，
**实际运行以所选配置文件及数据词表为准**，不是所有任务都使用下表尺寸。

| 字段 | 类默认值 | 作用 |
| :--- | :--- | :--- |
| `vocab_size` | `32000` | 词表大小；正文训练时由数据词表确定 |
| `hidden_size` | `512` | 隐藏层宽度 |
| `num_hidden_layers` | `8` | Transformer 层数 |
| `num_attention_heads` | `8` | 查询注意力头数 |
| `num_key_value_heads` | `2` | GQA 的 KV 头数 |
| `intermediate_size` | `1376` | 前馈网络中间维度 |
| `max_position_embeddings` | `2048` | 上下文窗口长度，包含边界标记 |
| `rope_theta` | `10000.0` | RoPE 频率基数 |
| `rms_norm_eps` | `0.000001` | RMSNorm 数值稳定项 |
| `attention_dropout` | `0.0` | 注意力 dropout |
| `tie_word_embeddings` | `true` | 是否共享输入嵌入和输出投影权重 |
| `pad_token_id` | `0` | PAD ID；正文训练时由数据词表确定 |
| `eos_token_id` | `2` | EOS ID；正文训练时由数据词表确定 |
| `arch_name` | `"SkeletonForCausalLM"` | 序列化保存的架构名称 |

- `vocab_size`、`pad_token_id`、`eos_token_id` 若显式填写，必须与数据词表一致。
- 层数和各维度须为正整数；上下文至少为 2；`attention_dropout` 在 `[0, 1)` 内。
- `hidden_size` 须能被查询头数整除；查询头数须能被 KV 头数整除；RoPE 单头维度须为偶数。
- 从已有导出继续训练时，全部模型配置及完整字符 ID 必须匹配，不能仅修改尺寸来迁移权重。
- SFT 从 `--model` 读取架构，没有独立的 `--config` 参数。

仓库内可用于从零训练的两个配置：

| 配置 | 隐藏维度 | 层数 | 查询头 / KV 头 | FFN 维度 | 上下文 |
| :--- | ---: | ---: | :---: | ---: | ---: |
| [`configs/mini.json`](../configs/mini.json) | 128 | 4 | 4 / 2 | 352 | 256 |
| [`configs/small-zh-v1.json`](../configs/small-zh-v1.json) | 256 | 6 | 8 / 2 | 704 | 256 |

## 4. 问答微调的命令行参数

`sft.py` 是**全参数、单轮问答、仅监督答案及 EOS 的 SFT**，不是 LoRA。
其参数直接放在命令行，不读取预训练配置中的 `training` 设置。

| 参数 | 默认值／要求 | 作用与用法 |
| :--- | :--- | :--- |
| `--model` | 必填 | 可信模型导出目录，包含 `config.json`、`tokenizer.json`、`model.pt` |
| `--data` | 必填 | 已划分并带 `manifest.json` 的问答数据目录 |
| `--output` | 必填 | 新输出目录，必须不存在；不覆盖源模型 |
| `--replay-data` | 默认不设置 | 可选的旧正文处理后目录；只用训练切分回放，另读验证切分监控 |
| `--steps` | `120` | 优化器更新总次数 |
| `--batch-size` | `8` | 每步问答样本数，轮末允许短批 |
| `--lr` | `0.0002` | 固定学习率 |
| `--eval-every` | `15` | 每多少步验证一次，最后一步也验证 |
| `--seed` | `42` | 随机种子，范围为 `[0, 2**63)` |
| `--device` | `cpu` | 只支持 `cpu`、`mps` |
| `--cpu-threads` | `4` | CPU 线程数，须为正整数 |
| `-h` / `--help` | — | 查看帮助，不启动训练 |

`--steps`、`--batch-size`、`--eval-every` 须为正整数；`--lr` 须为有限正数。

### 4.1 当前固定行为

以下行为写在实现中，**没有对应的 CLI 调节开关**：

- 新建 AdamW，`weight_decay=0.01`，`grad_clip=1.0`。
- 全模型参数参与更新，不冻结骨干。
- 没有预训练那套可调梯度累积参数，也没有预热和余弦学习率调度。
- **不保存可恢复的优化器断点，没有 `--resume`。**
- 按训练后的问答验证 NLL 选择 `best/`；初始零步只作对照，不参与最佳模型选择。
- 验证的 QA 批量固定为 8，正文验证批量固定为 4；`--batch-size` 只设置问答训练批量。
- 训练器读取训练与验证切分，不读取测试题。

### 4.2 正文回放

设置 `--replay-data` 后，每步额外混入一个旧正文训练窗口。
问答和正文按有效目标总数共同归一化，**不是固定 50% / 50% 权重**。
正文验证损失单独记录，不参与问答最佳模型选择。

回放词表的旧字符 ID 必须与当前模型兼容；“正文模型 → 保留旧 ID 的追加扩表 → SFT”
满足这一来源关系。不能重新拟合另一份词表后按相同大小假定兼容。

## 5. 两类数据要求

### 正文数据

原始 JSONL 每行一篇，字段为 `id`、`group`、`source`、`license`、`text`：

```json
{"id":"doc-001","group":"story-001","source":"自写示例","license":"格式演示，请替换为真实许可","text":"清晨，他打开窗户，开始整理今天的计划。"}
```

先使用 `prepare_data.py` 清洗、按组划分、拟合训练词表和生成清单，再将处理后目录传给 `--data`。
目录通常包含 `train.jsonl`、`val.jsonl`、`test.jsonl`、`tokenizer.json`、`manifest.json`。
一个示例对象不是足够的训练集；至少需要三个独立组才能运行该数据准备流程。

### 问答数据

每行一个单轮问答：

```json
{"query":"你是谁？","response":"我是一个用于本地实验的语言模型。","group":"identity"}
```

`--data` 指向已划分且具有真实哈希清单的目录，不是单个 JSONL 文件。
训练器至少读取 `train.jsonl`、`val.jsonl` 和 `manifest.json`；完整版本还应保留独立 `test.jsonl`。
普通 QA 目录不必另带分词器，实际使用 `--model` 中的词表。

内部自动拼接：

```text
BOS + 用户：问题 + 换行 + 助手： + 答案 + EOS
      └──── 可见上下文，不计损失 ────┘  └─ 计入损失 ─┘
```

- 问题和答案必须为非空单行，不要手工添加角色模板。
- 模板、BOS、问题、答案、EOS 的总长度不能超过模型上下文；超长报错，不自动截断。
- 所有训练字符及模板必须被词表覆盖；训练和验证答案都不能含未知字符。
- 验证问题可出现 UNK，但应报告其影响；不能读取验证或测试内容来补词表。
- 同一问题的改写须归同组，不可跨训练／验证切分；规范化后的重复问题会被拒绝。

清单格式、数据准备和自有 QA 示例见[数据格式与训练快速开始](training-data-quickstart.md)。

## 6. 完整命令示例

### 6.1 设置环境与独立输出目录

在同一 Bash 终端依次执行。先用仓库里的合成示例生成临时正文和问答数据，
或按[快速开始](training-data-quickstart.md)准备自己的数据并替换路径。
示例只验证流程，不应作为正式训练方案。

```bash
# 开发者：Jan。使用已激活且可导入 torch 的 Python 环境。
PYTHON=python

# 开发者：Jan。独立输出根目录；若仍重名，换名而非删除已有实验。
RUN="output/parameter-demo-$(date +%Y%m%d-%H%M%S)"
"$PYTHON" make_demo_data.py --output "$RUN/data"
```

### 6.2 从零训练正文

```bash
# 开发者：Jan。预算是有效预测目标数，不是文件字节数。
"$PYTHON" pretrain.py \
  --config configs/mini.json \
  --data "$RUN/data/text" \
  --output "$RUN/pretrain" \
  --target-tokens 1024 \
  --device cpu --cpu-threads 2
```

使用 `configs/mini.json` 的 128 隐藏维度、4 层、256 上下文；完整更新可能使实际计数超过 1024。
若需修改学习率、批量或预热，请另存配置并替换 `--config`，不要添加不存在的 `--lr` 等 CLI 选项。

### 6.3 从导出继续学习正文

```bash
# 开发者：Jan。与上一步使用同一兼容数据及架构；新建优化器和预算。
"$PYTHON" pretrain.py \
  --config configs/mini.json \
  --init-model "$RUN/pretrain/best" \
  --data "$RUN/data/text" \
  --output "$RUN/continued" \
  --target-tokens 1024 \
  --device cpu --cpu-threads 2
```

换新语料时，模型配置、词表大小和完整字符 ID 必须匹配，不能简单重新拟合一份词表。
继续预训练将源模型的零步验证结果也纳入最佳候选，更新后没有改善时可以保留源权重。

### 6.4 分段训练并恢复原任务

```bash
# 开发者：Jan。合成示例总预算 2048，本次在累计约 1024 个有效目标时暂停。
"$PYTHON" pretrain.py \
  --config configs/mini.json \
  --data "$RUN/data/text" \
  --output "$RUN/segmented" \
  --target-tokens 2048 --pause-at-tokens 1024 \
  --device cpu --cpu-threads 2

# 开发者：Jan。沿用原配置、预算、优化器、采样和 RNG。
"$PYTHON" pretrain.py \
  --resume "$RUN/segmented/latest.pt" \
  --data "$RUN/data/text"
```

断点在初始状态、验证点和计划停止点保存，不是每一步都保存。
**即使只修改参与校验的源码注释，也可能无法恢复旧断点**；应使用原源码、数据与环境，
不得篡改断点哈希绕过检查。文档修改本身不属于训练源码指纹。

### 6.5 扩充问答所需字符并微调

```bash
# 开发者：Jan。只扫描 QA 训练集；查看缺字，不加载权重、不写文件。
"$PYTHON" expand_vocab.py \
  --model "$RUN/pretrain/best" \
  --data "$RUN/data/qa" \
  --format qa --dry-run

# 开发者：Jan。保留旧字符 ID 和旧权重行，将缺字追加到词表末尾。
"$PYTHON" expand_vocab.py \
  --model "$RUN/pretrain/best" \
  --data "$RUN/data/qa" \
  --format qa --seed 42 \
  --output "$RUN/qa-expanded"

# 开发者：Jan。两步仅验证加载、掩码、训练与导出，不用于判断问答能力。
"$PYTHON" sft.py \
  --model "$RUN/qa-expanded" \
  --data "$RUN/data/qa" \
  --output "$RUN/sft" \
  --steps 2 --batch-size 4 --lr 0.0002 --eval-every 1 \
  --seed 42 --device cpu --cpu-threads 2
```

扩表不是训练；新增权重仍需后续学习。若训练字符已全部覆盖，可以直接使用原模型。
不能为了验证答案缺字而读取留出集补表。

需要正文回放时，使用下面这个**独立的新任务**，而不是覆盖上面的输出：

```bash
# 开发者：Jan。每步混入一个旧正文窗口；正文和 QA 共用有效目标分母。
"$PYTHON" sft.py \
  --model "$RUN/qa-expanded" \
  --data "$RUN/data/qa" \
  --replay-data "$RUN/data/text" \
  --output "$RUN/sft-with-replay" \
  --steps 2 --batch-size 4 --lr 0.0002 --eval-every 1 \
  --seed 42 --device cpu --cpu-threads 2
```

### 6.6 再次微调不是恢复断点

```bash
# 开发者：Jan。从上次最佳导出开启新 SFT，重新建立 AdamW。
"$PYTHON" sft.py \
  --model "$RUN/sft/best" \
  --data "$RUN/data/qa" \
  --output "$RUN/sft-next" \
  --steps 2 --batch-size 4 --lr 0.0002 --eval-every 1 \
  --seed 42 --device cpu --cpu-threads 2
```

### 6.7 查看真实 CLI 帮助

```bash
# 开发者：Jan。只显示帮助，不执行训练；JSON 超参数仍应查看第 3 节。
"$PYTHON" pretrain.py --help
"$PYTHON" sft.py --help
```

## 7. 怎样调整预算、轮次和内存

当前两个实际入口都**没有 `--epochs` 或 `--num_epochs` 参数**。

正文训练按有效预测目标预算控制，近似换算为：

```text
近似训练轮数 = target_tokens / manifest.json 中 splits.train.target_tokens
```

问答微调按优化步控制，完整轮次的换算为：

```text
每轮优化步数 = ceil(训练问答条数 / batch_size)
steps = 希望的完整轮数 × 每轮优化步数
```

例如 48 条训练问答、`batch_size=8`：每轮 6 步；10 轮为 `--steps 60`，20 轮为 `--steps 120`。
正文回放使用独立采样器，不改变上述 QA 轮次计算。

| 需求 | 正文训练 | 问答微调 |
| :--- | :--- | :--- |
| 内存不足 | 先降低 `micro_batch_size` | 先降低 `--batch-size` |
| 降低微批量后保持近似有效批量 | 相应增加 `grad_accum_steps` | 当前无可调梯度累积参数 |
| 训练更久 | 新任务增加 `--target-tokens`；不能扩写原断点预算 | 新任务增加 `--steps` |
| 学习率更小 | 修改配置的 `training.learning_rate` | 减小 `--lr` |
| 验证更频繁 | 减小 `eval_every_tokens` | 减小 `--eval-every` |
| 训练日志更频繁 | 减小 `log_every_steps` | 当前在验证点记录，没有独立日志间隔参数 |

小数据、长训练和过大学习率都可能导致过拟合或能力遗忘，应结合验证集指标判断。
当前没有可配置的自动早停；预训练连续三次验证未改善只提示，不自动结束预算。
不要反复使用测试集选择参数。

## 8. 输出与常见误用

| 产物 | 正文训练 | 问答微调 |
| :--- | :--- | :--- |
| `run.json` | 配置、预算、数据／源码指纹和环境 | 参数、来源模型／数据指纹和环境 |
| `metrics.jsonl` | 训练与验证指标 | 初始对照及训练后验证指标 |
| `best/` | 最佳推理导出；继续预训练可保留零步源权重 | 训练后最佳问答验证 NLL 对应导出 |
| `latest.pt` | 完整恢复断点，包含 AdamW 和采样状态 | 不提供 |
| `summary.json` | 不提供 | 训练完成摘要 |

`best/` 包含 `config.json`、`tokenizer.json`、`model.pt`，并附 `selection.json`。
只加载可信模型或断点；源模型导出与训练断点不是可互换的格式。

常见误用速查：

- 把 `--lr`、`--batch-size` 直接传给 `pretrain.py`：应改 JSON 的 `learning_rate`、`micro_batch_size`。
- 把 `--target-tokens`、`--resume` 或 `--config` 传给 `sft.py`：当前不支持。
- 给两套等大但字符 ID 不同的词表共用权重：不兼容；应保留原映射并按训练集追加扩表。
- 复用已存在的 `--output`：会拒绝；换新目录，不删除旧实验来强行重跑。
- 修改数据后沿用旧清单：会因哈希不符失败，应按完整流程冻结新的数据版本。

进一步阅读：[数据格式与训练快速开始](training-data-quickstart.md) ·
[开发指南：训练任务与断点](development-guide.md#训练任务与断点)。
