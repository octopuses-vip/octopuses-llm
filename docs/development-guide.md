# 开发指南

[← 返回 README](../README.md) · [数据格式与训练快速开始](training-data-quickstart.md) · [训练与微调参数](training-parameters.md) · [正式语料接收](formal-corpus-intake.md)

开发者：Jan

本页面向本地开发实验。公开源码不附带训练数据、模型权重或历史报告。
所有输入都应由使用者确认权利和隐私；开发示例不能代替正式语料接收、盲评或发布审批。

首次准备数据或希望直接跑通一次训练与微调，请先阅读[数据格式与训练快速开始](training-data-quickstart.md)。
该文包含两类 JSONL 示例、QA 清单生成及使用 `make_demo_data.py` 的完整命令；本文继续说明训练约定和边界。
查找 CLI、JSON 超参数默认值和调参示例，请阅读[训练与微调参数说明](training-parameters.md)。

## 选择入口

| 目标 | 入口 | 是否承接旧优化器 |
| :--- | :--- | :--- |
| 检查结构与保存加载 | `smoke_test.py` | 不训练 |
| 查看随机数据 LoRA 演示 | `train.py` | 否，仅内存中 5 步演示 |
| 从零做正文预训练 | `pretrain.py --config ...` | 否，新建 AdamW |
| 从兼容导出做正文继续预训练 | `pretrain.py --init-model ...` | 否，新任务、新建 AdamW |
| 恢复原预训练任务 | `pretrain.py --resume ...` | 是，连同采样、RNG 与计数恢复 |
| 从导出做答案监督微调 | `sft.py --model ...` | 否，新建 AdamW；不保存可恢复优化器断点 |
| 离线续写或单轮问答 | `infer.py` | 不训练 |
| 与字符频率基线比较 | `evaluate.py` | 不训练 |

`SkeletonModel(...)` 仅随机初始化；`from_pretrained` 或推理加载器才会读取已有权重。
不要把模型构造、权重加载、断点恢复当成同一件事。

## 环境与检查

在独立环境、项目根目录下运行：

```bash
# 开发者：Jan。安装依赖并检查公开源码，不需要私有数据。
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python smoke_test.py
```

本地验证环境为 Python 3.12.11 / PyTorch 2.2.2。依赖文件的 `torch>=2.0`
不是完整兼容性承诺。训练/推理 CLI 支持 CPU 与可用的 MPS，默认 CPU；
精确恢复一致性以 CPU 测试为准，MPS 不承诺逐位一致。

## 正文数据管线

### 输入与分组

原始输入是 UTF-8 JSONL，每行一篇，包含以下字符串字段：

| 字段 | 含义 |
| :--- | :--- |
| `id` | 唯一文档 ID |
| `group` | 关联文档组；同源章节、改版、转载、已知近重复归同组 |
| `source` | 来源说明或可定位的登记信息 |
| `license` | 实际许可说明；非空字符串本身不证明授权 |
| `text` | 正文 |

```bash
# 开发者：Jan。input 是自行准备且有权使用的本地文件，output 须不存在。
python prepare_data.py --input data/raw.jsonl \
  --output output/processed-demo --vocab-size 4096 --seed 42
```

流程是：**NFC 与空白清洗 → 精确去重并合并关联组 → 按组切分 → 仅训练集拟合词表 → 写清单**。
至少需要三个独立组，目标比例约为 90/5/5；这不是文档数或字符数的严格配额。
不会自动识别所有近重复，不能靠随机切分消除同源泄漏。

### 输出与目标数

| 输出 | 用途 |
| :--- | :--- |
| `train.jsonl` / `val.jsonl` / `test.jsonl` | 分组后的独立切分 |
| `tokenizer.json` | 仅训练集拟合的字符词表，大小不超过指定上限 |
| `manifest.json` | 版本、清洗/切分规则、来源、计数、UNK 与文件 SHA-256 |

每篇文档独立编码并添加 BOS/EOS；长文档的相邻窗口重叠一个上下文 token，
不跨文档拼接，也不重复计算同一个相邻预测目标。

- 批次右侧补齐到批内最长样本；PAD 的注意力掩码为 0，标签为 `-100`。
- `labels` 不预移位；损失函数将 logits 与标签错开一次。
- 有效目标是正文字符及每篇一个 EOS，不计 BOS 和 PAD。
- UNK 比例的分母是正文字符，不用 EOS 稀释。
- 训练/验证缺字不能通过偷读测试集来补表；按实际训练词表处理并报告 UNK。

## 训练任务与断点

### 从零训练与分段暂停

```bash
# 开发者：Jan。总预算 12 万有效目标；本次约 6 万时停在完整优化步之后。
python pretrain.py --config configs/small-zh-v1.json \
  --data output/processed-demo --output output/pretrain-demo-repro \
  --target-tokens 120000 --pause-at-tokens 60000 --device cpu --cpu-threads 4

# 开发者：Jan。恢复同一任务，不指定新配置、新输出或初始化权重。
python pretrain.py --resume output/pretrain-demo-repro/latest.pt \
  --data output/processed-demo
```

`--target-tokens` 决定整个学习率调度预算，恢复时不能改变。
`--pause-at-tokens` 只决定这次的累计停止点；更新组不会为凑整而拆开，实际计数可能略超预算。
梯度累积按整个累积组的有效目标总数归一化，每组只裁剪和更新一次，
不是把不同长度微批次的平均损失简单再平均。

| 训练产物 | 内容 |
| :--- | :--- |
| `latest.pt` | 完整状态：模型、AdamW、进度、历史最佳权重、采样器与 RNG；用于恢复，不用于发布 |
| `best/` | 最佳推理导出：`config.json`、`tokenizer.json`、`model.pt`，附选模记录 |
| `metrics.jsonl` | 训练与验证指标 |
| `run.json` | 配置、预算、环境、数据及代码指纹 |

从零训练在训练后验证时生成最佳导出；继续预训练会将零步源权重也纳入候选。
训练不读取测试文本。`best/` 不是完整训练断点，不能拿它恢复原 AdamW 状态。

### 源码注释与旧断点

**恢复校验的是源码字节 SHA-256，不是 AST。** 即使只加注释、行为不变，
修改 `pretrain.py` 等参与指纹校验的文件也会使旧断点与当前源码不匹配。

- 恢复旧任务应使用它原来的源码、数据和运行环境。
- 为每次训练保留源码版本，恢复前对照对应 `run.json` 核实指纹。
- 不修改断点或训练记录内的哈希来“修复”不匹配。
- 从可信导出开启新任务属于继续训练新实验，不是旧断点的精确恢复。

### 从导出继续预训练

```bash
# 开发者：Jan。示例路径需要替换为相互兼容的导出、数据和训练配置。
python pretrain.py --config configs/small-zh-v1.json \
  --init-model output/source-model \
  --data output/compatible-corpus --output output/continued-run \
  --target-tokens 120000 --device cpu --cpu-threads 4
```

全部模型配置、词表大小、字符 ID 顺序及特殊标记必须匹配。
同样大小的两个词表不一定兼容。新任务使用新 AdamW，记录来源导出指纹，
后续只能用这个新任务自身的 `latest.pt` 恢复。

## 扩词表与问答微调

### 只追加训练集缺字

先准备并划分数据；`expand_vocab.py` 只扫描 `--data` 下的 `train.jsonl`：

```bash
# 开发者：Jan。先只看计划；QA 模式使用训练时相同的角色模板。
python expand_vocab.py --model output/source-model \
  --data output/qa-splits --format qa --dry-run

# 开发者：Jan。另存扩展导出，不修改源模型。
python expand_vocab.py --model output/source-model \
  --data output/qa-splits --format qa --output output/expanded-model
```

正文数据使用 `--format text`。默认追加全部缺字；可用 `--max-new-chars` 限额，
按频次、同频按 Unicode 码点选择。旧字符 ID、旧嵌入行、旧输出头行及其他权重保留；
新增行随机初始化，默认 `--seed 42`。

`--dry-run` 不加载权重或写文件。扩表不是训练，不会更新数据目录的 `manifest.json`，
也不是更改网络层数的迁移工具。正文继续预训练的数据清单和词表仍须严格兼容，
不能简单把任意处理后的数据与扩展导出拼在一起使用。

### 答案监督与正文回放

先按[快速开始](training-data-quickstart.md)准备 `output/qa-splits` 的三个问答切分和清单，
用上一节命令生成 `output/expanded-model`。回放语料的旧字符 ID 须与该模型兼容。

```bash
# 开发者：Jan。全参数 SFT；可选回放已处理的旧开发正文，输出目录须不存在。
python sft.py --model output/expanded-model \
  --data output/qa-splits --replay-data output/processed-demo \
  --output output/qa-run --cpu-threads 4
```

扩表、训练、推理共用 `qa_prompt`：`用户：{query}\n助手：{response}`。
提示部分仍作为可见上下文，只有答案与 EOS 参与 QA 损失；可选正文回放按有效目标数一同归一化。
训练读取训练/验证切分，不读取测试题；按训练后的 QA 验证 NLL 保存最佳导出，
零步分数仅作对照，不参与 `sft.py` 最佳更新选择。
本入口不保存可恢复优化器断点，续调意味着从某次导出开启新任务。

## 离线生成与评估

推理只需 `config.json`、`tokenizer.json`、`model.pt`。请仅加载可信权重，
不要把不受信任的二进制断点当作安全文本文件。

```bash
# 开发者：Jan。固定种子采样；默认去掉 --sample 即为贪心。
python infer.py --model output/source-model --prompt '清晨，窗外起了风。' \
  --sample --seed 42 --max-new-tokens 48 --continuation-only --cpu-threads 4

# 开发者：Jan。查看实际模板、生成 ID、UNK、EOS 与缓存开关。
python infer.py --model output/qa-run/best \
  --question '你是谁？' --max-new-tokens 24 --json --cpu-threads 4
```

`--question` 拒绝空白和换行，不清理非空问题原文，不保存聊天历史。
它与 `--prompt` 互斥；问答模式默认只输出新增答案。
`--json` 中的 `prompt`、`prompt_tokens`、`prompt_unk_count` 包含实际模板。
自动模板不会修改权重或提高模型能力。

CPU 默认使用 KV 缓存。本机旧版 PyTorch 上观察到 MPS 缓存与全量前向偏差，
因此当前 MPS 推理每步重算前缀。种子只支持同设备、同环境的复现约定，不保证跨平台逐位一致。

```bash
# 开发者：Jan。验证集对照；报告父目录须存在，文件须不存在。
python evaluate.py --model output/pretrain-demo-repro/best --data output/processed-demo \
  --split val --run output/pretrain-demo-repro/run.json \
  --report output/pretrain-demo-repro/evaluation-val.json --cpu-threads 4
```

双方使用相同词表、窗口与有效目标；基线只由训练集的字符/EOS 频率加一平滑拟合。
`--run` 可选，用于核对训练记录的数据版本与架构；报告包含 NLL、PPL、UNK、目标数与指纹。
正式候选冻结后才使用 `--split test`，不能反复用测试得分挑模型。
测试 NLL 门槛只是[正式发布流程](formal-release.md)中的一项，不代表自动允许发布。

## 源码阅读建议

1. `tokenizer.py` / `dataset.py`：看字符映射、文档窗口与监督位置。
2. `config.py` / `model.py`：看维度约束、RoPE、紧凑 KV 缓存和因果掩码。
3. `train.py` / `pretrain.py`：看一次损失位移、有效目标归一化及可恢复状态。
4. `sft.py` / `infer.py`：看答案掩码、回放以及共享问答模板。
5. `tests/`：结合测试中的边界输入与断言说明核对行为。

所有函数保留函数级说明和开发者 Jan 标记；关键行注释解释目的、张量形状与边界。
注释不代替实际测试，也不扩大代码本来提供的校验范围。
