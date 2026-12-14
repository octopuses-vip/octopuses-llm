# 训练数据、微调数据与快速开始

[← 返回 README](../README.md) · [训练与微调参数](training-parameters.md) · [开发指南](development-guide.md)

开发者：Jan

本文说明**当前项目实际接受的数据格式**，并演示一次正文预训练和一次问答微调。
所有命令从项目根目录运行；示例是 CPU 小预算流程验证，**不代表训练出了可用的聊天模型**。
全部参数、默认值、模型结构配置与预算/轮次换算见[训练与微调参数说明](training-parameters.md)。

## 1. 先区分两种训练

| 对比项 | 正文预训练 | 问答微调（SFT） |
| :--- | :--- | :--- |
| 目标 | 学习正文的下一字符预测 | 学习看到问题后生成答案 |
| 入口 | `pretrain.py` | `sft.py` |
| 数据内容 | `text` 正文，加来源与分组信息 | `query` 问题、`response` 答案、`group` 关联组 |
| 初始权重 | `--config` 从零；可用 `--init-model` 从兼容导出开始新任务 | `--model` 加载已有导出 |
| 参与损失 | 正文字符及每篇的 EOS | 仅答案字符及 EOS；问题和角色模板不计损失 |
| 运行预算 | `--target-tokens`：累计有效预测目标，不是原始文件大小 | `--steps`：优化器更新次数 |
| 断点 | `latest.pt` 可恢复原任务 | 不保存可恢复的优化器断点；再次微调是新任务 |

当前 `sft.py` 是**全参数单轮问答微调**，不是 LoRA，也不是多轮 `messages` 训练器。
`train.py` 只是随机数据 LoRA 演示，不会读取下文的数据。

## 2. 正文预训练数据格式

### 2.1 原始文件：UTF-8 JSONL

每个非空物理行是一个完整 JSON 对象，不要在外面包数组。以下内容可保存为 `data/my-text.jsonl`：

```jsonl
{"id":"text-001","group":"story-001","source":"self-authored-demo","license":"项目自拟合成示例，仅供流程测试","text":"清晨，小林打开窗户。阳光落在桌上，他开始整理今天的计划。"}
{"id":"text-002","group":"story-002","source":"self-authored-demo","license":"项目自拟合成示例，仅供流程测试","text":"午后，小雨停了。小周走进书房，把读过的书放回书架。"}
{"id":"text-003","group":"story-003","source":"self-authored-demo","license":"项目自拟合成示例，仅供流程测试","text":"傍晚，小陈收好工具。他关上门，沿着安静的小路回家。"}
```

| 字段 | 要求和用途 |
| :--- | :--- |
| `id` | 非空字符串，整个原始文件中唯一 |
| `group` | 非空字符串；同源章节、改写、转载和已知近重复必须归同组 |
| `source` | 非空来源说明，便于追踪；真实数据请填写真实来源 |
| `license` | 非空许可说明；填写文字不等于已获得数据使用权 |
| `text` | 正文字符串；清洗后为空的文档会移除 |

上述 3 条只是最小格式演示。清洗、精确去重和关联合并后须至少有 **3 个独立组**；
这样的小数据无法支撑能力训练。正文允许换行，但须在 JSON 字符串内写成 `\n`，不能直接拆开物理行。
额外元数据不会由 `prepare_data.py` 保留到处理结果中。不要在正文手工写入 BOS/EOS。

### 2.2 准备与输出

```bash
# 开发者：Jan。先激活 Python 环境；这里的 python 必须能导入 torch。
PYTHON=python

# 开发者：Jan。清洗、去重、按组划分，只用训练集拟合词表；输出目录须不存在。
"$PYTHON" prepare_data.py --input data/my-text.jsonl \
  --output output/my-text-processed --vocab-size 2048 --seed 42
```

得到：

```text
output/my-text-processed/
├── train.jsonl
├── val.jsonl
├── test.jsonl
├── tokenizer.json
└── manifest.json
```

- 切分目标约为 **90/5/5 的组数比例**，不保证文档数比例严格一致。
- 清单记录 SHA-256、来源、计数、未知字符比例等；不要修改数据后继续使用旧清单。
- 词表是字符级、仅用训练正文拟合；验证或测试独有字符会记为 UNK，不要读留出集补表。
- `pretrain.py --data` 接收这个**处理后目录**，不直接接收原始 JSONL。
- 正文独立编码为 BOS + 正文 + EOS；长文按上下文窗口切分，不跨文档拼接。
- BOS、补齐 PAD 不作为预测目标；标签不需要手工移位或制作。

## 3. 问答微调数据格式

### 3.1 每条样本

```jsonl
{"query":"请计算2+3，只输出数字。","response":"5","group":"addition-2-3"}
```

| 字段 | 要求和用途 |
| :--- | :--- |
| `query` | 非空、单行字符串，不含回车或换行 |
| `response` | 非空、单行字符串，不含回车或换行 |
| `group` | 非空字符串；同题的不同问法、改写及相关样本归同组 |
| 其他字段 | 可加 `id`、`source`、`license`、`task` 等用于审计，但不会直接作为模型输入 |

内部自动拼接：

```text
BOS + 用户：{query}\n助手： + {response} + EOS
      └──── 可见上下文，不计损失 ────┘  └─ 参与损失 ─┘
```

这里的 `\n` 在实际模板中是一处换行，BOS/EOS 是特殊 token，不是要写入文件的字面字符串。
不要手工给 `query` 加“用户：”或“助手：”；不要改用 `instruction/output`、`prompt/completion`
或 `messages` 字段后直接交给当前入口。

**输入限制：**

- BOS + 角色模板 + 问题 + 答案 + EOS 的总长度不能超过源模型上下文；超长会报错，不会自动截断。
- 所有训练字符（含模板）必须在模型词表中；训练与验证的答案都不能含 UNK。
- 验证问题可以出现 UNK，但应报告并评估其影响；不要为消除留出集 UNK 而偷读留出集扩表。
- 同组不可跨切分。问题按 NFKC、大小写折叠、去标点及空白后的键检查重复，不能只改标点制造新题。
- 将数据先按组划分并冻结，再仅根据 `train.jsonl` 扩词表。

### 3.2 微调入口需要目录与清单

```text
output/my-qa-splits/
├── train.jsonl
├── val.jsonl
├── test.jsonl
└── manifest.json
```

`--data` 不是任意问答文件的路径。`sft.py` 会读取清单并核对 `train/val` 的 SHA-256、条数、
问题和分组；测试文件不参与训练或选模。完整数据版本仍应保留独立测试集。

清单至少包含以下结构；下方是结构说明，**占位哈希不能直接使用**：

```json
{
  "developer": "Jan",
  "splits": {
    "train": {"records": 1, "sha256": "train.jsonl 的真实 SHA-256"},
    "val": {"records": 1, "sha256": "val.jsonl 的真实 SHA-256"},
    "test": {"records": 1, "sha256": "test.jsonl 的真实 SHA-256"}
  }
}
```

普通 QA 目录**不要求另带 `tokenizer.json`**：微调实际使用 `--model` 中的词表。
不能用另一个任务的分词器替换已有模型的分词器。

## 4. 最快跑通：合成样例 → 预训练 → 微调

### 4.1 前提与环境

无需先做第 2、3 节。在同一 Bash 终端执行本节，使用独立新目录。
[`make_demo_data.py`](../make_demo_data.py) 仅使用内置合成示例，生成 8 篇正文和 6 条问答，
调用正式的数据处理函数计算词表与清单。样例只用于验证流程，不作能力评测。

```bash
# 开发者：Jan。使用已激活的环境；必要时先安装 requirements.txt 中的依赖。
PYTHON=python
"$PYTHON" -c "import torch; print(torch.__version__)"
RUN="output/quickstart-$(date +%Y%m%d-%H%M%S)"
"$PYTHON" make_demo_data.py --output "$RUN/data"
```

如果尚未安装依赖，在选定环境中运行 `"$PYTHON" -m pip install -r requirements.txt`。

### 4.2 启动一次小预算正文预训练

```bash
# 开发者：Jan。从随机权重训练，预算为 1024 个有效目标；独立保存，不动旧模型。
"$PYTHON" pretrain.py --config configs/mini.json \
  --data "$RUN/data/text" \
  --output "$RUN/pretrain" \
  --target-tokens 1024 --device cpu --cpu-threads 2
```

`mini.json` 使用 128 隐藏维度、4 层、256 上下文，CPU 即可用于小预算验证。
更新以完整梯度累积组为单位，实际目标数可能超过 1024；预算不是“精确跑 1024 个字符后立即中断”。

主要产物：

- `$RUN/pretrain/latest.pt`：完整恢复断点。
- `$RUN/pretrain/best/`：`config.json`、`tokenizer.json`、`model.pt` 推理导出。
- 同目录的 `run.json`、`metrics.jsonl`：任务配置、指纹与指标。

### 4.3 为问答仅追加训练缺字

```bash
# 开发者：Jan。先统计，不加载权重、不写文件；只扫描 QA 的 train.jsonl。
"$PYTHON" expand_vocab.py --model "$RUN/pretrain/best" \
  --data "$RUN/data/qa" --format qa --dry-run

# 开发者：Jan。保留全部旧字符 ID 与旧权重行；新增字符追加在末尾，另存导出。
"$PYTHON" expand_vocab.py --model "$RUN/pretrain/best" \
  --data "$RUN/data/qa" --format qa --seed 42 \
  --output "$RUN/qa-expanded"
```

即使数据目录中有其他词表，也不要直接拷贝覆盖模型词表。两张词表大小相同，不代表字符 ID 相同。
扩表本身不训练；新增字符的权重还需要后续 SFT 学习。

### 4.4 启动两步微调

```bash
# 开发者：Jan。加载刚才的导出，用新 AdamW 做全参数答案监督，另存结果。
"$PYTHON" sft.py --model "$RUN/qa-expanded" \
  --data "$RUN/data/qa" \
  --output "$RUN/sft" \
  --steps 2 --batch-size 4 --lr 0.0002 --eval-every 1 \
  --seed 42 --device cpu --cpu-threads 2
```

得到 `sft/run.json`、`sft/metrics.jsonl`、`sft/summary.json` 和 `sft/best/`。
最佳导出按**训练后的 QA 验证 NLL**选取；零步分数只作对照，不参与最佳更新选择。
这里两步仅确认加载、掩码、更新、验证和保存链路，不用于判断问答质量。

### 4.5 加载微调结果

```bash
# 开发者：Jan。--question 自动使用训练时的单轮模板，默认只输出新增答案。
"$PYTHON" infer.py --model "$RUN/sft/best" \
  --question '请计算2+3，只输出数字。' \
  --max-new-tokens 16 --device cpu --cpu-threads 2
```

只做了极少量更新，输出可能错误、重复或无意义。成功生成不等于模型已学会加法。
训练期间不使用测试集；不要反复看测试答案调参后仍把它称为独立评测。

## 5. 换成你自己的问答数据

### 5.1 先人工或用自己的规则分组划分

举例：建立 `data/my-qa/`，分别保存以下三个文件。它们只是 1/1/1 的最小格式示范，不是推荐规模。

`data/my-qa/train.jsonl`：

```jsonl
{"query":"请从红、蓝、绿中选出蓝，只输出颜色字。","response":"蓝","group":"color-blue","source":"self-authored-demo"}
```

`data/my-qa/val.jsonl`：

```jsonl
{"query":"请从红、蓝、绿中选出红，只输出颜色字。","response":"红","group":"color-red","source":"self-authored-demo"}
```

`data/my-qa/test.jsonl`：

```jsonl
{"query":"请从红、蓝、绿中选出绿，只输出颜色字。","response":"绿","group":"color-green","source":"self-authored-demo"}
```

不要为了生成切分而把同题改写分别放进训练和验证。真实任务应先确定关联组、来源授权及评估边界。
这三个颜色选择题共享模板，仅按选择目标分组，用于最小加载测试，不是泛化评估。
三个颜色字都在训练问题中出现，因此本例不需要根据验证或测试答案来扩表。

### 5.2 校验文件并生成真实清单

保存好三个文件后，在项目根目录执行；`data/my-qa/manifest.json` 须不存在。
该步骤检查并冻结数据，不训练模型，也不拟合词表：

```bash
# 开发者：Jan。给已划分的数据生成清单；测试集仅用于数据完整性检查，不参与拟合或扩表。
python qa_data.py --data data/my-qa
```

[`qa_data.py`](../qa_data.py) 检查三份数据的字段、单行要求、分组隔离与问题去重，
再写入条数和文件指纹。它不代替人工分组、授权审核或独立评估。

### 5.3 用你选定的基座扩表并微调

```bash
# 开发者：Jan。替换为可信且确实存在的推理导出目录，须含 config/tokenizer/model 三件套。
PYTHON=python
MODEL="$RUN/pretrain/best"
DATA=data/my-qa

# 开发者：Jan。只按训练集追加缺字，不复制新词表覆盖旧 ID。
"$PYTHON" expand_vocab.py --model "$MODEL" --data "$DATA" --format qa \
  --output output/my-qa-expanded --seed 42

# 开发者：Jan。独立微调任务，不覆盖 MODEL；步数与学习率仅为流程示例。
"$PYTHON" sft.py --model output/my-qa-expanded --data "$DATA" \
  --output output/my-qa-sft --steps 2 --batch-size 1 \
  --lr 0.0002 --eval-every 1 --seed 42 --device cpu --cpu-threads 2
```

自有数据若出现验证答案缺字，SFT 会拒绝；应选择合适的基座，或在独立构建、
不根据留出题反向设计的训练语料中建立必要覆盖，不能按验证/测试内容补词表。
正式训练应另行确定数据规模、学习率、步数和验证指标，不应照搬这三个样本和两步测试参数。

## 6. 可选：正文回放、继续预训练和恢复

- **SFT 正文回放：** 在微调命令增加 `--replay-data "$RUN/data/text"`。
  回放数据的旧字符 ID 必须与当前模型一致；第 4 节的“预训练导出 → 追加扩表”路径满足这一来源关系。
  每步至多混入一个正文窗口，与 QA 按有效目标总数归一化；正文验证指标单独记录，不参与 QA 选模。
- **已有导出继续正文训练：** 使用 `pretrain.py --init-model` 开启新任务，仍须提供兼容的配置、处理后数据和新输出目录。
  源配置及完整字符 ID 必须严格一致，不能把任意新拟合的词表直接接上旧权重。
- **恢复原预训练任务：** 使用 `pretrain.py --resume 原任务/latest.pt --data 原处理后目录`。
  不指定新 `--config`、`--output` 或 `--init-model`；总预算不能改变，源码、数据和环境须匹配原任务。
  已完成总预算的任务不会因恢复自动延长；分段暂停的详细命令见[开发指南](development-guide.md#训练任务与断点)。
- **继续微调：** 从 `sft/best/` 导出开启另一个新 SFT 任务；不是恢复旧 AdamW。

## 7. 常见错误速查

| 报错或现象 | 应检查什么 |
| :--- | :--- |
| `输出已存在` | 换一个新任务目录；不要为重跑删除旧模型 |
| `文件与数据清单不一致` / `切分与清单哈希不符` | 数据被修改；重新按完整流程冻结新版本，不伪造哈希绕过检查 |
| `训练问题含未知字符` | 检查模板字符与训练集覆盖；仅从训练集扩表 |
| `答案含未知字符` | 检查基座及训练覆盖；不能用验证/测试答案补表 |
| `规范化问题重复` / `问法族缺失或跨切分` | 检查等价问题及同组样本的切分 |
| `超出上下文` | 将模板和 BOS/EOS 也计入长度；人工调整样本，入口不自动截断 |
| 词表大小相同却加载失败或语义错乱 | 字符 ID 不一定相同；保留源词表，仅做追加扩表 |
| 运行完成但回答不正确 | 微量合成数据和两步更新只验证流程；需要真正的数据与独立评估 |

更多参数、训练目标计数和安全边界见[开发指南](development-guide.md)与
[训练与微调参数说明](training-parameters.md)。
