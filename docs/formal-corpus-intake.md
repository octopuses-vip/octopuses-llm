# 正式语料接收与首次试训

开发者：Jan

目标语体是**当代简体中文生活短文**，例如围绕做饭、通勤、家务、邻里和日常见闻的叙事或散文。新闻、百科、古文、技术说明、儿童译作及开发/合成样例不计入正式主语料。准备顺序：获取许可 → 人工审阅正文 → 按关联组划分 → 冻结版本 → 检查门槛。脚本不联网、不开爬虫，也不替项目确认权利。

## 1. 整理正文和凭据

建议用 `output/formal-input/intake.jsonl` 和 `output/formal-input/evidence/` 私有保存。JSONL 每行一篇。以下是单行结构示例，**不是真实文档或授权，不可直接导入**：

```json
{"id":"example-001","group":"work-family-001","split":"train","title":"示例标题","author":"作者署名","rights_holder":"权利人","source":"可定位到原作的 URL 或私有登记号","revision":"固定版本号或来源快照标识","license":"DIRECT","evidence_id":"authorization_001","evidence_sha256":"替换为授权凭据文件的 SHA-256","text_sha256":"替换为正文字符串的 SHA-256","reviewer":"审阅人","reviewed_on":"2025-01-10","profile":"contemporary_zh_hans_daily_prose","privacy_reviewed":true,"changes":"说明提取正文、删改和 NFC/空白规范化","permissions":{"copy_clean":true,"train":true,"release_model":true,"redistribute_text":false},"text":"此行只演示输入结构。"}
```

| 字段 | 准备规则 |
|---|---|
| `id`, `group`, `split` | ID 稳定且唯一。各组只分到 `train`、`val`、`test` 中一处。同源章节、改版、转载和已知近重复须归组；尽量按作者隔离留出集，避免验证/测试被单一来源垄断。三个集合都须有文档，留出集的语体和规模须另行人工复核。 |
| `title`, `author`, `rights_holder`, `source`, `revision` | 记录标题和需保留的署名、真正权利人、原始来源及固定版本；同一来源和版本不能重复。来源是单篇标识，不是全站首页；它的不同版本不可分到不同集合。 |
| `license` | 接收 `CC0-1.0`、`CC-BY-3.0`、`CC-BY-4.0` 或 `DIRECT`（权利人直接授权，含自有文本的书面声明）。这是本项目接收范围，不是法律判断。开源代码许可、RSS 可访问、许可不清、非商用/禁止衍生等不能充当本流程的放行凭据。 |
| `evidence_id`, `evidence_sha256` | 在凭据目录保留对应 `<evidence_id>.txt`，ID 使用 ASCII 字母、数字、连字符或下划线。文件记录原始授权出处、版本、适用正文范围与条款，并保留可复核的原凭据或快照。若许可明确覆盖整个固定快照或所附清单，可为该批文档共用一份凭据。哈希是该 `.txt` 的完整字节，而非其显示内容；可用 `shasum -a 256`。 |
| `text`, `text_sha256` | UTF-8 正文；哈希是 JSON 解码后的 `text` 字符串编码为 UTF-8 后计算，不含 JSON 引号或字段外的换行，也不要先做 NFC 或空白整理。原始字节、原文/处理后的内容和删改记录应能相互追溯。 |
| `reviewer`, `reviewed_on`, `profile`, `privacy_reviewed`, `changes` | 由实际审阅者确认符合语体、无不当隐私及第三方材料，填写日期、固定语体标识和清洗/删改说明。字段完整不等于授权真实。 |
| `permissions` | `copy_clean`、`train`、`release_model` 三项须各自确认并填 `true`，模型发布指项目预期的发布或部署范围；`redistribute_text` 如实填写 `true` 或 `false`，绝不能从可训练推断可以公开分发原文。 |

不把逐个联系作者作为多作者批次的准入前提。优先考虑项目自有原创或已有整批许可的固定版本：一次确认正文许可、适用清单和项目用途，再按清单匹配文档和版本、排除混合许可的例外项、转载及第三方材料；范围内的作品无需逐篇另寻授权。语体、隐私、近重复和留出隔离仍照常检查。有接近语体但条款不足的来源，先放在候选清单，不填写已授权声明。若将来单独分发允许再分发的语料，应按适用许可保留必要的署名、来源、许可及变更说明，不直接把整个快照、权利人私有凭据或测试正文放进模型包。

候选目录和询证草稿不能作为授权凭据或训练输入。授权原件、联络资料与审阅报告应保留在私有目录。

### 1.1 先跑私有授权样本预检

优先从项目自有原创或已有明确许可的固定批次中选 **30–50 篇**。人工核查权属或授权主体、适用版本、三项用途和逐篇例外后再预检。候选报告不是正式批次白名单。

在受限访问的私有目录里为每批准备以下文件，不与正式留出/盲题放在一起，也不把它们提交到版本库：

- `sample.jsonl`：上表正式记录的同名字段，但**不带 `split`，不加额外字段**。作者、语体、隐私及第三方材料必须先人工审查。对不符合条件的条目，不填虚假声明；在私有审阅记录注明拒收原因。只供试用但无预期模型发布授权的批次不走此脚本。
- `whitelist.jsonl`：**由审阅人依据许可凭据、适用篇目和版本及交付范围单独登记**，按样本范围一行一篇，只有 `id`、`title`、`author`、`rights_holder`、`source`、`revision`、`license`、`evidence_id`、`evidence_sha256`、`text_sha256`、`permissions`。`permissions` 含上表四项布尔值。许可凭据可以是权利人公开发布且明确适用于固定正文的许可声明快照，也可以是直接授权的签署凭据。先核正文与授权范围，再登记原始正文哈希；不能从待核样本自动抄清单取得所谓的独立凭据。对核对清单的实际文件字节计算 SHA-256，和对应的许可快照或签署附件版本一起独立留存。
- `evidence/`：存放对应的 `<evidence_id>.txt`，公开声明快照或固定附件及原始签署凭据另行留存，直接授权凭据私有保管；脚本只比对文本凭据的文件字节哈希，不解读、验签或替代法律／人工审核。

`$BATCH` 是样本私有目录，`$WHITELIST_SHA` 是先前独立登记的指纹，`report.json` 必须尚不存在：

```bash
# 开发者：Jan。使用已激活的 Python 环境执行私有样本预检。
python formal_batch_preflight.py --input "$BATCH/sample.jsonl" \
  --whitelist "$BATCH/whitelist.jsonl" --expect-whitelist-sha256 "$WHITELIST_SHA" \
  --evidence-dir "$BATCH/evidence" --report "$BATCH/report.json"
```

报告仅写指纹、行号、计数和规则，不写原文、署名、来源、篇目 ID 或回件内容；报告本身也仅作私有交接。`0` 表示样本技术核对无待处理项；`1` 表示已写报告但有缺项、拒收行、样本不足或待人工复核的关联；`2` 表示无法完成可信预检（如清单指纹不符、超过 50 行、输出已存在）。两份 JSONL 各限 8 MiB。出现关联对时结合原载人工确认，记录去留或归组依据，不根据分数自动认定同篇。

报告中的字符和 EOS 只针对通过逐篇核对的本批样本。清洗后全文精确重复只计一次；标点等规范化变体、同组／同源以及不同五字片段集合重合达到较小集合 80% 且至少共有 36 种的文本均标记复核，**不会被自动归并**。此规则可能漏掉改写、拼接和语义相似；报告只能辅助估计批内损耗，不能证明全局唯一、语体或法律授权，也不是正式有效训练目标。任何结果都不拟合词表、不建快照、不读正式训练库／验证／测试／盲题。须另行由负责人员执行跨批、跨来源和留出隔离审核，只把合格篇目抄录至正式接收清单，再走下面的冻结和门槛。

## 2. 冻结与核验

```bash
# 开发者：Jan。使用已激活的 Python 环境创建独立快照。
python formal_corpus.py build --input output/formal-input/intake.jsonl \
  --evidence-dir output/formal-input/evidence --output output/formal-v1
```

`build` 在新目录写出三份 JSONL、训练集拟合的 `tokenizer.json`、数据 `manifest.json`、逐篇审计 `attribution.jsonl` 与 `freeze.json`。保留被精确去重文档的署名和映射，但不复制本地凭据文件。自动拒绝跨集合的相同原始来源、关联组、全文或忽略标点和空白后相同的全文，不能发现所有改写、拼接或语义近重复。500 万门槛按清洗后全文精确去重计算；同集合标点变体不计入自动删除，人工审阅应在入库前剔除无价值变体。

独立保存构建命令打印的 `freeze_sha256`（例如随数据版本登记），不要在使用时临时从待核验目录生成期望值。下列命令中 `$FREEZE_SHA` 指独立留存的值：

```bash
python formal_corpus.py check --data output/formal-v1 --expect-freeze-sha256 "$FREEZE_SHA"
```

`check` 只核对文件指纹和门槛，不启动训练。为了核对完整性会读取测试文件的字节来计算哈希，不计算模型测试成绩。正常通过返回 `0`，规模/覆盖率不达标返回 `1`，输入或快照完整性有误返回 `2`。不传 `--expect-freeze-sha256` 只核对本地文件与清单自洽，不能证明与已登记的快照一致。

若继续增加训练文档，新输入包含原验证、原测试以及更新后的训练文档。保持原留出集，使用新输出目录：

```bash
python formal_corpus.py build --input output/formal-input/intake-v2.jsonl \
  --evidence-dir output/formal-input/evidence --output output/formal-v2 \
  --keep-holdouts output/formal-v1 --prior-sha256 "$FREEZE_SHA"
```

该命令拒绝变更验证/测试 JSONL 的任意字节。词表可随训练集合变化，因此不能用新版本恢复旧断点。切换数据版本后单独登记新冻结指纹。不要用测试结果反向挑选词表或训练数据。

## 3. 首次短训与后续判断

正式入口按去重后的训练集**至少 500 万有效目标**、验证集正文 **UNK ≤1%** 检查。有效目标为字符加每篇一个 EOS，不包含 BOS 或填充；UNK 分母只算验证正文字符。训练入口要求提供独立留存指纹，配置固定为 `small-zh-v1`，并在完整优化步边界暂停（计数可能略超 100 万）。拿到并审核合格语料后才执行：

试训前由保管人按[正式验收手册](formal-release.md)封存 20 题，并独立留存 `$PROMPTS_SHA`；`$PROMPTS` 是私有题目文件路径。`check` 不读取盲题，`trial` 会核对盲题指纹及与语料是否重叠。

```bash
python formal_corpus.py trial --data output/formal-v1 --expect-freeze-sha256 "$FREEZE_SHA" \
  --prompts "$PROMPTS" --expect-prompts-sha256 "$PROMPTS_SHA" \
  --output output/pretrain-formal-v1 --device cpu --cpu-threads 4
```

先看验证 NLL 趋势、与训练集字符频率基线的比较和独立开发提示的续写结果，再决定是否续训。决定继续时，先用同一冻结指纹复核数据，再按 README 用原运行的 `latest.pt`、数据、代码、环境和 1,000 万总预算恢复，不重新定学习率调度，不基于测试表现选模。发布阶段才在冻结测试上计算相对基线的 NLL 降幅 ≥10%，并做独立盲评 ≥14/20 及泄漏检查；通过后交付模型三件套。不用开发样本结果替代这些实测。
