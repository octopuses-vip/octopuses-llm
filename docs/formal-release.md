# 正式验收与离线发布

开发者：Jan

本流程不把开发样本、儿童译作、合成回归夹具或开发权重当作正式结果。不替代权利复核、留出集抽样或人工评审。以下是操作规范，不表示已有正式快照、题目、评审或权重。

## 1. 试训前封存留出集和盲题

按[正式语料接收说明](formal-corpus-intake.md)冻结验证、测试，单独记录 `$FREEZE_SHA`。盲题由不按结果调参的保管人独立创作并封存：20 条未公开、无个人隐私、与冻结文档无关的当代简体中文生活叙事开头，涵盖通勤、做饭、家务、邻里、日常物件和生活见闻；每题一两句，不附参考答案，不把题目加入训练、验证、测试或开发提示。按题记录 ID，不在仓库、公开报告、模型卡或提示词日志放正文。题目结构如下（只是结构说明，实际须正好 20 题）：

```json
{"version":1,"items":[{"id":"Q01","prompt":"替换为保管人单独创作的开头"}]}
```

每个 ID 由 1–48 个 ASCII 字母、数字、连字符或下划线组成；正文去标点空白后至少 8 字符，正文按码点最多 191 字符，给 BOS 和 64 个续写 token 留空间。不接受规范化重复。仅保管人在能读到冻结语料的受限位置运行：

```bash
python formal_release.py prompts --prompts "$PROMPTS"
```

独立留存返回的 `$PROMPTS_SHA`。`formal_corpus.py trial` 要求这份题目和独立 SHA-256，并检查它与全部冻结切分是否重叠；如命中，试训前由保管人复核并换题后重新封存。不向训练器传题，不在输出透露题目。后续扩训练集时不更换验证、测试或正式盲题；新快照仍须重新校验题目与语料重叠。试训结束写入 `trial.json`，绑定数据、题目和 `run.json`。如果首次试训异常结束、没有该登记，不应手写补签并冒充已经执行的试训。试训按约 100 万有效目标暂停；复核验证曲线、基线和开发提示后才继续同一运行至 1,000 万预算。

## 2. 冻结候选，才运行测试

```bash
python formal_release.py candidate --data output/formal-v1 --run output/pretrain-formal-v1 \
  --freeze-sha256 "$FREEZE_SHA" --prompts "$PROMPTS" --prompts-sha256 "$PROMPTS_SHA" \
  --output output/candidate-formal-v1
```

把 `candidate_sha256` 注册到独立评估记录成为 `$CANDIDATE_SHA`，再揭盲。该命令不计算测试得分：它核对试训登记、训练配置/代码/语料、1,000 万预算、验证选模步骤及最佳权重与 `latest.pt` 的逐张量一致性，然后在新目录冻结推理三件套。可从相同项目版本检查旧运行；不要改动旧断点来迁就代码哈希。

```bash
python formal_release.py assess --candidate output/candidate-formal-v1 \
  --candidate-sha256 "$CANDIDATE_SHA" --data output/formal-v1 --prompts "$PROMPTS" \
  --output output/assess-formal-v1 --cpu-threads 4
```

把 `assessment_sha256` 独立留存为 `$ASSESSMENT_SHA`。同一正式保留集只对事先登记的候选做一次判定，不循环试验选择模型或解码参数；工具拒绝覆盖，但独立登记负责阻止换目录重测挑选。固定 CPU 贪心，最多 64 新 token，EOS 即停；仅用种子 42 固定题目展示顺序，不采样或重抽。测试要求同词表和有效目标的模型 NLL ≤加一平滑的字符一元基线的 90%。正式评估包为内部资料：

| 文件 | 用途 |
|---|---|
| `assessment.json` | 固定候选、解码和三项结果文件的 SHA-256 |
| `test-evaluation.json` | 测试 NLL、PPL、相对基线降幅、数据和模型指纹；不发给盲评者 |
| `review-items.json` | 只含题号、原始提示、单次续写；两位评审各自独立完成，不看候选身份或其他分数 |
| `leak-hits.json` | 逐条列题号、字段、切分、文档 ID、命中长度下界；不给盲评者 |

## 3. 记录真人盲评与查漏

两位具名评审分别给每题 3 个布尔项：`on_topic`（续写接得上）、`coherent`（至少构成一个基本连贯的句子）、`non_degenerate`（没有明显循环或乱码）；空续写不能算读得通。三项均为真才算过。`review-a.json`、`review-b.json` 均提交完整 20 题，绑定实际送审 `review-items.json` 的 SHA-256。结构示例：

```json
{"reviewer":"评审的登记姓名或唯一代号","review_sha256":"送审文件 SHA-256","items":[{"id":"Q01","on_topic":true,"coherent":false,"non_degenerate":true}]}
```

两份提交完成后，由复核人提交 `adjudication.json`：相同结构，但只列任意评分项有分歧的题，每条加非空 `reason`；没有分歧则交空 `items`。保留内部失败样例与原因，不公开盲题或可能复述的片段。

自动检查 NFC 后去标点和空白的完整提示及提示中连续 30 字符片段，对照三个切分；续写的 30 字符片段只对照训练集。仅提供精确匹配线索，不保证发现改写、短泄漏、编码变体或所有隐私泄漏。泄漏复核人逐条查原作语境，并人工复核训练和留出集的近重复、作者/来源集中以及第三方或敏感细节。另交 `leak-review.json`，即使无命中也需给人工结论：

```json
{"reviewer":"复核人登记姓名或唯一代号","hits_sha256":"leak-hits.json 的 SHA-256","cross_split_clear":true,"cross_split_review_note":"记录所做检查、覆盖范围和结论","items":[{"hit_id":"H000001","verdict":"benign","reason":"记录实际复核理由"}]}
```

命中项 `verdict` 可以是 `benign`；确认提示来自语料用 `contamination`，确认续写背诵训练长段用 `memorized`。每个命中需有一条判定，不能用空表跳过。确认污染/背诵的题不计通过且阻断当前发布；确认跨切分污染则本次得分作废。近重复与语体质量不能通过哈希或 30 字符匹配自动证明。若依据测试成绩继续改模型或策略，应在下一次正式验收前另备独立保留集。

## 4. 只在全过时生成发行包

先核对候选实际发布对象、访问方式、期限、地域、是否允许商用及下游许可与所有权利凭据是否兼容；人工批准 `NOTICE.md` 的公开范围、适用署名/许可/变更声明，以及推理代码和权重的适用条款。验证到的非空和文件哈希只证明输入没被调包，不替代人工批准或法律判断。不要把私有作者身份、回件或正文写进 NOTICE。将批准文件的 SHA-256 独立留存为 `$NOTICE_SHA`。

```bash
python formal_release.py package --candidate output/candidate-formal-v1 \
  --candidate-sha256 "$CANDIDATE_SHA" --assessment output/assess-formal-v1 \
  --assessment-sha256 "$ASSESSMENT_SHA" --review-a "$REVIEW_A" --review-b "$REVIEW_B" \
  --adjudication "$ADJUDICATION" --leak-review "$LEAK_REVIEW" \
  --notice "$NOTICE" --notice-sha256 "$NOTICE_SHA" --output output/release-small-zh-v1
```

要求测试 NLL 降幅 ≥10%、盲评 ≥14/20、泄漏复核通过，且推理在发布目录的新进程能得到相同贪心 ID。项目的单测与冒烟检查也须先通过并登记。输出新目录包含 `model.pt/config.json/tokenizer.json`、仅推理需要的 Python 源码及其 `LICENSE`、运行说明、模型卡、`NOTICE.md`、无正文的测试和盲评汇总、`SHA256SUMS`。源码的 MIT 许可不自动适用于权重。不复制训练断点、训练或保留集正文、盲题及续写、私人审阅文件和原始授权。命令只在本地生成目录，不负责联网分发。
