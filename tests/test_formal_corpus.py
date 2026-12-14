"""覆盖正式语料冻结、授权声明、切分保护以及试训入口。开发者：Jan。"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from formal_corpus import LOCKED_FILES, PROFILE, build_snapshot, main, trial_gate, verify_snapshot
from pretrain import load_data
from prepare_data import file_sha256
from tokenizer import CharTokenizer


def sha(value: str) -> str:
    """计算测试正文的 UTF-8 哈希。开发者：Jan。"""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class FormalCorpusTest(unittest.TestCase):
    """在临时目录使用合成片段验证接口，不把测试样例纳入正式池。开发者：Jan。"""

    def setUp(self) -> None:
        """准备三份虚构文档及仅供单测的授权凭据。开发者：Jan。"""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "intake.jsonl"
        self.evidence = self.root / "evidence"
        self.evidence.mkdir()
        # 共用单测凭据但分设三份正文和来源，避免基础夹具意外触发跨切分关联。
        self.evidence_text = "单测凭据，不可作为真实授权。"
        (self.evidence / "unit.txt").write_bytes(self.evidence_text.encode("utf-8"))
        self.output = self.root / "frozen"
        self.docs = [self.doc("t", "train", "月亮升起来了。"), self.doc("v", "val", "月亮出来了。"),
                     self.doc("x", "test", "月亮照在河面。")]
        # 二十条封存提示与正文分离，后续只在专门的泄漏负例中制造重叠。
        self.prompts = self.root / "prompts.json"
        self.prompts.write_text(json.dumps({"version": 1, "items": [
            {"id": f"Q{i}", "prompt": f"这是一条仅供测试的提示{i}，"} for i in range(20)]}), encoding="utf-8")

    def trial_args(self, digest: str) -> list[str]:
        """构造试训 CLI 参数，使用单测封存题目字节。开发者：Jan。"""
        # 冻结数据和封存题目分别带外部预期哈希，测试不能仅信任文件内自报版本。
        return ["trial", "--data", str(self.output), "--expect-freeze-sha256", digest,
                "--output", str(self.root / "run"), "--prompts", str(self.prompts),
                "--expect-prompts-sha256", file_sha256(self.prompts)]

    def doc(self, identifier: str, split: str, text: str) -> dict:
        """生成一份含各项正向声明的测试记录。开发者：Jan。"""
        # 正文哈希绑定清洗前输入；允许模型发布不等于允许重新分发训练文本。
        return {"id": identifier, "group": identifier, "split": split, "title": "测试",
                "author": "虚构作者", "rights_holder": "虚构权利人", "source": f"测试来源/{identifier}",
                "revision": "v1", "license": "DIRECT", "evidence_id": "unit",
                "evidence_sha256": sha(self.evidence_text), "text_sha256": sha(text),
                "reviewer": "测试员", "reviewed_on": "2025-01-10", "profile": PROFILE,
                "changes": "测试 NFC 和空白整理", "privacy_reviewed": True, "text": text,
                "permissions": {"copy_clean": True, "train": True, "release_model": True,
                                "redistribute_text": False}}

    def build(self, output: Path | None = None, **kwargs) -> str:
        """写出当前测试数据并调用冻结构建器。开发者：Jan。"""
        self.source.write_text("".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in self.docs), encoding="utf-8")
        return build_snapshot(self.source, self.evidence, output or self.output, **kwargs)

    def test_reproducible_and_compatible(self) -> None:
        """复跑逐字节一致，词表仅来自训练集合，产物可以被训练器加载。开发者：Jan。"""
        first = self.build()
        other = self.root / "other"
        # 输出目录不同不应影响冻结指纹，也不应改变任何被锁定文件的字节。
        self.assertEqual(self.build(other), first)
        manifest, _ = verify_snapshot(self.output, first)
        for name in (*LOCKED_FILES, "freeze.json"):
            self.assertEqual((self.output / name).read_bytes(), (other / name).read_bytes())
        tokenizer = CharTokenizer.load(self.output / "tokenizer.json")
        # “出”只见于验证正文，必须保持未知，才能证明词表没有利用留出集拟合。
        self.assertEqual(tokenizer.encode("出"), [tokenizer.unk_token_id])
        self.assertEqual(manifest["splits"]["val"]["unk_characters"], 1)
        # 缩小上下文强制切窗，窗口目标总数仍须与冻结清单统计相等。
        _, train, val, _ = load_data(self.output, context=4)
        self.assertEqual(sum(len(ids) - 1 for ids in train), manifest["splits"]["train"]["target_tokens"])
        self.assertEqual(sum(len(ids) - 1 for ids in val), manifest["splits"]["val"]["target_tokens"])
        # 审核凭据只供校验，不应随可供训练的冻结快照复制出去。
        self.assertFalse((self.output / "unit.txt").exists())

    def test_dedup_retains_audit(self) -> None:
        """训练集重复项只计一次，但重复来源和组关系仍可追溯。开发者：Jan。"""
        # 原始字节不同、清洗正文相同，要求在正文去重后仍保留两条来源审计。
        self.docs.append(self.doc("dup", "train", self.docs[0]["text"] + "\r\n  "))
        digest = self.build()
        manifest, _ = verify_snapshot(self.output, digest)
        self.assertEqual(manifest["counts"], {"input_records": 4, "duplicate_documents_removed": 1,
                                             "documents_retained": 3})
        audit = [json.loads(line) for line in (self.output / "attribution.jsonl").read_text(encoding="utf-8").splitlines()]
        # 两个原 ID 均存在且指向同一个保留 ID，而不是把被去重记录从审计中删除。
        self.assertEqual({row["retained_id"] for row in audit if row["split"] == "train"}, {"dup"})
        self.assertEqual({row["id"] for row in audit if row["split"] == "train"}, {"dup", "t"})

    def test_shared_batch_evidence_preserves_distinct_authors(self) -> None:
        """同批不同作者可共用凭据，冻结审计仍分别保留署名、来源和凭据指纹。开发者：Jan。"""
        # 仅更换逐篇作者与权利人，共享凭据不能导致这些归属字段被合并或覆盖。
        for index, doc in enumerate(self.docs):
            doc.update(author=f"虚构作者{index}", rights_holder=f"虚构权利人{index}")
        digest = self.build()
        verify_snapshot(self.output, digest)
        audit = [json.loads(line) for line in
                 (self.output / "attribution.jsonl").read_text(encoding="utf-8").splitlines()]
        fields = ("id", "author", "rights_holder", "source", "evidence_id", "evidence_sha256")
        # 比较逐篇元数据而非列表顺序，允许稳定排序但不允许丢失来源归属。
        self.assertCountEqual([tuple(row[key] for key in fields) for row in audit],
                              [tuple(doc[key] for key in fields) for doc in self.docs])
        self.assertEqual({row["evidence_id"] for row in audit}, {"unit"})
        self.assertEqual({row["evidence_sha256"] for row in audit}, {sha(self.evidence_text)})
        self.assertFalse((self.output / "unit.txt").exists())

    def test_rejects_cross_split_duplicates_and_groups(self) -> None:
        """拒绝跨集合的全文、标点变体、原始来源与关联组。开发者：Jan。"""
        distinct = self.docs[1]
        # 分别只破坏关联组、原始来源或正文相似性，避免各负例互相叠加掩盖检查缺口。
        for item, message in (({**distinct, "group": "t"}, "关联组"),
                              ({**distinct, "source": "测试来源/t", "revision": "v2"}, "原始来源"),
                              (self.doc("v", "val", self.docs[0]["text"]), "全文"),
                              (self.doc("v", "val", "月亮，升起来了！"), "忽略标点")):
            with self.subTest(message=message):
                self.docs[1] = item
                with self.assertRaisesRegex(ValueError, message):
                    self.build()
                # 不合格输入必须在冻结目录创建前失败，不能留下部分合法的快照外观。
                self.assertFalse(self.output.exists())

    def test_requires_review_and_bound_permissions(self) -> None:
        """拒绝未同意发布、未审查隐私、限制型许可和正文变动。开发者：Jan。"""
        original = self.docs[0]
        # 每轮从同一原记录构造单项变更，分别覆盖发布许可、隐私、凭据路径及正文绑定。
        for changes, message in (({"permissions": {**original["permissions"], "release_model": False}}, "模型发布"),
                                 ({"privacy_reviewed": False}, "隐私"),
                                 ({"license": "CC-BY-NC-4.0"}, "许可类型"),
                                 ({"evidence_id": "../escape"}, "凭据 ID"),
                                 ({"text": "这是未经审阅的新版正文。"}, "正文 SHA-256")):
            with self.subTest(message=message):
                self.docs[0] = {**original, **changes}
                with self.assertRaisesRegex(ValueError, message):
                    self.build()
                self.assertFalse(self.output.exists())

    def test_requires_matching_evidence_file(self) -> None:
        """拒绝内容不符和缺少的授权凭据。开发者：Jan。"""
        evidence = self.evidence / "unit.txt"
        # 记录声明不变，先篡改再删除实际凭据，分别触发内容指纹和存在性检查。
        evidence.write_text("凭据改动", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "授权凭据 SHA-256 不符"):
            self.build()
        evidence.unlink()
        with self.assertRaisesRegex(ValueError, "缺少非空的本地授权凭据"):
            self.build()

    def test_holdouts_preserved_when_training_grows(self) -> None:
        """训练扩充可以改变词表，验证集和测试集无法在同一冻结链中变更。开发者：Jan。"""
        original = self.build()
        # 新训练正文含原先验证集独有的“出”，允许其降低 UNK，但不可改动留出文本。
        self.docs.append(self.doc("new", "train", "月亮从云层中出来了。"))
        second = self.root / "second"
        digest = self.build(second, prior=self.output, prior_sha256=original)
        manifest, _ = verify_snapshot(second, digest)
        self.assertEqual(manifest["splits"]["val"]["unk_characters"], 0)
        for split in ("val", "test"):
            self.assertEqual((self.output / f"{split}.jsonl").read_bytes(), (second / f"{split}.jsonl").read_bytes())
        # 分别篡改验证与测试正文，即使新记录的自身哈希有效，也须被上一版冻结链拒绝。
        for index in (1, 2):
            with self.subTest(split=self.docs[index]["split"]):
                before = self.docs[index]
                self.docs[index] = self.doc(before["id"], before["split"], "这是换掉的留出正文。")
                denied = self.root / "denied"
                with self.assertRaisesRegex(ValueError, "与上一版冻结内容不一致"):
                    self.build(denied, prior=self.output, prior_sha256=original)
                self.assertFalse(denied.exists())
                # 复原本轮修改，保证下一个子用例独立命中另一留出切分。
                self.docs[index] = before

    def test_snapshot_rejects_tampering(self) -> None:
        """校验程序拒绝正文变动和不匹配的外部版本指纹。开发者：Jan。"""
        digest = self.build()
        # 先检查外部留存指纹，再用正确留存值检查实际快照内容，区分两层完整性约束。
        with self.assertRaisesRegex(ValueError, "指纹与留存值不符"):
            verify_snapshot(self.output, "0" * 64)
        (self.output / "test.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "test.jsonl"):
            verify_snapshot(self.output, digest)

    def test_gate_boundary(self) -> None:
        """500 万训练目标和 1% 验证 UNK 的边界均包含等号。开发者：Jan。"""
        # 四组分别为恰好达标、少一个目标、UNK 略超 1% 及两项同时失败。
        for n, chars, unknowns, blockers in ((5_000_000, 100, 1, 0), (4_999_999, 100, 1, 1),
                                             (5_000_000, 999, 10, 1), (4_999_999, 999, 10, 2)):
            with self.subTest(n=n, chars=chars):
                manifest = {"splits": {"train": {"target_tokens": n},
                                       "val": {"characters": chars, "unk_characters": unknowns}}}
                self.assertEqual(len(trial_gate(manifest)[2]), blockers)

    def test_trial_gate_blocks_without_training(self) -> None:
        """不合格数据不调用训练器，也不创建训练输出目录。开发者：Jan。"""
        digest = self.build()
        run = self.root / "run"
        # 保留真实门槛逻辑，仅监视训练入口，确认拦截发生在任何训练输出之前。
        with patch("pretrain.main") as train, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(self.trial_args(digest)), 1)
            train.assert_not_called()
        self.assertFalse(run.exists())

    def test_trial_passes_fixed_budget_to_trainer(self) -> None:
        """通过门槛的分支仅用模拟训练器核对配置、10M 总预算、1M 暂停及运行选项。开发者：Jan。"""
        digest = self.build()
        run = self.root / "run"
        run.mkdir()
        # 模拟训练器已生成的运行记录，让后续试训元数据写入仍走真实逻辑。
        (run / "run.json").write_text("{}", encoding="utf-8")
        with (patch("formal_corpus.trial_gate", return_value=(5_000_000, 0.0, [])),
              patch("pretrain.main", return_value=0) as train, redirect_stdout(io.StringIO())):
            self.assertEqual(main(self.trial_args(digest) + ["--device", "mps", "--cpu-threads", "4"]), 0)
        # 将键值参数转为映射，核对固定配置、完整预算和中途暂停阈值没有串用。
        options = dict(zip(train.call_args.args[0][::2], train.call_args.args[0][1::2]))
        self.assertEqual(Path(options["--config"]).name, "small-zh-v1.json")
        self.assertEqual(options["--target-tokens"], "10000000")
        self.assertEqual(options["--pause-at-tokens"], "1000000")
        self.assertEqual(options["--data"], str(self.output))
        self.assertEqual((options["--device"], options["--cpu-threads"]), ("mps", "4"))
        # 试训记录还必须绑定实际封存题目文件，不能只记录训练数据版本。
        self.assertEqual(json.loads((run / "trial.json").read_bytes())["prompts_sha256"], file_sha256(self.prompts))

    def test_trial_blocks_overlapping_prompts(self) -> None:
        """即使规模门槛放行，盲题已见于正文时也不能调用训练器。开发者：Jan。"""
        items = json.loads(self.prompts.read_bytes())["items"]
        # 将封存题直接放入训练正文并强制规模达标，隔离验证独立的题目泄漏阻断。
        self.docs[0] = self.doc("t", "train", "这是测试正文。" + items[0]["prompt"])
        digest = self.build()
        with (patch("formal_corpus.trial_gate", return_value=(5_000_000, 0.0, [])),
              patch("pretrain.main") as train, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO())):
            self.assertEqual(main(self.trial_args(digest)), 1)
            train.assert_not_called()
        self.assertFalse((self.root / "run").exists())


if __name__ == "__main__":
    unittest.main()
