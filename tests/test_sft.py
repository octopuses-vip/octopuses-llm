"""验证问答掩码、切分隔离、全参数更新和最佳权重导出。开发者：Jan。"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch

from config import SkeletonConfig
from dataset import IGNORE_INDEX
from expand_vocab import qa_prompt
from infer import MODEL_FILES, load_export
from model import SkeletonModel
from prepare_data import file_sha256
from qa_data import check_splits
from sft import collate_qa, encode_qa, read_training_splits, run_sft
from tokenizer import CharTokenizer


class SFTTests(unittest.TestCase):
    """固定 CPU 随机状态，用临时模型测可训练权重和留出边界。开发者：Jan。"""

    def setUp(self) -> None:
        """构建可编解码问答和两套无共享问法族的切分。开发者：Jan。"""
        # 先保存全局状态再固定单线程与随机种子，避免测试间相互影响。
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(7)
        # 词表覆盖真实角色模板及答案，未知字符负例可单独控制。
        self.tokenizer = CharTokenizer(dict.fromkeys(qa_prompt("甲乙？") + "答。"))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        # 训练和验证使用不同问法族，后续只改组名即可隔离跨切分泄漏错误。
        self.splits = {
            "train": [{"query": "甲？", "response": "答。", "group": "a"}],
            "val": [{"query": "乙？", "response": "答。", "group": "b"}],
        }
        self.write_splits()

    def write_splits(self) -> None:
        """写入两个有哈希的切分；不生成训练程序不该打开的测试文件。开发者：Jan。"""
        entries = {}
        for name, rows in self.splits.items():
            path = self.data / f"{name}.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
            # 清单指纹来自本次实际落盘字节，让内容篡改和逻辑泄漏能分别测试。
            entries[name] = {"records": len(rows), "sha256": file_sha256(path)}
        (self.data / "manifest.json").write_text(json.dumps({"splits": entries}), encoding="utf-8")

    def test_answer_and_eos_are_the_only_targets(self) -> None:
        """移位后首个答案字符和 EOS 都计入；提示可见，右补齐不可见。开发者：Jan。"""
        # 两条样本的提示和答案长度均不同，使第二条较长序列触发第一条的右补齐。
        a = encode_qa("甲？", "答。", self.tokenizer, 32)
        b = encode_qa("甲甲乙？", "答", self.tokenizer, 32)
        batch = collate_qa([a, b])
        # 两字答案加 EOS 为 3 个目标，一字答案加 EOS 为 2 个，共 5 个。
        self.assertEqual(batch.num_targets, 5)
        for index, row in enumerate((a, b)):
            labels = batch.labels[index]
            # 提示只作为可见上下文，不参与监督；不能为掩码标签同时屏蔽提示注意力。
            self.assertTrue(torch.all(labels[:row.prefix_length] == IGNORE_INDEX))
            self.assertTrue(torch.all(batch.attention_mask[index, :row.prefix_length] == 1))
            shifted = labels[1:]
            # 因果移位之后的有效标签应保留整个答案及 EOS，不能丢失首个答案字符。
            self.assertEqual(shifted[shifted != IGNORE_INDEX].tolist(), row.input_ids[row.prefix_length:])
            self.assertEqual(labels[len(row.input_ids) - 1].item(), self.tokenizer.eos_token_id)
            # 补齐区域既不能成为训练目标，也不能作为注意力可见的有效输入。
            self.assertTrue(torch.all(labels[len(row.input_ids):] == IGNORE_INDEX))
            self.assertTrue(torch.all(batch.attention_mask[index, len(row.input_ids):] == 0))

    def test_rejects_unknown_answer_and_context_overflow(self) -> None:
        """禁止把未知字符当作监督答案或静默截断上下文。开发者：Jan。"""
        # 未知字符放在答案而非提示中，专门约束监督目标不能退化为 UNK。
        with self.assertRaisesRegex(ValueError, "答案含未知字符"):
            encode_qa("甲？", "龘", self.tokenizer, 32)
        # 两个位置不足以容纳模板和答案，应明确报错而非截断监督序列。
        with self.assertRaisesRegex(ValueError, "超出上下文"):
            encode_qa("甲？", "答。", self.tokenizer, 2)

    def test_rejects_changed_training_and_cross_split_groups(self) -> None:
        """拦截训练文件篡改与训练验证问法族意外重叠。开发者：Jan。"""
        # 即使只是新增空行，也必须按清单中的原始字节指纹拒绝。
        with (self.data / "train.jsonl").open("a", encoding="utf-8") as handle:
            handle.write("\n")
        with self.assertRaisesRegex(ValueError, "哈希不符"):
            read_training_splits(self.data, self.tokenizer, 32)
        # 重写并刷新合法指纹后再制造同组泄漏，避免前一个哈希错误掩盖组校验。
        self.splits["val"][0]["group"] = "a"
        self.write_splits()
        with self.assertRaisesRegex(ValueError, "问法族"):
            read_training_splits(self.data, self.tokenizer, 32)

    def test_normalized_near_duplicates_are_rejected(self) -> None:
        """大小写和标点不同的相同问题不能分入不同切分。开发者：Jan。"""
        # 组名不同仍不够隔离：大小写、全半角和标点归一化后的问题实际相同。
        splits = {"train": [{"query": "甲AI？", "group": "a"}],
                  "val": [{"query": "甲ａｉ！", "group": "b"}]}
        with self.assertRaisesRegex(ValueError, "重复问题"):
            check_splits(splits)

    def test_run_updates_backbone_and_never_reads_test(self) -> None:
        """没有测试文件也可训练；输出可重载，嵌入和骨干已更新，源文件保留。开发者：Jan。"""
        source, output = self.root / "orig", self.root / "trained"
        model = SkeletonModel(SkeletonConfig(vocab_size=self.tokenizer.vocab_size, hidden_size=16,
                                             num_hidden_layers=1, num_attention_heads=2,
                                             num_key_value_heads=1, intermediate_size=32,
                                             max_position_embeddings=32))
        model.save_pretrained(str(source))
        self.tokenizer.save(source / "tokenizer.json")
        # 记录源模型三件套的字节指纹，后续更新必须只落在新的输出目录。
        before = {name: file_sha256(source / name) for name in MODEL_FILES}
        args = argparse.Namespace(model=source, data=self.data, output=output, replay_data=None,
                                  steps=2, batch_size=1, eval_every=1, lr=0.003,
                                  seed=42, device="cpu", cpu_threads=1)
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_sft(args)
        # 每步一个两字答案加 EOS，两步共 6 个目标；未启用回放应保持回放计数为零。
        self.assertEqual(result["answer_tokens"], 6)
        self.assertEqual(result["replay_tokens"], 0)
        # 每步验证后的最佳步必须来自实际两次更新，源模型文件则逐字节保持不变。
        self.assertIn(result["best_step"], (1, 2))
        self.assertEqual(before, {name: file_sha256(source / name) for name in MODEL_FILES})
        # 严格重载最佳导出，分别验证嵌入与 Transformer 层均参与训练而非仅调输出头。
        tuned, _ = load_export(output / "best", torch.device("cpu"))
        self.assertFalse(torch.equal(model.embed_tokens.weight, tuned.embed_tokens.weight))
        before_weights = dict(model.named_parameters())
        self.assertTrue(any(not torch.equal(before_weights[name], tensor)
                            for name, tensor in tuned.named_parameters() if name.startswith("layers.")))


if __name__ == "__main__":
    unittest.main()
