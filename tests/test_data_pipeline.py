"""验证中文数据准备、分词、批次及与现有模型的衔接。开发者：Jan。"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import SkeletonConfig
from dataset import IGNORE_INDEX, CausalTextDataset, collate_batch
from model import SkeletonModel
from prepare_data import clean_text, deduplicate_records, prepare_data, read_records, split_records
from tokenizer import CharTokenizer
from train import causal_lm_loss


def record(doc_id: str, group: str, text: str) -> dict[str, str]:
    """构造带可识别来源的测试文档。开发者：Jan。"""
    return {"id": doc_id, "group": group, "source": "测试样本", "license": "仅供测试", "text": text}


def write_records(path: Path, records: list[dict[str, str]]) -> None:
    """把测试文档写成 UTF-8 JSONL。开发者：Jan。"""
    path.write_text("".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in records), encoding="utf-8")


class TokenizerTests(unittest.TestCase):
    """检查特殊标记、稳定建表及词表文件格式。开发者：Jan。"""

    def test_chinese_round_trip_after_reload(self):
        """带标点、空格及换行的已知中文可无损往返。开发者：Jan。"""
        # 将标点、行内空格和换行一并纳入词表，检查保存重载不会偷偷清洗输入。
        text = "清晨， 薄雾散去。\n窗台亮了。"
        tokenizer = CharTokenizer.fit([text])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"
            tokenizer.save(path)
            loaded = CharTokenizer.load(path)
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        # 固定边界符 ID，并检查重载后编码结果及解码原文仍逐项一致。
        self.assertEqual((ids[0], ids[-1]), (3, 2))
        self.assertEqual(ids, loaded.encode(text, add_bos=True, add_eos=True))
        self.assertEqual(loaded.decode(ids), text)
        # 跳过结构性特殊符号时仍保留 UNK 的替换字符，不能把未知内容静默吞掉。
        self.assertEqual(loaded.decode([0, 1, 2, 3], skip_special_tokens=False), "<pad><unk><eos><bos>")
        self.assertEqual(loaded.decode([0, 1, 2, 3]), "\ufffd")

    def test_vocab_limit_and_stable_ties(self):
        """词表按字符频次及码点排序，且不为达到上限填充词表。开发者：Jan。"""
        # 仅给普通字符留下两个位置；甲胜在频次，丙与乙同频时按码点决胜。
        first = CharTokenizer.fit(["甲甲", "丙", "乙"], vocab_size=6)
        second = CharTokenizer.fit(["乙丙甲甲"], vocab_size=6)
        self.assertEqual(first.vocab_size, 6)
        self.assertEqual(first.encode("甲丙乙"), [4, 5, 1])
        self.assertEqual(first.encode("甲丙乙"), second.encode("甲丙乙"))
        # 上限不是扩充目标；空语料或只有特殊符号容量的词表均不可用。
        self.assertEqual(CharTokenizer.fit(["甲"]).vocab_size, 5)
        with self.assertRaises(ValueError):
            CharTokenizer.fit([""])
        with self.assertRaises(ValueError):
            CharTokenizer.fit(["甲"], vocab_size=4)

    def test_invalid_vocab_and_id(self):
        """重复字符、越界 ID 与损坏的特殊标记顺序均应报错。开发者：Jan。"""
        with self.assertRaises(ValueError):
            CharTokenizer(["中", "中"])
        with self.assertRaises(ValueError):
            CharTokenizer(["中"]).decode([-1])
        # JSON 结构看似合法但交换了 PAD/UNK 的固定位置，加载时必须拒绝。
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"
            path.write_text(json.dumps({"type": "character", "version": 1,
                                       "special_tokens": ["<unk>", "<pad>", "<eos>", "<bos>"],
                                       "characters": ["中"]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                CharTokenizer.load(path)


class PreparationTests(unittest.TestCase):
    """检查原始语料清洗、去重、分组隔离与统计。开发者：Jan。"""

    def test_clean_and_skip_empty_documents(self):
        """空白文档被统计并跳过；换行、行内空白和组合字符被规范化。开发者：Jan。"""
        # 一条输入同时覆盖 CRLF、制表符、重复空白和 Unicode NFC 组合归一化。
        self.assertEqual(clean_text(" \r\n 清晨，\t 雨停。\r e\u0301 \n"), "清晨， 雨停。\né")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "raw.jsonl"
            write_records(path, [record("1", "a", " \n\t "), record("2", "a", " 窗  亮。 ")])
            docs, counts, digest = read_records(path)
            self.assertEqual(counts, {"input_records": 2, "empty_documents_removed": 1})
            self.assertEqual([(doc["id"], doc["text"]) for doc in docs], [("2", "窗 亮。")])
            # 指纹绑定原始文件字节，不应随清洗结果或空白文档剔除而变化。
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_bad_input_has_line_number(self):
        """拒绝坏 JSON、重复 ID 和乱码，错误指出输入行号。开发者：Jan。"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "raw.jsonl"
            # 首行留空仍占物理行号，错误定位不能按有效记录重新编号。
            path.write_text("\n{broken\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"raw\.jsonl:2:"):
                read_records(path)
            write_records(path, [record("1", "a", "甲"), record("1", "b", "乙")])
            with self.assertRaisesRegex(ValueError, r"raw\.jsonl:2:.*重复文档 ID"):
                read_records(path)
            write_records(path, [record("1", "a", "乱码\ufffd")])
            with self.assertRaisesRegex(ValueError, r"raw\.jsonl:1:.*替换字符"):
                read_records(path)

    def test_duplicate_text_links_related_groups(self):
        """跨组重复造成的关联具有传递性；其余同组文档保留并归到同一组。开发者：Jan。"""
        # 重复的早晨连接 a/b，重复的午后连接 b/c，傍晚虽不重复也必须随组归并。
        records = [record("1", "a", "早晨。"), record("2", "b", "早晨。"),
                   record("3", "b", "午后。"), record("4", "c", "午后。"),
                   record("5", "c", "傍晚。"), record("6", "d", "夜里。"), record("7", "e", "黎明。")]
        docs, removed = deduplicate_records(records)
        self.assertEqual(removed, 2)
        self.assertEqual({doc["id"]: doc["group"] for doc in docs},
                         {"1": "a", "3": "a", "5": "a", "6": "d", "7": "e"})
        splits = split_records(docs, seed=42)
        self.assertEqual(sum(any(doc["group"] == "a" for doc in split) for split in splits.values()), 1)
        # 三篇保留文档可能仍只有一个关联组，不能按文档数量判断能否三分。
        with self.assertRaisesRegex(ValueError, "至少需要 3"):
            split_records(docs[:3], seed=42)

    def test_manifest_split_reproducible_and_no_vocab_leakage(self):
        """相同输入和种子产生相同文件；保留集独有字符不进入词表。开发者：Jan。"""
        # 每组末尾附独有字符，使词表泄漏可被直接观察；另加同组新文和精确重复文档。
        records = [record(str(i), f"group-{i:02}", "同一清晨，" + chr(0x4E20 + i)) for i in range(20)]
        records += [record("extra", "group-00", "同一清晨。"), record("duplicate", "group-00", records[0]["text"])]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "raw.jsonl"
            write_records(source, records)
            first, second = root / "a", root / "b"
            manifest = prepare_data(source, first, seed=42)
            self.assertEqual(manifest, prepare_data(source, second, seed=42))
            self.assertEqual(manifest["counts"]["documents_retained"], 21)
            self.assertEqual(manifest["counts"]["duplicate_documents_removed"], 1)
            self.assertEqual([manifest["splits"][name]["groups"] for name in ("train", "val", "test")], [18, 1, 1])
            # 对照两次产物字节和清单哈希，同时累计组集合检查三个切分互斥。
            tokenizer = CharTokenizer.load(first / "tokenizer.json")
            all_groups = set()
            for name, stats in manifest["splits"].items():
                first_file = first / stats["file"]
                data = first_file.read_bytes()
                self.assertEqual(data, (second / stats["file"]).read_bytes())
                self.assertEqual(hashlib.sha256(data).hexdigest(), stats["sha256"])
                docs = [json.loads(line) for line in data.decode("utf-8").splitlines()]
                groups = {doc["group"] for doc in docs}
                self.assertTrue(all_groups.isdisjoint(groups))
                all_groups |= groups
                # 留出集独有末字应编码为 UNK；额外文档不带此探针字符，故单独排除。
                for doc in docs:
                    if name != "train" and doc["id"] != "extra":
                        self.assertEqual(tokenizer.encode(doc["text"])[-1], tokenizer.unk_token_id)
                # 小窗口重叠仅提供上下文，不得让清单中的有效目标数重复或丢失。
                windows = CausalTextDataset.from_jsonl(first_file, tokenizer, block_size=4)
                self.assertEqual(sum(len(window) - 1 for window in windows), stats["target_tokens"])
            token_file = first / "tokenizer.json"
            self.assertEqual(hashlib.sha256(token_file.read_bytes()).hexdigest(), manifest["tokenizer"]["sha256"])
            self.assertEqual(token_file.read_bytes(), (second / "tokenizer.json").read_bytes())
            with self.assertRaises(FileExistsError):
                prepare_data(source, first)


class BatchTests(unittest.TestCase):
    """检查窗口覆盖、填充语义和真实文本接入模型。开发者：Jan。"""

    def test_windows_preserve_boundary_targets(self):
        """即使块长为 2，也保留每个目标恰好一次且不跨文档。开发者：Jan。"""
        texts = ["春夏秋冬。", "雨。"]
        tokenizer = CharTokenizer.fit(texts)
        # 期望序列包含每篇 EOS、不包含 BOS；窗口首 token 只作上下文而不计为目标。
        expected = [target for text in texts for target in tokenizer.encode(text, add_eos=True)]
        for size in (2, 3, 4, 7, 16):
            with self.subTest(block_size=size):
                # 从最小合法块长跨到整篇可装下的块长，并确认纯空白文档不生成样本。
                windows = list(CausalTextDataset([*texts, " \n"], tokenizer, size))
                self.assertTrue(all(2 <= len(ids) <= size for ids in windows))
                self.assertEqual([token for ids in windows for token in ids[1:]], expected)
                # 每篇仅一个 BOS/EOS，防止切块时额外插入边界或拼接不同文档。
                self.assertEqual(sum(ids[0] == tokenizer.bos_token_id for ids in windows), 2)
                self.assertEqual(sum(ids[-1] == tokenizer.eos_token_id for ids in windows), 2)
        with self.assertRaises(ValueError):
            CausalTextDataset(texts, tokenizer, block_size=1)

    def test_batch_alignment_and_padding(self):
        """右补齐不改变实际标签，移位后的目标数排除每行首项与 PAD。开发者：Jan。"""
        # 第二行含真实 UNK 且短一格，用于区分“未知目标有效”和“补齐目标忽略”。
        batch = collate_batch([[3, 4, 5, 2], [3, 1, 2]])
        self.assertEqual(batch.input_ids.tolist(), [[3, 4, 5, 2], [3, 1, 2, 0]])
        self.assertEqual(batch.labels.tolist(), [[3, 4, 5, 2], [3, 1, 2, IGNORE_INDEX]])
        self.assertEqual(batch.attention_mask.tolist(), [[1, 1, 1, 1], [1, 1, 1, 0]])
        # 两行有效目标分别是 3 和 2，标签只在损失计算时移位一次。
        self.assertEqual(batch.num_targets, 5)
        self.assertEqual(batch.num_targets, int(batch.labels[:, 1:].ne(IGNORE_INDEX).sum()))
        # 空批、无下一 token 的短窗口和原始窗口携带 PAD 都应在拼批前拒绝。
        for windows in ([], [[3]], [[3, 0]]):
            with self.assertRaises(ValueError):
                collate_batch(windows)

    def test_processed_demo_one_optimizer_update(self):
        """用独立合成夹具检查损失与参数更新，不依赖未公开语料。开发者：Jan。"""
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "raw.jsonl"
            # 多种句长让真实准备链路产生可验证的右补齐，而不是全等长的退化批次。
            texts = [
                "雨停了。",
                "窗台上的花开了。",
                "清晨，我把门口的落叶扫进簸箕。",
                "午后，阳光照着桌上的杯子，水面轻轻摇晃。",
                "晚饭后，我沿着小路散步，听见远处传来几声鸟鸣。",
                "夜里起了风，我关好窗户，把第二天要看的书放在桌边。",
            ]
            write_records(source, [record(str(i), f"scene-{i}", text) for i, text in enumerate(texts)])
            output = Path(temp) / "prepared"
            manifest = prepare_data(source, output)
            tokenizer = CharTokenizer.load(output / "tokenizer.json")
            training = CausalTextDataset.from_jsonl(output / "train.jsonl", tokenizer, block_size=48)
            self.assertEqual(sum(len(ids) - 1 for ids in training), manifest["splits"]["train"]["target_tokens"])
            batch = next(iter(DataLoader(training, batch_size=2, collate_fn=collate_batch)))
            # 确认所取批次确实有有效监督及补齐，再测试掩码传递和数值稳定性。
            self.assertGreater(batch.num_targets, 0)
            self.assertTrue(batch.attention_mask.eq(0).any())
            model = SkeletonModel(SkeletonConfig(
                vocab_size=tokenizer.vocab_size, hidden_size=32, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
                max_position_embeddings=48, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            ))
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            before = model.embed_tokens.weight.detach().clone()
            logits, _ = model(batch.input_ids, attention_mask=batch.attention_mask)
            self.assertEqual(tuple(logits.shape), (*batch.input_ids.shape, tokenizer.vocab_size))
            loss = causal_lm_loss(logits, batch.labels)
            self.assertTrue(torch.isfinite(loss))
            # 检查有限梯度后再核对嵌入确实更新，避免只验证前向可运行却没有学习。
            optimizer.zero_grad()
            loss.backward()
            self.assertTrue(torch.isfinite(model.embed_tokens.weight.grad).all())
            optimizer.step()
            self.assertFalse(torch.equal(before, model.embed_tokens.weight.detach()))


if __name__ == "__main__":
    unittest.main()
