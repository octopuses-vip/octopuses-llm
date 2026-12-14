"""验证只用训练集扩词表、保留权重及严格重载。开发者：Jan。"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from config import SkeletonConfig
from expand_vocab import VOCAB_WEIGHTS, expand_from_training
from infer import MODEL_FILES, continue_text, load_export
from model import SkeletonModel
from tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


class VocabularyExpansionTests(unittest.TestCase):
    """用小模型和隔离数据检查词表扩容。开发者：Jan。"""

    def setUp(self) -> None:
        """准备临时模型和不可被误读的留出文件。开发者：Jan。"""
        # 夹具会固定线程及种子，先登记恢复以免影响同进程后续用例。
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        # 留出文件故意不是合法 JSONL；误读会失败，独有字还可作为字符泄漏探针。
        for name in ("val.jsonl", "test.jsonl"):
            (self.data / name).write_text('不合法的留出数据，含独有字「龘」\n', encoding="utf-8")
        self.train = self.data / "train.jsonl"
        self.src = self.root / "model"
        self.dst = self.root / "expanded"
        self.vocab = CharTokenizer("旧字")
        self.save_base(self.src)

    def save_base(self, path: Path, *, tied: bool = True) -> None:
        """建立固定的小型推理导出，可用非共享输出头。开发者：Jan。"""
        # 固定源权重随机种子，使新增行的可复现性不被源模型差异干扰。
        torch.manual_seed(55)
        model = SkeletonModel(SkeletonConfig(vocab_size=self.vocab.vocab_size, hidden_size=16,
                                              num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                              intermediate_size=32, max_position_embeddings=16,
                                              tie_word_embeddings=tied))
        model.save_pretrained(str(path))
        self.vocab.save(path / "tokenizer.json")

    def write_train(self, *rows: dict[str, str]) -> None:
        """写入测试用的已划分训练切分。开发者：Jan。"""
        self.train.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding="utf-8")

    def test_dry_run_uses_only_train_without_weights(self) -> None:
        """预览不读权重和留出，来源字段中的字符也不计入。开发者：Jan。"""
        # 元数据放入未见字，并删除权重文件，验证预览仅依赖训练正文和旧词表。
        self.write_train({"text": "旧乙甲乙丙甲", "source": "龘"})
        (self.src / "model.pt").unlink()
        report = expand_from_training(self.src, self.data, data_format="text", max_new_chars=2, seed=42,
                                      output=None)
        self.assertFalse(self.dst.exists())
        self.assertEqual(report['distinct_unknown_before'], 3)
        # 最多追加两字：乙与甲同频按码点排序，丙仍未知；四个特殊 ID 及旧字 ID 不动。
        self.assertEqual((report['train_characters'], report['train_unk_before'], report['train_unk_after']), (6, 5, 1))
        self.assertEqual(report['added'], [{'character': '乙', 'id': 6, 'count': 2},
                                           {'character': '甲', 'id': 7, 'count': 2}])

    def test_qa_expansion_preserves_parameters_ids_and_tying(self) -> None:
        """问答和模板都能覆盖；重载后旧 ID 和旧参数逐项相等。开发者：Jan。"""
        # 只提供问答正文，角色前缀及换行应由实际模板纳入待追加字符。
        self.write_train({"query": "天色如何？", "response": "今天是晴天。", "tag": "zh"})
        original_files = {name: (self.src / name).read_bytes() for name in MODEL_FILES}
        before_rng = torch.get_rng_state().clone()
        report = expand_from_training(self.src, self.data, data_format="qa", max_new_chars=None, seed=42,
                                      output=self.dst)
        # 扩容不得消耗调用方 RNG 或改写源三件套，输出也不能夹带额外文件。
        self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
        self.assertEqual(report['train_unk_after'], 0)
        self.assertEqual({name: (self.src / name).read_bytes() for name in MODEL_FILES}, original_files)
        self.assertEqual({path.name for path in self.dst.iterdir()}, set(MODEL_FILES))
        original, old_tokenizer = load_export(self.src, CPU)
        expanded, tokenizer = load_export(self.dst, CPU)
        self.assertEqual(tokenizer.encode("旧字", add_bos=True, add_eos=True),
                         old_tokenizer.encode("旧字", add_bos=True, add_eos=True))
        self.assertEqual(tokenizer.encode("龘z"), [tokenizer.unk_token_id] * 2)
        # 整段模板往返覆盖新增前缀字符；共享输出头还须保留为同一个参数对象。
        sample = "用户：天色如何？\n助手：今天是晴天。"
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)
        self.assertIs(expanded.embed_tokens.weight, expanded.lm_head.weight)
        self.assert_preserved_weights(original, expanded)
        # 通过真实推理接口检查扩容导出可用，且提示词的模板部分不再含 UNK。
        result = continue_text(expanded, tokenizer, "用户：天色如何？\n助手：", max_new_tokens=2)
        self.assertEqual(result.prompt_unk_count, 0)

    def assert_preserved_weights(self, source: SkeletonModel, expanded: SkeletonModel) -> None:
        """逐参数检查除新增词表行之外没有任何变化。开发者：Jan。"""
        after = expanded.state_dict()
        for name, existing in source.state_dict().items():
            # 仅嵌入与输出头允许追加行；它们的旧行及所有骨干参数必须逐元素保持。
            value = after[name][:self.vocab.vocab_size] if name in VOCAB_WEIGHTS else after[name]
            self.assertTrue(torch.equal(existing, value), name)

    def test_untied_head_and_seed_are_preserved(self) -> None:
        """非共享输出头的旧行独立保留；同种子的新行可重复。开发者：Jan。"""
        source = self.root / "untied"
        # 独立输出头是另一条扩容分支，不能沿用共享权重路径而意外绑定两个参数。
        self.save_base(source, tied=False)
        self.write_train({"text": "新字符"})
        other = self.root / "another"
        for output in (self.dst, other):
            expand_from_training(source, self.data, data_format="text", max_new_chars=None, seed=42, output=output)
        before, _ = load_export(source, CPU)
        first, _ = load_export(self.dst, CPU)
        second, _ = load_export(other, CPU)
        # 同种子两次导出的新增参数相同，但单次导出中嵌入与独立输出头的新行应不同。
        self.assertIsNot(first.embed_tokens.weight, first.lm_head.weight)
        self.assert_preserved_weights(before, first)
        for name in VOCAB_WEIGHTS:
            self.assertTrue(torch.equal(first.state_dict()[name], second.state_dict()[name]))
        self.assertFalse(torch.equal(first.embed_tokens.weight[self.vocab.vocab_size:],
                                     first.lm_head.weight[self.vocab.vocab_size:]))

    def test_identical_vocab_still_exports(self) -> None:
        """即使训练集无缺字也能另存，所有权重全部相同。开发者：Jan。"""
        # 空追加集合也走完整另存及重载路径，不能将“无需扩容”误判为不产生导出。
        self.write_train({"text": "旧字"})
        report = expand_from_training(self.src, self.data, data_format="text", max_new_chars=None, seed=42,
                                      output=self.dst)
        self.assertEqual(report['added'], [])
        before, _ = load_export(self.src, CPU)
        after, tokenizer = load_export(self.dst, CPU)
        self.assertEqual(tokenizer.vocab_size, self.vocab.vocab_size)
        self.assert_preserved_weights(before, after)

    def test_rejects_reading_train_symlink(self) -> None:
        """不允许名为 train.jsonl 的符号链接指向留出文件。开发者：Jan。"""
        # 文件名看似训练切分，但真实目标属于留出集，需在读取内容或创建输出前拒绝。
        self.train.symlink_to(self.data / "val.jsonl")
        with self.assertRaisesRegex(ValueError, "普通训练文件"):
            expand_from_training(self.src, self.data, data_format="text", max_new_chars=None, seed=42, output=self.dst)
        self.assertFalse(self.dst.exists())

    def test_rejects_invalid_training_row(self) -> None:
        """不隐式丢弃坏样本，并能定位错误行。开发者：Jan。"""
        # 首行合法、次行缺 response，验证扫描不会只读取第一条或静默跳过损坏记录。
        self.write_train({"query": "问题", "response": "回答"}, {"query": "缺回答"})
        with self.assertRaisesRegex(ValueError, r"train\.jsonl:2:.*response"):
            expand_from_training(self.src, self.data, data_format="qa", max_new_chars=None, seed=42, output=self.dst)
        self.assertFalse(self.dst.exists())

    def test_cli_writes_loadable_export_and_rejects_overwrite(self) -> None:
        """命令行能实际扩容导出，再次写同一路径时明确失败。开发者：Jan。"""
        # “字”已有 ID，实际只应追加“新”，借此检查 CLI 统计与重载后的 ID 一致。
        self.write_train({"text": "新字"})
        command = [sys.executable, '-B', str(ROOT / 'expand_vocab.py'), '--model', str(self.src),
                   '--data', str(self.data), '--output', str(self.dst)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report['new_vocab_size'], self.vocab.vocab_size + 1)
        _, tokenizer = load_export(self.dst, CPU)
        self.assertEqual(tokenizer.encode('新'), [self.vocab.vocab_size])
        # 记录首次产物字节，再次执行同一命令必须报错且不能覆盖已有权重。
        written = (self.dst / 'model.pt').read_bytes()
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('输出已存在', result.stderr)
        self.assertEqual((self.dst / 'model.pt').read_bytes(), written)


if __name__ == '__main__':
    unittest.main()
