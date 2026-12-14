"""验证公开合成数据、分组校验和清单可直接供训练读取。开发者：Jan。"""

import json
import tempfile
import unittest
from pathlib import Path

from expand_vocab import plan_expansion, training_characters
from make_demo_data import make_demo
from prepare_data import file_sha256
from qa_data import freeze_qa
from sft import read_training_splits
from tokenizer import CharTokenizer


class DemoDataTests(unittest.TestCase):
    """只在临时目录生成小型数据，不读取用户的旧样本。开发者：Jan。"""

    def setUp(self) -> None:
        """为每个测试生成独立正文与问答目录。开发者：Jan。"""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.demo = Path(temporary.name) / 'demo'
        make_demo(self.demo)
        self.qa = self.demo / 'qa'

    def test_training_compatible(self) -> None:
        """三份切分哈希正确，并可只按 QA 训练集扩表和编码。开发者：Jan。"""
        for directory in (self.demo / 'text', self.qa):
            manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
            for name in ('train', 'val', 'test'):
                self.assertEqual(manifest['splits'][name]['sha256'], file_sha256(directory / f'{name}.jsonl'))
        original = CharTokenizer.load(self.demo / 'text' / 'tokenizer.json')
        counts, _ = training_characters(self.qa / 'train.jsonl', 'qa')
        tokenizer, _ = plan_expansion(original, counts, None)
        examples, _ = read_training_splits(self.qa, tokenizer, 256)
        self.assertEqual({key: len(rows) for key, rows in examples.items()}, {'train': 4, 'val': 1})

    def test_no_overwrite(self) -> None:
        """已有演示目录和清单均不能被覆盖。开发者：Jan。"""
        with self.assertRaises(FileExistsError):
            make_demo(self.demo)
        with self.assertRaises(FileExistsError):
            freeze_qa(self.qa)

    def test_bad_holdout_not_frozen(self) -> None:
        """问法组跨切分、空白组或多行内容都不能得到新清单。开发者：Jan。"""
        manifest = self.qa / 'manifest.json'
        manifest.unlink()
        first = json.loads((self.qa / 'train.jsonl').read_text(encoding='utf-8').splitlines()[0])
        for group, answer in [(first['group'], '1'), (' ', '1'), ('other', '1\n2')]:
            with self.subTest(group=group):
                row = {'query': '新的问题', 'response': answer, 'group': group}
                (self.qa / 'test.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
                with self.assertRaises(ValueError):
                    freeze_qa(self.qa)
                self.assertFalse(manifest.exists())
