"""验证自动问答模板与原始续写模式的兼容性及真实 CLI 行为。开发者：Jan。"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import torch

from config import SkeletonConfig
from expand_vocab import qa_prompt as expansion_prompt
from infer import continue_text, main, qa_prompt
from model import SkeletonModel
from sft import encode_qa
from tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parents[1]


def run_inference(*args: str | Path) -> subprocess.CompletedProcess[str]:
    """在新进程调用推理入口，使用单个 CPU 线程且不写字节码。开发者：Jan。"""
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "infer.py"), "--cpu-threads", "1", *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )


class QuestionInferenceTests(unittest.TestCase):
    """使用临时小模型验证模板、输出、输入互斥与上下文边界。开发者：Jan。"""

    def setUp(self) -> None:
        """创建隔离的 32 位置模型，并在测试结束时恢复线程和随机状态。开发者：Jan。"""
        # 恢复钩子先于固定随机环境注册，避免本测试的线程数和种子影响其他用例。
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(2026)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.export = Path(temporary.name) / "model"
        # 词表包含角色模板、换行和空格，但不含后续专门测试的雪人字符。
        self.tokenizer = CharTokenizer(dict.fromkeys("用户：\n助手你是谁？我是小书童。甲乙 "))
        self.model = SkeletonModel(SkeletonConfig(
            vocab_size=self.tokenizer.vocab_size, hidden_size=16,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            intermediate_size=32, max_position_embeddings=32,
        )).eval()
        self.model.save_pretrained(str(self.export))
        self.tokenizer.save(self.export / "tokenizer.json")

    def test_template_shared_with_expansion_and_sft(self) -> None:
        """训练、扩词表与推理使用同一个函数，问题原文与真实换行不变。开发者：Jan。"""
        # 校验函数对象相同，而非仅比较某个示例输出，防止各入口复制模板后分叉。
        self.assertIs(expansion_prompt, qa_prompt)
        query = " 你是谁？ "
        expected = "用户： 你是谁？ \n助手："
        # 两端空格与真实换行必须保留，不能改成反斜杠加 n 的字面文本。
        self.assertEqual(qa_prompt(query), expected)
        self.assertNotIn("\\n", qa_prompt(query))
        encoded = encode_qa(query, "我是小书童。", self.tokenizer, 32)
        # SFT 的提示段需与推理模板含 BOS 的编码逐 ID 对齐。
        self.assertEqual(encoded.input_ids[:encoded.prefix_length],
                         self.tokenizer.encode(expected, add_bos=True))

    def test_question_json_equals_manual_template(self) -> None:
        """自动包装与手写完整模板在新进程中得到完全相同的 JSON 与 token。开发者：Jan。"""
        common = ("--model", self.export, "--max-new-tokens", "4", "--json")
        # 只切换输入入口，保持导出模型与解码参数相同，隔离自动模板的影响。
        automatic = run_inference(*common, "--question", "你是谁？")
        manual = run_inference(*common, "--prompt", "用户：你是谁？\n助手：")
        self.assertEqual(automatic.returncode, 0, automatic.stderr)
        self.assertEqual(manual.returncode, 0, manual.stderr)
        actual = json.loads(automatic.stdout)
        self.assertEqual(actual, json.loads(manual.stdout))
        self.assertEqual(actual["prompt"], "用户：你是谁？\n助手：")
        # 模板字符全在词表中，字符级提示长度只需额外计入一个 BOS。
        self.assertEqual(actual["prompt_tokens"], len(actual["prompt"]) + 1)
        self.assertEqual(actual["prompt_unk_count"], 0)
        expected = continue_text(self.model, self.tokenizer, qa_prompt("你是谁？"), max_new_tokens=4)
        # 跨进程 JSON 的生成 ID 还要与内存模型一致，避免仅两个 CLI 路径同错。
        self.assertEqual(actual["generated_token_ids"], expected.generated_token_ids)

    def test_question_default_outputs_only_answer(self) -> None:
        """问答默认不回显角色前缀，与旧模式的纯续写输出完全相同。开发者：Jan。"""
        common = ("--model", self.export, "--max-new-tokens", "4")
        # 对照问答默认、问答显式纯续写及原始提示纯续写三种输出约定。
        automatic = run_inference(*common, "--question", "你是谁？")
        explicit = run_inference(*common, "--question", "你是谁？", "--continuation-only")
        manual = run_inference(*common, "--prompt", qa_prompt("你是谁？"), "--continuation-only")
        for result in (automatic, explicit, manual):
            self.assertEqual(result.returncode, 0, result.stderr)
        expected = continue_text(self.model, self.tokenizer, qa_prompt("你是谁？"), max_new_tokens=4)
        # 终端只打印答案和结束换行，不能把角色前缀或问题再次回显。
        self.assertEqual(automatic.stdout, expected.continuation + "\n")
        self.assertEqual(automatic.stdout, explicit.stdout)
        self.assertEqual(automatic.stdout, manual.stdout)

    def test_raw_prompt_output_and_empty_prompt_unchanged(self) -> None:
        """原始模式不加模板，仍回显多行原文，空字符串仍仅包含 BOS。开发者：Jan。"""
        # 原始模式允许多行及两端空白，新增问答入口不能收紧旧模式输入。
        prompt = " 甲\n乙 "
        expected = continue_text(self.model, self.tokenizer, prompt, max_new_tokens=4)
        result = run_inference("--model", self.export, "--prompt", prompt, "--max-new-tokens", "4")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, prompt + expected.continuation + "\n")
        # 显式传入空字符串与完全未提供输入不同：前者仍是合法 BOS 起始续写。
        empty = run_inference("--model", self.export, "--prompt", "", "--max-new-tokens", "4", "--json")
        self.assertEqual(empty.returncode, 0, empty.stderr)
        actual = json.loads(empty.stdout)
        self.assertEqual(actual["prompt"], "")
        self.assertEqual(actual["prompt_tokens"], 1)
        self.assertEqual(actual["generated_token_ids"],
                         continue_text(self.model, self.tokenizer, "", max_new_tokens=4).generated_token_ids)

    def test_question_preserves_whitespace_and_reports_unknown(self) -> None:
        """非空问题不被 strip 或重写，新增未知字符计数基于完整实际提示。开发者：Jan。"""
        # 保留两端空格且仅加入一个未知字符，长度与 UNK 统计分别约束原文保持。
        question = " 你是谁☃？ "
        result = run_inference("--model", self.export, "--question", question,
                               "--max-new-tokens", "4", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        actual = json.loads(result.stdout)
        self.assertEqual(actual["prompt"], qa_prompt(question))
        self.assertEqual(actual["prompt_unk_count"], 1)
        self.assertEqual(actual["prompt_tokens"], len(qa_prompt(question)) + 1)

    def test_invalid_question_and_ambiguous_cli_rejected_before_loading(self) -> None:
        """拒绝空白、多行、重复模式与缺失输入，并且不会为这些错误加载模型。开发者：Jan。"""
        # 区分空白、两种换行、误传完整模板、互斥参数及缺失输入的错误诊断。
        cases = (
            (["--question", ""], "非空单行"),
            (["--question", " \t "], "非空单行"),
            (["--question", "甲\n乙"], "仅接收单行"),
            (["--question", "甲\r乙"], "仅接收单行"),
            (["--question", qa_prompt("你是谁？")], "请用 --prompt"),
            (["--question", "甲", "--prompt", "乙"], "not allowed"),
            ([], "required"),
        )
        # 每例单独监视加载入口，要求参数解析失败早于任何模型加载。
        for arguments, message in cases:
            with self.subTest(arguments=arguments), patch("infer.load_export") as loader:
                error_text = io.StringIO()
                with redirect_stderr(error_text), self.assertRaises(SystemExit) as raised:
                    main(["--model", str(self.export), *arguments])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, error_text.getvalue())
                loader.assert_not_called()

    def test_question_context_counts_template_and_bos(self) -> None:
        """模板和 BOS 都占用上下文；贴边有效，超预算时不静默截断。开发者：Jan。"""
        # 23 个正文字符加 7 个模板字符及 BOS 共 31 个位置，恰好只剩一次续写。
        valid = run_inference("--model", self.export, "--question", "甲" * 23,
                              "--max-new-tokens", "1", "--json")
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertEqual(json.loads(valid.stdout)["prompt_tokens"], 31)
        # 提示不变但申请两个新 token，应报告剩余额度而非缩短用户预算。
        budget_overflow = run_inference("--model", self.export, "--question", "甲" * 23,
                                        "--max-new-tokens", "2")
        self.assertEqual(budget_overflow.returncode, 2)
        self.assertIn("最多允许续写 1", budget_overflow.stderr)
        # 再增加一个正文字符后提示占满 32 个位置，连一次续写也必须拒绝。
        prompt_overflow = run_inference("--model", self.export, "--question", "甲" * 24,
                                        "--max-new-tokens", "1")
        self.assertEqual(prompt_overflow.returncode, 2)
        self.assertIn("未留出续写位置", prompt_overflow.stderr)


if __name__ == "__main__":
    unittest.main()
