"""检验离线续写、重载一致性及基线评估的计数和数据完整性。开发者：Jan。"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import torch

from config import SkeletonConfig
from dataset import CausalTextDataset
from evaluate import count_targets, evaluate_export, unigram_nll
from generate import generate
from infer import continue_text, load_export
from model import SkeletonModel
from prepare_data import prepare_data
from tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parents[1]
CPU = torch.device("cpu")


def invoke(script: str, *args: str | Path) -> subprocess.CompletedProcess[str]:
    """在独立进程运行离线命令，固定 CPU 线程。开发者：Jan。"""
    command = [sys.executable, "-B", str(ROOT / script), "--cpu-threads", "1", *map(str, args)]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=30)


class InferenceEvaluationTests(unittest.TestCase):
    """用小型临时导出与人工可算的数据覆盖关键边界。开发者：Jan。"""

    def setUp(self) -> None:
        """建立隔离语料和模型目录，固定测试线程与随机数。开发者：Jan。"""
        # 登记原始线程与 RNG 状态的恢复，保证固定种子不会影响其他测试。
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(2026)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data"
        self.export = self.root / "best"
        raw = self.root / "raw.jsonl"
        # 文本长度逐条增加且各自成组，为窗口计数和训练/留出隔离提供非等长夹具。
        raw.write_text("".join(json.dumps({"id": str(i), "group": str(i), "source": "单测", "license": "单测",
                                          "text": "甲乙丙，" * (i + 1) + "。"}, ensure_ascii=False) + "\n"
                               for i in range(5)), encoding="utf-8")
        self.manifest = prepare_data(raw, self.data)
        self.tokenizer = CharTokenizer.load(self.data / "tokenizer.json")
        # 八个位置的小上下文使长度边界易于精确构造，导出权重供重载和 CLI 共用。
        self.model = SkeletonModel(SkeletonConfig(vocab_size=self.tokenizer.vocab_size, hidden_size=16,
                                                  num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                                  intermediate_size=32, max_position_embeddings=8)).eval()
        self.model.save_pretrained(str(self.export))
        self.tokenizer.save(self.export / "tokenizer.json")

    def test_export_greedy_ids_match_new_process(self) -> None:
        """同设备下内存模型、严格重载和 CLI 生成完全相同的贪心 ID。开发者：Jan。"""
        # 雪人不在训练词表内，重载一致性与未知字符统计可同时检查。
        prompt = "甲乙☃"
        expected = continue_text(self.model, self.tokenizer, prompt, max_new_tokens=4)
        reloaded, tokenizer = load_export(self.export, CPU)
        self.assertEqual(continue_text(reloaded, tokenizer, prompt, max_new_tokens=4), expected)
        actual = invoke("infer.py", "--model", self.export, "--prompt", prompt, "--max-new-tokens", "4", "--json")
        # 独立进程的输出需与内存推理逐 token 一致，且保留原提示与 CPU 缓存标记。
        self.assertEqual(actual.returncode, 0, actual.stderr)
        result = json.loads(actual.stdout)
        self.assertEqual(result["generated_token_ids"], expected.generated_token_ids)
        self.assertEqual(result["prompt"], prompt)
        self.assertEqual(result["prompt_unk_count"], 1)
        self.assertTrue(result["used_kv_cache"])

    def test_cpu_generation_matches_full_prefix(self) -> None:
        """CPU 缓存解码与每步重算前缀的 token 一致。开发者：Jan。"""
        ids = torch.tensor([self.tokenizer.encode("甲乙", add_bos=True)])
        # 保持模型、输入和贪心策略相同，仅改变是否使用 KV 缓存。
        cached = generate(self.model, ids, max_new_tokens=4, do_sample=False)
        recomputed = generate(self.model, ids, max_new_tokens=4, do_sample=False, use_cache=False)
        self.assertTrue(torch.equal(cached, recomputed))

    @unittest.skipUnless(torch.backends.mps.is_available(), "本机没有 MPS")
    def test_mps_generation_recomputes_prefix(self) -> None:
        """MPS 续写只走完整前缀，避免单 token 缓存路径上的后端偏差。开发者：Jan。"""
        model, tokenizer = load_export(self.export, torch.device("mps"))
        ids = tokenizer.encode("甲乙", add_bos=True)
        suppressed = [tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.unk_token_id]
        expected = []
        # 独立手算完整前缀解码：取末位分数、屏蔽特殊候选，并在 EOS 立即停止。
        with torch.no_grad():
            for _ in range(4):
                logits, _ = model(torch.tensor([ids + expected], device="mps"))
                logits = logits[0, -1].cpu()
                logits[suppressed] = float("-inf")
                expected.append(logits.argmax().item())
                if expected[-1] == tokenizer.eos_token_id:
                    break
        actual = continue_text(model, tokenizer, "甲乙", max_new_tokens=4)
        # 除 token 一致外，还要确认 MPS 没有误走 CPU 使用的缓存路径。
        self.assertFalse(actual.used_kv_cache)
        self.assertEqual(actual.generated_token_ids, expected)

    def test_eos_empty_prompt_and_invalid_context(self) -> None:
        """全零分数在屏蔽 PAD/BOS/UNK 后首步选 EOS；严格检查两类超长。开发者：Jan。"""
        # 清零权重制造并列分数，空提示仅补 BOS，最小合法候选应为 EOS。
        with torch.no_grad():
            for param in self.model.parameters():
                param.zero_()
        result = continue_text(self.model, self.tokenizer, "", max_new_tokens=7)
        self.assertEqual(result.prompt_tokens, 1)
        self.assertEqual(result.continuation, "")
        self.assertEqual(result.generated_token_ids, [self.tokenizer.eos_token_id])
        self.assertTrue(result.stopped_on_eos)
        # 分别覆盖提示含 BOS 已占满八个位置，以及仍有空位但请求续写超过余额。
        with self.assertRaisesRegex(ValueError, "未留出续写位置"):
            continue_text(self.model, self.tokenizer, "甲" * 7, max_new_tokens=1)
        with self.assertRaisesRegex(ValueError, "最多允许续写 3"):
            continue_text(self.model, self.tokenizer, "甲" * 4, max_new_tokens=4)
        # 非有限温度和零长度预算都应在生成前按参数错误拒绝。
        with self.assertRaisesRegex(ValueError, "有限正数"):
            continue_text(self.model, self.tokenizer, "", max_new_tokens=1, temperature=float("nan"))
        with self.assertRaisesRegex(ValueError, "正整数"):
            continue_text(self.model, self.tokenizer, "", max_new_tokens=0)

    def test_sampling_repeatable_and_suppressed(self) -> None:
        """同一 CPU 种子可重现采样；即使极小温度也不产生非法候选。开发者：Jan。"""
        # 关闭 top-k 截断并保留全部概率质量，重复种子应复现完整采样结果。
        torch.manual_seed(77)
        first = continue_text(self.model, self.tokenizer, "甲", max_new_tokens=6, sample=True, top_k=0, top_p=1.0)
        torch.manual_seed(77)
        second = continue_text(self.model, self.tokenizer, "甲", max_new_tokens=6, sample=True, top_k=0, top_p=1.0)
        self.assertEqual(first, second)
        # 极小温度触及数值稳定性边界，仍不能让被屏蔽的特殊 token 重新成为候选。
        narrow = continue_text(self.model, self.tokenizer, "甲", max_new_tokens=6, sample=True, temperature=1e-100)
        for result in (first, narrow):
            self.assertFalse({self.tokenizer.pad_token_id, self.tokenizer.unk_token_id,
                              self.tokenizer.bos_token_id}.intersection(result.generated_token_ids))

    def test_export_rejects_inconsistent_configuration(self) -> None:
        """推理在权重加载前校验配置和词表的边界符 ID。开发者：Jan。"""
        path = self.export / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        # 只改配置中的 EOS，使其与 PAD 冲突，避免把权重损坏误当成配置校验。
        config["eos_token_id"] = 0
        path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "PAD/EOS"):
            load_export(self.export, CPU)

    def test_unigram_matches_hand_calculation_with_window_boundaries(self) -> None:
        """短窗口中的重叠不重复计数，BOS/PAD 不计，未见目标采用加一。开发者：Jan。"""
        tokenizer = CharTokenizer(["甲", "乙"])
        a, b = tokenizer.encode("甲乙")
        # 五个正文字目标加两篇各自的 EOS 应恰为七个目标，不重复计算窗口重叠。
        train = CausalTextDataset(["甲甲乙甲", "乙"], tokenizer, block_size=3)
        train_counts = count_targets(train, {"documents": 2, "target_tokens": 7, "characters": 5,
                                            "unk_characters": 0}, tokenizer, "train")
        self.assertEqual(train_counts, Counter({a: 3, b: 2, tokenizer.eos_token_id: 2}))
        # 两个丙映射为训练计数中未出现的 UNK，最短窗口仍应各计一次。
        evaluated = CausalTextDataset(["甲丙丙"], tokenizer, block_size=2)
        evaluated_counts = count_targets(evaluated, {"documents": 1, "target_tokens": 4, "characters": 3,
                                                    "unk_characters": 2}, tokenizer, "val")
        # 加一平滑分母为 7+6=13，甲、UNK、EOS 的分子分别为 4、1、3。
        expected = (math.log(13 / 4) + 2 * math.log(13) + math.log(13 / 3)) / 4
        self.assertAlmostEqual(unigram_nll(train_counts, evaluated_counts, tokenizer.vocab_size), expected)

    def test_eval_uniform_model_and_split_isolation(self) -> None:
        """均匀模型 NLL 等于 ln(V)，验证可在测试文件不存在时运行。开发者：Jan。"""
        # 全零 logits 对所有词给出相同概率，提供不依赖模型学习的 NLL 理论值。
        with torch.no_grad():
            for param in self.model.parameters():
                param.zero_()
        self.model.save_pretrained(str(self.export))
        held_out = self.data / "test.jsonl"
        contents = held_out.read_bytes()
        # 暂时移除测试文件，验证 val 路径不会误读或校验未请求的切分。
        held_out.unlink()
        val = evaluate_export(self.export, self.data, "val", CPU, batch_size=2)
        self.assertEqual(val["target_tokens"], self.manifest["splits"]["val"]["target_tokens"])
        self.assertAlmostEqual(val["model"]["nll"], math.log(self.tokenizer.vocab_size), places=6)
        self.assertIsNone(val["test_nll_gate_passed"])
        self.assertNotIn("test.jsonl", val["data_sha256"])
        # 恢复测试集后才记录其指纹，并以相对基线至少降低 10% 判定测试门槛。
        held_out.write_bytes(contents)
        test = evaluate_export(self.export, self.data, "test", CPU)
        self.assertEqual(test["target_tokens"], self.manifest["splits"]["test"]["target_tokens"])
        self.assertIn("test.jsonl", test["data_sha256"])
        self.assertEqual(test["test_nll_gate_passed"], test["model"]["nll"] <= 0.9 * test["baseline"]["nll"])

    def test_eval_rejects_hash_and_mapping_mismatch(self) -> None:
        """拦截切分内容被改动，以及大小相同但 ID 顺序不同的词表。开发者：Jan。"""
        path = self.data / "val.jsonl"
        contents = path.read_bytes()
        # 仅增加空行也改变原始字节指纹，不能因可解析记录不变而放行。
        path.write_bytes(contents + b"\n")
        with self.assertRaisesRegex(ValueError, "哈希不一致.*val.jsonl"):
            evaluate_export(self.export, self.data, "val", CPU)
        path.write_bytes(contents)
        path = self.export / "tokenizer.json"
        vocab = json.loads(path.read_text(encoding="utf-8"))
        # 恢复切分后只反转字符 ID 顺序，验证词表大小相等不足以判定兼容。
        vocab["characters"].reverse()
        path.write_text(json.dumps(vocab), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "tokenizer.json 不同"):
            evaluate_export(self.export, self.data, "val", CPU)

    def test_eval_cli_report_and_run_record(self) -> None:
        """CLI 写同一报告且不覆盖；训练记录的错误哈希会被拒绝。开发者：Jan。"""
        run = self.root / "run.json"
        # 模型配置正确但缺少数据指纹，训练记录仍不能作为有效来源凭据。
        run.write_text(json.dumps({"model": self.model.config.to_dict(), "data_sha256": {}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "训练记录的数据哈希"):
            evaluate_export(self.export, self.data, "val", CPU, run=run)
        report = self.root / "eval.json"
        args = ("--model", self.export, "--data", self.data, "--report", report)
        done = invoke("evaluate.py", *args)
        self.assertEqual(done.returncode, 0, done.stderr)
        saved = report.read_text(encoding="utf-8")
        self.assertEqual(done.stdout, saved)
        # 同参数再次执行必须拒绝覆盖，且已有报告内容逐字不变。
        again = invoke("evaluate.py", *args)
        self.assertNotEqual(again.returncode, 0)
        self.assertIn("报告已存在", again.stderr)
        self.assertEqual(report.read_text(encoding="utf-8"), saved)


if __name__ == "__main__":
    unittest.main()
