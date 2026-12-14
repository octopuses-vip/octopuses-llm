"""验证全参数预训练的加权损失、固定批次学习和跨进程恢复。开发者：Jan。"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from config import SkeletonConfig
from dataset import CausalTextDataset, collate_batch
from generate import generate
from model import SkeletonModel
from prepare_data import prepare_data
from pretrain import TrainingOptions, evaluate_batches, learning_rate, load_data, optimizer_update
from tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parents[1]


def small_model(vocab: int) -> SkeletonModel:
    """构造足够小、没有 dropout 的模型用于比较数值。开发者：Jan。"""
    return SkeletonModel(SkeletonConfig(vocab_size=vocab, hidden_size=32, num_hidden_layers=1,
                                        num_attention_heads=4, num_key_value_heads=2,
                                        intermediate_size=64, max_position_embeddings=32))


def invoke(*arguments: str | Path) -> subprocess.CompletedProcess[str]:
    """启动独立 Python 进程执行预训练 CLI。开发者：Jan。"""
    return subprocess.run([sys.executable, "-B", str(ROOT / "pretrain.py"), *map(str, arguments)],
                          cwd=ROOT, capture_output=True, text=True, timeout=45)


class TrainingTests(unittest.TestCase):
    """检查本地训练的数值语义、版本校验及 CLI。开发者：Jan。"""

    def setUp(self) -> None:
        """为测试固定 CPU 线程数，并在测试后恢复进程设置。开发者：Jan。"""
        # 线程数与 RNG 都登记恢复，确保固定种子的数值比较不污染其他测试。
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_accumulation_matches_joint_update(self) -> None:
        """长度不同的微批梯度与拼成一个大批次的梯度一致。开发者：Jan。"""
        a, b = small_model(10), small_model(10)
        # 两份模型从完全相同的参数出发，排除随机初始化对更新差异的影响。
        b.load_state_dict(a.state_dict())
        # 微批既有不同样本数又有不同有效长度，可检出按批平均而非按目标加权的错误。
        left, right = [[3, 4, 2]], [[3, 5, 6, 7, 2], [3, 5, 8, 2]]
        separate = [collate_batch(left), collate_batch(right)]
        together = [collate_batch(left + right)]
        a.eval()
        loss, count = evaluate_batches(a, iter(separate))
        # 评估结束应保留调用前的 eval 模式；分批与合批的损失和目标总数一致。
        self.assertFalse(a.training)
        expected, expected_count = evaluate_batches(a, iter(together))
        self.assertAlmostEqual(loss, expected, places=6)
        self.assertEqual(count, expected_count)
        # 两种批次组织各完成一次 SGD 更新，逐参数比较以覆盖梯度归一化语义。
        loss_a, tokens_a = optimizer_update(a, torch.optim.SGD(a.parameters(), lr=0.001), separate, 1.0)
        loss_b, tokens_b = optimizer_update(b, torch.optim.SGD(b.parameters(), lr=0.001), together, 1.0)
        self.assertEqual(tokens_a, tokens_b)
        self.assertAlmostEqual(loss_a, loss_b, places=6)
        for pa, pb in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(pa, pb, rtol=1e-5, atol=1e-7)

    def test_learning_rate_schedule(self) -> None:
        """检查预热点、衰减下界和末步允许超出 token 边界。开发者：Jan。"""
        options = TrainingOptions(learning_rate=0.01, warmup_ratio=0.1, min_lr_ratio=0.2)
        # 总预算 100、预热 10 个目标：覆盖预热中点、峰值和余弦衰减中点。
        self.assertAlmostEqual(learning_rate(options, 5, 100), 0.005)
        self.assertAlmostEqual(learning_rate(options, 10, 100), 0.01)
        self.assertAlmostEqual(learning_rate(options, 55, 100), 0.006)
        # 最后完整更新可以越过预算，但学习率不得低于初始值的 20%。
        self.assertAlmostEqual(learning_rate(options, 105, 100), 0.002)

    def test_nonfinite_loss_does_not_update(self) -> None:
        """遇到非有限损失时停止，优化器状态和未损坏权重不被更新。开发者：Jan。"""
        model = small_model(10)
        # 仅破坏归一化权重，使损失非有限；另存未损坏的嵌入作为原地更新哨兵。
        with torch.no_grad():
            model.norm.weight[0] = float("nan")
        before = model.embed_tokens.weight.detach().clone()
        opt = torch.optim.AdamW(model.parameters())
        with self.assertRaisesRegex(FloatingPointError, "NaN/Inf"):
            optimizer_update(model, opt, [collate_batch([[3, 4, 2]])], 1.0)
        # 失败不能创建 AdamW 动量、修改完好权重或残留下一步会用到的梯度。
        self.assertFalse(opt.state)
        self.assertTrue(torch.equal(before, model.embed_tokens.weight))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_fixed_chinese_batch_overfits(self) -> None:
        """mini 模型在不超过 200 步内学会两条指定中文续写。开发者：Jan。"""
        texts = ["清晨，鸟儿在唱歌。", "傍晚，路灯亮起来。"]
        prompts = ["清晨，", "傍晚，"]
        tokenizer = CharTokenizer.fit(texts)
        # 使用同一固定小批反复学习，隔离数据遍历因素，直接检查优化和续写能力。
        architecture = json.loads((ROOT / "configs/mini.json").read_text(encoding="utf-8"))["model"]
        model = SkeletonModel(SkeletonConfig(vocab_size=tokenizer.vocab_size, **architecture))
        batch = collate_batch(list(CausalTextDataset(texts, tokenizer)))
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        initial, _ = evaluate_batches(model, iter([batch]))
        # 每十步检查损失，达到初值的 30% 即停止，但最多只允许两百次完整更新。
        for step in range(1, 201):
            optimizer_update(model, optimizer, [batch], 1.0)
            if step % 10 == 0:
                final, _ = evaluate_batches(model, iter([batch]))
                if final < initial * 0.3:
                    break
        self.assertLess(final, initial * 0.3)
        # 低损失还不足以通过：两个已知前缀的贪心输出都必须还原整条原文。
        for prefix, expected in zip(prompts, texts):
            context = torch.tensor([tokenizer.encode(prefix, add_bos=True)])
            out = generate(model, context, max_new_tokens=16, do_sample=False, eos_token_id=tokenizer.eos_token_id)
            self.assertEqual(tokenizer.decode(out[0].tolist()), expected)
        print(f"fixed-batch: step={step}, loss={initial:.6f} -> {final:.6f}, 2/2 greedy matches", flush=True)

    def test_resume_new_process_matches_continuous(self) -> None:
        """用非零 dropout 和跨轮洗牌，验证断点后样本、参数、AdamW 与损失完全一致。开发者：Jan。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw.jsonl"
            # 不等长的独立文档使断点两侧经历不同批次和跨轮采样状态。
            raw.write_text("".join(json.dumps({"id": str(i), "group": str(i), "source": "测试",
                                               "license": "测试", "text": text}, ensure_ascii=False) + "\n"
                                   for i, text in enumerate(["清晨。", "小鸟在唱歌。", "窗外下雨。", "雨停了。", "傍晚，路灯亮了。"])),
                           encoding="utf-8")
            data = root / "data"
            prepare_data(raw, data)
            (data / "test.jsonl").unlink()  # 训练不读取测试集。
            config = root / "config.json"
            # 非零 dropout 令全局 RNG 恢复成为逐步数值一致的必要条件。
            config.write_text(json.dumps({"model": {"hidden_size": 32, "num_hidden_layers": 1,
                                                      "num_attention_heads": 4, "num_key_value_heads": 2,
                                                      "intermediate_size": 64, "max_position_embeddings": 12,
                                                      "attention_dropout": 0.2},
                                          "training": {"eval_every_tokens": 60, "log_every_steps": 1}}), encoding="utf-8")
            common = ("--data", data)
            new = (*common, "--config", config, "--target-tokens", "220", "--cpu-threads", "1")
            first, second = root / "continuous", root / "resumed"
            # 一路连续完成，另一路在有效目标阈值暂停；两路均由独立 CLI 进程运行。
            for result in (invoke(*new, "--output", first),
                           invoke(*new, "--output", second, "--pause-at-tokens", "75")):
                self.assertEqual(result.returncode, 0, result.stderr)
            paused = torch.load(second / "latest.pt", weights_only=True)["progress"]
            # 暂停只发生在完整更新之后，允许略超暂停点，但不能提前完成总预算。
            self.assertGreaterEqual(paused["tokens"], 75)
            self.assertLess(paused["tokens"], 220)
            # 恢复任务必须沿用原预算，拒绝改变训练目标以免调度曲线漂移。
            fail = invoke(*common, "--resume", second, "--target-tokens", "221")
            self.assertNotEqual(fail.returncode, 0)
            self.assertIn("不能更改", fail.stderr)
            # 注入超前日志和半条 JSON，检验恢复时能截去断点之后及未完整落盘的记录。
            with (second / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write('{"step": 1000, "tokens": 10000}\n{"step":')
            result = invoke(*common, "--resume", second / "latest.pt")
            self.assertEqual(result.returncode, 0, result.stderr)
            one, two = (torch.load(run / "latest.pt", map_location="cpu", weights_only=True) for run in (first, second))
            self.assertGreaterEqual(two["progress"]["tokens"], 220)
            # 计数、最佳步及全部模型参数均精确比较，不用容差掩盖恢复轨迹差异。
            for key in ("step", "tokens", "best_step", "best_loss", "non_improving"):
                self.assertEqual(one["progress"][key], two["progress"][key])
            for key in one["model"]:
                self.assertTrue(torch.equal(one["model"][key], two["model"][key]), key)
            # 全局随机状态、采样游标、当前排列及采样器 RNG 一并恢复才保证下个样本相同。
            self.assertTrue(torch.equal(one["torch_rng"], two["torch_rng"]))
            self.assertEqual(one["sampler"]["cursor"], two["sampler"]["cursor"])
            for key in ("order", "rng"):
                self.assertTrue(torch.equal(one["sampler"][key], two["sampler"][key]))
            # 连 AdamW 的参数组与逐参数内部状态也必须一致，而不仅是最终权重一致。
            self.assertEqual(one["optimizer"]["param_groups"], two["optimizer"]["param_groups"])
            for key, state in one["optimizer"]["state"].items():
                for name, tensor in state.items():
                    self.assertTrue(torch.equal(tensor, two["optimizer"]["state"][key][name]), name)
            logs = [[json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
                    for run in (first, second)]
            # 比较训练轨迹字段，既检查清理脏日志，也检查恢复后的学习率与验证节奏。
            fields = ("step", "tokens", "train_loss", "lr", "val_loss", "val_tokens", "best_step")
            self.assertEqual(*[[tuple(row.get(field) for field in fields) for row in events] for events in logs])
            # 最佳导出须对应断点保存的最佳快照，不能误用最后一步模型参数。
            best = torch.load(second / "best/model.pt", weights_only=True)
            for name, tensor in best.items():
                self.assertTrue(torch.equal(tensor, two["best_weights"][name]))
            self.assertTrue((second / "best/tokenizer.json").is_file())
            # 训练结束后篡改训练文件，重新加载时仍必须执行清单指纹校验。
            with (data / "train.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "文件与数据清单不一致"):
                load_data(data, 12)


if __name__ == "__main__":
    unittest.main()
