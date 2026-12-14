"""验证 mini 模型从完整导出继续正文预训练的初始化、拒绝条件和恢复。开发者：Jan。"""

from __future__ import annotations

import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import torch

import pretrain
from config import SkeletonConfig
from dataset import collate_batch
from infer import MODEL_FILES, load_export
from model import SkeletonModel
from prepare_data import file_sha256, prepare_data
from pretrain import (
    ShuffledBatches,
    TrainingOptions,
    evaluate_batches,
    learning_rate,
    load_data,
    optimizer_update,
    validation_batches,
)
from tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parents[1]


def invoke(*arguments: str | Path) -> subprocess.CompletedProcess[str]:
    """在单线程 CPU 独立进程执行真实预训练 CLI，不生成字节码。开发者：Jan。"""
    # 独立进程隔离随机状态，固定线程数以便对连续训练和恢复结果做精确比较。
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "pretrain.py"), *map(str, arguments),
         "--device", "cpu", "--cpu-threads", "1"],
        cwd=ROOT,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )


class ContinuedPretrainingTests(unittest.TestCase):
    """仅用临时 mini 导出和正文数据覆盖 continued pretrain 契约。开发者：Jan。"""

    def setUp(self) -> None:
        """隔离数据、配置和已更新两步的源模型，并保护调用方随机状态。开发者：Jan。"""
        # 在改变线程数和随机状态前登记恢复，避免此夹具影响同进程其他测试。
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(random.setstate, random.getstate())
        torch.set_num_threads(1)
        temporary = tempfile.TemporaryDirectory(prefix="continued-pretrain-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        raw = self.root / "raw.jsonl"
        # 不同长度、彼此独立的文档同时覆盖变长批次、尾批和按组切分。
        texts = ["春雨。", "雨落窗前。", "清晨，风吹过窗。", "窗前小鸟唱歌。",
                 "小路上雨停了。", "晚风吹来，树叶轻轻摇。", "雨后，我沿小路慢慢走回家。"]
        raw.write_text(
            "".join(json.dumps({"id": str(index), "group": str(index),
                                "source": "Jan 测试原创", "license": "仅用于测试", "text": text},
                               ensure_ascii=False) + "\n" for index, text in enumerate(texts)),
            encoding="utf-8",
        )
        self.data = self.root / "data"
        prepare_data(raw, self.data)
        self.mini = json.loads((ROOT / "configs/mini.json").read_text(encoding="utf-8"))
        self.config = self.write_config("config.json")
        settings = json.loads(self.config.read_text(encoding="utf-8"))
        self.options = TrainingOptions(**settings["training"])
        # 通过真实数据加载路径取得窗口和词表，使手算首步与 CLI 使用同一输入。
        self.tokenizer, self.training, self.validation, _ = load_data(
            self.data, settings["model"]["max_position_embeddings"]
        )
        self.source = self.root / "source"
        self.export_source(settings["model"])
        # 在任何续训前冻结源目录指纹，连多写一个文件也会被完整性断言发现。
        self.source_hashes = self.fingerprints(self.source)

    def write_config(self, name: str, model_overrides: dict | None = None) -> Path:
        """复用 mini 架构，只调整 dropout、小批训练选项和指定的负例字段。开发者：Jan。"""
        # 非零 dropout 让恢复测试必须正确续接随机数，而不能仅靠确定性前向蒙混通过。
        config = {
            "model": {**self.mini["model"], "attention_dropout": 0.2, **(model_overrides or {})},
            "training": {**self.mini["training"], "seed": 73, "micro_batch_size": 2,
                         "grad_accum_steps": 2, "learning_rate": 0.001,
                         "weight_decay": 0.03, "warmup_ratio": 0.1, "min_lr_ratio": 0.2,
                         "eval_every_tokens": 1, "log_every_steps": 1},
        }
        path = self.root / name
        path.write_text(json.dumps(config, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def export_source(self, architecture: dict) -> None:
        """用不同种子和两步 AdamW 制作完整导出，避免误用随机初始化也通过。开发者：Jan。"""
        torch.manual_seed(1701)
        cfg = SkeletonConfig(**{**architecture, "vocab_size": self.tokenizer.vocab_size,
                                "pad_token_id": self.tokenizer.pad_token_id,
                                "eos_token_id": self.tokenizer.eos_token_id})
        model = SkeletonModel(cfg)
        # 源权重先经历真实更新；后续任务只能继承权重，不能继承这里的 AdamW 步数。
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
        batch = collate_batch([self.training[0], self.training[-1]])
        for _ in range(2):
            optimizer_update(model, optimizer, [batch], 1.0)
        self.assertTrue(all(state["step"].item() == 2 for state in optimizer.state.values()))
        model.save_pretrained(str(self.source))
        self.tokenizer.save(self.source / "tokenizer.json")

    def fingerprints(self, directory: Path) -> dict[str, str]:
        """记录整个目录的文件集合及字节哈希，以发现覆盖和额外写入。开发者：Jan。"""
        return {str(path.relative_to(directory)): file_sha256(path)
                for path in sorted(directory.rglob("*")) if path.is_file()}

    def arguments(self, output: Path, target: int, pause: int | None = None,
                  source: Path | None = None, config: Path | None = None) -> list[str]:
        """生成新任务 CLI 参数，同时供真实子进程和受控选模测试使用。开发者：Jan。"""
        result = ["--data", str(self.data), "--config", str(config or self.config),
                  "--init-model", str(source or self.source), "--output", str(output),
                  "--target-tokens", str(target)]
        if pause is not None:
            result.extend(["--pause-at-tokens", str(pause)])
        return result

    def checkpoint(self, output: Path) -> dict:
        """以纯权重模式在 CPU 读取本测试产生的完整训练断点。开发者：Jan。"""
        return torch.load(output / "latest.pt", map_location="cpu", weights_only=True)

    def first_step_tokens(self) -> int:
        """使用生产采样器计算完整首步的有效目标数，不假定暂停点可切批。开发者：Jan。"""
        # 以累积组而非单个微批计数，作为小预算和暂停边界的共同参照。
        sampler = ShuffledBatches(self.training, self.options.micro_batch_size, self.options.seed)
        return sum(sampler.next_batch().num_targets for _ in range(self.options.grad_accum_steps))

    def assert_states_equal(self, expected: object, actual: object, path: str = "state") -> None:
        """递归逐项精确比较张量、优化器、采样器及 RNG 状态，不放宽容差。开发者：Jan。"""
        if isinstance(expected, torch.Tensor):
            # 同时检查元信息和逐元素精确值，不以浮点容差掩盖恢复偏差。
            self.assertIsInstance(actual, torch.Tensor, path)
            self.assertEqual(expected.dtype, actual.dtype, path)
            self.assertEqual(expected.shape, actual.shape, path)
            self.assertTrue(torch.equal(expected, actual), path)
        elif isinstance(expected, dict):
            self.assertIsInstance(actual, dict, path)
            # 先检查键集合，防止递归比较时漏掉额外或缺失的状态。
            self.assertEqual(set(expected), set(actual), path)
            for key in expected:
                self.assert_states_equal(expected[key], actual[key], f"{path}.{key}")
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(len(expected), len(actual), path)
            for index, (left, right) in enumerate(zip(expected, actual)):
                self.assert_states_equal(left, right, f"{path}[{index}]")
        else:
            self.assertIs(type(actual), type(expected), path)
            self.assertEqual(expected, actual, path)

    def test_first_step_matches_loaded_export_and_fresh_adamw(self) -> None:
        """暂停点为 1 时，首步权重及 AdamW 必须等于加载源导出后的直接单步。开发者：Jan。"""
        # 用与新任务相同的种子加载导出，保存更新前权重和完整初始验证结果。
        torch.manual_seed(self.options.seed)
        model, _ = load_export(self.source, torch.device("cpu"))
        initial_weights = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        initial_loss, initial_count = evaluate_batches(
            model, validation_batches(self.validation, self.options.micro_batch_size)
        )
        # 新建优化器必须尚无动量状态，区别于源模型已经训练两步的优化器。
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.options.learning_rate,
                                      weight_decay=self.options.weight_decay)
        self.assertFalse(optimizer.state)
        sampler = ShuffledBatches(self.training, self.options.micro_batch_size, self.options.seed)
        batches = [sampler.next_batch() for _ in range(self.options.grad_accum_steps)]
        count = sum(batch.num_targets for batch in batches)
        target = count * 3 + 1
        # 学习率按本次完整更新后的目标数计算，与生产首步调度保持一致。
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(self.options, count, target)
        expected_loss, expected_count = optimizer_update(model, optimizer, batches, self.options.grad_clip)
        output = self.root / "one-step"
        # 暂停阈值故意小于一个累积组，要求仍完成整步而非截断输入。
        result = invoke(*self.arguments(output, target, pause=1))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("paused: step=1", result.stdout)
        checkpoint = self.checkpoint(output)
        self.assertEqual(checkpoint["progress"]["step"], 1)
        self.assertEqual(checkpoint["progress"]["tokens"], expected_count)
        self.assertGreater(count, 1)
        self.assertLess(count, target)
        # 权重、AdamW 和采样游标共同一致，才足以证明 CLI 执行的是同一个首步。
        self.assert_states_equal(model.state_dict(), checkpoint["model"], "first-step weights")
        self.assert_states_equal(optimizer.state_dict(), checkpoint["optimizer"], "fresh AdamW")
        self.assert_states_equal(sampler.state_dict(), checkpoint["sampler"], "first-step sampler")
        self.assertTrue(all(state["step"].item() == 1
                            for state in checkpoint["optimizer"]["state"].values()))
        self.assertTrue(any(not torch.equal(initial_weights[name], value)
                            for name, value in checkpoint["model"].items()))
        # 日志既要包含继承权重的 step 0 评估，也要记录真实首步的训练损失。
        events = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
        self.assertEqual([event["step"] for event in events], [0, 1])
        self.assertEqual(events[0]["val_tokens"], initial_count)
        self.assertEqual(events[0]["val_loss"], initial_loss)
        self.assertEqual(events[1]["train_loss"], expected_loss)
        self.assertEqual(self.fingerprints(self.source), self.source_hashes)

    def test_one_token_budget_still_performs_one_complete_step(self) -> None:
        """预算仅为 1 也必须从源模型完成一个更新，不可漏训练或截断累积批。开发者：Jan。"""
        output = self.root / "one-token-budget"
        result = invoke(*self.arguments(output, target=1))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("completed: step=1", result.stdout)
        # 预算允许被整步越过；实际 token 数必须等于完整累积组而非硬裁成 1。
        progress = self.checkpoint(output)["progress"]
        self.assertEqual(progress["step"], 1)
        self.assertEqual(progress["tokens"], self.first_step_tokens())
        self.assertGreater(progress["tokens"], 1)

    def test_same_sized_reordered_tokenizer_is_rejected_without_output(self) -> None:
        """同字符集合、同大小但首部或尾部字符 ID 对调的词表必须提前拒绝。开发者：Jan。"""
        original = self.tokenizer.decode(range(4, self.tokenizer.vocab_size))
        self.assertGreaterEqual(len(original), 4)
        for label, indices in (("first", (0, 1)), ("last", (-2, -1))):
            with self.subTest(position=label):
                source = self.root / f"reordered-{label}"
                shutil.copytree(self.source, source)
                # 只交换字符位置，刻意保持词表大小和字符集合不变以排除形状检查的作用。
                characters = list(original)
                left, right = indices
                characters[left], characters[right] = characters[right], characters[left]
                reordered = CharTokenizer(characters)
                self.assertEqual(reordered.vocab_size, self.tokenizer.vocab_size)
                self.assertEqual(set(characters), set(original))
                self.assertNotEqual("".join(characters), original)
                reordered.save(source / "tokenizer.json")
                before = self.fingerprints(source)
                output = self.root / f"rejected-tokenizer-{label}"
                # 拒绝不兼容 ID 必须发生在创建输出前，也不能回写被检查的导出。
                result = invoke(*self.arguments(output, target=1, source=source))
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("字符 ID 不一致", result.stderr)
                self.assertFalse(output.exists())
                self.assertEqual(self.fingerprints(source), before)

    def test_incompatible_config_is_rejected_without_output(self) -> None:
        """同时拒绝权重形状变化和不改变权重形状的上下文、RoPE 配置变化。开发者：Jan。"""
        # 后两项可不改变参数形状，要求兼容性检查比较架构语义而不只尝试加载权重。
        changes = {
            "intermediate_size": self.mini["model"]["intermediate_size"] + 16,
            "max_position_embeddings": self.mini["model"]["max_position_embeddings"] + 16,
            "rope_theta": SkeletonConfig.rope_theta * 2,
        }
        for field, value in changes.items():
            with self.subTest(field=field):
                config = self.write_config(f"mismatch-{field}.json", {field: value})
                output = self.root / f"rejected-config-{field}"
                result = invoke(*self.arguments(output, target=1, config=config))
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("初始化导出与训练配置不一致", result.stderr)
                self.assertFalse(output.exists())
        self.assertEqual(self.fingerprints(self.source), self.source_hashes)

    def test_resume_and_init_model_are_mutually_exclusive(self) -> None:
        """真实断点的目录和文件两种 resume 形式均拒绝 init-model，且不改断点。开发者：Jan。"""
        # 先生成可用断点，避免互斥参数测试被“断点不存在”的错误提前截获。
        output = self.root / "paused-conflict"
        result = invoke(*self.arguments(output, self.first_step_tokens() * 3 + 1, pause=1))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        before = self.fingerprints(output)
        # 同时覆盖目录自动寻找 latest.pt 和显式断点路径两个入口。
        for resume in (output, output / "latest.pt"):
            with self.subTest(resume=resume.name):
                result = invoke("--data", self.data, "--resume", resume, "--init-model", self.source)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("不接受", result.stderr)
                self.assertIn("--init-model", result.stderr)
                self.assertEqual(self.fingerprints(output), before)
        self.assertEqual(self.fingerprints(self.source), self.source_hashes)

    def test_continuous_and_paused_resume_match_exactly(self) -> None:
        """非零 dropout、变长尾批及跨轮采样下，新任务连续和跨进程恢复精确一致。开发者：Jan。"""
        # 先确认夹具确有随机失活、变长样本和尾批，避免退化成过于容易的恢复场景。
        self.assertGreater(json.loads(self.config.read_text())["model"]["attention_dropout"], 0)
        self.assertGreater(len({len(ids) for ids in self.training}), 1)
        self.assertNotEqual(len(self.training) % self.options.micro_batch_size, 0)
        epoch_tokens = sum(len(ids) - 1 for ids in self.training)
        # 超过三轮的预算迫使采样器跨轮重排，恢复时不能仅复用当前批次。
        target = epoch_tokens * 3 + 1
        continuous, resumed = self.root / "continuous", self.root / "resumed"
        for output, pause in ((continuous, None), (resumed, 1)):
            result = invoke(*self.arguments(output, target, pause=pause))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        paused = self.checkpoint(resumed)
        self.assertEqual(paused["progress"]["step"], 1)
        self.assertLess(paused["progress"]["tokens"], target)
        result = invoke("--data", self.data, "--resume", resumed / "latest.pt")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        one, two = self.checkpoint(continuous), self.checkpoint(resumed)
        self.assertGreaterEqual(two["progress"]["tokens"], target)
        for field in ("step", "tokens", "best_step", "best_loss", "non_improving"):
            self.assertEqual(one["progress"][field], two["progress"][field], field)
        # 连优化器、最佳快照及各类 RNG 都逐项比较，不只比较最终模型参数。
        for field in ("metadata", "model", "optimizer", "sampler", "best_weights",
                      "torch_rng", "python_rng", "mps_rng"):
            self.assert_states_equal(one[field], two[field], field)
        self.assertEqual(paused["metadata"]["initialization"], two["metadata"]["initialization"])
        # 仅抽取训练语义字段比较日志，排除耗时等不影响恢复正确性的运行差异。
        fields = ("step", "tokens", "batch_tokens", "train_loss", "lr", "val_loss", "val_tokens",
                  "best_step", "evaluations_without_improvement")
        logs = []
        for output, checkpoint in ((continuous, one), (resumed, two)):
            events = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
            logs.append([tuple(event.get(field) for field in fields) for event in events])
            best = torch.load(output / "best/model.pt", map_location="cpu", weights_only=True)
            # 导出的最佳权重及选模信息必须与各自完整断点中的最佳状态同步。
            self.assert_states_equal(checkpoint["best_weights"], best, "exported best")
            selection = json.loads((output / "best/selection.json").read_text())
            self.assertEqual(selection, {"step": checkpoint["progress"]["best_step"],
                                         "val_loss": checkpoint["progress"]["best_loss"]})
        self.assertEqual(logs[0], logs[1])
        self.assertEqual(self.fingerprints(self.source), self.source_hashes)

    def test_source_is_unchanged_and_initialization_metadata_is_recorded(self) -> None:
        """源三件套字节不变，run 与断点完整记录初始化方式、路径和逐文件哈希。开发者：Jan。"""
        output = self.root / "metadata"
        result = invoke(*self.arguments(output, target=1))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(set(self.source_hashes), set(MODEL_FILES))
        self.assertEqual(self.fingerprints(self.source), self.source_hashes)
        metadata = json.loads((output / "run.json").read_text(encoding="utf-8"))
        # 来源路径、逐文件哈希和新优化器语义均写入运行记录，断点还须保存同一份元数据。
        expected = {"method": "continued_pretraining", "developer": "Jan", "source_model": str(self.source),
                    "source_sha256": self.source_hashes, "optimizer": "fresh AdamW",
                    "selection_includes_initial": True}
        self.assertEqual(metadata["initialization"], expected)
        self.assertEqual(self.checkpoint(output)["metadata"], metadata)
        self.assertEqual(metadata["runtime"]["device"], "cpu")
        self.assertEqual(metadata["runtime"]["cpu_threads"], 1)
        self.assertEqual(metadata["code_sha256"]["infer.py"], file_sha256(ROOT / "infer.py"))

    def assert_initial_best(self, output: Path, initial_weights: dict, initial_loss: float) -> None:
        """检查 step 0 的最佳权重是独立快照，而非被后续训练原地改写。开发者：Jan。"""
        checkpoint = self.checkpoint(output)
        progress = checkpoint["progress"]
        self.assertEqual(progress["best_step"], 0)
        self.assertEqual(progress["best_loss"], initial_loss)
        # 每个后续更新都未改善时，不改善计数应随已完成步数累计。
        self.assertEqual(progress["non_improving"], progress["step"])
        self.assertGreater(progress["step"], 0)
        self.assert_states_equal(initial_weights, checkpoint["best_weights"], "initial best checkpoint")
        best = torch.load(output / "best/model.pt", map_location="cpu", weights_only=True)
        self.assert_states_equal(initial_weights, best, "initial best export")
        self.assertEqual(json.loads((output / "best/selection.json").read_text()),
                         {"step": 0, "val_loss": initial_loss})
        # 当前模型确实改变而最佳快照不变，才能排除快照与训练参数共享可变存储。
        self.assertTrue(any(not torch.equal(initial_weights[name], tensor)
                            for name, tensor in checkpoint["model"].items()))
        exported, tokenizer = load_export(output / "best", torch.device("cpu"))
        self.assert_states_equal(initial_weights, exported.state_dict(), "reload initial best")
        self.assertEqual(tokenizer.decode(range(4, tokenizer.vocab_size)),
                         self.tokenizer.decode(range(4, self.tokenizer.vocab_size)))

    def test_step_zero_best_survives_worse_validation_and_resume(self) -> None:
        """仅控制验证分数，真实更新并恢复训练，证明初始 best 可始终保留。开发者：Jan。"""
        output = self.root / "initial-best"
        initial_weights = torch.load(self.source / "model.pt", map_location="cpu", weights_only=True)
        val_count = sum(len(ids) - 1 for ids in self.validation)
        arguments = self.arguments(output, self.first_step_tokens() * 3 + 1, pause=1)
        # 初评设为 1、首步评估设为 2，仅替换评分，保留真实训练和保存路径。
        with mock.patch("pretrain.evaluate_batches", side_effect=[(1.0, val_count), (2.0, val_count)]) as evaluate:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(pretrain.main([*arguments, "--device", "cpu", "--cpu-threads", "1"]), 0)
        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(self.checkpoint(output)["progress"]["step"], 1)
        self.assert_initial_best(output, initial_weights, 1.0)
        # 恢复后评分继续恶化，验证 step 0 最佳快照能跨断点保留到任务结束。
        with mock.patch("pretrain.evaluate_batches", return_value=(3.0, val_count)) as evaluate:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(pretrain.main(["--data", str(self.data), "--resume", str(output),
                                                "--device", "cpu", "--cpu-threads", "1"]), 0)
        self.assertGreater(evaluate.call_count, 0)
        checkpoint = self.checkpoint(output)
        self.assertGreaterEqual(checkpoint["progress"]["tokens"], checkpoint["metadata"]["target_tokens"])
        self.assert_initial_best(output, initial_weights, 1.0)
        events = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
        # 恢复不应再次插入 step 0 初评事件，否则日志会伪造新的训练起点。
        self.assertEqual(sum(event["step"] == 0 for event in events), 1)
        self.assertEqual(events[0]["val_loss"], 1.0)
        self.assertEqual(self.fingerprints(self.source), self.source_hashes)


if __name__ == "__main__":
    unittest.main()
