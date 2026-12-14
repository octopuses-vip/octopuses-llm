"""从零或现有导出进行单设备全参数预训练，支持有效目标计数和恢复。开发者：Jan。"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from config import SkeletonConfig
from dataset import CausalBatch, CausalTextDataset, collate_batch
from infer import MODEL_FILES, load_export
from model import SkeletonModel
from prepare_data import file_sha256
from tokenizer import CharTokenizer
from train import causal_lm_loss

CHECKPOINT_VERSION = 1  # 断点格式版本；恢复时拒绝不兼容的状态结构。
CODE_FILES = ("pretrain.py", "config.py", "dataset.py", "model.py", "prepare_data.py", "tokenizer.py", "train.py")  # 纳入恢复一致性校验的源码。


@dataclass(frozen=True)
class TrainingOptions:
    """优化、采样与验证参数；续训时保持不变。开发者：Jan。"""

    seed: int = 42
    micro_batch_size: int = 2
    grad_accum_steps: int = 4
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every_tokens: int = 100_000
    log_every_steps: int = 100

    def __post_init__(self) -> None:
        """拒绝无法解释或会产生非有限更新的设置。开发者：Jan。"""
        # 批量、累积次数和日志/验证间隔必须是严格正整数，布尔值也不接受。
        for key in ("micro_batch_size", "grad_accum_steps", "eval_every_tokens", "log_every_steps"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} 须为正整数")
        # 限制种子范围，使随机数初始化与断点恢复使用可表示的整数。
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed 须为 [0, 2**63) 内的整数")
        for key in ("learning_rate", "min_lr_ratio", "warmup_ratio", "weight_decay", "grad_clip"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value):  # 提前阻止 NaN/Inf 进入优化器。
                raise ValueError(f"{key} 须为有限数值")
        # 学习率与裁剪阈值为正；预热不占满预算，衰减下限不超过初始学习率。
        if not (self.learning_rate > 0 and self.grad_clip > 0 and self.weight_decay >= 0
                and 0 <= self.min_lr_ratio <= 1 and 0 <= self.warmup_ratio < 1):
            raise ValueError("训练学习率、预热、权重衰减或梯度裁剪设置超出有效范围")


@dataclass
class Progress:
    """保存只在完成完整优化步后才推进的计数和最佳验证值。开发者：Jan。"""

    step: int = 0
    tokens: int = 0
    best_loss: float | None = None
    best_step: int = 0
    non_improving: int = 0
    train_seconds: float = 0.0


class ShuffledBatches:
    """每轮独立洗牌，不丢尾批，保存独立生成器、顺序与游标。开发者：Jan。"""

    def __init__(self, dataset: CausalTextDataset, batch_size: int, seed: int) -> None:
        """初始化 CPU 采样器，不消耗模型的全局随机状态。开发者：Jan。"""
        if not len(dataset) or batch_size < 1:
            raise ValueError("训练数据不能为空，批量须为正")
        self.dataset = dataset
        self.batch_size = batch_size
        self.generator = torch.Generator(device="cpu").manual_seed(seed)  # 与模型全局 RNG 隔离，洗牌可独立恢复。
        self.order = torch.randperm(len(dataset), generator=self.generator)  # 保存整轮样本排列，不依赖重新洗牌推算。
        self.cursor = 0  # 指向下一批首个尚未消费的样本。

    def next_batch(self) -> CausalBatch:
        """返回下一批；本轮耗尽后在下一次读取时重新洗牌。开发者：Jan。"""
        if self.cursor == len(self.order):
            self.order = torch.randperm(len(self.dataset), generator=self.generator)  # 整轮耗尽才生成下一轮顺序。
            self.cursor = 0
        end = min(self.cursor + self.batch_size, len(self.order))  # 轮末保留不足整批的样本，不跨轮补齐。
        indices = self.order[self.cursor:end].tolist()
        self.cursor = end  # 更新后的游标会随完成的优化步写入断点。
        return collate_batch([self.dataset[index] for index in indices])  # 同时构造填充标签和注意力掩码。

    def state_dict(self) -> dict:
        """获取恢复到下一个样本所需的所有采样状态。开发者：Jan。"""
        return {"order": self.order, "cursor": self.cursor, "rng": self.generator.get_state()}  # 顺序、位置与下一轮洗牌状态缺一不可。

    def load_state_dict(self, state: dict) -> None:
        """恢复同一份数据的当前乱序排列和下一个样本的位置。开发者：Jan。"""
        order, cursor = state["order"], state["cursor"]
        # 数据窗口数或游标范围变化时不能接续原采样序列。
        if order.shape != (len(self.dataset),) or not 0 <= cursor <= len(order):
            raise ValueError("断点采样状态与训练数据不匹配")
        self.order, self.cursor = order, cursor
        self.generator.set_state(state["rng"])  # 恢复未来轮次的随机排列，而不重新播种。


def load_data(path: Path, context: int) -> tuple[CharTokenizer, CausalTextDataset, CausalTextDataset, dict]:
    """校验清单、词表和训练/验证切分；不读取测试文本。开发者：Jan。"""
    manifest_file = path / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))  # 先读版本清单，再按其中的指纹加载数据。
    if not isinstance(manifest, dict) or manifest.get("version") != 1:
        raise ValueError("需要由 prepare_data.py 生成的第 1 版数据清单")
    fingerprints = {"manifest.json": file_sha256(manifest_file)}  # 清单本身也绑定到训练元信息。
    try:
        # 明确只取训练、验证与词表；测试正文不参与训练和选模。
        files = {"tokenizer.json": manifest["tokenizer"], "train.jsonl": manifest["splits"]["train"],
                 "val.jsonl": manifest["splits"]["val"]}
        for name, entry in files.items():
            # 同时校验逻辑文件名与实际字节哈希，拒绝替换或错配的切分。
            if entry["file"] != name or file_sha256(path / name) != entry["sha256"]:
                raise ValueError(f"文件与数据清单不一致：{name}")
            fingerprints[name] = entry["sha256"]
        tokenizer = CharTokenizer.load(path / "tokenizer.json")  # 复用冻结映射，不从留出文本拟合字符。
        if tokenizer.vocab_size != files["tokenizer.json"]["vocab_size"]:
            raise ValueError("实际词表大小与清单不一致")
        # 两个切分使用同一词表和上下文长度构造下一 token 窗口。
        train, val = (CausalTextDataset.from_jsonl(path / name, tokenizer, context)
                      for name in ("train.jsonl", "val.jsonl"))
        for split, dataset in (("train", train), ("val", val)):
            # 每窗首 token 只提供上下文；余下目标计数应与字符加 EOS 的清单统计一致。
            if not len(dataset) or sum(len(ids) - 1 for ids in dataset) != manifest["splits"][split]["target_tokens"]:
                raise ValueError(f"{split} 切分为空或目标 token 数与清单不一致")
    except (KeyError, TypeError) as error:
        raise ValueError("数据清单缺少必要的词表或切分信息") from error
    return tokenizer, train, val, fingerprints


def learning_rate(options: TrainingOptions, tokens: int, target_tokens: int) -> float:
    """按本步完成后的累计有效目标数线性预热、余弦衰减，不重复预热。开发者：Jan。"""
    progress = min(tokens / target_tokens, 1.0)  # 完整累积步可能略超预算，调度进度封顶为 1。
    warmup = options.warmup_ratio
    if progress < warmup:
        return options.learning_rate * progress / warmup  # 以累计有效目标数线性预热，而非以微批数计时。
    fraction = (progress - warmup) / (1.0 - warmup)  # 将预热后的剩余预算映射到 [0, 1]。
    decay = (1 + math.cos(math.pi * fraction)) / 2  # 余弦系数由 1 平滑降至 0。
    return options.learning_rate * (options.min_lr_ratio + (1 - options.min_lr_ratio) * decay)  # 保留指定学习率下限。


def batch_loss_sum(model: SkeletonModel, batch: CausalBatch) -> torch.Tensor:
    """传递填充掩码，并重用训练损失中的一次移位，返回该批 NLL 总和。开发者：Jan。"""
    device = model.device
    logits, _ = model(batch.input_ids.to(device), attention_mask=batch.attention_mask.to(device))  # 填充位置不作为可见键。
    return causal_lm_loss(logits, batch.labels.to(device), reduction="sum")  # 损失内部只移位一次，忽略被屏蔽标签并求总 NLL。


def optimizer_update(model: SkeletonModel, optimizer: torch.optim.Optimizer,
                     batches: Sequence[CausalBatch], grad_clip: float) -> tuple[float, int]:
    """按整个累积组的有效目标归一化，每组只裁剪和更新一次。开发者：Jan。"""
    total = sum(batch.num_targets for batch in batches)  # 归一化分母覆盖整个累积组，避免短批获得过大权重。
    if not batches or any(batch.num_targets <= 0 for batch in batches):
        raise ValueError("每个累积批次都需要有效目标 token")
    model.train()  # 启用训练模式下的随机层行为。
    optimizer.zero_grad(set_to_none=True)  # 本组开始时清空上一组梯度。
    nll = 0.0
    try:
        for batch in batches:
            loss = batch_loss_sum(model, batch)  # 保留计算图供当前微批反向传播。
            value = loss.detach().item()  # 日志累加脱离计算图，避免跨微批持有图。
            if not math.isfinite(value):  # 出现非有限损失时跳过本次参数更新。
                raise FloatingPointError("训练 NLL 出现 NaN/Inf，未更新此步")
            nll += value
            (loss / total).backward()  # 所有微批共享分母，梯度等价于合并后的有效目标平均损失。
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)  # 累积结束后统一裁剪一次。
        if not math.isfinite(norm.item()):
            raise FloatingPointError("梯度范数出现 NaN/Inf，未更新此步")
        optimizer.step()  # 每组只推进一次 AdamW 状态和模型参数。
    finally:
        optimizer.zero_grad(set_to_none=True)  # 成功或异常都清空梯度，防止残留污染下一组。
    return nll / total, total  # 返回目标加权均值及真实计数，供日志和预算累计。


@torch.no_grad()
def evaluate_batches(model: SkeletonModel, batches: Iterator[CausalBatch]) -> tuple[float, int]:
    """用验证目标总数加权汇总 NLL，结束时恢复模型的原模式。开发者：Jan。"""
    was_training = model.training  # 记住进入评估前的模式，避免评估永久关闭训练行为。
    model.eval()  # 配合 no_grad 禁用梯度记录和训练模式随机层。
    nll, count = 0.0, 0
    try:
        for batch in batches:
            if batch.num_targets:
                nll += batch_loss_sum(model, batch).item()  # 先加总 NLL，不平均各批均值。
                count += batch.num_targets  # 短批和不同长度文档按有效监督位置加权。
        if not count or not math.isfinite(nll):
            raise FloatingPointError("验证集无有效目标或 NLL 出现 NaN/Inf")
        return nll / count, count
    finally:
        model.train(was_training)  # 即使验证抛出异常，也恢复原模式。


def validation_batches(dataset: CausalTextDataset, size: int) -> Iterator[CausalBatch]:
    """按固定顺序完整遍历验证集，不对验证样本洗牌或复用训练采样器。开发者：Jan。"""
    for start in range(0, len(dataset), size):
        # 使用顺序索引并保留尾批，不消费训练采样器的游标或随机状态。
        yield collate_batch([dataset[index] for index in range(start, min(start + size, len(dataset)))])


def atomic_save(value: dict, path: Path) -> None:
    """先在同目录写入完整临时文件，再原子替换旧的单文件断点。开发者：Jan。"""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as handle:  # 同目录保证替换不跨文件系统。
        temp = Path(handle.name)
    try:
        with temp.open("wb") as handle:
            torch.save(value, handle)  # 先完整序列化到临时文件，不触碰旧断点。
            handle.flush()  # 清空 Python 用户态缓冲。
            os.fsync(handle.fileno())  # 请求落盘临时文件内容后再提交。
        os.replace(temp, path)  # 单文件原子替换；不是多个导出文件的整体事务。
    finally:
        temp.unlink(missing_ok=True)  # 失败时清理临时文件；成功替换后允许路径已不存在。


def setup_runtime(device_name: str, cpu_threads: int | None, seed: int) -> tuple[torch.device, dict]:
    """准备 CPU 或 MPS，记录影响断点一致性的本地运行环境。开发者：Jan。"""
    if cpu_threads is not None:
        if cpu_threads < 1:
            raise ValueError("--cpu-threads 须为正整数")
        torch.set_num_threads(cpu_threads)  # 固定 CPU 并行度并记录到恢复元信息。
    # MPS 不仅要可用，还必须能保存和恢复随机状态。
    if device_name == "mps" and (not torch.backends.mps.is_available()
                                 or not hasattr(torch.mps, "get_rng_state")
                                 or not hasattr(torch.mps, "set_rng_state")):
        raise ValueError("当前 PyTorch 不支持 MPS 训练或 MPS 随机状态保存，请改用 CPU")
    random.seed(seed)  # 初始化 Python 全局 RNG；恢复断点时会再覆盖为已保存状态。
    torch.manual_seed(seed)  # 初始化模型和训练所用的 PyTorch RNG。
    # 设备、线程数和解释器/框架版本共同参与严格恢复检查。
    return torch.device(device_name), {"device": device_name, "cpu_threads": torch.get_num_threads(),
                                       "torch": str(torch.__version__), "python": list(sys.version_info[:3])}


def save_latest(path: Path, model: SkeletonModel, optimizer: torch.optim.Optimizer, sampler: ShuffledBatches,
                progress: Progress, metadata: dict, best_weights: dict | None) -> None:
    """保存完整训练状态；最佳权重也存入断点，避免导出中断使两者不一致。开发者：Jan。"""
    # 同一次提交绑定模型、优化器、采样进度、最佳快照及 Python/CPU/MPS 随机状态。
    atomic_save({"version": CHECKPOINT_VERSION, "metadata": metadata, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "sampler": sampler.state_dict(), "progress": asdict(progress),
                 "best_weights": best_weights, "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                 "mps_rng": torch.mps.get_rng_state() if model.device.type == "mps" else None}, path)


def restore_state(checkpoint: dict, model: SkeletonModel, optimizer: torch.optim.Optimizer,
                  sampler: ShuffledBatches) -> Progress:
    """恢复参数、AdamW、采样及 RNG；初始化模型消耗的随机数不影响续训。开发者：Jan。"""
    model.load_state_dict(checkpoint["model"])  # 覆盖构造模型时生成的参数。
    optimizer.load_state_dict(checkpoint["optimizer"])  # 恢复 AdamW 动量与步数，不作为新任务重新开始。
    sampler.load_state_dict(checkpoint["sampler"])  # 恢复到下一个未消费窗口。
    random.setstate(checkpoint["python_rng"])  # 消除重建运行对象对 Python RNG 的影响。
    torch.set_rng_state(checkpoint["torch_rng"])  # 恢复 CPU 随机序列，而不是仅重复设置初始种子。
    if model.device.type == "mps":
        torch.mps.set_rng_state(checkpoint["mps_rng"])  # 设备随机层从断点位置继续取样。
    return Progress(**checkpoint["progress"])  # 继续原 token 预算、学习率进度与最佳验证记录。


def export_best(path: Path, config: SkeletonConfig, tokenizer: CharTokenizer, weights: dict,
                progress: Progress) -> None:
    """写出与 SkeletonModel.from_pretrained 兼容的最佳推理三件套及验证指标。开发者：Jan。"""
    path.mkdir(exist_ok=True)  # 允许后续最佳模型更新同一导出目录。
    if not (path / "config.json").exists():
        config.save(path / "config.json")  # 架构在同一训练任务中固定，仅首次导出时写入。
    if not (path / "tokenizer.json").exists():
        tokenizer.save(path / "tokenizer.json")  # 保留同一冻结字符映射。
    atomic_save(weights, path / "model.pt")  # 最佳权重单文件原子更新。
    # 选模记录单独写出；恢复时可由完整训练断点重新生成导出。
    (path / "selection.json").write_text(json.dumps({"step": progress.best_step, "val_loss": progress.best_loss},
                                                  indent=2) + "\n", encoding="utf-8")


def log_metrics(path: Path, event: dict) -> None:
    """在控制台输出结构化指标，并追加到当前训练目录。开发者：Jan。"""
    line = json.dumps(event, ensure_ascii=False, allow_nan=False)  # 拒绝把非有限指标写成非标准 JSON。
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")  # 每个事件一行，方便断点恢复按步数截去未提交记录。
    print(line, flush=True)  # 控制台同步输出同一事件。


def discard_uncommitted_logs(path: Path, step: int) -> None:
    """续训时丢弃晚于最近断点的日志和不完整的记录。开发者：Jan。"""
    saved: dict[int, dict] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # 崩溃造成的半行记录不参与恢复。
            # 仅保留最近已提交断点及之前的合法事件，同一步以最后一条为准。
            if isinstance(event, dict) and type(event.get("step")) is int and 0 <= event["step"] <= step:
                saved[event["step"]] = event
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as handle:  # 日志也采用同目录暂存。
        temp = Path(handle.name)
    try:
        with temp.open("w", encoding="utf-8") as handle:
            for number in sorted(saved):  # 恢复为按优化步递增的完整 JSONL。
                handle.write(json.dumps(saved[number], ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())  # 暂存日志写稳后再替换原文件。
        os.replace(temp, path)  # 避免恢复中途留下截断的正式日志。
    finally:
        temp.unlink(missing_ok=True)  # 异常路径清理暂存日志。


def run_pretraining(args: argparse.Namespace) -> None:
    """从零、兼容导出或原断点训练；新任务新建优化器并记录来源。开发者：Jan。"""
    checkpoint = None
    init_model = getattr(args, "init_model", None)
    if args.resume is not None:
        # 原任务恢复不得混入新架构、新输出目录或另一套初始化权重。
        if args.config is not None or args.output is not None or init_model is not None:
            raise ValueError("续训使用断点中的配置及所在目录，不接受 --config、--output 或 --init-model")
        latest = args.resume / "latest.pt" if args.resume.is_dir() else args.resume  # 只接受完整状态断点，不接受推理导出。
        if latest.name != "latest.pt":
            raise ValueError("请传入训练目录或其中的 latest.pt")
        output = latest.parent
        checkpoint = torch.load(latest, map_location="cpu", weights_only=True)  # 先在 CPU 读取状态，限制反序列化类型。
        if not isinstance(checkpoint, dict) or checkpoint.get("version") != CHECKPOINT_VERSION:
            raise ValueError("不支持的预训练断点版本")
        old = checkpoint["metadata"]
        architecture, settings, target = old["model"], old["training"], old["target_tokens"]  # 沿用原任务的完整调度预算。
        if args.target_tokens is not None and args.target_tokens != target:
            raise ValueError("续训不能更改 --target-tokens；请用 --pause-at-tokens 分段")
        device_name = args.device or old["runtime"]["device"]  # 显式指定的环境稍后仍须通过严格一致性校验。
        threads = args.cpu_threads if args.cpu_threads is not None else old["runtime"]["cpu_threads"]
    else:
        if args.config is None or args.output is None or args.target_tokens is None:
            raise ValueError("新训练需要 --config、--output 和 --target-tokens")
        output = args.output
        latest = output / "latest.pt"
        config_data = json.loads(args.config.read_text(encoding="utf-8"))  # 新任务从配置读取架构与优化参数。
        if not isinstance(config_data, dict) or not isinstance(config_data.get("model"), dict):
            raise ValueError("训练配置需要 model 对象")
        architecture, settings, target = config_data["model"], config_data.get("training", {}), args.target_tokens
        device_name, threads = args.device or "cpu", args.cpu_threads

    start_tokens = checkpoint["progress"]["tokens"] if checkpoint else 0  # 暂停阈值基于整个任务的累计目标数。
    pause = args.pause_at_tokens
    if target <= 0 or (pause is not None and not start_tokens < pause < target):
        raise ValueError("总预算须为正；暂停点须大于已训练 token 数并小于总预算")
    options = TrainingOptions(**settings)  # 构造时集中验证训练超参数。
    context = architecture.get("max_position_embeddings", SkeletonConfig.max_position_embeddings)
    if type(context) is not int or context < 2:
        raise ValueError("max_position_embeddings 须为至少 2 的整数")
    tokenizer, training, validation, data_hashes = load_data(args.data, context)  # 不读取测试文本。
    # 词表大小及特殊 ID 以冻结数据为准，配置显式给出时必须完全匹配。
    derived = {"vocab_size": tokenizer.vocab_size, "pad_token_id": tokenizer.pad_token_id,
               "eos_token_id": tokenizer.eos_token_id}
    for key, value in derived.items():
        if key in architecture and architecture[key] != value:
            raise ValueError(f"配置中的 {key} 与数据词表不匹配：应为 {value}")
    unknown = set(architecture) - set(SkeletonConfig.__dataclass_fields__)  # 不默默忽略可能拼错的配置字段。
    if unknown:
        raise ValueError(f"未知模型配置字段：{', '.join(sorted(unknown))}")
    # 逐项验证层数和维度，避免布尔值或非正数进入模型构造。
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "intermediate_size"):
        size = architecture.get(key, getattr(SkeletonConfig, key))
        if type(size) is not int or size < 1:
            raise ValueError(f"{key} 须为正整数")
    dropout = architecture.get("attention_dropout", SkeletonConfig.attention_dropout)
    if type(dropout) not in (float, int) or not 0 <= dropout < 1:
        raise ValueError("attention_dropout 须在 [0, 1) 内")
    cfg = SkeletonConfig(**{**architecture, **derived})  # 合并数据派生字段并触发架构自身的维度约束。
    if cfg.head_dim % 2:
        raise ValueError("RoPE 需要偶数注意力头维度")
    device, runtime = setup_runtime(device_name, threads, options.seed)  # 在创建模型之前设置运行环境与初始 RNG。
    initialized_model = None
    initialization = checkpoint["metadata"].get("initialization") if checkpoint else None
    if init_model is not None:
        initialized_model, source_tokenizer = load_export(init_model, device)  # 只取导出权重；它没有原优化器进度。
        if initialized_model.config.to_dict() != cfg.to_dict():
            raise ValueError("初始化导出与训练配置不一致；不可改变网络结构或词表大小")
        # 相同词表大小不代表 ID 相同，逐 ID 解码字符序列后再对照。
        source_chars = source_tokenizer.decode(range(4, source_tokenizer.vocab_size))
        data_chars = tokenizer.decode(range(4, tokenizer.vocab_size))
        if source_chars != data_chars:
            raise ValueError("初始化导出与数据词表的字符 ID 不一致")
        initialization = {"method": "continued_pretraining", "developer": "Jan",  # 标记为从导出开启的新任务，而非原断点恢复。
                          "source_model": str(init_model),
                          "source_sha256": {name: file_sha256(init_model / name) for name in MODEL_FILES},
                          "optimizer": "fresh AdamW", "selection_includes_initial": True}
    source = Path(__file__).resolve().parent
    code_files = (*CODE_FILES, "infer.py") if initialization else CODE_FILES  # 导出初始化额外绑定加载器源码。
    # 模型、训练参数、预算、环境、数据字节和源码字节均纳入断点身份。
    metadata = {"model": cfg.to_dict(), "training": asdict(options), "target_tokens": target,
                "runtime": runtime, "data_sha256": data_hashes,
                "code_sha256": {name: file_sha256(source / name) for name in code_files}}
    if initialization:
        metadata["initialization"] = initialization
    if checkpoint:
        for key in metadata:
            if metadata[key] != checkpoint["metadata"][key]:  # 任何已记录条件改变都拒绝继续原任务。
                raise ValueError(f"与断点的 {key} 不符；请使用原始数据、代码与运行环境")
    else:
        output.mkdir(parents=True, exist_ok=False)  # 新任务必须新建目录，避免覆盖已有权重或记录。
        (output / "run.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    model = initialized_model if initialized_model is not None else SkeletonModel(cfg).to(device)  # 复用初始化导出或从零构造。
    model.requires_grad_(True)  # 全参数训练，不冻结骨干。
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate, weight_decay=options.weight_decay)  # 新任务新建 AdamW，恢复任务随后载入其状态。
    sampler = ShuffledBatches(training, options.micro_batch_size, options.seed)  # 训练窗口采用独立随机采样状态。
    progress = Progress()
    best_weights = None
    metrics = output / "metrics.jsonl"
    print(f"run={output.name} device={device} parameters={model.num_parameters():,} target_tokens={target:,}", flush=True)
    if checkpoint:
        progress = restore_state(checkpoint, model, optimizer, sampler)  # 在所有对象创建后覆盖 RNG，保持接续序列。
        best_weights = checkpoint["best_weights"]  # 恢复历史最佳快照，而非误用当前最新权重。
        del checkpoint
        discard_uncommitted_logs(metrics, progress.step)  # 删除日志中先写出但尚未进入断点的事件。
        if best_weights is not None:
            export_best(output / "best", cfg, tokenizer, best_weights, progress)  # 修复可能被中断的最佳导出。
    else:
        val_loss, count = evaluate_batches(model, validation_batches(validation, options.micro_batch_size))  # 新任务先记录零步基线。
        log_metrics(metrics, {"step": 0, "tokens": 0, "train_seconds": 0.0, "val_loss": val_loss, "val_tokens": count})
        if initialization:
            progress.best_loss = val_loss  # 继续预训练把原导出也纳入候选，避免更差更新覆盖它。
            # 深拷贝到 CPU，后续参数更新不会修改已选择的最佳权重。
            best_weights = {name: param.detach().to(device="cpu", copy=True)
                            for name, param in model.state_dict().items()}
            export_best(output / "best", cfg, tokenizer, best_weights, progress)
        save_latest(latest, model, optimizer, sampler, progress, metadata, best_weights)  # 首次更新前就保存可恢复状态。

    stop_at = target if pause is None else pause  # 暂停只改变本次停止点，不改变整体学习率调度预算。
    while progress.tokens < stop_at:
        started = time.perf_counter()
        batches = [sampler.next_batch() for _ in range(options.grad_accum_steps)]  # 始终收集完整累积组，不为凑预算截断目标。
        upcoming = progress.tokens + sum(batch.num_targets for batch in batches)  # 以本步完成后的实际监督数计算学习率。
        lr = learning_rate(options, upcoming, target)
        for group in optimizer.param_groups:
            group["lr"] = lr  # 同步所有参数组，恢复后不会重新预热。
        try:
            train_loss, count = optimizer_update(model, optimizer, batches, options.grad_clip)  # 完整组成功后才推进计数。
        except FloatingPointError as error:
            raise FloatingPointError(f"step={progress.step + 1}, tokens={progress.tokens}：{error}；保留 {latest}") from error
        if device.type == "mps":
            torch.mps.synchronize()  # 等待异步设备计算完成后测量本步耗时。
        elapsed = time.perf_counter() - started
        previous = progress.tokens
        progress.step += 1  # 记录已提交的完整优化更新数。
        progress.tokens += count  # 累计有效目标，不含填充或纯上下文位置。
        progress.train_seconds += elapsed  # 验证与保存耗时不计入本步训练计时。
        event = {"step": progress.step, "tokens": progress.tokens, "batch_tokens": count,
                 "train_loss": train_loss, "lr": lr, "train_seconds": progress.train_seconds,
                 "step_tokens_per_sec": count / max(elapsed, 1e-9)}
        # 跨过目标间隔或达到完整预算就验证，长累积步跨多个间隔也只验证一次。
        eval_due = (progress.tokens >= target or
                    progress.tokens // options.eval_every_tokens > previous // options.eval_every_tokens)
        improved = False
        if eval_due:
            try:
                val_loss, val_tokens = evaluate_batches(model, validation_batches(validation, options.micro_batch_size))  # 选模只看固定验证集。
            except FloatingPointError as error:
                raise FloatingPointError(f"step={progress.step}, tokens={progress.tokens}：{error}；保留 {latest}") from error
            event.update(val_loss=val_loss, val_tokens=val_tokens)
            if progress.best_loss is None or val_loss < progress.best_loss:  # 严格下降才更新最佳；相同分数保留旧候选。
                progress.best_loss, progress.best_step, improved = val_loss, progress.step, True
                progress.non_improving = 0  # 改善后重置连续未改善次数。
                # 冻结当前权重的独立 CPU 副本，供断点和最佳导出共同使用。
                best_weights = {name: param.detach().to(device="cpu", copy=True)
                                for name, param in model.state_dict().items()}
            else:
                progress.non_improving += 1  # 仅作趋势提示，不提前终止训练预算。
                if progress.non_improving == 3:
                    print("连续三次验证未改善；请检查数据与过拟合情况。保留最佳权重。", file=sys.stderr, flush=True)
            event.update(best_step=progress.best_step, evaluations_without_improvement=progress.non_improving)
        at_stop = progress.tokens >= stop_at  # 只在完整优化步边界检查暂停或完成。
        if eval_due or at_stop or progress.step % options.log_every_steps == 0:
            log_metrics(metrics, event)
        if eval_due or at_stop:
            save_latest(latest, model, optimizer, sampler, progress, metadata, best_weights)  # 先提交完整断点，再更新可重建的最佳导出。
        if improved:
            export_best(output / "best", cfg, tokenizer, best_weights, progress)
    status = "completed" if progress.tokens >= target else "paused"  # 区分总预算完成与分段暂停。
    print(f"{status}: step={progress.step} tokens={progress.tokens} latest={latest}", flush=True)


def main(argv: list[str] | None = None) -> int:
    """解析训练 CLI；配置、数据、数值和运行失败以非零状态退出。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="新训练使用的模型与训练选项 JSON")
    parser.add_argument("--init-model", type=Path, help="新任务从严格匹配的导出三件套初始化；新建优化器")
    parser.add_argument("--data", type=Path, required=True, help="prepare_data.py 的输出目录")
    parser.add_argument("--output", type=Path, help="新训练输出目录（须不存在）")
    parser.add_argument("--resume", type=Path, help="原训练目录或 latest.pt 文件")
    parser.add_argument("--target-tokens", type=int, help="完整学习率调度的有效目标 token 预算")
    parser.add_argument("--pause-at-tokens", type=int, help="达到该累计 token 数后停在完整优化步边界")
    parser.add_argument("--device", choices=("cpu", "mps"), help="新训练默认 CPU；恢复时保持断点设备")
    parser.add_argument("--cpu-threads", type=int, help="PyTorch CPU 线程数；恢复时默认沿用断点值")
    args = parser.parse_args(argv)
    try:
        run_pretraining(args)  # 仅命令行入口触发训练；导入模块不启动任务。
    except (OSError, ValueError, TypeError, KeyError, EOFError, pickle.UnpicklingError, FloatingPointError, RuntimeError) as error:
        parser.exit(1, f"预训练失败：{error}\n")  # 输入、断点或数值错误明确返回失败状态。
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
