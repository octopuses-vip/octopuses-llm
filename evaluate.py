"""在冻结切分上比较模型与加一平滑的字符频率基线。开发者：Jan。"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import Counter
from pathlib import Path

import torch

from dataset import CausalTextDataset
from infer import MODEL_FILES, inference_device, load_export
from prepare_data import file_sha256
from pretrain import evaluate_batches, validation_batches
from tokenizer import CharTokenizer

REQUIRED_NLL_REDUCTION = 0.10


def verify_entry(directory: Path, filename: str, entry: dict) -> str:
    """确认清单中的文件名和 SHA-256 与磁盘一致。开发者：Jan。"""
    if entry["file"] != filename:  # 先核对逻辑文件名，避免清单条目指向错误切分。
        raise ValueError(f"数据清单的文件名不匹配：{filename}")
    digest = file_sha256(directory / filename)  # 使用磁盘真实字节，不依赖已加载对象。
    if digest != entry["sha256"]:  # 拒绝冻结后被替换或修改的数据。
        raise ValueError(f"数据文件与清单哈希不一致：{filename}")
    return digest


def count_targets(dataset: CausalTextDataset, stats: dict, tokenizer: CharTokenizer, split: str) -> Counter[int]:
    """按一次移位的有效目标计数，核对字符、UNK、EOS 与清单。开发者：Jan。"""
    counts: Counter[int] = Counter()
    for window in dataset:
        counts.update(window[1:])  # 窗口首 token 只作上下文，排除后与损失的一次移位对齐。
    documents = counts[tokenizer.eos_token_id]  # 每篇文档恰有一个 EOS 目标，用于交叉核验文档数。
    total = counts.total()  # 字符目标与 EOS 都计入有效目标总数。
    # 联合检查总量、文档数、正文字符及未知字符，避免模型与基线比较口径不同。
    if (not total or documents != stats["documents"] or total != stats["target_tokens"]
            or total - documents != stats["characters"]
            or counts[tokenizer.unk_token_id] != stats["unk_characters"]):
        raise ValueError(f"{split} 切分为空或实际目标计数与清单不一致")
    return counts


def unigram_nll(train: Counter[int], targets: Counter[int], vocab_size: int) -> float:
    """只用训练计数估计 (count + 1)/(训练目标总数 + V)，按同一评估目标加权。开发者：Jan。"""
    denominator = train.total() + vocab_size  # 每个词表项加一，未出现过的目标也有非零概率。
    # 频率仅来自训练集；按评估目标实际频数加权，输出自然对数口径的平均 NLL。
    return math.fsum(count * math.log(denominator / (train[token_id] + 1))
                     for token_id, count in targets.items()) / targets.total()


def audit_run(run: Path, data_hashes: dict[str, str], model_config: dict) -> str:
    """核对所供训练记录的数据哈希与架构；不凭训练记录断言某权重的训练来源。开发者：Jan。"""
    record = json.loads(run.read_text(encoding="utf-8"))  # 读取外部提供的运行记录，不据此替代权重校验。
    required = ("manifest.json", "tokenizer.json", "train.jsonl")  # 基线拟合数据与词表必须属于同一冻结版本。
    if "val.jsonl" in data_hashes:
        required += ("val.jsonl",)  # 验证评估额外核对验证集；不要求训练记录包含最终测试文件。
    # 逐个比对必需文件的指纹，不能只比较路径或文件名。
    if (not isinstance(record, dict) or not isinstance(record.get("data_sha256"), dict)
            or any(record["data_sha256"].get(name) != data_hashes[name] for name in required)):
        raise ValueError("训练记录的数据哈希与本次评估不一致")
    if record.get("model") != model_config:  # 运行记录中的完整架构须与当前导出一致。
        raise ValueError("训练记录的架构与导出模型不一致")
    return file_sha256(run)  # 将实际使用的运行记录指纹写入评估报告。


def evaluate_export(model_dir: Path, data_dir: Path, split: str, device: torch.device,
                    batch_size: int = 4, run: Path | None = None) -> dict:
    """用同一词表和窗口在目标切分比较 NLL；验证时不读测试 JSONL。开发者：Jan。"""
    if split not in {"val", "test"} or batch_size < 1:
        raise ValueError("评估切分须为 val 或 test，--batch-size 须为正整数")
    manifest_file = data_dir / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))  # 只接受已知版本的数据格式。
    if not isinstance(manifest, dict) or type(manifest.get("version")) is not int or manifest["version"] != 1:
        raise ValueError("需要由 prepare_data.py 生成的第 1 版数据清单")

    model_hashes = {name: file_sha256(model_dir / name) for name in MODEL_FILES}  # 绑定参与评估的模型三件套字节。
    data_hashes = {"manifest.json": file_sha256(manifest_file)}  # 同时绑定切分说明与统计。
    try:
        vocab_entry = manifest["tokenizer"]
        data_hashes["tokenizer.json"] = verify_entry(data_dir, "tokenizer.json", vocab_entry)
        if model_hashes["tokenizer.json"] != data_hashes["tokenizer.json"]:  # 必须整份词表文件相同，防止相同大小但 ID 重排。
            raise ValueError("模型与数据的 tokenizer.json 不同；相同词表大小不足以证明 ID 映射一致")
        for name in ("train", split):  # 只读取基线拟合所需训练集与当前评估切分。
            filename = f"{name}.jsonl"
            data_hashes[filename] = verify_entry(data_dir, filename, manifest["splits"][name])
        model, tokenizer = load_export(model_dir, device)  # 使用导出自身的架构和字符映射加载权重。
        if tokenizer.vocab_size != vocab_entry["vocab_size"]:
            raise ValueError("实际词表大小与清单不一致")
        run_hash = audit_run(run, data_hashes, model.config.to_dict()) if run is not None else None

        context = model.config.max_position_embeddings
        train = CausalTextDataset.from_jsonl(data_dir / "train.jsonl", tokenizer, context)  # 基线计数采用与模型相同的窗口边界。
        train_counts = count_targets(train, manifest["splits"]["train"], tokenizer, "train")
        del train  # 只保留频率计数，释放训练窗口内存。
        evaluated = CausalTextDataset.from_jsonl(data_dir / f"{split}.jsonl", tokenizer, context)  # 不读取另一个留出切分。
        target_counts = count_targets(evaluated, manifest["splits"][split], tokenizer, split)
    except (KeyError, TypeError) as error:
        raise ValueError(f"数据清单或模型配置缺少必要信息或格式不正确：{error}") from error

    model_nll, count = evaluate_batches(model, validation_batches(evaluated, batch_size))  # 顺序遍历所有评估窗口，按有效目标加权。
    if count != target_counts.total():  # 模型损失与频率基线必须覆盖同一组目标。
        raise RuntimeError("模型与基线的有效目标数不一致")
    baseline_nll = unigram_nll(train_counts, target_counts, tokenizer.vocab_size)  # 不用评估集重新估计字符概率。
    nll_limit = (1 - REQUIRED_NLL_REDUCTION) * baseline_nll  # 相对基线预设下降幅度，非按测试表现调阈值。
    documents = target_counts[tokenizer.eos_token_id]
    characters = count - documents  # 从目标总数中剔除每文档一个 EOS，得到正文字符分母。
    unknowns = target_counts[tokenizer.unk_token_id]
    return {
        "version": 1,
        "split": split,
        "model_sha256": model_hashes,
        "data_sha256": data_hashes,
        "training_record_sha256": run_hash,
        "runtime": {"device": str(device), "cpu_threads": torch.get_num_threads(),
                    "batch_size": batch_size, "python": list(sys.version_info[:3]), "torch": str(torch.__version__)},
        "vocab_size": tokenizer.vocab_size,
        "window_size": context,
        "documents": documents,
        "characters": characters,
        "unk_characters": unknowns,
        "unk_rate": unknowns / characters,
        "target_tokens": count,
        "model": {"nll": model_nll, "ppl": math.exp(model_nll)},
        "baseline": {"name": "character_unigram_add_one", "fit_split": "train", "alpha": 1,
                     "train_target_tokens": train_counts.total(), "nll": baseline_nll, "ppl": math.exp(baseline_nll)},
        "relative_nll_reduction": (baseline_nll - model_nll) / baseline_nll,
        "required_nll_reduction": REQUIRED_NLL_REDUCTION,
        "model_nll_limit": nll_limit,
        "test_nll_gate_passed": model_nll <= nll_limit if split == "test" else None,  # 验证集只报分，不冒充最终测试门槛。
    }


def main(argv: list[str] | None = None) -> int:
    """输出可复跑的 JSON 指标；可写新报告，不覆盖以往证据。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="推理三件套目录")
    parser.add_argument("--data", type=Path, required=True, help="含已冻结清单和切分的目录")
    parser.add_argument("--split", choices=("val", "test"), default="val", help="默认验证集；候选冻结后才选 test")
    parser.add_argument("--run", type=Path, help="可选：训练 run.json，核对数据版本及架构")
    parser.add_argument("--report", type=Path, help="以新文件另存报告；其父目录须已存在")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--cpu-threads", type=int)
    args = parser.parse_args(argv)
    try:
        if args.report is not None and (args.report.exists() or args.report.is_symlink()):  # 不覆盖历史报告或符号链接。
            raise FileExistsError(f"评估报告已存在：{args.report}")
        device = inference_device(args.device, args.cpu_threads)
        report = evaluate_export(args.model, args.data, args.split, device, args.batch_size, args.run)
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)  # 非有限指标不能进入正式 JSON 报告。
        if args.report is not None:
            with args.report.open("x", encoding="utf-8", newline="\n") as handle:  # 排他创建，防止检查后出现同名文件仍被覆盖。
                handle.write(text + "\n")
    except (EOFError, OSError, TypeError, ValueError, RuntimeError, ArithmeticError, pickle.UnpicklingError) as error:
        parser.error(str(error))
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
