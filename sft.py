"""从已有的本地模型导出做全参数单轮问答微调，可混入旧开发训练正文。开发者：Jan。"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from dataset import IGNORE_INDEX, CausalBatch, CausalTextDataset, collate_batch
from expand_vocab import qa_prompt, training_characters
from infer import MODEL_FILES, inference_device, load_export
from prepare_data import file_sha256
from pretrain import Progress, evaluate_batches, export_best, log_metrics, optimizer_update, validation_batches
from qa_data import query_key
from tokenizer import CharTokenizer


@dataclass(frozen=True)
class QAExample:
    """未填充的问答 ID 及答案开始的位置。开发者：Jan。"""

    input_ids: list[int]
    prefix_length: int


def encode_qa(query: str, answer: str, tokenizer: CharTokenizer, context: int) -> QAExample:
    """保留完整提示用于注意力；答案的第一个字符紧接助手标记。开发者：Jan。"""
    # 拒绝空问答和多行内容，避免绕过固定的单轮角色模板。
    if not query.strip() or not answer.strip() or any(c in query + answer for c in "\r\n"):
        raise ValueError("问答必须为非空单行文本")
    prefix = tokenizer.encode(qa_prompt(query), add_bos=True)  # 问题连同助手前缀、BOS 都作为可见上下文。
    reply = tokenizer.encode(answer, add_eos=True)  # EOS 也属于答案监督，训练模型在回答后停止。
    if tokenizer.unk_token_id in reply:
        raise ValueError("答案含未知字符；请先用训练集扩词表，不能用留出集补字")
    if len(prefix) + len(reply) > context:  # 计入模板与边界标记，不截掉答案或 EOS。
        raise ValueError("问答含边界标记后超出上下文，不自动截断")
    return QAExample(prefix + reply, len(prefix))  # 记录答案起点，供拼批后屏蔽提示标签。


def collate_qa(rows: Sequence[QAExample]) -> CausalBatch:
    """屏蔽提示标签但不屏蔽其注意力，保留首个答案字符、后续字符和 EOS。开发者：Jan。"""
    batch = collate_batch([row.input_ids for row in rows])  # 先生成通用填充掩码和未移位标签。
    for index, row in enumerate(rows):
        batch.labels[index, :row.prefix_length] = IGNORE_INDEX  # 只取消提示损失，不取消其注意力可见性。
    # 第一个答案字符保留在标签中，损失移位后由助手前缀的最后位置预测。
    return CausalBatch(batch.input_ids, batch.labels, batch.attention_mask,
                       sum(len(row.input_ids) - row.prefix_length for row in rows))


def qa_batches(rows: Sequence[QAExample], size: int) -> Iterator[CausalBatch]:
    """按固定顺序遍历问答切分。开发者：Jan。"""
    for start in range(0, len(rows), size):
        yield collate_qa(rows[start:start + size])


def read_qa(path: Path) -> list[dict]:
    """校验问答文件及模板字符，只读调用者指定的切分。开发者：Jan。"""
    training_characters(path, "qa")  # 复用问答字段和模板字符检查，不扩展当前词表。
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]  # 只读取指定文件。


def read_training_splits(data: Path, tokenizer: CharTokenizer, context: int) -> tuple[dict, dict]:
    """只加载已冻结的 train/val，验证哈希、问法去重，并禁止训练提示出现 UNK。开发者：Jan。"""
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))  # 加载冻结清单。
    hashes = {"manifest.json": file_sha256(data / "manifest.json")}  # 记录数据版本以便追溯本次微调。
    splits = {}
    queries = set()  # 训练和验证共用规范化问题集合，检测跨切分重复。
    groups = {}  # 将每个问法族绑定到首次出现的切分。
    for name in ("train", "val"):  # 测试题不进入训练过程或选模。
        path = data / f"{name}.jsonl"
        hashes[path.name] = file_sha256(path)
        entry = manifest["splits"][name]
        if hashes[path.name] != entry["sha256"]:  # 原始字节变化即拒绝使用。
            raise ValueError(f"切分与清单哈希不符：{name}")
        records = read_qa(path)
        if len(records) != entry["records"]:  # 额外核对解析后的记录数。
            raise ValueError(f"切分与清单条数不符：{name}")
        examples = []
        for row in records:
            key = query_key(row["query"])  # 忽略大小写、标点与空白识别等价问法。
            group = row["group"]
            if not key or key in queries:
                raise ValueError(f"规范化问题重复或为空：{name}")
            if not isinstance(group, str) or not group or groups.setdefault(group, name) != name:  # 同族问法不能泄漏到另一切分。
                raise ValueError("问法族缺失或跨切分")
            queries.add(key)
            example = encode_qa(row["query"], row["response"], tokenizer, context)
            if name == "train" and tokenizer.unk_token_id in example.input_ids:  # 训练提示与答案都须由冻结词表完整表示。
                raise ValueError("训练问题含未知字符；请先扩词表")
            examples.append(example)
        splits[name] = examples
    return splits, hashes


def read_replay(data: Path, tokenizer: CharTokenizer, context: int) -> tuple[dict, dict]:
    """验证旧词表是当前词表的前缀；只读取旧开发正文的训练和验证切分。开发者：Jan。"""
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    hashes = {"manifest.json": file_sha256(data / "manifest.json")}
    original = CharTokenizer.load(data / "tokenizer.json")
    chars = original.decode(range(len(original.SPECIAL_TOKENS), original.vocab_size))  # 按旧 ID 顺序展开普通字符。
    if original.encode(chars) != tokenizer.encode(chars):  # 扩词表后旧字符必须仍落在相同 ID。
        raise ValueError("旧开发数据与当前模型的旧字符 ID 不一致")
    hashes["tokenizer.json"] = file_sha256(data / "tokenizer.json")
    if hashes["tokenizer.json"] != manifest["tokenizer"]["sha256"]:  # 防止回放数据搭配另一版旧词表。
        raise ValueError("旧开发词表与清单哈希不符")
    splits = {}
    for name in ("train", "val"):  # 正文回放也不读取旧测试切分。
        path = data / f"{name}.jsonl"
        hashes[path.name] = file_sha256(path)
        if hashes[path.name] != manifest["splits"][name]["sha256"]:  # 回放正文须与冻结清单逐字节一致。
            raise ValueError(f"旧开发切分与清单哈希不符：{name}")
        # 回放和趋势监控沿用旧字符映射；跨模型对照时目标 ID 保持一致。
        dataset = CausalTextDataset.from_jsonl(path, original, context)
        if not len(dataset):  # 空回放集无法提供训练或有效验证目标。
            raise ValueError(f"旧开发切分为空：{name}")
        splits[name] = dataset
    return splits, hashes


def shuffled_batches(size: int, batch_size: int, rng: random.Random) -> Iterator[list[int]]:
    """按轮洗牌并遍历所有样本，轮末允许短批。开发者：Jan。"""
    while True:
        order = list(range(size))  # 每轮重建完整索引，不跳过任何样本。
        rng.shuffle(order)  # 使用调用方独立 RNG，不消费另一种数据的采样状态。
        yield from (order[start:start + batch_size] for start in range(0, size, batch_size))  # 保留轮末短批后再洗牌。


def score_validation(model, qa: Sequence[QAExample], replay: CausalTextDataset | None) -> dict:
    """独立汇报问答验证 NLL 与（若使用）旧开发验证 NLL。开发者：Jan。"""
    nll, tokens = evaluate_batches(model, qa_batches(qa, 8))  # 只统计答案字符和 EOS，不统计提示。
    result = {"val_loss": nll, "val_answer_tokens": tokens}
    if replay is not None:
        loss, count = evaluate_batches(model, validation_batches(replay, 4))  # 正文回归单列，不混入问答选模分数。
        result.update(replay_val_loss=loss, replay_val_tokens=count)
    return result


def run_sft(args: argparse.Namespace) -> dict:
    """从导出开启新优化器，微调完整模型，按问答验证 NLL 另存最佳更新。开发者：Jan。"""
    if min(args.steps, args.batch_size, args.eval_every) < 1 or not 0 <= args.seed < (1 << 63):
        raise ValueError("训练步数、批大小、验证间隔须为正；随机种子须在 [0, 2**63)")
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("学习率须为有限正数")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(f"输出已存在，请指定新目录：{args.output}")
    device = inference_device(args.device, args.cpu_threads)  # 验证设备能力并设置线程数。
    torch.manual_seed(args.seed)  # 固定微调过程中模型随机层的初始状态。
    model, tokenizer = load_export(args.model, device)  # 从导出开启新任务，不恢复任何旧优化器状态。
    model.requires_grad_(True)  # 骨干、嵌入及输出头均参与微调。
    context = model.config.max_position_embeddings
    qa, qa_hashes = read_training_splits(args.data, tokenizer, context)  # 先完成切分与字符验证，再创建输出。
    replay, replay_hashes = read_replay(args.replay_data, tokenizer, context) if args.replay_data else ({}, {})
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)  # 固定学习率的新 AdamW，不沿用预训练调度。
    train_indices = shuffled_batches(len(qa["train"]), args.batch_size, random.Random(args.seed))  # 问答独立洗牌。
    replay_indices = shuffled_batches(len(replay["train"]), 1, random.Random(args.seed + 1)) if replay else None  # 每步最多混入一个正文窗口。
    args.output.mkdir(parents=True, exist_ok=False)  # 独占创建，保留源模型与以往任务。
    metrics = args.output / "metrics.jsonl"
    # 固化初始化来源、数据指纹、全参数规模与选模约定，便于复核实验。
    record = {
        "developer": "Jan", "method": "full-parameter answer-only SFT for QA", "qa_template": qa_prompt("{query}"),
        "model": model.config.to_dict(), "source_model": str(args.model),
        "source_model_sha256": {name: file_sha256(args.model / name) for name in MODEL_FILES},
        "data": str(args.data), "data_sha256": qa_hashes, "replay_data": str(args.replay_data) if replay else None,
        "replay_data_sha256": replay_hashes, "parameters": model.num_parameters(),
        "trainable_parameters": model.num_parameters(only_trainable=True), "steps": args.steps,
        "batch_size": args.batch_size, "replay_windows_per_step": int(bool(replay)), "learning_rate": args.lr,
        "weight_decay": 0.01, "grad_clip": 1.0, "eval_every": args.eval_every,
        "seed": args.seed, "device": str(device), "torch": str(torch.__version__),
        "python": list(sys.version_info[:3]), "cpu_threads": torch.get_num_threads(),
        "selection": "最低的问答验证 NLL（不含初始步，仅比较训练后的检查点）",
    }
    (args.output / "run.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    before = score_validation(model, qa["val"], replay.get("val"))  # 初始分数只作对照，不参与本脚本的最佳更新选择。
    log_metrics(metrics, {"step": 0, **before})
    totals = {"answer_tokens": 0, "replay_tokens": 0}
    best = Progress()  # 空最佳记录确保首个训练后评估成为候选。
    for step in range(1, args.steps + 1):
        pair_batch = collate_qa([qa["train"][i] for i in next(train_indices)])  # 当前问答批只监督答案与 EOS。
        batches = [pair_batch]
        totals["answer_tokens"] += pair_batch.num_targets  # 分开累计问答与正文的有效监督数。
        if replay_indices is not None:
            text_batch = collate_batch([replay["train"][i] for i in next(replay_indices)])
            batches.append(text_batch)
            totals["replay_tokens"] += text_batch.num_targets
        loss, _ = optimizer_update(model, optimizer, batches, grad_clip=1.0)  # 问答与回放共享有效目标总分母，累积后只更新一次。
        if step % args.eval_every == 0 or step == args.steps:  # 固定间隔和末步均评估，不读取测试题。
            scores = score_validation(model, qa["val"], replay.get("val"))
            if best.best_loss is None or scores["val_loss"] < best.best_loss:  # 仅问答验证 NLL 严格改善才换最佳。
                best.best_step, best.best_loss = step, scores["val_loss"]
                export_best(args.output / "best", model.config, tokenizer, model.state_dict(), best)  # 复用单文件原子权重保存。
            log_metrics(metrics, {"step": step, **totals, "train_loss_last_step": loss,
                                  **scores, "best_step": best.best_step})
    result = {"status": "completed", "steps": args.steps, **totals, "best_step": best.best_step,
              "best_val_loss": best.best_loss, "initial_val_loss": before["val_loss"]}
    # 完成标记在全部训练和选模结束后写出，供后评估入口检查。
    (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    """启动本地全参数问答训练；输入独立验证，按选模结果导出模型。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="已扩词表的模型导出目录")
    parser.add_argument("--data", type=Path, required=True, help="带清单的已划分问答数据")
    parser.add_argument("--output", type=Path, required=True, help="须不存在；不覆盖原模型")
    parser.add_argument("--replay-data", type=Path, help="可选：只回放已处理旧开发数据的训练切分")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--eval-every", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    try:
        print(json.dumps(run_sft(args), ensure_ascii=False), flush=True)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, EOFError, pickle.UnpicklingError) as error:
        parser.exit(1, f"微调失败：{error}\n")  # 失败不伪造完成摘要，命令行返回非零状态。
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
