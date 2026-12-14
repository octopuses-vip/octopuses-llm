"""冻结正式候选、生成盲评材料，以及在门槛全过时打包离线模型。开发者：Jan。"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

from config import SkeletonConfig
from evaluate import evaluate_export
from formal_corpus import TOTAL_TARGETS, trial_gate, verify_snapshot
from infer import MODEL_FILES, continue_text, inference_device, load_export
from prepare_data import file_sha256
from pretrain import CHECKPOINT_VERSION, CODE_FILES, TrainingOptions
from release_audit import (MATCH_LENGTH, NEW_TOKENS, expect_digest, load_prompts, overlap_hits, read_object,
                           score_reviews, write_json)
from tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs" / "small-zh-v1.json"
# 公开交付只复制明确列出的推理代码；盲题、私有评审和训练正文不在此列。
INFERENCE_FILES = ("infer.py", "config.py", "tokenizer.py", "model.py", "generate.py")
REVIEW_FILES = ("test-evaluation.json", "review-items.json", "leak-hits.json")
PUBLIC_PROBE = "锅里的水快烧开了，"


def new_directory(path: Path) -> None:
    """拒绝覆盖已有产物，包括可能指向不存在路径的符号链接。开发者：Jan。"""
    # exists 无法识别悬空链接，须额外检查 is_symlink 才能覆盖该边界。
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"输出目录已存在：{path}")


def model_hashes(path: Path) -> dict:
    """计算推理三件套指纹。开发者：Jan。"""
    # 权重、配置与词表一起绑定，不能只验证权重而容许词表 ID 漂移。
    return {name: file_sha256(path / name) for name in MODEL_FILES}


def verify_train_end(data: Path, run: Path, freeze_sha: str, prompts_sha: str) -> dict:
    """验证固定配置、完整预算及最佳权重确实对应正式运行的断点。开发者：Jan。"""
    manifest, _ = verify_snapshot(data, freeze_sha)
    if blockers := trial_gate(manifest)[2]:
        raise ValueError("语料未达到试训门槛：" + "；".join(blockers))
    # 试训登记把正式语料、独立盲题与本次运行记录绑定为同一条训练链。
    trial = read_object(run / "trial.json")
    run_sha = file_sha256(run / "run.json")
    if trial != {"version": 1, "freeze_sha256": freeze_sha, "prompts_sha256": prompts_sha, "run_sha256": run_sha}:
        raise ValueError("试训登记与正式语料、盲题或训练记录不符")
    record = read_object(run / "run.json")
    # 仅在 CPU 以纯权重模式读取本地断点，随后核对版本及完整运行元数据。
    checkpoint = torch.load(run / "latest.pt", map_location="cpu", weights_only=True)
    if checkpoint["version"] != CHECKPOINT_VERSION or checkpoint["metadata"] != record:
        raise ValueError("训练断点与 run.json 不匹配")
    # 重新取当前数据及训练源码哈希，防止登记之后替换了训练依据。
    data_sha = {name: file_sha256(data / name) for name in ("manifest.json", "train.jsonl", "val.jsonl", "tokenizer.json")}
    current_code = {name: file_sha256(ROOT / name) for name in CODE_FILES}
    formal = read_object(CONFIG)
    tokenizer = CharTokenizer.load(data / "tokenizer.json")
    # 从正式架构和冻结词表重新派生配置，包含实际词表大小及边界符 ID。
    expected = SkeletonConfig(**formal["model"], vocab_size=tokenizer.vocab_size,
                              pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id).to_dict()
    # 正式发布不接受任意训练超参数、非正式数据或不足约定的总目标预算。
    if (record["data_sha256"] != data_sha or record["code_sha256"] != current_code or record["model"] != expected
            or record["training"] != asdict(TrainingOptions(**formal["training"])) or record["target_tokens"] != TOTAL_TARGETS):
        raise ValueError("训练数据、训练代码、配置或总预算与正式流程不符")
    progress = checkpoint["progress"]
    selection = read_object(run / "best" / "selection.json")
    nll = progress["best_loss"]
    # 每次完整更新至多包含这些有效目标；预算可因不可拆分的末步略微超出。
    max_update = (expected["max_position_embeddings"] - 1) * record["training"]["micro_batch_size"] * record["training"]["grad_accum_steps"]
    # 末步超额必须小于一个更新上界，最佳步须真实训练过且验证值有限非负。
    if (not TOTAL_TARGETS <= progress["tokens"] < TOTAL_TARGETS + max_update
            or not 0 < progress["best_step"] <= progress["step"] or not math.isfinite(nll) or nll < 0
            or selection != {"step": progress["best_step"], "val_loss": nll}):
        raise ValueError("尚未完成正式训练预算，或最佳验证记录不一致")
    return {"weights": checkpoint["best_weights"], "record": record, "run_sha256": run_sha,
            "selection": selection, "tokens": progress["tokens"], "steps": progress["step"],
            "unique_train_targets": manifest["splits"]["train"]["target_tokens"]}


def stage_candidate(data: Path, run: Path, output: Path, freeze_sha: str, prompts: Path, prompts_sha: str) -> str:
    """在任何正式测试之前，将验证选中的推理文件复制并绑定出处。开发者：Jan。"""
    new_directory(output)
    # 先检查题目契约和独立指纹，再核验训练完成状态；此处不看测试成绩。
    load_prompts(prompts)
    expect_digest(prompts, prompts_sha)
    info = verify_train_end(data, run, freeze_sha, prompts_sha)
    output.parent.mkdir(parents=True, exist_ok=True)
    # 临时目录隔离未完成候选，全部一致后才提交到新路径。
    with tempfile.TemporaryDirectory(prefix=".candidate-", dir=output.parent) as staging:
        staged = Path(staging) / "candidate"
        staged.mkdir()
        # 冻结验证选择的 best 三件套，不从 latest 或测试结果另行选模。
        for name in MODEL_FILES:
            shutil.copyfile(run / "best" / name, staged / name)
        digests = model_hashes(staged)
        # 词表必须与训练时逐字节一致，而不只是字符数量相同。
        if digests["tokenizer.json"] != info["record"]["data_sha256"]["tokenizer.json"]:
            raise ValueError("best 词表与正式词表不符")
        model, _ = load_export(staged, torch.device("cpu"))
        weights = torch.load(staged / "model.pt", map_location="cpu", weights_only=True)
        saved = info["weights"]
        # 逐参数核对键集合、dtype、值和有限性，确保导出真是断点中的最佳权重。
        if (model.config.to_dict() != info["record"]["model"] or not isinstance(saved, dict)
                or weights.keys() != saved.keys() or any(
                    value.dtype != saved[key].dtype or not torch.equal(value, saved[key])
                    or not torch.isfinite(value).all() for key, value in weights.items())):
            raise ValueError("best 权重或配置与验证选模断点不符")
        # 候选登记保留数据、题目、运行、选模和代码指纹，后续评估不能换候选。
        write_json(staged / "candidate.json", {"version": 1, "developer": "Jan", "freeze_sha256": freeze_sha,
                   "prompts_sha256": prompts_sha, "run_sha256": info["run_sha256"], "model_sha256": digests,
                   "selection": info["selection"], "tokens": info["tokens"], "steps": info["steps"],
                   "unique_train_targets": info["unique_train_targets"], "model_parameters": model.num_parameters(),
                   "training_runtime": info["record"]["runtime"], "training_code_sha256": info["record"]["code_sha256"]})
        # 写完再查目标是否被占用，避免沿用先前路径状态作提交依据。
        new_directory(output)
        staged.rename(output)
    return file_sha256(output / "candidate.json")


def read_candidate(path: Path, digest: str) -> dict:
    """用独立记录的候选摘要和文件指纹锁定评估及发布的唯一权重。开发者：Jan。"""
    # 先用外部摘要验证登记文件，再按其中的指纹检查全部模型文件。
    expect_digest(path / "candidate.json", digest)
    record = read_object(path / "candidate.json")
    if record["version"] != 1 or record["model_sha256"] != model_hashes(path):
        raise ValueError("候选清单版本错误，或模型文件已改变")
    return record


def inference_hashes(directory: Path) -> dict:
    """锁定评估实际使用的推理代码，防止打包时切换解码实现。开发者：Jan。"""
    # 同时覆盖模型定义、词表和采样代码，避免只锁入口脚本仍改变推理语义。
    return {name: file_sha256(directory / name) for name in INFERENCE_FILES}


def assess(candidate: Path, candidate_sha: str, data: Path, prompts: Path, output: Path, threads: int) -> str:
    """执行测试 NLL、固定解码和泄漏筛查；只将题目和续写交给盲评者。开发者：Jan。"""
    new_directory(output)
    record = read_candidate(candidate, candidate_sha)
    verify_snapshot(data, record["freeze_sha256"])
    expect_digest(prompts, record["prompts_sha256"])
    # 统一 CPU 解码并记录推理源码，隔离设备和实现变化对评审的影响。
    device = inference_device("cpu", threads)
    inference_code = inference_hashes(ROOT)
    model, tokenizer = load_export(candidate, device)
    items = load_prompts(prompts, model.config.max_position_embeddings)
    # 局部固定种子只打乱展示顺序，不消耗全局随机状态或改变题目内容。
    random.Random(42).shuffle(items)
    for item in items:
        # 使用统一最大续写长度；评审材料只追加这份候选的真实输出。
        result = continue_text(model, tokenizer, item["prompt"], max_new_tokens=NEW_TOKENS)
        item["continuation"] = result.continuation
    # 生成前后重复检查语料和题目指纹，发现期间修改即终止评估。
    verify_snapshot(data, record["freeze_sha256"])
    expect_digest(prompts, record["prompts_sha256"])
    hits = overlap_hits(data, items)
    # 只在候选已经冻结后读取测试集，测试 NLL 不是选模依据。
    evaluation = evaluate_export(candidate, data, "test", device)
    # 评估返回的模型指纹与再次读取的候选必须同时保持不变。
    if evaluation["model_sha256"] != record["model_sha256"] or read_candidate(candidate, candidate_sha) != record:
        raise ValueError("评估时模型文件发生变化")
    if inference_hashes(ROOT) != inference_code:
        raise ValueError("评估时推理代码发生变化")
    evaluation["candidate_sha256"] = candidate_sha
    evaluation["freeze_sha256"] = record["freeze_sha256"]
    evaluation["training_record_sha256"] = record["run_sha256"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".assessment-", dir=output.parent) as staging:
        stage = Path(staging) / "assessment"
        # 盲题和续写属于内部材料，目录权限限制为当前用户。
        stage.mkdir(mode=0o700)
        write_json(stage / REVIEW_FILES[0], evaluation)
        write_json(stage / REVIEW_FILES[1], {"version": 1, "items": items})
        write_json(stage / REVIEW_FILES[2], {"version": 1, "match_length": MATCH_LENGTH, "items": hits})
        # 固定解码设置和三份材料摘要，使人工评审能够绑定同一版本。
        write_json(stage / "assessment.json", {"version": 1, "candidate_sha256": candidate_sha,
                   "decode": {"device": "cpu", "method": "greedy", "max_new_tokens": NEW_TOKENS, "shuffle_seed": 42},
                   "inference_code_sha256": inference_code,
                   "sha256": {name: file_sha256(stage / name) for name in REVIEW_FILES}})
        new_directory(output)
        stage.rename(output)
    return file_sha256(output / "assessment.json")


def render_model_card(info: dict, evaluation: dict, review: dict) -> str:
    """写明训练范围、指标和首版能力边界，不含私有正文。开发者：Jan。"""
    # 只嵌入汇总指标与用途限制，不把提示、续写或授权凭据拼入公开模型卡。
    return f"""# small-zh-v1 模型卡

开发者：Jan

这是从随机权重全参数训练的 PyTorch decoder-only 当代简体中文生活短文续写模型，不是聊天或指令模型。
参数量：{info['model_parameters']:,}；上下文：{evaluation['window_size']}；字符词表：{evaluation['vocab_size']:,}。
去重训练有效目标：{info['unique_train_targets']:,}；实际累计训练：{info['tokens']:,}（约 {info['tokens'] / info['unique_train_targets']:.2f} 遍）。
最终优化步：{info['steps']:,}；仅按验证 NLL 选出的发布步：{info['selection']['step']:,}。
测试 NLL 降幅：{evaluation['relative_nll_reduction']:.2%}；双人盲评：{review['passed_questions']}/{review['questions']}。
规则化匹配与人工查漏通过只说明本次验收未发现阻断项，不保证不会复述训练语料。

仅适合短篇文本补全；输出可能重复、失实或不连贯，不应用于问答、事实检索或高风险决策。
使用限制及署名见 `NOTICE.md`。候选、数据与代码的版本见 `audit.json`。
"""


def offline_probe(staged: Path, prompt: str) -> None:
    """在只含发布文件的目录新起 Python，验证不依赖训练数据的贪心 ID 一致。开发者：Jan。"""
    inference_device("cpu", 1)
    model, tokenizer = load_export(staged, torch.device("cpu"))
    # 以当前进程的固定贪心 ID 为参照，避免仅比较可见文本漏掉边界符差异。
    expected = continue_text(model, tokenizer, prompt, max_new_tokens=NEW_TOKENS).generated_token_ids
    # 在交付目录单独启动解释器，忽略 Python 环境变量且不生成字节码。
    child = subprocess.run([sys.executable, "-E", "-B", "infer.py", "--model", ".", "--prompt", prompt, "--max-new-tokens",
                            str(NEW_TOKENS), "--cpu-threads", "1", "--json"], cwd=staged, capture_output=True,
                           check=True, encoding="utf-8", timeout=90)
    # 新进程只有发布文件，结果一致才能证明不依赖训练目录中的隐含资源。
    if json.loads(child.stdout)["generated_token_ids"] != expected:
        raise ValueError("新进程重载的贪心 token ID 不一致")


def package(candidate: Path, candidate_sha: str, assessment: Path, assessment_sha: str, first: Path, second: Path,
            adjudication: Path, leak_review: Path, notice: Path, notice_sha: str, output: Path) -> str:
    """只向新目录发布三件套与批准公开的材料；失败时不留下正式包。开发者：Jan。"""
    new_directory(output)
    info = read_candidate(candidate, candidate_sha)
    # 将评估登记绑定到外部摘要，并限制它只能列出约定的三份评审材料。
    expect_digest(assessment / "assessment.json", assessment_sha)
    record = read_object(assessment / "assessment.json")
    if (record["version"] != 1 or record["candidate_sha256"] != candidate_sha
            or set(record["sha256"]) != set(REVIEW_FILES)):
        raise ValueError("评估登记指向不同候选或缺少材料")
    for name in REVIEW_FILES:
        expect_digest(assessment / name, record["sha256"][name])
    evaluation, review, hits = (read_object(assessment / name) for name in REVIEW_FILES)
    base, actual = evaluation["baseline"]["nll"], evaluation["model"]["nll"]
    # 候选、语料及运行指纹须全部相同；独立测试 NLL 至少比基线下降 10%。
    if (evaluation["split"] != "test" or evaluation["model_sha256"] != info["model_sha256"]
            or evaluation["candidate_sha256"] != candidate_sha or evaluation["freeze_sha256"] != info["freeze_sha256"]
            or evaluation["training_record_sha256"] != info["run_sha256"]
            or evaluation["test_nll_gate_passed"] is not True or not (0 < base < math.inf and 0 <= actual <= 0.90 * base)):
        raise ValueError("未通过独立测试的 NLL 门槛")
    reviews = {"review_a": first, "review_b": second, "adjudication": adjudication, "leak_review": leak_review}
    # 保存私有审阅文件的指纹，公开审计只引用这些指纹而不复制其原文。
    review_hashes = {name: file_sha256(path) for name, path in reviews.items()}
    a, b, resolve, leak = (read_object(path) for path in reviews.values())
    # 读后重核摘要，防止读取期间切换人工结论文件。
    for name, path in reviews.items():
        expect_digest(path, review_hashes[name])
    score = score_reviews(review["items"], record["sha256"][REVIEW_FILES[1]], a, b, resolve,
                          hits["items"], record["sha256"][REVIEW_FILES[2]], leak)
    # 盲评计数达标与无污染/记忆阻断必须同时成立，任何一项失败都不出包。
    if not score["blind_gate_passed"] or not score["leak_gate_passed"]:
        raise ValueError(f"未通过盲评或泄漏门槛：{score}")
    # NOTICE 必须是预先批准的非空版本，不能把授权审阅省略为默认通过。
    expect_digest(notice, notice_sha)
    if not notice.read_text(encoding="utf-8").strip():
        raise ValueError("NOTICE 不能为空；发布前应经人工许可与署名审阅")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".release-", dir=output.parent) as staging:
        staged = Path(staging) / "release"
        staged.mkdir()
        # 使用逐文件白名单复制，不递归打包候选、评审或语料目录。
        for name in MODEL_FILES:
            shutil.copyfile(candidate / name, staged / name)
        for name in INFERENCE_FILES:
            shutil.copyfile(ROOT / name, staged / name)
        # 开发者：Jan。随推理源码保留 MIT 版权和许可正文，权重许可由单独审核的 NOTICE 说明。
        shutil.copyfile(ROOT / "LICENSE", staged / "LICENSE")
        shutil.copyfile(notice, staged / "NOTICE.md")
        # 对复制后的 NOTICE、模型和推理代码重新核验，捕获复制阶段的变化。
        expect_digest(staged / "NOTICE.md", notice_sha)
        if model_hashes(staged) != info["model_sha256"]:
            raise ValueError("打包时模型文件发生变化")
        if inference_hashes(staged) != record["inference_code_sha256"]:
            raise ValueError("发布包的推理代码与评估时不一致")
        # 探针使用公开的固定句子，不以私有盲题验证公开交付包。
        offline_probe(staged, PUBLIC_PROBE)
        write_json(staged / "test-evaluation.json", evaluation)
        # 审计仅汇总分数、出处和摘要；不复制评审逐题内容或命中文本。
        write_json(staged / "audit.json", {"developer": "Jan", "candidate_sha256": candidate_sha,
                   "assessment_sha256": assessment_sha, "candidate": info, "blind": score,
                   "decode": record["decode"], "offline_reload_passed": True,
                   "inference_code_sha256": record["inference_code_sha256"],
                   "private_review_sha256": review_hashes, "notice_sha256": notice_sha})
        (staged / "MODEL_CARD.md").write_text(render_model_card(info, evaluation, score), encoding="utf-8")
        (staged / "README.md").write_text("# 离线续写\n\n开发者：Jan\n\n需要已安装 PyTorch ≥2.0 的 Python 环境。无需网络或语料。\n\n"
            "```bash\npython infer.py --model . --prompt '锅里的水快烧开了，' --max-new-tokens 64 --cpu-threads 4\n"
            "shasum -a 256 -c SHA256SUMS\n```\n\n推理源码见 `LICENSE`；模型说明与权重条款见 `MODEL_CARD.md` 与 `NOTICE.md`。\n", encoding="utf-8")
        # 汇总清单固定文件名顺序；清单本身尚未生成，故不自引用。
        names = sorted(file.name for file in staged.iterdir() if file.is_file())
        (staged / "SHA256SUMS").write_text("".join(f"{file_sha256(staged / name)}  {name}\n" for name in names), encoding="utf-8")
        # 所有校验和离线探针成功才提交新目录，失败由临时目录负责清理。
        new_directory(output)
        staged.rename(output)
    return file_sha256(output / "SHA256SUMS")


def main(argv: list[str] | None = None) -> int:
    """分离题目核验、候选冻结、盲评出包与正式交付四步。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    question = commands.add_parser("prompts", help="核验保管人单独提交的盲题，打印摘要，不显示内容")
    freeze = commands.add_parser("candidate", help="从已完成的正式运行冻结验证选出的模型，不计算任何测试成绩")
    evaluation = commands.add_parser("assess", help="一次评估预登记候选，输出仅限内部核验的资料")
    delivery = commands.add_parser("package", help="以人工评审记录和批准公开的 NOTICE 为输入，达标才打包")
    for command in (question, freeze, evaluation):
        command.add_argument("--prompts", type=Path, required=True)
    for command in (freeze, evaluation, delivery):
        command.add_argument("--output", type=Path, required=True)
    for command in (freeze, evaluation):
        command.add_argument("--data", type=Path, required=True)
    for command in (evaluation, delivery):
        command.add_argument("--candidate", type=Path, required=True)
        command.add_argument("--candidate-sha256", required=True)
    freeze.add_argument("--run", type=Path, required=True)
    freeze.add_argument("--freeze-sha256", required=True)
    freeze.add_argument("--prompts-sha256", required=True)
    evaluation.add_argument("--cpu-threads", type=int, default=4)
    for name in ("assessment", "review-a", "review-b", "adjudication", "leak-review", "notice"):
        delivery.add_argument("--" + name, type=Path, required=True)
    delivery.add_argument("--assessment-sha256", required=True)
    delivery.add_argument("--notice-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        # 每个子命令只推进一个阶段；控制台统一只报告最终产物的外部摘要。
        if args.action == "prompts":
            load_prompts(args.prompts)
            label, digest = "prompts_sha256", file_sha256(args.prompts)
        elif args.action == "candidate":
            label, digest = "candidate_sha256", stage_candidate(args.data, args.run, args.output, args.freeze_sha256,
                                                               args.prompts, args.prompts_sha256)
        elif args.action == "assess":
            label, digest = "assessment_sha256", assess(args.candidate, args.candidate_sha256, args.data, args.prompts,
                                                        args.output, args.cpu_threads)
        else:
            label, digest = "sha256sums_sha256", package(args.candidate, args.candidate_sha256, args.assessment,
                args.assessment_sha256, args.review_a, args.review_b, args.adjudication, args.leak_review,
                args.notice, args.notice_sha256, args.output)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, RuntimeError, ArithmeticError,
            pickle.UnpicklingError, subprocess.SubprocessError) as error:
        # 结构、完整性、数值或子进程错误均阻断验收，不降级生成发布包。
        parser.exit(2, f"正式验收未完成：{error}\n")
    print(f"{label}={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
