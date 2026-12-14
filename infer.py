"""使用本地导出权重续写中文或按单轮问答模板回答，不访问网络。开发者：Jan。"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from config import SkeletonConfig
from generate import generate
from model import SkeletonModel
from tokenizer import CharTokenizer

MODEL_FILES = ("config.json", "tokenizer.json", "model.pt")  # 导出目录固定包含模型配置、字符词表与权重三件套。


def qa_prompt(query: str) -> str:
    """构造扩词表、微调和推理共用的问答前缀；原样保留问题。开发者：Jan。"""
    return f"用户：{query}\n助手："  # 只拼接固定角色前缀与换行，不清理或改写问题中的字符。


@dataclass(frozen=True)  # 禁止结果字段重新赋值；同一结构供文本输出与 JSON 序列化使用。
class Continuation:
    """保留原始提示、续写及检查重载一致性所需的 token。开发者：Jan。"""

    prompt: str  # 记录实际传给续写函数的提示；问答模式下已包含角色模板。
    continuation: str  # 由 tokenizer.decode 解码新增 ID 得到的续写文本。
    prompt_tokens: int  # 输入位置预算，包含提示字符和一个 BOS。
    prompt_unk_count: int  # 编码后的输入 ID 中等于 UNK ID 的数量。
    generated_token_ids: list[int]  # 原样保留新增 ID，包括实际生成的 EOS，便于检查结果。
    stopped_on_eos: bool  # 由新增序列的最后一个 ID 是否等于 EOS 判定。
    used_kv_cache: bool  # 记录传入生成器的 KV 缓存开关，而非额外检测缓存内容。


def inference_device(name: str, cpu_threads: int | None) -> torch.device:
    """检查 CPU/MPS 运行设备；只在调用方指定时修改线程数。开发者：Jan。"""
    if name not in {"cpu", "mps"}:  # 仅接受此推理入口支持的两种设备名。
        raise ValueError("仅支持 CPU 或 MPS")  # 不将其他设备名静默替换为 CPU。
    if name == "mps" and not torch.backends.mps.is_available():  # 请求 MPS 时先检查运行环境是否可用。
        raise ValueError("当前 PyTorch 不支持 MPS 推理，请改用 CPU")  # 不可用时明确报错，而非自动迁移设备。
    if cpu_threads is not None:  # 未显式指定时保持 PyTorch 当前线程设置。
        if cpu_threads < 1:  # 显式线程数必须为正数。
            raise ValueError("--cpu-threads 必须为正整数")  # 在调用线程配置接口之前拒绝无效值。
        torch.set_num_threads(cpu_threads)  # 按请求更新 PyTorch 的 CPU 线程数。
    return torch.device(name)  # 返回设备描述，模型迁移在加载导出权重后完成。


def load_export(directory: Path, device: torch.device) -> tuple[SkeletonModel, CharTokenizer]:
    """只加载导出三件套，核对词表与边界符；以纯权重模式严格恢复。开发者：Jan。"""
    config_name, tokenizer_name, weights_name = MODEL_FILES  # 分别定位配置、词表与权重文件，不读取训练检查点入口。
    config = SkeletonConfig.load(str(directory / config_name))  # 从指定导出目录加载模型结构及 token 配置。
    tokenizer = CharTokenizer.load(directory / tokenizer_name)  # 加载此导出的字符词表，后续编码沿用其中的 ID。
    if (config.vocab_size, config.pad_token_id, config.eos_token_id) != (  # 核对模型配置中的词表大小与 PAD/EOS ID。
        tokenizer.vocab_size, tokenizer.pad_token_id, tokenizer.eos_token_id  # 与词表逐项比较，不在这里重排字符 ID；此条件未比较 BOS/UNK。
    ):
        raise ValueError("模型配置与字符词表的大小或 PAD/EOS ID 不一致")  # 不允许带着词表规模或已检查的特殊 ID 不一致继续生成。
    if type(config.max_position_embeddings) is not int or config.max_position_embeddings < 2:  # 要求原生 int 且至少容纳 BOS 和一个新增位置。
        raise ValueError("模型上下文至少需要两个位置")  # 拒绝无法支持最小续写预算的上下文配置。
    state = torch.load(directory / weights_name, map_location="cpu", weights_only=True)  # 先在 CPU 上以纯权重模式读取状态，不直接恢复整个模型对象。
    model = SkeletonModel(config)  # 按导出配置构造待恢复权重的模型。
    model.load_state_dict(state, strict=True)  # 严格匹配状态字典，不忽略缺失或多余的参数键。
    return model.to(device).eval(), tokenizer  # 将模型迁移到已检查的设备并设为评估模式，连同配套词表返回。


def continue_text(
    model: SkeletonModel,
    tokenizer: CharTokenizer,
    prompt: str,
    *,
    max_new_tokens: int = 64,
    sample: bool = False,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
) -> Continuation:
    """在 BOS 和原样提示后续写；超长显式报错，EOS 即停。开发者：Jan。"""
    if max_new_tokens < 1:  # 至少允许生成一个新 token，后续才可检查新增序列末项。
        raise ValueError("--max-new-tokens 必须为正整数")  # 不接受零长度或负长度的续写请求。
    if not math.isfinite(temperature) or temperature <= 0:  # 此入口即使使用贪心，也要求温度有限且为正。
        raise ValueError("--temperature 必须为有限正数")  # 与底层生成器允许非正温度退回贪心的接口约束不同。
    if top_k < 0 or not 0 < top_p <= 1:  # top-k 可为零以关闭过滤，top-p 可为一以关闭核采样。
        raise ValueError("需要 --top-k >= 0 且 0 < --top-p <= 1")  # 统一拒绝此入口范围之外的采样配置。

    limit = model.config.max_position_embeddings  # 以加载的模型配置为上下文上限，不另设推理长度。
    prompt_length = len(prompt) + 1  # 按字符提示长度加一个 BOS 预算输入位置，不为 EOS 另计输入位置。
    if prompt_length >= limit:  # 提示占满或超过上下文时，连一个续写位置也无法预留。
        raise ValueError(f"提示含 BOS 共 {prompt_length} 个 token，上下文上限 {limit}，未留出续写位置")  # 显式报告预算冲突，不截断提示。
    if prompt_length + max_new_tokens > limit:  # 输入与请求的全部新增位置之和必须在上限内，生成的 EOS 也占新增位置。
        raise ValueError(f"提示含 BOS 共 {prompt_length} 个 token，上下文最多允许续写 {limit - prompt_length} 个 token")  # 报告剩余预算，不自动缩减生成上限。

    ids = tokenizer.encode(prompt, add_bos=True)  # 显式请求加入 BOS，编码结果同时用于模型输入和 UNK 计数。
    # 本机 PyTorch 2.2.2 的 MPS 缓存前向与完整前向不一致，MPS 续写始终重算前缀。
    use_cache = model.device.type != "mps"  # MPS 回退仅关闭 KV 缓存，模型仍在原设备；其他设备请求使用缓存。
    output = generate(  # 使用完整编码提示启动单条序列的生成。
        model, torch.tensor([ids], dtype=torch.long, device=model.device),  # 构造 [1, 输入长度] 的整数 ID 张量，设备与模型一致。
        max_new_tokens=max_new_tokens, do_sample=sample,  # 明确新增上限，并选择随机采样或默认贪心解码。
        temperature=temperature, top_k=top_k, top_p=top_p,  # 原样转交已校验的温度和两级候选过滤参数。
        eos_token_id=tokenizer.eos_token_id,  # 使用配套词表的 EOS ID 作为生成结束标记。
        suppress_token_ids=(tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.unk_token_id),  # 只禁选新增的 PAD/BOS/UNK，不改动输入中的这些 ID。
        use_cache=use_cache,  # 将按设备确定的缓存策略传给底层生成器。
    )
    new_ids = output[0, prompt_length:].tolist()  # 取单条输出并剥离含 BOS 的提示前缀，保留全部新增 ID。
    return Continuation(prompt, tokenizer.decode(new_ids), prompt_length, ids.count(tokenizer.unk_token_id),  # 保留原提示、解码续写、输入预算及编码后的 UNK 数量。
                        new_ids, new_ids[-1] == tokenizer.eos_token_id, use_cache)  # 记录原始新增 ID、末项 EOS 状态与传入生成器的缓存开关。


def main(argv: list[str] | None = None) -> int:
    """问题自动加模板并默认仅打印答案；原始提示保持旧输出行为。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)  # 使用模块说明作为命令行帮助描述。
    parser.add_argument("--model", type=Path, required=True, help="含推理三件套的目录，不是 latest.pt")  # 必须显式指定导出目录。
    inputs = parser.add_mutually_exclusive_group(required=True)  # 原样提示与单轮问题必须且只能选择一种。
    inputs.add_argument("--prompt", help="原样续写的提示；空字符串从 BOS 开始，不自动添加模板")  # 允许空字符串或多行原样提示，不自动套问答模板。
    inputs.add_argument("--question", help="非空单行问题，自动添加用户/助手模板；默认只输出答案")  # 问题模式在解析后校验，再统一构造角色前缀。
    parser.add_argument("--max-new-tokens", type=int, default=64, help="新增 token 上限，包含生成的 EOS")  # 限制新增位置数，而不是输入与输出的总长度。
    parser.add_argument("--sample", action="store_true", help="使用采样而非默认的贪心解码")  # 未提供此标志时默认走贪心分支。
    parser.add_argument("--seed", type=int, default=42, help="采样种子，范围为 [0, 2**63)")  # 种子始终校验，但仅启用随机采样时实际设置。
    parser.add_argument("--temperature", type=float, default=0.8)  # 接收温度参数，有限正值约束在续写入口检查。
    parser.add_argument("--top-k", type=int, default=50, help="0 关闭 top-k")  # 零值跳过 top-k，正值还会被底层限制到词表大小。
    parser.add_argument("--top-p", type=float, default=0.9, help="1 关闭 top-p")  # 一表示跳过核采样过滤，其他合法值限定累计概率范围。
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")  # 默认使用 CPU，显式选择 MPS 后再检查其可用性。
    parser.add_argument("--cpu-threads", type=int)  # 缺省不主动改变现有 CPU 线程配置。
    output = parser.add_mutually_exclusive_group()  # 纯续写文本与 JSON 两个输出选项不能同时指定。
    output.add_argument("--continuation-only", action="store_true")  # 只影响打印内容，不移除模型输入提示。
    output.add_argument("--json", action="store_true", help="输出 JSON，含生成的 token ID")  # 选择携带生成 ID 和状态字段的结构化输出。
    args = parser.parse_args(argv)  # 按传入参数列表解析；未传列表时沿用命令行参数。
    try:  # 将下列校验、加载和续写中的指定异常统一转换为命令行错误。
        if not 0 <= args.seed < (1 << 63):  # 在贪心和采样模式下都检查种子是否落入约定范围。
            raise ValueError("--seed 必须在 [0, 2**63) 内")  # 超范围时不继续加载模型。
        prompt = args.prompt  # 原样提示路径直接使用用户输入，问题路径随后覆盖此值。
        if args.question is not None:  # 区分未选择问题模式与传入空问题，后者仍需报错。
            if not args.question.strip():  # 仅用 strip 判断是否全为空白，不把清理结果作为实际问题。
                raise ValueError("--question 必须为非空单行问题")  # 禁止空串或纯空白问题。
            if "\n" in args.question or "\r" in args.question:  # 检查换行和回车，避免此入口接收多行问题。
                raise ValueError("--question 仅接收单行问题；完整模板或多行文本请用 --prompt")  # 原样多行输入必须改走提示入口。
            prompt = qa_prompt(args.question)  # 保留问题原字符并加入角色模板，整个模板都计入后续输入预算。
        device = inference_device(args.device, args.cpu_threads)  # 先验证设备并按需设置线程数。
        model, tokenizer = load_export(args.model, device)  # 加载严格匹配的导出配置、权重和字符词表。
        if args.sample:  # 仅随机采样需要在生成前设置种子。
            torch.manual_seed(args.seed)  # 固定 PyTorch 随机种子以控制采样过程。
        result = continue_text(model, tokenizer, prompt, max_new_tokens=args.max_new_tokens,  # 转交完整提示并进行输入与新增位置预算校验。
                               sample=args.sample, temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)  # 原样传入解码开关及采样参数，接收续写与状态记录。
    except (EOFError, OSError, TypeError, ValueError, RuntimeError, pickle.UnpicklingError) as error:  # 仅捕获列出的输入、文件、权重读取和运行错误。
        parser.error(str(error))  # 由 argparse 输出错误并以命令行错误状态退出。
    if args.json:  # JSON 路径输出完整结果结构，不额外打印文本模式的 UNK 提醒。
        print(json.dumps(asdict(result), ensure_ascii=False))  # 数据类转字典，保留中文及生成 ID、EOS 和缓存状态字段。
    else:  # 普通文本路径按模式选择答案或完整续写内容。
        if result.prompt_unk_count:  # 仅在实际编码输入含 UNK 时提醒用户。
            print(f"提示中 {result.prompt_unk_count} 个字符不在词表；模型按 UNK 读取，原始提示保留。", file=sys.stderr)  # 提醒写入标准错误，不混入标准输出的正文。
        print(result.continuation if args.question is not None or args.continuation_only else result.prompt + result.continuation)  # 问题或纯续写模式只打印新增文本，否则拼回原提示。
    return 0  # 解析、加载、生成与输出成功后的退出码。


if __name__ == "__main__":  # 仅脚本直接运行时执行命令行入口，导入模块不自动推理。
    raise SystemExit(main())  # 将入口函数的返回值作为进程退出码。
