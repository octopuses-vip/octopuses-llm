"""从已划分的训练 JSONL 自动追加缺字，另存模型，不训练。开发者：Jan。"""

from __future__ import annotations

import argparse
import json
import pickle
import unicodedata
from collections import Counter
from dataclasses import replace
from pathlib import Path

import torch

from infer import load_export, qa_prompt
from model import SkeletonModel
from tokenizer import CharTokenizer

VOCAB_WEIGHTS = ("embed_tokens.weight", "lm_head.weight")  # 只对输入嵌入和输出投影这两项沿词表维扩行，其余权重按原形状载入。


def training_characters(path: Path, data_format: str) -> tuple[Counter[str], int]:
    """逐行扫描训练正文或实际问答模板，不清洗、不编码，也不读取其他切分。开发者：Jan。"""
    if path.is_symlink() or not path.is_file():  # 检查传入的文件路径本身，拒绝符号链接、目录或不存在的文件。
        raise ValueError(f"需要已划分的普通训练文件（不能是符号链接）：{path}")  # 不在此扫描目录或自行寻找其他切分。
    if data_format not in {"text", "qa"}:  # 仅支持正文和问答两种字段解释方式。
        raise ValueError("训练格式须为 text 或 qa")  # 格式不明时不猜测字段，也不继续统计。
    fields = ("text",) if data_format == "text" else ("query", "response")  # 后续按选定格式校验必需字段。
    counts: Counter[str] = Counter()  # 统计 Unicode 字符出现次数，而非编码后的 token 或 UNK 次数。
    records = 0  # 仅计入完成解析和校验的非空记录。
    with path.open(encoding="utf-8-sig") as handle:  # 接受 UTF-8 文件开头的 BOM，不把它计作正文字符。
        for number, line in enumerate(handle, 1):  # 保留物理行号，便于精确定位坏记录。
            if not line.strip():  # 仅跳过空行，不裁剪有效记录中的字段内容。
                continue  # 空行不贡献字符频次或记录数。
            try:
                row = json.loads(line)  # 每行只解析一条 JSON 记录。
                if not isinstance(row, dict) or any(  # 非对象直接拒绝；对象则逐项检查当前格式的必需字段。
                    not isinstance(row.get(key), str) or not row[key].strip() for key in fields  # 每个必需值须为非空白字符串；短路避免对非字符串调用 strip。
                ):
                    raise ValueError(f"需要含非空字符串字段 {', '.join(fields)} 的 JSON 对象")  # 不对缺失、错误类型或空白字段静默补值。
                text = row["text"] if data_format == "text" else qa_prompt(row["query"]) + row["response"]  # 问答统计同时覆盖提示模板、问题和回答，正文模式则只统计 text。
                if any(char == "\ufffd" or (unicodedata.category(char) in {"Cc", "Cs"} and char not in "\n\r\t")  # 拒绝替换字符、代理码点和大多数控制字符，允许换行、回车、制表符。
                       for char in text):  # 检查实际参与计数的完整文本，包括问答模板。
                    raise ValueError("包含替换字符或非法控制字符，请先清洗训练集")  # 本函数只校验，不删除或替换问题字符。
            except ValueError as error:  # 为 JSON 解码、字段和字符校验的失败统一补充位置。
                raise ValueError(f"{path}:{number}: {error}") from error  # 保留底层异常链，便于定位训练数据问题。
            counts.update(text)  # 只有整条记录通过校验后才累计原样字符频次。
            records += 1  # 字符统计成功后再计入一条有效记录。
    if not records:  # 空文件或只有空行的文件不允许用于规划扩表。
        raise ValueError(f"训练文件没有有效记录：{path}")  # 避免正常调用链把空字符统计送入覆盖率计算。
    return counts, records  # 同时返回训练字符频次与记录数，不创建新词表或改写数据文件。


def plan_expansion(tokenizer: CharTokenizer, counts: Counter[str], max_new_chars: int | None) -> tuple[CharTokenizer, dict]:
    """按频次、同频按码点追加缺字；旧字符顺序保留，并统计覆盖变化。开发者：Jan。"""
    if max_new_chars is not None and max_new_chars < 0:  # None 表示不设上限；显式上限不能为负。
        raise ValueError("--max-new-chars 须为非负整数")  # 拒绝负切片语义，以免误解为排除末尾若干缺字。
    old_chars = tokenizer.decode(range(len(tokenizer.SPECIAL_TOKENS), tokenizer.vocab_size))  # 按旧 ID 顺序恢复普通字符，排除固定的保留 token 区间。
    known = set(old_chars)  # 集合只用于成员判断，不用于生成新词表顺序。
    missing = sorted((char for char in counts if char not in known), key=lambda char: (-counts[char], char))  # 只选训练统计中的缺字，按频次降序、同频码点升序确定追加顺序。
    added = missing[:max_new_chars]  # None 选取全部，0 不追加；正数只截取优先级最高的缺字。
    expanded = CharTokenizer([*old_chars, *added])  # 旧字符前缀保持原序，新字符仅追加到末尾，已有字符和保留 token 的 ID 均不变。
    total = sum(counts.values())  # 覆盖率分母为传入训练文本的字符总次数；此函数本身不另做非零校验。
    before = sum(counts[char] for char in missing)  # 扩表前 UNK 次数按缺字出现频次加总，不是缺字种类数。
    after = before - sum(counts[char] for char in added)  # 只减去实际追加字符的频次，受上限截断的其余缺字仍计作 UNK。
    return expanded, {  # 返回新分词器和基于相同训练统计的覆盖报告，不修改传入分词器。
        "old_vocab_size": tokenizer.vocab_size,  # 原总词表大小，包括保留 token。
        "new_vocab_size": expanded.vocab_size,  # 新总大小只增加实际选中的缺字数。
        "distinct_unknown_before": len(missing),  # 扩表前未覆盖的不同字符种类数。
        "train_characters": total,  # 字符频次总和，问答模式包含模板字符。
        "train_unk_before": before,  # 原词表在所统计训练文本上的未覆盖字符次数。
        "train_unk_after": after,  # 新词表在同一批训练文本上的未覆盖字符次数。
        "train_unk_rate_before": before / total,  # 原未覆盖率按字符次数计算，不按记录数或词表大小计算。
        "train_unk_rate_after": after / total,  # 使用相同分母衡量追加后的未覆盖率。
        "added": [{"character": char, "id": idx, "count": counts[char]}  # 记录每个新增字符、分配 ID 及其训练出现次数。
                  for idx, char in enumerate(added, tokenizer.vocab_size)],  # 首个新增 ID 等于旧词表大小，后续连续递增且不复用旧 ID。
    }


@torch.no_grad()  # 扩容和权重复制不记录梯度，不包含反向传播或优化步骤。
def resize_model(model: SkeletonModel, vocab_size: int) -> SkeletonModel:
    """只扩展嵌入和输出头的新增行；保留旧行、其余权重及共享设置。开发者：Jan。"""
    old_size = model.config.vocab_size  # 旧词表行数同时界定需要保留的嵌入和输出头前缀。
    if vocab_size < old_size:  # 禁止通过缩表删除已有 ID 对应的权重行。
        raise ValueError("此工具不允许缩减词表")  # 不尝试裁剪原模型权重。
    if vocab_size == old_size:  # 没有新增字符时，不重建模型或消耗扩容初始化的随机数。
        return model  # 原样返回输入模型，此分支也不主动切换其训练/评估模式。
    # 只替换词表大小，不修改绑权等其他配置；参数共享的建立仍交给模型构造器，此处不手动重绑。
    expanded = SkeletonModel(replace(model.config, vocab_size=vocab_size))  # 先按新形状初始化模型，新增行随后保留这次初始化的值。
    source = model.state_dict()  # 取得原模型全部状态；之后替换此映射中的两项，不原位写入旧模型参数。
    target = expanded.state_dict()  # 新模型状态张量提供扩容后的完整形状，并关联其现有参数存储。
    for name in VOCAB_WEIGHTS:  # 输入嵌入和输出头都按同一旧 ID 边界保留前缀。
        target[name][:old_size].copy_(source[name])  # 逐值覆盖全部旧行；后缀新增行仍为新模型的初始化值。
        source[name] = target[name]  # 仅把待加载映射中的该项换成新形状，其他项继续使用原模型状态。
    expanded.load_state_dict(source, strict=True)  # 严格载入完整状态，保留其他原权重及新模型已构造的参数共享关系。
    return expanded.eval()  # 扩容分支返回评估模式模型，不在此执行训练。


def expand_from_training(
    model_dir: Path, data_dir: Path, *, data_format: str, max_new_chars: int | None,
    seed: int, output: Path | None,
) -> dict:
    """只读取数据目录的 train.jsonl；可仅统计，或在新目录保存推理三件套。开发者：Jan。"""
    if not 0 <= seed < (1 << 63):  # 要求种子位于非负的 63 位范围内，统计分支同样会检查。
        raise ValueError("--seed 须在 [0, 2**63) 内")  # 越界时在加载数据和模型前报错。
    if output is not None and (output.exists() or output.is_symlink()):  # 连同悬空符号链接一起拒绝，避免覆盖已有路径。
        raise FileExistsError(f"输出已存在，请指定新目录：{output}")  # 输出必须指向一个新目录。
    training_file = data_dir / "train.jsonl"  # 只选已划分的训练文件，不用验证集或测试集字符决定扩表。
    counts, records = training_characters(training_file, data_format)  # 校验并计数唯一选定的训练文件，不在此重新划分数据。
    if output is None:  # 仅统计模式不需要读取模型权重或写出新目录。
        old = CharTokenizer.load(model_dir / "tokenizer.json")  # 只读取原分词器以识别已有字符及 ID。
        _, stats = plan_expansion(old, counts, max_new_chars)  # 计算拟追加项和覆盖变化，丢弃临时新分词器。
    else:
        # 在 CPU 上构造和导出；不改变调用者的随机状态。
        # 随机状态隔离针对 PyTorch CPU 默认生成器；devices=[] 不备份 CUDA，也不涉及 Python 或 NumPy 随机源。
        with torch.random.fork_rng(devices=[]):  # 保存进入前的 CPU 随机状态，正常退出或异常退出时均恢复。
            model, old = load_export(model_dir, torch.device("cpu"))  # 显式选择 CPU 加载原模型与词表，加载阶段也放入随机状态隔离范围。
            tokenizer, stats = plan_expansion(old, counts, max_new_chars)  # 根据训练缺字确定新词表与需要的嵌入/输出头总行数。
            torch.random.default_generator.manual_seed(seed)  # 加载后再设 CPU 种子，使扩容初始化从指定状态开始，不改 CUDA 生成器。
            expanded = resize_model(model, tokenizer.vocab_size)  # 同尺寸时直接复用；变大时保留旧行并初始化追加行。
        output.mkdir(parents=True, exist_ok=False)  # 离开随机隔离范围后再建新目录；若路径已被占用则失败，不覆盖已有目录。
        expanded.save_pretrained(str(output))  # 调用模型保存接口写入新目录，本函数不发起训练。
        tokenizer.save(output / "tokenizer.json")  # 同目录保存扩表后的 ID 顺序，使词表与新增权重行对应。
    return {"training_file": str(training_file), "train_records": records, "format": data_format,  # 报告实际使用的训练路径、有效记录数与统计格式。
            "output": str(output) if output is not None else None, **stats}  # 统计模式输出路径为空，两种模式都附带相同结构的扩表统计。


def main(argv: list[str] | None = None) -> int:
    """解析扩词表命令，输出新增 ID 和训练字符 UNK 统计；不启动训练。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)  # 命令说明直接采用模块原有文档字符串。
    parser.add_argument("--model", type=Path, required=True, help="原模型推理三件套目录")  # 必须显式提供源模型目录，解析为路径对象。
    parser.add_argument("--data", type=Path, required=True, help="已划分的数据目录，只扫描 train.jsonl")  # 只接收数据目录，实际训练文件名在扩表入口固定。
    parser.add_argument("--format", choices=("text", "qa"), default="text",  # 限制字段解释方式，默认使用正文模式。
                        help="text 读正文；qa 读 query、response，并计入用户/助手模板")
    parser.add_argument("--max-new-chars", type=int, help="最多追加几个缺字；默认不限，优先出现频次高的字")  # 未提供时为 None，交给规划函数表示不设追加上限。
    parser.add_argument("--seed", type=int, default=42, help="新增权重的 CPU 初始化种子")  # 只控制扩容初始化所用 CPU 生成器，数值范围另行校验。
    mode = parser.add_mutually_exclusive_group(required=True)  # 要求且只允许选择统计或另存扩容结果的一种模式。
    mode.add_argument("--dry-run", action="store_true", help="只看统计，不加载权重或写文件")  # 选此项时 output 保持 None，因此进入仅统计分支。
    mode.add_argument("--output", type=Path, help="扩容后的新模型目录（须不存在）")  # 给出路径时加载模型并写入新目录，不覆盖源目录。
    args = parser.parse_args(argv)  # argv 为 None 时读取命令行，并在此完成类型、必填项与互斥规则检查。
    try:
        result = expand_from_training(args.model, args.data, data_format=args.format,  # 统一调用训练集扩表入口，不在命令行层另外扫描数据。
                                      max_new_chars=args.max_new_chars, seed=args.seed, output=args.output)  # 转交上限、种子及可选输出路径，由 output 决定是否加载和保存模型。
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, EOFError, pickle.UnpicklingError) as error:  # 将列明的数据、文件或模型加载错误转为命令行失败信息。
        parser.exit(1, f"扩词表失败：{error}\n")  # 非零退出，不在失败后打印成功统计。
    print(json.dumps(result, ensure_ascii=False, indent=2))  # 成功时在标准输出打印含原样中文字符的结构化统计。
    return 0  # 用零状态码表示本次统计或扩容导出完成。


if __name__ == "__main__":  # 仅作为脚本执行时启动命令行流程，导入模块不会自动扩表。
    raise SystemExit(main())  # 将入口返回值作为进程退出状态。
