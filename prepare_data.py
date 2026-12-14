"""清洗并分组切分 UTF-8 JSONL 中文语料，保存训练集词表与数据清单。开发者：Jan。"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from collections import defaultdict
from pathlib import Path

from tokenizer import CharTokenizer

REQUIRED_FIELDS = ("id", "group", "source", "license", "text")


def clean_text(text: str) -> str:
    """统一为 NFC 并规范行内空白与换行；乱码和不允许的控制字符视为输入错误。开发者：Jan。"""
    # 替换字符通常代表解码损失；控制字符与代理码点不能直接进入训练正文。
    if any(char == "\ufffd" or (unicodedata.category(char) in {"Cc", "Cs"} and char not in "\n\r\t")
           for char in text):
        raise ValueError("text 包含替换字符或不允许的控制字符，请检查原始文本")
    text = unicodedata.normalize("NFC", text)  # 合并规范等价字符，使去重与字符统计采用同一形式。
    return "\n".join(" ".join(line.split()) for line in text.splitlines()).strip()  # 行内折叠空白，保留规范化后的段落换行。


def read_records(source: Path) -> tuple[list[dict[str, str]], dict[str, int], str]:
    """验证 JSONL 必填字段及唯一 ID，跳过空文档，返回文档、计数和输入字节哈希。开发者：Jan。"""
    digest = hashlib.sha256()  # 对输入原始字节取指纹，不对清洗结果取指纹。
    records = []
    seen_ids = set()
    stats = {"input_records": 0, "empty_documents_removed": 0}
    with source.open("rb") as handle:  # 逐行读取以保留真实行号和源文件字节。
        for number, raw_line in enumerate(handle, 1):
            digest.update(raw_line)  # 空行和 BOM 也参与源文件哈希。
            try:
                line = raw_line.decode("utf-8-sig" if number == 1 else "utf-8")  # 只允许首行消除 UTF-8 BOM。
                if not line.strip():
                    continue
                record = json.loads(line)  # 每个非空行必须是一条独立 JSON 记录。
                # 要求五个必填字段全部为字符串，额外字段不进入输出。
                if not isinstance(record, dict) or any(not isinstance(record.get(key), str) for key in REQUIRED_FIELDS):
                    raise ValueError("需要包含 id、group、source、license、text 字符串字段的 JSON 对象")
                doc = {key: record[key].strip() for key in REQUIRED_FIELDS if key != "text"}  # 元数据去首尾空白，正文另走清洗规则。
                if not all(doc.values()):
                    raise ValueError("id、group、source、license 不能为空")
                if any(0xD800 <= ord(char) <= 0xDFFF for value in doc.values() for char in value):  # 拒绝无法正常编码的代理码点。
                    raise ValueError("元数据包含无效 Unicode 字符")
                if doc["id"] in seen_ids:  # ID 去重覆盖全部输入，包括稍后因空正文被跳过的记录。
                    raise ValueError(f"重复文档 ID：{doc['id']}")
                seen_ids.add(doc["id"])
                doc["text"] = clean_text(record["text"])  # 统一文本后再判断空文档与精确重复。
            except ValueError as error:
                raise ValueError(f"{source}:{number}: {error}") from error  # 附带源路径与原始行号定位错误。
            stats["input_records"] += 1
            if not doc["text"]:
                stats["empty_documents_removed"] += 1
                continue  # 保留移除计数，但不让空文本进入切分或词表拟合。
            records.append(doc)
    return records, stats, digest.hexdigest()


def _root(parents: dict[str, str], group: str) -> str:
    """查找关联组的代表，并压缩路径以加速后续查询。开发者：Jan。"""
    while parents[group] != group:
        parents[group] = parents[parents[group]]  # 路径减半，加速传递关联组查找。
        group = parents[group]  # 继续向代表组移动直到根节点。
    return group


def deduplicate_records(records: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
    """保留每份清洗后完全相同文本的首条记录；去重前合并重复文本连接的组。开发者：Jan。"""
    parents = {record["group"]: record["group"] for record in records}  # 初始时每个来源组独立。
    unique: dict[str, dict[str, str]] = {}
    for record in records:
        previous = unique.setdefault(record["text"], record)  # 相同清洗正文只保留首次记录。
        first = _root(parents, previous["group"])
        second = _root(parents, record["group"])
        if first != second:
            parents[max(first, second)] = min(first, second)  # 重复正文连接的两个组必须整体切分，根选择保持确定性。
    retained = [dict(record, group=_root(parents, record["group"])) for record in unique.values()]  # 将传递关联统一为最终组名。
    return retained, len(records) - len(retained)


def split_records(records: list[dict[str, str]], seed: int) -> dict[str, list[dict[str, str]]]:
    """按关联组固定种子切分约 90/5/5，至少三组，确保各集合非空。开发者：Jan。"""
    by_group = defaultdict(list)
    for record in records:
        by_group[record["group"]].append(record)  # 同组文档不可分散到不同切分。
    groups = sorted(by_group)  # 洗牌前固定初始顺序，使结果不依赖字典构建顺序。
    if len(groups) < 3:
        raise ValueError("清洗及合并重复来源后，至少需要 3 个独立文档组")
    random.Random(seed).shuffle(groups)  # 独立随机实例，不污染训练全局 RNG。
    held_out = max(1, (len(groups) + 10) // 20)  # 验证和测试各约占组数 5%，且至少一个组。
    split_groups = {"train": groups[2 * held_out:], "val": groups[:held_out], "test": groups[held_out:2 * held_out]}  # 以组而非窗口划分，防止同源泄漏。
    return {name: [doc for group in members for doc in by_group[group]] for name, members in split_groups.items()}


def file_sha256(path: Path) -> str:
    """流式计算已写出文件的 SHA-256。开发者：Jan。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):  # 分块读取，不一次装入大文件。
            digest.update(chunk)  # 按字节顺序累计，与读取分块大小无关。
    return digest.hexdigest()


def _write_split(path: Path, records: list[dict[str, str]], tokenizer: CharTokenizer) -> dict:
    """输出独立 JSONL 并统计文档、组、目标 token、未知字符比例与文件哈希。开发者：Jan。"""
    characters = unknown = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:  # 明确 UTF-8 和 LF，保证相同输入可稳定复现。
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")  # 保留文档来源、许可和关联组。
            ids = tokenizer.encode(record["text"])  # 此处只编码正文，不加 BOS/EOS。
            characters += len(ids)  # 字符级词表中正文位置数即字符目标数。
            unknown += ids.count(tokenizer.unk_token_id)  # 留出集缺字只记 UNK，不反向扩充词表。
    return {
        "file": path.name,
        "sha256": file_sha256(path),  # 关闭写入句柄后再计算输出指纹。
        "documents": len(records),
        "groups": len({record["group"] for record in records}),
        "characters": characters,
        "target_tokens": characters + len(records),  # 每篇文档的字符与 EOS；不计 BOS 或填充。
        "unk_characters": unknown,
        "unk_rate": unknown / characters,  # 分母只取正文字符，不用 EOS 稀释未知率。
    }


def prepare_data(source: str | Path, output: str | Path, vocab_size: int = 4096, seed: int = 42) -> dict:
    """从原始语料在新目录写入三份切分、训练集词表及版本化清单，并返回清单。开发者：Jan。"""
    source, output = Path(source), Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"输出目录已存在，请指定新目录：{output}")
    raw, counts, input_digest = read_records(source)  # 完成结构验证和规范化，尚不写输出。
    records, duplicates = deduplicate_records(raw)  # 先合并重复连接的组，后续再切分。
    splits = split_records(records, seed)  # 训练、验证、测试按独立来源组划分。
    tokenizer = CharTokenizer.fit((doc["text"] for doc in splits["train"]), vocab_size)  # 仅训练正文决定词表，防止留出集信息泄漏。
    provenance = sorted({(doc["source"], doc["license"]) for doc in raw})  # 去重移除的来源许可也保留在审计中。

    output.mkdir(parents=True, exist_ok=False)  # 独占创建新目录；此流程并非整个目录的原子事务。
    tokenizer_path = output / "tokenizer.json"
    tokenizer.save(tokenizer_path)  # 三个切分共享同一冻结词表。
    stats = {name: _write_split(output / f"{name}.jsonl", docs, tokenizer) for name, docs in splits.items()}  # 输出数据及其实际统计。
    # 清单同时绑定源字节、清洗/分组约定、去重计数、词表与各切分指纹。
    manifest = {
        "version": 1,
        "seed": seed,
        "source_file": {"name": source.name, "sha256": input_digest},
        "sources": [{"source": name, "license": license_} for name, license_ in provenance],
        "rules": {
            "cleaning": "NFC；换行转 LF；行内空白折叠；去除首尾空白；空文档跳过",
            "deduplication": "清洗后全篇精确匹配；保留首条并合并相关组；近重复须在原始 group 中标记",
            "split_unit": "关联文档组，目标比例 90/5/5，三集合非空",
        },
        "counts": {**counts, "duplicate_documents_removed": duplicates, "documents_retained": len(records)},
        "tokenizer": {"file": tokenizer_path.name, "sha256": file_sha256(tokenizer_path),
                      "vocab_size_limit": vocab_size, "vocab_size": tokenizer.vocab_size},
        "splits": stats,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # 数据写完后再生成可核验清单。
    return manifest


def main(argv: list[str] | None = None) -> int:
    """解析数据准备命令，输出各切分计数和未知字符比例；输入错误以非零状态退出。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="原始 UTF-8 JSONL")
    parser.add_argument("--output", required=True, type=Path, help="尚未存在的输出目录")
    parser.add_argument("--vocab-size", default=4096, type=int, help="含特殊 token 的词表大小上限")
    parser.add_argument("--seed", default=42, type=int, help="数据切分随机种子")
    args = parser.parse_args(argv)
    try:
        manifest = prepare_data(args.input, args.output, args.vocab_size, args.seed)  # CLI 只准备数据，不启动训练。
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for name, stats in manifest["splits"].items():
        print(f"{name}: {stats['documents']} 篇 / {stats['groups']} 组 / "
              f"{stats['target_tokens']} 个有效目标 / UNK {stats['unk_rate']:.2%}")
    print(f"实际词表 {manifest['tokenizer']['vocab_size']} 项；清单：{args.output / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
