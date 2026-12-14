"""接收人工审阅的正式短文，冻结数据快照并在试训前核验门槛。开发者：Jan。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import unicodedata
from datetime import date
from pathlib import Path

from prepare_data import _write_split, clean_text, deduplicate_records, file_sha256
from tokenizer import CharTokenizer

SPLITS = ("train", "val", "test")
DATA_FILES = tuple(f"{split}.jsonl" for split in SPLITS)
# 冻结清单同时锁定正文、训练词表、统计及逐篇署名审计，防止只换其中一个文件。
LOCKED_FILES = (*DATA_FILES, "tokenizer.json", "manifest.json", "attribution.jsonl")
PROFILE = "contemporary_zh_hans_daily_prose"
LICENSES = {"CC0-1.0", "CC-BY-3.0", "CC-BY-4.0", "DIRECT"}
FIELDS = ("id", "group", "split", "title", "author", "rights_holder", "source", "revision",
          "license", "evidence_id", "evidence_sha256", "text_sha256", "reviewer", "reviewed_on",
          "profile", "changes")
HEX64 = re.compile(r"[0-9a-f]{64}")
EVIDENCE_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")
# 区分入场所需的去重规模、全程累计预算与首次暂停点，不将重复遍历误作独立语料。
MIN_TRAIN_TARGETS = 5_000_000
TOTAL_TARGETS = 10_000_000
TRIAL_TARGETS = 1_000_000


def _sha_text(text: str) -> str:
    """计算 JSON 解码后的原始正文或清洗后正文的 UTF-8 哈希。开发者：Jan。"""
    # 哈希绑定字符的 UTF-8 字节，不绑定 JSON 的转义或缩进方式。
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _review_record(row: object, evidence_dir: Path, cache: dict[str, str]) -> dict:
    """校验逐篇审阅声明和凭据文件完整性；不替代人工核对授权、隐私及语体。开发者：Jan。"""
    if not isinstance(row, dict):
        raise ValueError("需要 JSON 对象")
    meta = {}
    for key in FIELDS:
        value = row.get(key)
        # 拒绝空字段和控制字符，保留可追溯的非空元数据。
        if not isinstance(value, str) or not value.strip() or not value.isprintable():
            raise ValueError(f"{key} 须为非空可打印字符串")
        meta[key] = value.strip()
    # 切分由审阅记录显式指定，语体及许可都必须落在本版接收范围内。
    if meta["split"] not in SPLITS or meta["profile"] != PROFILE:
        raise ValueError("必须指定 train/val/test 及约定的当代简体生活短文语体")
    if meta["license"] not in LICENSES:
        raise ValueError("许可类型不在本项目 v1 接收范围")
    # 往返格式检查排除不能稳定表示为约定日期的输入。
    if date.fromisoformat(meta["reviewed_on"]).isoformat() != meta["reviewed_on"]:
        raise ValueError("reviewed_on 须为 YYYY-MM-DD")
    # 必须是显式布尔确认；技术校验不能代替隐私及第三方权利的人工审查。
    if row.get("privacy_reviewed") is not True:
        raise ValueError("须人工审查正文隐私及第三方内容")
    rights = row.get("permissions")
    confirmed = ("copy_clean", "train", "release_model")
    # 模型发布授权与原文再分发分开记录，后者允许为 false，但不能缺省或用整数代替。
    if (not isinstance(rights, dict) or any(rights.get(key) is not True for key in confirmed)
            or type(rights.get("redistribute_text")) is not bool):
        raise ValueError("须确认复制清洗、训练、预期模型发布，并明确原文能否再分发")
    evidence_id = meta["evidence_id"]
    # 凭据标识只能生成受限文件名，不能含路径片段；摘要固定为小写十六进制。
    if not EVIDENCE_ID.fullmatch(evidence_id) or not HEX64.fullmatch(meta["evidence_sha256"]):
        raise ValueError("授权凭据 ID 或 SHA-256 格式错误")
    if evidence_id not in cache:
        evidence = evidence_dir / f"{evidence_id}.txt"
        # 不跟随凭据符号链接，也不接受缺失或零字节文件。
        if not evidence.is_file() or evidence.is_symlink() or evidence.stat().st_size == 0:
            raise ValueError(f"缺少非空的本地授权凭据：{evidence_id}.txt")
        # 同批共享凭据只读一次，但每篇仍须与自己声明的摘要一致。
        cache[evidence_id] = file_sha256(evidence)
    if cache[evidence_id] != meta["evidence_sha256"]:
        raise ValueError(f"授权凭据 SHA-256 不符：{evidence_id}")
    text = row.get("text")
    if not isinstance(text, str) or not (cleaned := clean_text(text)):
        raise ValueError("正文为空或无效")
    # 先绑定人工审阅的原文，不能用清洗后的摘要掩盖审阅之后的正文修改。
    if meta["text_sha256"] != _sha_text(text):
        raise ValueError("正文 SHA-256 与审阅版不符")
    # 另存清洗后指纹以支撑去重及审计；实际送入后续流程的是清洗正文。
    return {**meta, "privacy_reviewed": True,
            "permissions": {key: rights[key] for key in (*confirmed, "redistribute_text")},
            "cleaned_text_sha256": _sha_text(cleaned), "text": cleaned}


def _read_intake(source: Path, evidence_dir: Path) -> tuple[list[dict], str]:
    """逐行读取并绑定原始输入哈希，检查重复 ID、版本及跨集合泄漏。开发者：Jan。"""
    docs, digest, evidence_cache = [], hashlib.sha256(), {}
    ids, versions, split_by_key = set(), set(), {}
    with source.open("rb") as handle:
        for number, line in enumerate(handle, 1):
            # 输入指纹覆盖所有原始字节，包括空行与首行 BOM，而非重序列化后的 JSON。
            digest.update(line)
            try:
                decoded = line.decode("utf-8-sig" if number == 1 else "utf-8")
                if not decoded.strip():
                    continue
                doc = _review_record(json.loads(decoded), evidence_dir, evidence_cache)
                version = (doc["source"], doc["revision"])
                # 同一篇目 ID 或同一来源版本只能登记一次，避免元数据歧义。
                if doc["id"] in ids or version in versions:
                    raise ValueError("文档 ID 或（来源，版本）重复")
                ids.add(doc["id"])
                versions.add(version)
                # 去标点及空白只用于发现表面改写，不覆盖实际清洗正文。
                simple = "".join(char for char in doc["text"]
                                 if not char.isspace() and not unicodedata.category(char).startswith("P"))
                # 分别锁定组、来源、全文；同源不同版本也不能分到训练与留出两侧。
                keys = [("关联组", doc["group"]), ("原始来源", doc["source"]),
                        ("全文", doc["cleaned_text_sha256"])]
                if simple:
                    keys.append(("忽略标点和空白后的全文", _sha_text(simple)))
                for key in keys:
                    # 首次出现确定归属；同集合重复留给后续去重，跨集合立即拒绝。
                    previous_split, previous_id = split_by_key.setdefault(key, (doc["split"], doc["id"]))
                    if previous_split != doc["split"]:
                        raise ValueError(f"{key[0]}跨集合：{previous_id} / {doc['id']}")
                docs.append(doc)
            except ValueError as error:
                # 错误携带原始行号，便于定位审阅记录而无需打印整篇正文。
                raise ValueError(f"{source}:{number}: {error}") from error
    # 不允许缺失任何集合，避免把未准备好的留出集当作可用快照。
    if {doc["split"] for doc in docs} != set(SPLITS):
        raise ValueError("train、val、test 都须有审阅后的文档")
    # 稳定排序使相同登记内容生成一致产物，原始输入顺序仍由输入哈希记录。
    return sorted(docs, key=lambda doc: doc["id"]), digest.hexdigest()


def _write_json(path: Path, content: dict) -> None:
    """使用稳定 UTF-8 与 LF 写出数据版本清单。开发者：Jan。"""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(content, handle, ensure_ascii=False, indent=2)
        # 固定末尾换行，让不同机器生成的清单保持相同字节。
        handle.write("\n")


def verify_snapshot(path: Path, expected_sha256: str | None = None) -> tuple[dict, str]:
    """先核对留存的冻结指纹，再核对每个快照文件及训练清单的交叉引用。开发者：Jan。"""
    freeze_bytes = (path / "freeze.json").read_bytes()
    actual = hashlib.sha256(freeze_bytes).hexdigest()
    # 外部独立留存值先锚定 freeze.json，防止清单与数据一起被替换后仍自洽。
    if expected_sha256 is not None and expected_sha256 != actual:
        raise ValueError("freeze.json 指纹与留存值不符")
    frozen = json.loads(freeze_bytes)
    # 必须恰好包含受锁定文件全集，不能通过删掉待检查项绕过校验。
    if (not isinstance(frozen, dict) or type(frozen.get("version")) is not int
            or frozen["version"] != 1 or frozen.get("profile") != PROFILE
            or not isinstance(frozen.get("sha256"), dict) or set(frozen["sha256"]) != set(LOCKED_FILES)):
        raise ValueError("不是支持的正式语料冻结清单")
    for name in LOCKED_FILES:
        target = path / name
        # 拒绝符号链接，并逐个核对实际文件字节与冻结清单。
        if target.is_symlink() or not target.is_file() or frozen["sha256"][name] != file_sha256(target):
            raise ValueError(f"冻结快照文件缺失或 SHA-256 不符：{name}")
    manifest = json.loads((path / "manifest.json").read_bytes())
    entries = {"tokenizer.json": manifest["tokenizer"],
               **{f"{split}.jsonl": manifest["splits"][split] for split in SPLITS}}
    # 再核对训练器所读 manifest 的文件名与摘要，保证它指向同一份冻结文件。
    if (type(manifest.get("version")) is not int or manifest["version"] != 1
            or manifest.get("attribution_sha256") != frozen["sha256"]["attribution.jsonl"]
            or any(entry["file"] != name or entry["sha256"] != frozen["sha256"][name]
                   for name, entry in entries.items())):
        raise ValueError("manifest.json 与冻结快照不匹配")
    return manifest, actual


def build_snapshot(source: Path, evidence_dir: Path, output: Path, vocab_size: int = 4096,
                   prior: Path | None = None, prior_sha256: str | None = None) -> str:
    """精确去重后拟合训练词表，在新目录冻结正文和逐篇审计，支持保持旧验证/测试不变。开发者：Jan。"""
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"输出目录已存在：{output}")
    # 延续冻结链时，旧快照与其独立指纹必须成对给出。
    if (prior is None) != (prior_sha256 is None):
        raise ValueError("--keep-holdouts 和 --prior-sha256 须同时提供")
    previous = verify_snapshot(prior, prior_sha256)[0] if prior is not None else None
    docs, digest = _read_intake(source, evidence_dir)
    # 先完成全文去重及关联组归并，再统计实际训练规模。
    deduped, removed = deduplicate_records(docs)
    by_split = {split: [] for split in SPLITS}
    for doc in deduped:
        # 训练文件只带必需字段；授权凭据和审阅元数据留在独立审计文件。
        by_split[doc["split"]].append({k: doc[k] for k in ("id", "group", "source", "license", "text")})
    # 词表只拟合训练正文，验证/测试字符不得反向影响训练表示。
    tokenizer = CharTokenizer.fit((doc["text"] for doc in by_split["train"]), vocab_size)
    kept_by_hash = {doc["cleaned_text_sha256"]: doc for doc in deduped}
    output.parent.mkdir(parents=True, exist_ok=True)
    # 在同一父目录的临时区完成全部写入和检查，失败时不留下正式快照。
    with tempfile.TemporaryDirectory(prefix=".formal-", dir=output.parent) as staging:
        snapshot = Path(staging) / "snapshot"
        snapshot.mkdir()
        tokenizer_path = snapshot / "tokenizer.json"
        tokenizer.save(tokenizer_path)
        stats = {split: _write_split(snapshot / f"{split}.jsonl", by_split[split], tokenizer) for split in SPLITS}
        if previous is not None:
            for split in ("val", "test"):
                # 允许训练扩充与词表变化，但原验证/测试文件字节必须完全不变。
                if stats[split]["sha256"] != previous["splits"][split]["sha256"]:
                    raise ValueError(f"{split}.jsonl 与上一版冻结内容不一致")
        with (snapshot / "attribution.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
            for doc in docs:
                kept = kept_by_hash[doc["cleaned_text_sha256"]]
                # 包括被去重项在内逐篇留痕，但审计文件不重复写入正文。
                audit = {key: value for key, value in doc.items() if key != "text"}
                # 记录重复项最终指向的保留篇目和归并组，保持来源可追溯。
                audit.update(retained_id=kept["id"], canonical_group=kept["group"])
                handle.write(json.dumps(audit, ensure_ascii=False) + "\n")
        # 训练清单绑定原始输入、逐篇审计、词表和各切分的统计及指纹。
        _write_json(snapshot / "manifest.json", {
            "version": 1, "source_file": {"name": source.name, "sha256": digest},
            "attribution_sha256": file_sha256(snapshot / "attribution.jsonl"),
            "counts": {"input_records": len(docs), "duplicate_documents_removed": removed,
                       "documents_retained": len(deduped)},
            "tokenizer": {"file": tokenizer_path.name, "sha256": file_sha256(tokenizer_path),
                          "vocab_size_limit": vocab_size, "vocab_size": tokenizer.vocab_size},
            "splits": stats,
        })
        # 外层冻结清单再锁定全部产物，并保留上版冻结指纹形成版本链。
        _write_json(snapshot / "freeze.json", {
            "version": 1, "developer": "Jan", "profile": PROFILE, "prior_sha256": prior_sha256,
            "sha256": {name: file_sha256(snapshot / name) for name in LOCKED_FILES},
        })
        # 提交前再次检查，缩短首次检查到重命名之间被占用输出路径的窗口。
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"输出目录已存在：{output}")
        snapshot.rename(output)
    # 返回需独立保存的外层指纹，供试训和后续发布再次验证。
    return file_sha256(output / "freeze.json")


def trial_gate(manifest: dict) -> tuple[int, float, list[str]]:
    """按去重后训练目标和验证字符的精确比例判断是否放行，不以测试表现选模。开发者：Jan。"""
    training, val = (manifest["splits"][name] for name in ("train", "val"))
    n, chars, unk = training["target_tokens"], val["characters"], val["unk_characters"]
    # 排除布尔数、空集合与不合理计数，后面的比例及规模判断才有意义。
    if any(type(i) is not int for i in (n, chars, unk)) or not (n > 0 and chars > 0 and 0 <= unk <= chars):
        raise ValueError("训练目标或验证字符计数无效")
    blockers = []
    # 规模门槛含等号，使用去重后训练目标而不是累计训练遍数。
    if n < MIN_TRAIN_TARGETS:
        blockers.append(f"去重训练目标不足 {MIN_TRAIN_TARGETS:,}")
    # 整数交叉相乘避免浮点边界误判，恰好 1% 的未知字符允许通过。
    if unk * 100 > chars:
        blockers.append("验证 UNK 高于 1%")
    return n, unk / chars, blockers


def main(argv: list[str] | None = None) -> int:
    """接收语料、核验冻结快照或在固定预算下启动通过门槛的首次短训。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    build = actions.add_parser("build", help="接收已审阅资料并构建新快照，不启动任何训练")
    build.add_argument("--input", type=Path, required=True)
    build.add_argument("--evidence-dir", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--vocab-size", type=int, default=4096)
    build.add_argument("--keep-holdouts", type=Path)
    build.add_argument("--prior-sha256")
    check = actions.add_parser("check", help="核对快照与试训门槛，不启动训练")
    trial = actions.add_parser("trial", help="门槛达标时，从零启动并在约 100 万有效目标暂停")
    for sub in (check, trial):
        sub.add_argument("--data", type=Path, required=True)
        # 试训入口强制提供外部冻结指纹；纯检查也可选择提供以增强核验。
        sub.add_argument("--expect-freeze-sha256", required=sub is trial)
    trial.add_argument("--output", type=Path, required=True)
    trial.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    trial.add_argument("--cpu-threads", type=int)
    trial.add_argument("--prompts", type=Path, required=True, help="独立封存的 20 题 JSON；仅供试训前查重")
    trial.add_argument("--expect-prompts-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "build":
            # 构建分支只产出冻结快照，成功后直接返回，不进入训练入口。
            digest = build_snapshot(args.input, args.evidence_dir, args.output, args.vocab_size,
                                    args.keep_holdouts, args.prior_sha256)
            print(f"已冻结数据：{args.output}\nfreeze_sha256={digest}")
            return 0
        # 先核验文件身份再判断规模；任何阻断项都应在加载训练器之前返回。
        manifest, digest = verify_snapshot(args.data, args.expect_freeze_sha256)
        n, unk, blockers = trial_gate(manifest)
        print(f"freeze_sha256={digest}\n训练目标：{n:,}；验证 UNK：{unk:.4%}", flush=True)
        if blockers:
            print("不放行试训：" + "；".join(blockers), file=sys.stderr)
            return 1
        if args.action == "check":
            print("数据试训门槛通过；未启动训练。")
            return 0
        from release_audit import expect_digest, load_prompts, overlap_hits

        # 独立封存题目只用于污染筛查，不交给训练器或写入训练集。
        expected = expect_digest(args.prompts, args.expect_prompts_sha256)
        prompts = load_prompts(args.prompts)
        # 空续写使预检只检查提示；提示命中任一切分都必须先复核或重新封存。
        if overlap_hits(args.data, [{**item, "continuation": ""} for item in prompts]):
            print("不放行试训：盲评提示与冻结语料出现重叠；由保管人复核或更换并重新封存。", file=sys.stderr)
            return 1
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        # 输入、完整性或结构错误统一作为检查失败，不降级为可训练数据。
        parser.exit(2, f"正式语料检查失败：{error}\n")
    from pretrain import main as pretrain_main

    config = Path(__file__).resolve().parent / "configs" / "small-zh-v1.json"
    # 正式配置、10M 全程预算与 1M 首次暂停点固定，不由调用方任意替换。
    arguments = ["--config", str(config), "--data", str(args.data), "--output", str(args.output),
                 "--target-tokens", str(TOTAL_TARGETS), "--pause-at-tokens", str(TRIAL_TARGETS),
                 "--device", args.device]
    if args.cpu_threads is not None:
        arguments.extend(["--cpu-threads", str(args.cpu_threads)])
    status = pretrain_main(arguments)
    if status == 0:
        from release_audit import write_json

        try:
            # 仅训练器成功返回后登记数据、盲题及运行三方指纹，供发布验证出处。
            write_json(args.output / "trial.json", {"version": 1, "freeze_sha256": digest,
                       "prompts_sha256": expected, "run_sha256": file_sha256(args.output / "run.json")})
        except OSError as error:
            parser.exit(2, f"试训登记失败：{error}\n")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
