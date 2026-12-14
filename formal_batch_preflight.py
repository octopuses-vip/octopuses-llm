"""离线预检单批授权样本，不读取正式快照、留出或盲题。开发者：Jan。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import unicodedata
from collections import Counter
from itertools import combinations
from pathlib import Path

from formal_corpus import FIELDS, HEX64, _review_record

# 预检仅面向 30–50 条的小批样本；文件大小与关联阈值都不表示正式准入结论。
MIN_SAMPLE, MAX_SAMPLE = 30, 50
MAX_FILE_BYTES = 8 * 1024 * 1024
BOUND_STRINGS = ("id", "title", "author", "rights_holder", "source", "revision", "license",
                 "evidence_id", "evidence_sha256", "text_sha256")
# 与独立授权清单逐项绑定身份、正文和权限，不允许样本自行改写这些声明。
BOUND = (*BOUND_STRINGS, "permissions")
REQUIRED_RIGHTS = ("copy_clean", "train", "release_model")
SAMPLE_FIELDS = (set(FIELDS) - {"split"}) | {"text", "privacy_reviewed", "permissions"}
GRAM_SIZE, MIN_SHARED_GRAMS, MIN_OVERLAP_PERCENT = 5, 36, 80


def _read_bytes(path: Path) -> bytes:
    """只读显式提供的普通文件，限制单个小样本输入的大小。开发者：Jan。"""
    # 拒绝符号链接与非普通文件，避免把输入路径解析成其他资料。
    if path.is_symlink() or not path.is_file():
        raise ValueError("样本和核对清单均须为普通文件，不能使用符号链接")
    with path.open("rb") as handle:
        # 多读一字节即可区分恰好到上限和超限，无需把整个大文件读进内存。
        raw = handle.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("样本或核对清单超过 8 MiB，不适用小批预检")
    return raw


def _strict_object(pairs: list[tuple[str, object]]) -> dict:
    """拒绝重复 JSON 键，避免后一个值掩盖前面的授权声明。开发者：Jan。"""
    result = {}
    for key, value in pairs:
        # 在字典覆盖之前检查重复键，防止前后相反的授权值被静默吞掉。
        if key in result:
            raise ValueError("重复 JSON 键")
        result[key] = value
    return result


def _rows(raw: bytes) -> list[tuple[int, dict | None]]:
    """保留原始行号；用空值标记格式错误，不回显任何输入字段。开发者：Jan。"""
    rows = []
    for number, line in enumerate(raw.split(b"\n"), 1):
        try:
            # 仅首行接受 BOM；保留原始行号用于脱离正文的定位报告。
            text = line.decode("utf-8-sig" if number == 1 else "utf-8")
            if not text.strip():
                continue
            row = json.loads(text, object_pairs_hook=_strict_object)
        except (ValueError, RecursionError):
            # 格式错误仍占一条样本名额，但不回显可能含敏感内容的解析详情。
            row = None
        rows.append((number, row if isinstance(row, dict) else None))
        # 非对象 JSON 也计入非空记录数，不能通过坏行绕过批大小限制。
        if len(rows) > MAX_SAMPLE:
            raise ValueError(f"单批最多 {MAX_SAMPLE} 条非空记录")
    return rows


def _whitelist(raw: bytes, expected: str) -> dict[str, tuple[int, dict]]:
    """核对独立留存的清单指纹，拒绝缺失、歧义或重复的篇目及来源版本。开发者：Jan。"""
    # 必须先核对原始字节与独立指纹，再信任其中的授权字段。
    if not HEX64.fullmatch(expected) or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("核对清单 SHA-256 与独立留存值不符")
    entries, versions = {}, set()
    for line, row in _rows(raw):
        # 字段集合必须精确一致；禁止缺项、额外字段以及首尾空白造成的身份歧义。
        if (row is None or set(row) != set(BOUND) or any(
                not isinstance(row[key], str) or not row[key] or row[key] != row[key].strip() or not row[key].isprintable()
                for key in BOUND_STRINGS) or any(not HEX64.fullmatch(row[key])
                                                  for key in ("evidence_sha256", "text_sha256"))):
            raise ValueError(f"核对清单第 {line} 行字段不完整或格式错误")
        rights = row["permissions"]
        # 三项用途必须为 true，原文再分发则要求明确的布尔选择。
        if (not isinstance(rights, dict) or set(rights) != {*REQUIRED_RIGHTS, "redistribute_text"}
                or any(rights[key] is not True for key in REQUIRED_RIGHTS)
                or type(rights["redistribute_text"]) is not bool):
            raise ValueError(f"核对清单第 {line} 行未明确三项授权或原文再分发条件")
        version = (row["source"], row["revision"])
        # 同一 ID 或来源版本不能出现两份可能冲突的核准声明。
        if row["id"] in entries or version in versions:
            raise ValueError(f"核对清单第 {line} 行 ID 或来源版本重复")
        entries[row["id"]] = (line, row)
        versions.add(version)
    # 空授权清单不能作为允许任意样本进入的默认策略。
    if not entries:
        raise ValueError("核对清单不能为空")
    return entries


def _signature(text: str) -> tuple[str, set[str]]:
    """用 NFKC、小写折叠和字母数字过滤构建字面近重复签名，不修改正文。开发者：Jan。"""
    # 宽窄字符、大小写及标点差异被折叠，只改变用于比对的签名。
    normalized = "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())
    # 使用不同五字符片段的集合，重复片段不会人为抬高重合计数。
    return normalized, {normalized[i:i + GRAM_SIZE] for i in range(len(normalized) - GRAM_SIZE + 1)}


def _related(docs: list[tuple[int, dict]]) -> list[dict]:
    """标记全同、字面重合和已知同源线索；仅给出样本行号，不自动合并。开发者：Jan。"""
    signatures = [(line, doc, *_signature(doc["text"])) for line, doc in docs]
    hits = []
    # 只在本批已通过逐篇核验的样本内两两比较，不读取正式留出集或盲题。
    for (left, first, a, grams_a), (right, second, b, grams_b) in combinations(signatures, 2):
        shared, smaller = len(grams_a & grams_b), min(len(grams_a), len(grams_b))
        rules = []
        # 同组与同源是独立线索，可和正文相似规则同时报告。
        if first["group"] == second["group"]:
            rules.append("same_group")
        if first["source"] == second["source"]:
            rules.append("same_source")
        # 正文规则按精确相同、规范化相同、五字符片段高覆盖依次选择。
        if first["text"] == second["text"]:
            rules.append("exact_after_cleaning")
        elif a and a == b:
            rules.append("normalized_exact_match")
        # 同时要求绝对重合量和较小集合的覆盖比例，避免短文本偶合。
        elif shared >= MIN_SHARED_GRAMS and shared * 100 >= smaller * MIN_OVERLAP_PERCENT:
            rules.append("shared_char_5grams")
        if rules:
            # 只报告行号、规则及计数，不公开署名、正文或自动合并篇目。
            hits.append({"sample_lines": [left, right], "rules": rules,
                         "shared_5grams": shared, "smaller_5gram_set": smaller})
    return hits


def preflight(sample: Path, evidence_dir: Path, whitelist: Path, expected_sha256: str) -> dict:
    """比对人工核准的清单、审阅记录和凭据哈希，只返回私有的批内筛查报告。开发者：Jan。"""
    allowed = _whitelist(_read_bytes(whitelist), expected_sha256)
    # 凭据根目录也拒绝符号链接，限定本次显式提供的本地目录。
    if evidence_dir.is_symlink() or not evidence_dir.is_dir():
        raise ValueError("凭据目录须为实际存在的目录，不可用符号链接")
    raw = _read_bytes(sample)
    rows, issues, docs, evidence_cache = _rows(raw), [], [], {}
    # 先统计全批 ID，让重复 ID 的每一行都失败，而不是只拒绝后出现者。
    occurrences = Counter(row["id"] for _, row in rows if row is not None and isinstance(row.get("id"), str))
    matched, raw_chars = set(), 0
    for line, row in rows:
        failure, fields = None, []
        if row is None:
            failure = "invalid_json_object"
        # 预检不决定 train/val/test；禁止夹带切分信息伪装成正式入库记录。
        elif "split" in row:
            failure = "split_not_allowed"
        elif set(row) != SAMPLE_FIELDS:
            failure = "invalid_sample_fields"
        elif not isinstance(row["id"], str) or row["id"] not in allowed:
            failure = "not_on_whitelist"
        else:
            identifier = row["id"]
            # 已递交但有错误的篇目与完全未递交的篇目分开统计。
            matched.add(identifier)
            if occurrences[identifier] > 1:
                failure = "duplicate_sample_id"
            else:
                # 与原授权清单比较原值，不替调用方修剪或宽松转换声明。
                fields = [key for key in BOUND if row[key] != allowed[identifier][1][key]]
                if fields:
                    failure = "whitelist_field_mismatch"
                else:
                    try:
                        # 仅供复用校验器；原始样本不带 split，也不会产生可入库的记录文件。
                        doc = _review_record({**row, "split": "train"}, evidence_dir, evidence_cache)
                    except (OSError, ValueError):
                        # 凭据路径及正文错误归入固定原因码，避免异常消息泄露字段。
                        failure = "invalid_review_body_or_evidence"
                    else:
                        # 只有已绑定授权且正文核验通过的行参与关联与字符统计。
                        docs.append((line, doc))
                        raw_chars += len(row["text"])
        if failure:
            issues.append({"sample_line": line, "reason": failure, **({"fields": fields} if fields else {})})
    # 缺交清单按清单行号稳定排序，报告不携带篇目身份。
    missing = sorted(entry[0] for identifier, entry in allowed.items() if identifier not in matched)
    pairs = _related(docs)
    # 精确去重计数只是批内估算，不生成词表或正式冻结文件。
    unique_texts = {doc["text"] for _, doc in docs}
    blockers = []
    # 数量、逐篇错误、缺交与关联四类条件各自阻断，全部消除才技术通过。
    if not MIN_SAMPLE <= len(rows) <= MAX_SAMPLE:
        blockers.append("sample_size_outside_30_to_50")
    if issues:
        blockers.append("sample_rows_need_correction")
    if missing:
        blockers.append("whitelist_rows_not_delivered")
    if pairs:
        blockers.append("related_pairs_need_manual_review")
    # 返回范围标签和输入指纹，明确本报告不是正式授权、入库或训练放行。
    return {
        "version": 1, "developer": "Jan", "scope": "private_batch_only_not_formal_intake",
        "status": "needs_review" if blockers else "technical_checks_passed", "blockers": blockers,
        "sample_sha256": hashlib.sha256(raw).hexdigest(), "whitelist_sha256": expected_sha256,
        "counts": {
            "whitelist_rows": len(allowed), "sample_rows": len(rows), "rows_checked_ok": len(docs),
            "sample_rows_with_issues": len(issues), "whitelist_rows_not_delivered": len(missing),
            "distinct_author_labels_in_checked_rows": len({doc["author"] for _, doc in docs}),
            "raw_characters_in_checked_rows": raw_chars,
            "cleaned_characters_in_checked_rows": sum(len(doc["text"]) for _, doc in docs),
            "batch_exact_duplicate_rows": len(docs) - len(unique_texts),
            "batch_exact_unique_characters": sum(map(len, unique_texts)),
            "batch_exact_unique_characters_plus_one_eos_per_doc": sum(map(len, unique_texts)) + len(unique_texts),
            "related_pairs": len(pairs),
        },
        "pair_rules": {"gram_size": GRAM_SIZE, "min_shared_grams": MIN_SHARED_GRAMS,
                       "min_percent_of_smaller_gram_set": MIN_OVERLAP_PERCENT},
        "sample_issues": issues, "missing_whitelist_lines": missing, "related_pairs": pairs,
    }


def _write_private(path: Path, report: dict) -> None:
    """在已有私有目录独占创建权限至多 0600 的报告，不覆盖既有文件。开发者：Jan。"""
    payload = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    # O_EXCL 防止覆盖文件或符号链接；0600 再受当前 umask 限制。
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(payload)


def main(argv: list[str] | None = None) -> int:
    """CLI 退出码：0 技术检查通过，1 报告待处理，2 无法生成报告。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="单批 30–50 篇的私有样本 JSONL；不含 split")
    parser.add_argument("--whitelist", type=Path, required=True, help="从固定授权附件复核后登记的样本清单 JSONL")
    parser.add_argument("--expect-whitelist-sha256", required=True, help="独立登记的核对清单指纹")
    parser.add_argument("--evidence-dir", type=Path, required=True, help="隔离的样本凭据目录")
    parser.add_argument("--report", type=Path, required=True, help="私有目录中的新 JSON 报告路径")
    args = parser.parse_args(argv)
    try:
        # 仅预检成功返回后才创建报告，读取或授权校验失败不生成半成品。
        report = preflight(args.input, args.evidence_dir, args.whitelist, args.expect_whitelist_sha256)
        _write_private(args.report, report)
    except OSError as error:
        # 文件错误只输出系统原因，不输出可能带私有路径的完整异常。
        print(f"样本预检失败：{error.strerror or type(error).__name__}", file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"样本预检失败：{error}", file=sys.stderr)
        return 2
    counts = report["counts"]
    print(f"样本预检：{counts['rows_checked_ok']}/{counts['sample_rows']} 行通过逐篇核对，"
          f"{counts['related_pairs']} 对需人工复核。此报告不用于正式入库或放行。")
    # 报告内仍有阻断项时返回 1，与无法生成报告的退出码 2 区分。
    return int(bool(report["blockers"]))


if __name__ == "__main__":
    raise SystemExit(main())
