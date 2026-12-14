"""检查独立盲评资料及字符级泄漏线索。开发者：Jan。"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from prepare_data import file_sha256

# 首版要求固定 20 题中至少 14 题达标，不能靠增删题目改变分母。
QUESTION_COUNT = 20
PASS_COUNT = 14
# 同时固定续写上限与字符匹配窗口，确保题目容量和查漏规则一致。
NEW_TOKENS = 64
MATCH_LENGTH = 30
HEX64 = re.compile(r"[0-9a-f]{64}")
# 一道题必须接题、连贯且无退化，三个维度不是择一通过。
CRITERIA = ("on_topic", "coherent", "non_degenerate")
IDENTIFIER = re.compile(r"[A-Za-z0-9_-]{1,48}")


def read_object(path: Path) -> dict:
    """读取一份 UTF-8 JSON 对象，不接受数组或标量。开发者：Jan。"""
    result = json.loads(path.read_bytes())
    # 阻止数组或标量进入后续按字段访问的评审协议。
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} 必须是 JSON 对象")
    return result


def write_json(path: Path, value: dict | list) -> None:
    """仅创建新 JSON 文件，拒绝覆盖与非有限数值。开发者：Jan。"""
    # 先序列化并拒绝 NaN/Infinity，避免创建文件后才发现指标不可公开复核。
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    # 独占创建保护既有登记结果，不能悄悄覆盖旧的冻结证据。
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def expect_digest(path: Path, expected: str) -> str:
    """与独立留存值比对文件 SHA-256。开发者：Jan。"""
    # 先检查摘要格式，再读取并比对文件；只接受确切的外部留存值。
    if not isinstance(expected, str) or not HEX64.fullmatch(expected) or file_sha256(path) != expected:
        raise ValueError(f"{path.name} SHA-256 与留存值不符")
    return expected


def normalize(text: str) -> str:
    """NFC 后去掉标点和空白，保留其余字符以进行精确片段匹配。开发者：Jan。"""
    # 用统一形式比对标点异文；这不是语义相似度判断，也不会改写原始材料。
    return "".join(char for char in unicodedata.normalize("NFC", text)
                   if not char.isspace() and not unicodedata.category(char).startswith("P"))


def load_prompts(path: Path, context: int = 256) -> list[dict]:
    """要求恰好二十条、无规范化重复，且每题都留出固定解码空间。开发者：Jan。"""
    record = read_object(path)
    items = record.get("items")
    # 版本必须是真正的整数，不能让 JSON true 冒充 v1。
    if type(record.get("version")) is not int or record["version"] != 1 or not isinstance(items, list) or len(items) != QUESTION_COUNT:
        raise ValueError(f"盲评题须为 v1 JSON 对象和 {QUESTION_COUNT} 个 items")
    ids, seen = set(), set()
    result = []
    for item in items:
        identifier, prompt = item["id"], item["prompt"]
        # 题号受字符集和长度限制，并在整套盲题中唯一。
        if not isinstance(identifier, str) or not IDENTIFIER.fullmatch(identifier) or identifier in ids:
            raise ValueError("盲评题 ID 格式错误或重复")
        # 字符级上下文须同时容纳提示、一个 BOS 和固定数量的续写 token。
        if not isinstance(prompt, str) or not prompt.isprintable() or len(prompt) + 1 + NEW_TOKENS > context:
            raise ValueError(f"盲评题 {identifier} 含不可打印字符或过长")
        normalized = normalize(prompt)
        # 原文不同但仅有标点或空白变化也算重复，短于八字则不足以稳定查重。
        if len(normalized) < 8 or normalized in seen:
            raise ValueError(f"盲评题 {identifier} 规范化后不足 8 字符或重复")
        seen.add(normalized)
        ids.add(identifier)
        # 只传递题号和提示，不把提交材料中的额外元数据交给评估者。
        result.append({"id": identifier, "prompt": prompt})
    return result


def corpus_rows(path: Path) -> Iterator[tuple[str, str]]:
    """逐行取冻结切分的文档 ID 和正文，不把原文写进审计报告。开发者：Jan。"""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            # 按文档流式比对，输出命中时只引用 ID，不复制原文。
            yield row["id"], row["text"]


def overlap_hits(data: Path, items: list[dict]) -> list[dict]:
    """在全文中查短提示和 30 字符窗口；续写只对照训练集。开发者：Jan。"""
    targets = defaultdict(lambda: defaultdict(set))
    for item in items:
        prompt = normalize(item["prompt"])
        # 完整提示单独建索引，使不足 30 字符的提示也能查出全文命中。
        targets[len(prompt)][prompt].add((item["id"], "prompt"))
        for field in ("prompt", "continuation"):
            value = normalize(item[field])
            # 长提示和续写按连续 30 字符窗口检查，集合复用同一片段的多处来源。
            for start in range(len(value) - MATCH_LENGTH + 1):
                targets[MATCH_LENGTH][value[start:start + MATCH_LENGTH]].add((item["id"], field))
    matches = {}
    for split in ("train", "val", "test"):
        for document, text in corpus_rows(data / f"{split}.jsonl"):
            # 冻结语料采用相同规范化规则，避免标点差异遮住精确片段。
            text = normalize(text)
            # 只有少量不同长度的完整提示，用 C 实现的 find 比扫描各长度更省时。
            for width, needles in targets.items():
                if width == MATCH_LENGTH:
                    # 对固定窗口扫描正文一次，通过字典查找所有目标片段。
                    candidates = (needles.get(text[i:i + width], ()) for i in range(len(text) - width + 1))
                else:
                    candidates = (entries for needle, entries in needles.items() if needle in text)
                for entries in candidates:
                    for question, field in entries:
                        # 提示在任何切分命中都可能污染；续写只以训练集命中作为记忆线索。
                        if split == "train" or field == "prompt":
                            key = question, field, split, document
                            # 同题同字段同文档合并为一条，保留已发现的最大匹配长度。
                            matches[key] = max(matches.get(key, 0), width)
    # 稳定排序后生成命中 ID，便于人工复核文件逐项绑定且不暴露命中原文。
    return [{"hit_id": f"H{index:06d}", "question": key[0], "field": key[1], "split": key[2],
             "document_id": key[3], "matched_characters_at_least": width}
            for index, (key, width) in enumerate(sorted(matches.items()), 1)]


def named(record: dict, key: str) -> str:
    """要求可记录的非空具名审阅字段。开发者：Jan。"""
    name = record.get(key)
    # 同样用于评审者身份和复核理由，拒绝空值及不可打印内容。
    if not isinstance(name, str) or not name.strip() or not name.isprintable():
        raise ValueError(f"缺少有效的 {key}")
    return name.strip()


def index_rows(items: list, key: str, expected: set[str]) -> dict:
    """禁止缺题、多题和重复审阅记录。开发者：Jan。"""
    if not isinstance(items, list):
        raise ValueError(f"{key} 记录必须为数组")
    rows = {item[key]: item for item in items}
    # 同时检查去重前后数量和题号全集，不能用重复项掩盖缺题或多题。
    if len(rows) != len(items) or set(rows) != expected:
        raise ValueError(f"{key} 记录必须恰好覆盖所需项目，不允许重复")
    return rows


def marks(row: dict) -> tuple[bool, ...]:
    """检查接题、连贯及无循环乱码的三项布尔记录。开发者：Jan。"""
    values = tuple(row[key] for key in CRITERIA)
    # 只接受显式 JSON 布尔值，整数 0/1 或字符串不能充当评分。
    if any(type(value) is not bool for value in values):
        raise ValueError("三个盲评评分项均须为 JSON true/false")
    return values


def final_marks(key: str, aligned: dict, resolved: dict) -> tuple[bool, ...]:
    """取一致评审结果；存在分歧时取已验证标注理由的复核结果。开发者：Jan。"""
    # 无分歧时两人结果相同；有分歧的题只使用对应的复核评分。
    return marks(resolved[key]) if key in resolved else aligned[key][0]


def score_reviews(items: list[dict], review_sha: str, first: dict, second: dict, adjudication: dict,
                  hits: list[dict], hits_sha: str, leak_review: dict) -> dict:
    """合并两份独立评审、分歧复核与逐条泄漏判定，生成不含文本的汇总。开发者：Jan。"""
    # 两份初评和复核必须引用同一个已冻结的盲评材料指纹。
    if any(record.get("review_sha256") != review_sha for record in (first, second, adjudication)):
        raise ValueError("评审或复核所用盲评文件 SHA-256 不一致")
    names = [named(record, "reviewer") for record in (first, second, adjudication)]
    # 忽略大小写后仍须是两名不同初评者，防止同名换写法冒充独立评审。
    if names[0].casefold() == names[1].casefold():
        raise ValueError("需要两位不同的独立评审")
    ids = {item["id"] for item in items}
    if len(items) != QUESTION_COUNT or len(ids) != QUESTION_COUNT:
        raise ValueError("盲评材料须包含恰好 20 个不同题号")
    a, b = (index_rows(record["items"], "id", ids) for record in (first, second))
    aligned = {key: (marks(a[key]), marks(b[key])) for key in ids}
    # 任一评分维度有差异即视为分歧，复核记录必须恰好覆盖这些题。
    differences = {key for key, (one, two) in aligned.items() if one != two}
    resolved = index_rows(adjudication["items"], "id", differences)
    for row in resolved.values():
        # 分歧裁定必须给出非空具名理由，不能只悄悄替换布尔分数。
        named(row, "reason")
    # 泄漏结论单独绑定自动命中清单，不能沿用另一版本的查漏结果。
    if leak_review.get("hits_sha256") != hits_sha:
        raise ValueError("泄漏复核所用命中文件 SHA-256 不一致")
    named(leak_review, "reviewer")
    named(leak_review, "cross_split_review_note")
    if type(leak_review.get("cross_split_clear")) is not bool:
        raise ValueError("须明确记录跨集合的人工近重复与污染检查结果")
    # 每个自动命中都须得到人工判定；即使零命中，也保留跨切分人工检查要求。
    findings = index_rows(leak_review["items"], "hit_id", {row["hit_id"] for row in hits})
    excluded = set()
    for hit in hits:
        finding = findings[hit["hit_id"]]
        named(finding, "reason")
        # 提示命中归为污染，续写命中归为记忆；允许人工说明其为无害重合。
        outcome = "contamination" if hit["field"] == "prompt" else "memorized"
        if finding["verdict"] not in {"benign", outcome}:
            raise ValueError(f"无效的泄漏复核判定：{hit['hit_id']}")
        if finding["verdict"] == outcome:
            # 同题多次命中仅剔除一次，但任一实质污染或记忆都会阻断发布。
            excluded.add(hit["question"])
    scores = {key: final_marks(key, aligned, resolved) for key in ids}
    # 分母保持 20；被剔除题不能贡献通过数，三个评分维度须全部通过。
    passed = sum(key not in excluded and all(values) for key, values in scores.items())
    # 汇总不包含题目及续写，细分维度计数保留剔除前值以便解释审计。
    return {"passed_questions": passed, "questions": len(ids), "requires_passes": PASS_COUNT,
            "criterion_pass_counts_before_exclusions": {criterion: sum(values[i] for values in scores.values())
                                                        for i, criterion in enumerate(CRITERIA)},
            "disagreements": len(differences), "flagged_matches": len(hits), "excluded_questions": len(excluded),
            "blind_gate_passed": passed >= PASS_COUNT,
            # 达到 14 题并不抵销泄漏：人工跨集合检查通过且无实质剔除才放行。
            "leak_gate_passed": leak_review["cross_split_clear"] and not excluded}
