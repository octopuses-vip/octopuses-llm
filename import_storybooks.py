"""从固定的 Global ASP 快照导入中文故事补充语料；不下载、不训练。开发者：Jan。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import unicodedata
from itertools import combinations
from pathlib import Path
from urllib.parse import quote

from prepare_data import clean_text, file_sha256, prepare_data

COMMIT = "f2c47ccb16e64040cff180a8efbb088eb2d225de"
ARCHIVE_SHA256 = "04ac2de38b96125cf9b4f7bf01aec11f08ad8838db1c8718775a568a363f51da"
BASE = f"https://github.com/global-asp/global-asp/blob/{COMMIT}/"
ARCHIVE_URL = f"https://codeload.github.com/global-asp/global-asp/tar.gz/{COMMIT}"
INDEX_ROW = re.compile(
    r"^([0-9]{4})\s*\|\s*\[(.+?)\]\((https?://[^)]+)\)\s*\|\s*"
    r"\[(CC-BY(?:-NC)?)\]\((https://creativecommons\.org/licenses/(?:by|by-nc)/(?:3\.0|4\.0)/)\)"
    r"\s*(?:\||$)"
)
RISKS = re.compile(r"https?://|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?<!\d)\d{8,}(?!\d)", re.I)
MIN_TRAIN_TARGETS = 5_000_000
MAX_VAL_UNK = 0.01
MIN_SHARED_GRAMS = 36
NEAR_THRESHOLD = 0.80


def read_index(contents: str) -> dict[str, dict[str, str]]:
    """从上游 INDEX.md 复核逐篇原作链接和许可编号，拒绝重复编号和许可冲突。开发者：Jan。"""
    rows = {}
    for line in contents.splitlines():
        match = INDEX_ROW.match(line)  # 只接受目录表中格式明确的编号、原作 URL 和许可链接。
        if not match:
            continue  # 表头和其他说明不当作故事记录。
        story_id, title, url, label, license_url = match.groups()
        # 既拒绝重复编号，也校验展示的许可标签与 URL 中的许可类型一致。
        if story_id in rows or f"/licenses/{label[3:].lower()}/" not in license_url:
            raise ValueError(f"目录编号重复或许可标签与链接冲突：{story_id}")
        rows[story_id] = {"original_title": title, "original_source": url,
                          "license_label": label, "original_license_url": license_url}
    return rows


def parse_story(contents: str) -> tuple[str, str, dict[str, list[str]]]:
    """拆开封面、正文页及署名页，保留多条署名并规范正文换行。开发者：Jan。"""
    sections = re.split(r"^##[ \t]*$", contents, flags=re.M)  # 独立的二级标题行分隔封面、正文页和署名页。
    cover = sections[0].strip().splitlines()  # 封面只用于标题，不加入语言模型训练正文。
    if len(sections) < 3 or not cover or not cover[0].startswith("# ") or not cover[0][2:].strip():
        raise ValueError("找不到封面标题或正文与署名页的分隔符")
    credits: dict[str, list[str]] = {}
    for line in sections[-1].splitlines():
        match = re.fullmatch(r"\* ([A-Za-z]+):\s*(.+)", line.strip())
        if match:
            key, value = match.groups()
            credits.setdefault(key, []).append(value)  # 保留同类多条署名，不以后一条覆盖前一条。
    # 要求明确中文语言、唯一许可标记及作者/译者，缺少任一项均不继续导入。
    if credits.get("Language") != ["zh"] or len(credits.get("License", [])) != 1 or not all(
        credits.get(key) for key in ("Text", "Translation")
    ):
        raise ValueError("缺少逐篇中文译版语言、许可、作者或译者")
    text = clean_text("\n".join(page.strip() for page in sections[1:-1]))  # 只拼接正文页并统一 Unicode、空白与换行。
    if not text or re.search(r"^[ \t]*(?:[#*<]|!\[)", text, re.M):  # 防止空内容或残留 Markdown/HTML 标记混入正文。
        raise ValueError("正文为空或含疑似未解析的标记")
    return cover[0][2:].strip(), text, credits


def load_snapshot(path: Path) -> tuple[list[dict[str, str]], list[dict]]:
    """校验快照完整性，仅从归档中读逐篇中文正文；许可不明或非商用不入库。开发者：Jan。"""
    if file_sha256(path) != ARCHIVE_SHA256:  # 所有路径和许可规则仅应用于已固定的快照字节。
        raise ValueError("源快照 SHA-256 不匹配，不使用未知版本")
    root = f"global-asp-{COMMIT}"
    records, provenance, seen = [], [], set()
    with tarfile.open(path, "r:gz") as archive:  # 只在归档内读成员，不解包到文件系统。
        index_member = archive.getmember(f"{root}/INDEX.md")
        with archive.extractfile(index_member) as handle:
            index = read_index(handle.read().decode("utf-8-sig"))  # 先取得逐篇原作与许可依据。
        for member in sorted(archive.getmembers(), key=lambda item: item.name):  # 固定导入顺序，避免归档排列影响产物。
            match = re.fullmatch(re.escape(root) + r"/(zh/([0-9]{4})_[^/]+\.md)", member.name)  # 仅匹配指定根目录下的中文故事。
            if not match:
                continue
            relative_path, story_id = match.groups()
            if not member.isfile() or story_id in seen or story_id not in index:  # 拒绝链接/目录、重复故事及缺失索引的成员。
                raise ValueError(f"归档成员不是唯一、已索引的中文故事：{member.name}")
            seen.add(story_id)
            with archive.extractfile(member) as handle:
                raw = handle.read()  # 留存原始成员字节，用于逐篇来源哈希。
            title, text, credits = parse_story(raw.decode("utf-8-sig"))  # 正文与署名分别保存。
            entry = index[story_id]
            if credits["License"] != [f"[{entry['license_label']}]"]:  # 中文译文本身也必须和索引许可相符。
                raise ValueError(f"译文本身的许可标记与目录不同：{story_id}")
            source = BASE + quote(relative_path)  # 对文件路径做 URL 编码并绑定固定提交。
            doc_id = f"global-asp-zh-{story_id}"
            # 非商用许可或疑似个人标识/链接只进入排除审计，不进入候选正文。
            reason = ("noncommercial_license" if entry["license_label"] != "CC-BY" else
                      "possible_personal_identifier_or_url" if RISKS.search(text) else None)
            # 原成员和清洗正文分别取哈希；被排除记录也保留许可与署名证据。
            provenance.append({"id": doc_id, "title": title, "source": source, **entry,
                               "credits": credits, "source_sha256": hashlib.sha256(raw).hexdigest(),
                               "body_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                               "exclusion": reason})
            if reason is None:  # 仅规则筛查通过的正文才进入后续分组和切分。
                records.append({"id": doc_id, "group": doc_id, "source": source,
                                "license": (f"原作及译版逐篇标记为 CC BY；原作：{entry['original_license_url']}；"
                                            f"译版许可说明：{BASE}README.md#license"), "text": text})
    return records, provenance


def related_stories(records: list[dict[str, str]], provenance: list[dict]) -> list[dict]:
    """筛查同原作链接、忽略标点的重复及五字片段高度重合的候选。开发者：Jan。"""
    sources = {item["id"]: item["original_source"] for item in provenance}  # 原作 URL 用来连接不同译本。
    signatures = {}
    for doc in records:
        text = "".join(char for char in unicodedata.normalize("NFKC", doc["text"]).casefold() if char.isalnum())  # 近重复特征忽略空白、标点和兼容字形差别。
        signatures[doc["id"]] = (text, {text[index:index + 5] for index in range(len(text) - 4)})  # 用去重后的连续五字片段集合比较。
    pairs = []
    for left, right in combinations(signatures, 2):  # 每一对候选只比较一次。
        first, first_grams = signatures[left]
        second, second_grams = signatures[right]
        shared = len(first_grams & second_grams)  # 统计共有片段种类，而非重复出现次数。
        smaller = min(len(first_grams), len(second_grams))  # 使用较短文本的片段数作覆盖率分母。
        if sources[left] == sources[right]:
            rule = "same_original_url"
        elif first and first == second:
            rule = "normalized_exact_match"
        elif shared >= MIN_SHARED_GRAMS and shared / smaller >= NEAR_THRESHOLD:  # 最少交集门槛先成立，短路避免零分母。
            rule = "shared_char_5grams"
        else:
            continue
        # 记录命中的关系及量化证据，后续只合组而非宣称已穷尽近重复。
        pairs.append({"ids": [left, right], "rule": rule, "shared_5grams": shared,
                      "shorter_5gram_set_size": smaller})
    return pairs


def merge_groups(records: list[dict[str, str]], related: list[dict]) -> None:
    """把关系具有传递性的故事归入同一组，避免译本或改写本被拆开。开发者：Jan。"""
    groups = {doc["id"]: doc["id"] for doc in records}  # 每篇先作为独立组，随后合并关系连通的故事。
    for pair in related:
        left, right = (groups[doc_id] for doc_id in pair["ids"])
        if left != right:
            lower, upper = sorted((left, right))  # 固定用字典序较小的组 ID 作代表。
            for doc_id in groups:
                if groups[doc_id] == upper:
                    groups[doc_id] = lower  # 改写整组成员，使后续关联具有传递性。
    for doc in records:
        doc["group"] = groups[doc["id"]]  # 数据准备器按合并后的组整体切分，防止译本跨集合。


def write_json(path: Path, data: dict) -> None:
    """保存稳定 UTF-8 审计清单。开发者：Jan。"""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # 普通 UTF-8 写入，保留中文与末尾换行；不作原子替换。


def build_candidate(archive: Path, output: Path) -> dict:
    """导入、去重、冻结切分并记录试训门槛；该批儿童译作不作为正式主语料。开发者：Jan。"""
    records, provenance = load_snapshot(archive)  # 先验证快照、许可、署名与正文结构。
    related = related_stories(records, provenance)  # 在切分前识别同源及近重复候选。
    merge_groups(records, related)  # 关系具有传递性的文档统一分组。
    output.mkdir(parents=True, exist_ok=False)  # 新建候选目录，拒绝覆盖已有版本。
    raw_path = output / "raw.jsonl"
    with raw_path.open("w", encoding="utf-8", newline="\n") as handle:
        for doc in records:
            handle.write(json.dumps(doc, ensure_ascii=False) + "\n")  # 中间原始 JSONL 保留正文、许可和关联组。
    manifest = prepare_data(raw_path, output / "processed", vocab_size=4096, seed=42)  # 精确去重后按组切分，仅训练集拟合词表。
    splits = manifest["splits"]
    audit = {
        "version": 1, "developer": "Jan", "classification": "supplemental_only",
        "scope": "儿童故事中文译作，不代表当代成人生活短文；不计入正式主语料规模。",
        "snapshot": {"commit": COMMIT, "url": ARCHIVE_URL, "sha256": ARCHIVE_SHA256,
                     "index": BASE + "INDEX.md", "license_statement": BASE + "README.md#license"},
        "changes": "仅提取中文正文；移除封面、页分隔及署名段，逐篇署名仍见 documents；按现有流程规范 Unicode 和空白。",
        "rules": {"dedup": "交给 prepare_data 精确去重；有已知关系的文档只归组，不声称已穷尽近重复。",
                  "near_duplicate": {"gram_size": 5, "min_shared": MIN_SHARED_GRAMS,
                                     "min_fraction_of_smaller": NEAR_THRESHOLD},
                  "pii_screen": "仅筛 URL、电子邮件和连续八位以上数字；并非人工隐私审查。"},
        "counts": {"files_reviewed_by_rules": len(provenance), "input_records": len(records),
                   "excluded_noncommercial": sum(item["exclusion"] == "noncommercial_license" for item in provenance),
                   "excluded_pattern": sum(item["exclusion"] == "possible_personal_identifier_or_url" for item in provenance),
                   "exact_duplicates_removed": manifest["counts"]["duplicate_documents_removed"]},
        "related_pairs": related, "documents": provenance,
        "processed_manifest": {"file": "processed/manifest.json",
                               "sha256": file_sha256(output / "processed" / "manifest.json")},
        # 规模与 UNK 只给出技术门槛；语体不符仍明确禁止由此自动放行试训。
        "gate": {"recommended_train_targets": MIN_TRAIN_TARGETS, "max_validation_unk_rate": MAX_VAL_UNK,
                 "candidate_train_targets": splits["train"]["target_tokens"],
                 "candidate_validation_unk_rate": splits["val"]["unk_rate"],
                 "passes_size_recommendation": splits["train"]["target_tokens"] >= MIN_TRAIN_TARGETS,
                 "passes_validation_unk": splits["val"]["unk_rate"] <= MAX_VAL_UNK,
                 "passes_target_register": False, "trial_authorized_by_data_gate": False},
    }
    write_json(output / "audit.json", audit)  # 冻结逐篇许可、排除原因、关系证据和处理清单指纹。
    return audit


def main(argv: list[str] | None = None) -> int:
    """解析命令行并报告候选数据的规模与验证 UNK，不启动试训。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="固定提交的上游 tar.gz")
    parser.add_argument("--output", type=Path, required=True, help="尚未存在的候选数据目录")
    args = parser.parse_args(argv)
    try:
        audit = build_candidate(args.archive, args.output)  # 本入口只导入本地快照并评估数据门槛，不下载或训练。
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        parser.error(str(error))
    gate = audit["gate"]
    print(f"补充语料：{gate['candidate_train_targets']:,} 个训练目标；"
          f"验证 UNK {gate['candidate_validation_unk_rate']:.2%}；不启动试训。")
    print(f"逐篇审计及冻结切分：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
