"""验证逐篇许可核验、正文提取、关联分组和候选数据的可复现处理。开发者：Jan。"""

from __future__ import annotations

import io
import json
import tarfile
import tempfile
import unittest
from itertools import combinations
from pathlib import Path
from unittest.mock import patch

from import_storybooks import COMMIT, build_candidate, load_snapshot, merge_groups, parse_story, read_index, related_stories
from prepare_data import file_sha256


def story(body: str, label: str = "CC-BY") -> str:
    """构造仅用于单测的故事 Markdown，不将真实译文并入测试文件。开发者：Jan。"""
    # 保留标题、分节边界和逐篇元数据，使夹具能区分正文提取与许可解析。
    return (f"# 测试标题\n附标题\n\n##\n{body}\n##\n"
            f"* License: [{label}]\n* Text: 测试作者\n* Translation: 测试译者\n* Language: zh\n")


def index_row(number: str, label: str = "CC-BY", version: str = "4.0") -> str:
    """构造可核对许可标签、版本和原作链接的测试目录行。开发者：Jan。"""
    # 由许可标签派生链接路径，后续负例再单独改链接以制造标签冲突。
    license_path = label[3:].lower()
    return (f"{number} | [测试原作](https://example.org/{number}) | "
            f"[{label}](https://creativecommons.org/licenses/{license_path}/{version}/) | zh")


def snapshot(path: Path, rows: list[str], stories: dict[str, str]) -> None:
    """创建最小本地归档，支持离线测试而不访问上游。开发者：Jan。"""
    data = {"INDEX.md": "\n".join(rows), **{f"zh/{key}_test.md": text for key, text in stories.items()}}
    with tarfile.open(path, "w:gz") as archive:
        for name, contents in data.items():
            payload = contents.encode("utf-8")
            # 模拟固定提交的归档根目录；TarInfo 的大小必须按 UTF-8 字节而非字符计算。
            entry = tarfile.TarInfo(f"global-asp-{COMMIT}/{name}")
            entry.size = len(payload)
            archive.addfile(entry, io.BytesIO(payload))


class StorybooksTests(unittest.TestCase):
    """覆盖正文、许可、离线快照及组间隔离。开发者：Jan。"""

    def test_body_and_multiple_credits(self):
        """封面和署名不进入正文，保留所有译者并拒绝非中文元数据。开发者：Jan。"""
        # 同时加入节内空白、额外分节和第二译者，检验清洗边界与重复署名字段。
        source = story(" 昨天下雨。\n\n##\n  今天放晴。 ").replace("* Language: zh", "* Translation: 第二译者\n* Language: zh")
        title, body, credits = parse_story(source)
        self.assertEqual((title, body), ("测试标题", "昨天下雨。\n今天放晴。"))
        self.assertEqual(credits["Translation"], ["测试译者", "第二译者"])
        # 语言元数据不匹配时拒绝整篇，不依赖正文看起来是否为中文。
        with self.assertRaisesRegex(ValueError, "缺少逐篇中文"):
            parse_story(source.replace("Language: zh", "Language: en"))
        # 图片 Markdown 不能被悄悄当作已解析的纯文本正文。
        with self.assertRaisesRegex(ValueError, "未解析"):
            parse_story(story("![图片](https://example.org/image)"))

    def test_index_versions_and_duplicate_or_conflicting_license(self):
        """解析具体许可版本，拒绝重复原作编号和错误许可链接。开发者：Jan。"""
        first = index_row("0001", version="3.0")
        second = index_row("0002", "CC-BY-NC")
        # 混用旧版许可和 NC 标签，确保解析不把所有条目统一为默认许可。
        rows = read_index(f"{first}\n{second}")
        self.assertTrue(rows["0001"]["original_license_url"].endswith("/by/3.0/"))
        self.assertEqual(rows["0002"]["license_label"], "CC-BY-NC")
        # 分别覆盖编号重复与显示标签、实际链接不一致两种目录错误。
        for conflicting in (first + "\n" + first, second.replace("/by-nc/", "/by/")):
            with self.assertRaisesRegex(ValueError, "重复或许可"):
                read_index(conflicting)

    def test_archive_hash_and_translation_license_must_match(self):
        """更改哈希或造成译文与原作标签不同，都会拒绝导入。开发者：Jan。"""
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "sample.tar.gz"
            snapshot(path, [index_row("0001")], {"0001": story("今天晴。", "CC-BY-NC")})
            # 未替换固定快照指纹时，合成归档首先被完整性检查拒绝。
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_snapshot(path)
            # 只放行当前归档指纹，让原作 BY 与译文 BY-NC 的冲突成为实际失败原因。
            with patch("import_storybooks.ARCHIVE_SHA256", file_sha256(path)):
                with self.assertRaisesRegex(ValueError, "译文本身的许可标记"):
                    load_snapshot(path)

    def test_normalized_and_contained_duplicates_form_transitive_groups(self):
        """同源、标点异文和高度覆盖的篇章会并为具有传递性的文档组。开发者：Jan。"""
        common = "春日山间薄雾渐退孩子拾起落叶手心仍然微凉邻居院内风铃轻轻摇晃远处小桥浮现有人沿岸散步买菜准备吃饭"
        records = [{"id": key, "group": key, "text": text} for key, text in (
            ("a", common), ("b", common + "！"), ("c", "清晨" + common + "回家"),
            ("d", "另一篇很短的文章"), ("e", "独立文本"))]
        # a/b 是标点异文，c 包含共同长段，c/d 又共享来源，形成跨规则传递链。
        provenance = [{"id": key, "original_source": source} for key, source in zip("abcde", "xyzzw")]
        pairs = related_stories(records, provenance)
        self.assertEqual({pair["rule"] for pair in pairs},
                         {"normalized_exact_match", "shared_char_5grams", "same_original_url"})
        merge_groups(records, pairs)
        # 合并后 a 至 d 统一代表组，完全无关的 e 仍保持独立。
        self.assertEqual([doc["group"] for doc in records], ["a", "a", "a", "a", "e"])

    def test_candidate_keeps_attribution_and_is_byte_reproducible(self):
        """排除 NC 与疑似标识符，冻结三集合，保留署名清单且不会训练。开发者：Jan。"""
        # 三篇可用短文外另放 NC 文本和邮箱文本，分别触发许可与疑似标识符排除。
        stories = {"0001": story("雨停了。"), "0002": story("风停了。"), "0003": story("今天起雾。"),
                   "0004": story("只用于非商用。", "CC-BY-NC"), "0005": story("联系 someone@example.org。")}
        rows = [index_row(number, "CC-BY-NC" if number == "0004" else "CC-BY") for number in stories]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "sample.tar.gz"
            snapshot(path, rows, stories)
            one, two = root / "first", root / "second"
            with patch("import_storybooks.ARCHIVE_SHA256", file_sha256(path)):
                # 同输入写入两个新目录应可复现，但不能覆盖已经生成的候选目录。
                audit = build_candidate(path, one)
                build_candidate(path, two)
                with self.assertRaises(FileExistsError):
                    build_candidate(path, one)
            self.assertEqual(audit["counts"]["input_records"], 3)
            self.assertEqual(audit["counts"]["excluded_noncommercial"], 1)
            self.assertEqual(audit["counts"]["excluded_pattern"], 1)
            self.assertEqual(audit["documents"][0]["credits"]["Text"], ["测试作者"])
            # 技术处理产物必须保留署名，且不足规模的数据不能获得试训授权。
            self.assertFalse(audit["gate"]["trial_authorized_by_data_gate"])
            # 按相对路径逐文件比较字节，覆盖候选正文、审计信息和关联元数据。
            for path in one.rglob("*"):
                if path.is_file():
                    self.assertEqual(path.read_bytes(), (two / path.relative_to(one)).read_bytes())
            docs = [json.loads(path.read_text(encoding="utf-8")) for path in (one / "processed").glob("*.jsonl")]
            # 此最小夹具每个切分各一篇，任意两份的 ID、关联组和正文都不能相同。
            for left, right in combinations(docs, 2):
                for key in ("id", "group", "text"):
                    self.assertNotEqual(left[key], right[key])


if __name__ == "__main__":
    unittest.main()
