"""验证私有授权样本预检；所有样本和凭据均为临时单测夹具。开发者：Jan。"""

from __future__ import annotations

import hashlib
import io
import json
import stat
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from formal_batch_preflight import BOUND, main, preflight
from formal_corpus import PROFILE


def _sha(raw: bytes) -> str:
    """计算单测输入的精确字节指纹。开发者：Jan。"""
    return hashlib.sha256(raw).hexdigest()


class FormalBatchPreflightTest(unittest.TestCase):
    """覆盖权限绑定、样本缺失和批内关联，不生成任何正式数据。开发者：Jan。"""

    def setUp(self) -> None:
        """准备隔离目录与 30 条只有单测意义的不同记录。开发者：Jan。"""
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.evidence = self.root / "proof"
        self.evidence.mkdir()
        # 凭据明确标记为单测材料，所有样本均引用这份可独立核对指纹的临时文件。
        self.proof = self.evidence / "unit.txt"
        self.proof.write_bytes(b"test fixture only not a rights grant\n")
        self.sample = self.root / "sample.jsonl"
        self.whitelist = self.root / "whitelist.jsonl"
        self.report = self.root / "report.json"
        self.docs = [self.doc(i) for i in range(30)]

    def doc(self, number: int, text: str | None = None) -> dict:
        """生成可通过技术检查但绝非真实授权的输入行。开发者：Jan。"""
        # 原始正文带 CRLF 和尾空白，便于区分授权绑定的原文字节与清洗后的计数。
        if text is None:
            text = f"私有正文标记{number}。\r\n  "
        return {"id": f"id-{number}", "group": f"group-{number}", "title": "私有标题标记",
                "author": f"私有署名标记{number}", "rights_holder": "虚构权利人",
                "source": f"private-unit/{number}", "revision": "v1", "license": "DIRECT",
                "evidence_id": "unit", "evidence_sha256": _sha(self.proof.read_bytes()),
                "text_sha256": _sha(text.encode("utf-8")), "text": text, "reviewer": "虚构审阅人",
                "reviewed_on": "2025-01-10", "profile": PROFILE, "privacy_reviewed": True,
                "changes": "单测空白规范化", "permissions": {"copy_clean": True, "train": True,
                             "release_model": True, "redistribute_text": False}}

    def write_rows(self, path: Path, rows: list[dict]) -> str:
        """以 UTF-8 JSONL 保存测试输入，并返回独立预期指纹。开发者：Jan。"""
        raw = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
        path.write_bytes(raw)
        return _sha(raw)

    def write_batch(self, docs: list[dict] | None = None) -> str:
        """写出授权核对清单和独立的待校验样本。开发者：Jan。"""
        # 清单始终取未改动的夹具，待检样本可另传篡改副本，从而真正测试字段绑定。
        catalog = [{field: doc[field] for field in BOUND} for doc in self.docs]
        digest = self.write_rows(self.whitelist, catalog)
        self.write_rows(self.sample, self.docs if docs is None else docs)
        return digest

    def cli(self, digest: str, report: Path | None = None) -> tuple[int, str]:
        """执行 CLI 并记录标准输出和错误输出，方便检查内容没有外泄。开发者：Jan。"""
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            code = main(["--input", str(self.sample), "--evidence-dir", str(self.evidence),
                         "--whitelist", str(self.whitelist), "--expect-whitelist-sha256", digest,
                         "--report", str(report if report is not None else self.report)])
        return code, output.getvalue()

    def test_report_is_private_deterministic_and_not_a_snapshot(self) -> None:
        """只打开样本、已指明清单和凭据，报告无原文/署名且重复输出字节相同。开发者：Jan。"""
        digest = self.write_batch()
        before = set(self.root.iterdir())
        permitted_reads = {self.sample, self.whitelist, self.proof}
        # 在替换 Path.open 前保留真实入口；拦截器仅放行明确授权的三个输入文件。
        original_open = Path.open
        other = self.root / "report-other.json"

        def limited_open(path: Path, *args, **kwargs):
            """未授权的文件读取直接令测试失败。开发者：Jan。"""
            self.assertIn(path, permitted_reads)
            return original_open(path, *args, **kwargs)

        # 两次仅改变报告路径，既检查受限读取，也检查报告内容与文件名无关。
        with patch.object(Path, "open", limited_open):
            first_status, console = self.cli(digest)
            second_status, _ = self.cli(digest, other)
        self.assertEqual((first_status, second_status), (0, 0))
        self.assertEqual(set(self.root.iterdir()) - before, {self.report, other})
        self.assertEqual(self.report.read_bytes(), other.read_bytes())
        # 报告限本人读写，报告及控制台都不得包含正文、署名、来源或凭据内容。
        self.assertEqual(stat.S_IMODE(self.report.stat().st_mode), 0o600)
        serialized = self.report.read_text(encoding="utf-8")
        for sensitive in ("私有正文标记", "私有标题标记", "私有署名标记", "private-unit/", "test fixture only"):
            self.assertNotIn(sensitive, serialized + console)
        data = json.loads(serialized)
        # 统计清洗后每篇字符数并各加一个 EOS；技术预检结果不能冒充正式冻结快照。
        chars = sum(len(doc["text"].strip()) for doc in self.docs)
        self.assertEqual(data["counts"]["batch_exact_unique_characters_plus_one_eos_per_doc"], chars + 30)
        self.assertEqual(data["counts"]["rows_checked_ok"], 30)
        self.assertEqual(data["scope"], "private_batch_only_not_formal_intake")
        self.assertEqual(data["status"], "technical_checks_passed")
        self.assertNotIn("freeze_sha256", data)

    def test_reports_exact_normalized_near_and_existing_links(self) -> None:
        """确认四类关联线索进入人工复核而不被静默合并。开发者：Jan。"""
        body = "清晨外面下着雨，楼梯转角的灯还亮着。我拿起伞走出大门，看见隔壁铺子的老板正在收拾门口湿透的纸箱。"
        # 分别制造清洗后相等、忽略标点相等、长片段近似及同组同源，定位各条关联规则。
        self.docs[:5] = [self.doc(0, body), self.doc(1, body + "\r\n"),
                         self.doc(2, body.replace("，", "；")), self.doc(3, body + "后来，我去买菜。"),
                         {**self.doc(4), "source": self.docs[0]["source"], "revision": "v2", "group": "group-0"}]
        status, _ = self.cli(self.write_batch())
        self.assertEqual(status, 1)
        data = json.loads(self.report.read_bytes())
        pairs = {tuple(pair["sample_lines"]): pair["rules"] for pair in data["related_pairs"]}
        self.assertIn("exact_after_cleaning", pairs[(1, 2)])
        self.assertIn("normalized_exact_match", pairs[(1, 3)])
        self.assertIn("shared_char_5grams", pairs[(1, 4)])
        self.assertEqual(pairs[(1, 5)], ["same_group", "same_source"])
        # 关联只增加人工复核阻断项，不得静默合并样本或把授权合格行当作格式错误剔除。
        self.assertEqual(data["counts"]["batch_exact_duplicate_rows"], 1)
        self.assertIn("related_pairs_need_manual_review", data["blockers"])
        self.assertEqual(data["counts"]["rows_checked_ok"], 30)

    def test_rejects_wrong_scope_and_changed_declarations(self) -> None:
        """未列名、未授权、正文变化、凭据指纹不符或带切分的记录都不得通过。开发者：Jan。"""
        # 只修改待检副本，每行破坏一类约束；替换整个 permissions 字典避免污染原清单。
        docs = [dict(row) for row in self.docs]
        docs[0]["split"] = "val"
        docs[1]["id"] = "unknown"
        docs[2]["permissions"] = {**docs[2]["permissions"], "release_model": False}
        docs[3]["permissions"] = {**docs[3]["permissions"], "redistribute_text": True}
        docs[4]["text"] += "追加正文"
        docs[5]["revision"] = "v2"
        docs[6]["privacy_reviewed"] = False
        digest = self.write_batch(docs)
        data = preflight(self.sample, self.evidence, self.whitelist, digest)
        issues = {issue["sample_line"]: issue for issue in data["sample_issues"]}
        # 按物理行核对失败类别，同时验证未通过身份匹配的清单行仍被报告为缺失。
        self.assertEqual([issues[i]["reason"] for i in range(1, 8)], [
            "split_not_allowed", "not_on_whitelist", "whitelist_field_mismatch", "whitelist_field_mismatch",
            "invalid_review_body_or_evidence", "whitelist_field_mismatch", "invalid_review_body_or_evidence"])
        self.assertEqual(issues[4]["fields"], ["permissions"])
        self.assertEqual(data["counts"]["rows_checked_ok"], 23)
        self.assertEqual(data["missing_whitelist_lines"], [1, 2])
        # 共享凭据被改写后，原先合格的其他行也必须全部失效，不能复用旧验证结果。
        self.proof.write_text("changed", encoding="utf-8")
        changed = preflight(self.sample, self.evidence, self.whitelist, digest)
        self.assertEqual(changed["counts"]["rows_checked_ok"], 0)

    def test_duplicate_and_broken_rows_do_not_count_as_clean(self) -> None:
        """重复样本 ID 两行皆剔除；重复键的 JSON 归入格式错误。开发者：Jan。"""
        # 用第 1 条替换第 30 条，再附加含重复键的原始 JSON，避开字典写出时的自动去重。
        digest = self.write_batch([*self.docs[:29], self.docs[0]])
        with self.sample.open("ab") as handle:
            handle.write(b'{"id":"bad","id":"other"}\n')
        data = preflight(self.sample, self.evidence, self.whitelist, digest)
        # 重复 ID 的首行也不能保留；被替换掉的第 30 条清单记录应继续算作缺失。
        self.assertEqual(data["sample_issues"], [{"sample_line": 1, "reason": "duplicate_sample_id"},
                         {"sample_line": 30, "reason": "duplicate_sample_id"},
                         {"sample_line": 31, "reason": "invalid_json_object"}])
        self.assertEqual(data["missing_whitelist_lines"], [30])

    def test_digest_and_whitelist_are_fail_closed(self) -> None:
        """错误指纹、重复清单行或未经许可的用途都返回 2，且无报告。开发者：Jan。"""
        self.write_batch()
        self.assertEqual(self.cli("0" * 64)[0], 2)
        row = {field: self.docs[0][field] for field in BOUND}
        # 为损坏清单提供正确的新指纹，确保后两例命中结构/类型检查而非先被哈希拦截。
        self.assertEqual(self.cli(self.write_rows(self.whitelist, [row, row]))[0], 2)
        # 整数 1 虽与 True 相等，但授权字段必须是严格布尔值，不能接受宽松真值判断。
        row["permissions"] = {**row["permissions"], "train": 1}
        self.assertEqual(self.cli(self.write_rows(self.whitelist, [row]))[0], 2)
        self.assertFalse(self.report.exists())

    def test_size_and_output_overwrite_boundaries(self) -> None:
        """验证 29/50/51 条边界，且普通文件、符号链接均不能覆盖。开发者：Jan。"""
        # 29 条属于可写报告的规模不达标，区别于超过上限时直接拒绝输出的输入错误。
        self.docs = [self.doc(i) for i in range(29)]
        status, _ = self.cli(self.write_batch())
        self.assertEqual(status, 1)
        before = self.report.read_bytes()
        self.docs.extend(self.doc(i) for i in range(29, 50))
        valid = self.write_batch()
        # 扩到合法上界后沿用已有路径仍须失败，并原样保留先前的阻断报告。
        self.assertEqual(self.cli(valid)[0], 2)
        self.assertEqual(self.report.read_bytes(), before)
        # 悬空符号链接也视为已存在，不能通过跟随链接为其目标创建报告。
        missing_target = self.root / "missing-target"
        link = self.root / "existing-link"
        link.symlink_to(missing_target)
        self.assertEqual(self.cli(valid, link)[0], 2)
        self.assertFalse(missing_target.exists())
        # 50 条在新路径可通过；追加到 51 条后不得留下半成品报告。
        self.assertEqual(self.cli(valid, self.root / "valid-50.json")[0], 0)
        self.docs.append(self.doc(50))
        oversized = self.root / "oversized.json"
        self.assertEqual(self.cli(self.write_batch(), oversized)[0], 2)
        self.assertFalse(oversized.exists())


if __name__ == "__main__":
    unittest.main()
