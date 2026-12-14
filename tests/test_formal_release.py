"""以隔离的合成快照和测试模型验证发布门槛；不生成正式结果。开发者：Jan。"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch

import formal_release as release
from config import SkeletonConfig
from formal_corpus import PROFILE, build_snapshot
from model import SkeletonModel
from prepare_data import file_sha256
from pretrain import CHECKPOINT_VERSION, TrainingOptions
from release_audit import CRITERIA, load_prompts, overlap_hits, read_object, score_reviews, write_json
from tokenizer import CharTokenizer


def sha(text: str) -> str:
    """生成单测用正文和凭据 UTF-8 指纹。开发者：Jan。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FormalReleaseTests(unittest.TestCase):
    """每项均在临时目录运行，试验结束即清理。开发者：Jan。"""

    def setUp(self) -> None:
        """生成隔离的训练/验证/测试 JSONL、封存题和单测专用候选。开发者：Jan。"""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # 先登记恢复操作，再固定线程与随机种子，避免测试间共享状态泄漏。
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(73)
        self.data, self.run = self.root / "data", self.root / "run"
        self.candidate, self.results = self.root / "candidate", self.root / "results"
        self.delivery = self.root / "delivery"
        source = self.root / "intake.jsonl"
        evidence = self.root / "unit.txt"
        # 三份正文各自归组，并绑定仅供单测的授权凭据及正文指纹。
        evidence.write_text("仅单测用，非真实授权。", encoding="utf-8")
        sentences = {"train": "水烧开了，窗外起了风。", "val": "窗外的水响了。", "test": "风起了，水开了。"}
        rows = []
        for split, text in sentences.items():
            rows.append({"id": split, "group": split, "split": split, "title": "仅测试", "author": "测试作者",
                         "rights_holder": "测试人", "source": f"测试/{split}", "revision": "v1", "license": "DIRECT",
                         "evidence_id": "unit", "evidence_sha256": file_sha256(evidence), "text_sha256": sha(text),
                         "reviewer": "测试人", "reviewed_on": "2025-01-10", "profile": PROFILE, "changes": "仅用于测试",
                         "permissions": {"copy_clean": True, "train": True, "release_model": True,
                                         "redistribute_text": False}, "privacy_reviewed": True, "text": text})
        source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.freeze = build_snapshot(source, self.root, self.data)
        self.promise = self.root / "private-prompts.json"
        # 固定二十道封存题，为后续 14/20 门槛和题目完整性校验提供共同基准。
        self.items = [{"id": f"Q{i:02d}", "prompt": f"盲评工程专用示例{i}的开头，"} for i in range(20)]
        write_json(self.promise, {"version": 1, "items": self.items})
        self.prompts_sha = file_sha256(self.promise)
        self.config_path = self.root / "config.json"
        architecture = {"max_position_embeddings": 96, "hidden_size": 8, "num_hidden_layers": 1,
                        "num_attention_heads": 2, "num_key_value_heads": 1, "intermediate_size": 16}
        write_json(self.config_path, {"model": architecture, "training": {}})
        tokenizer = CharTokenizer.load(self.data / "tokenizer.json")
        model = SkeletonModel(SkeletonConfig(**architecture, vocab_size=tokenizer.vocab_size))
        model.save_pretrained(str(self.run / "best"))
        tokenizer.save(self.run / "best" / "tokenizer.json")
        # 最佳步为第 2 步而非当前第 3 步，用于区分选模记录与训练进度。
        self.selection = {"step": 2, "val_loss": 1.3}
        write_json(self.run / "best" / "selection.json", self.selection)
        metadata = {"model": model.config.to_dict(), "training": asdict(TrainingOptions()), "target_tokens": 20,
                    "runtime": {"device": "cpu", "test_fixture": True},
                    "code_sha256": {name: file_sha256(release.ROOT / name) for name in release.CODE_FILES},
                    "data_sha256": {name: file_sha256(self.data / name) for name in
                                    ("manifest.json", "tokenizer.json", "train.jsonl", "val.jsonl")}}
        write_json(self.run / "run.json", metadata)
        # 将冻结数据、封存题和运行记录逐层绑定，断点初始权重与最佳导出保持一致。
        write_json(self.run / "trial.json", {"version": 1, "freeze_sha256": self.freeze,
                   "prompts_sha256": self.prompts_sha, "run_sha256": file_sha256(self.run / "run.json")})
        self.checkpoint = {"version": CHECKPOINT_VERSION, "metadata": metadata, "best_weights": model.state_dict(),
                           "progress": {"best_loss": 1.3, "best_step": 2, "step": 3, "tokens": 20}}
        self.save_checkpoint()

    def save_checkpoint(self) -> None:
        """写出单测专用的已完成或故意损坏的断点。开发者：Jan。"""
        torch.save(self.checkpoint, self.run / "latest.pt")

    def stage(self) -> str:
        """仅替换成本过高的规模和预算常量，运行其余真实验收校验。开发者：Jan。"""
        # 缩小预算并放行语料规模检查，但候选冻结和指纹一致性仍走真实实现。
        with (patch.object(release, "CONFIG", self.config_path), patch.object(release, "TOTAL_TARGETS", 20),
              patch.object(release, "trial_gate", return_value=(100, 0.0, []))):
            return release.stage_candidate(self.data, self.run, self.candidate, self.freeze, self.promise, self.prompts_sha)

    def reviews(self, review_sha: str, hits_sha: str, n: int = 14) -> tuple[dict, dict, dict, dict]:
        """生成固定的评审结构，专门覆盖计分边界。开发者：Jan。"""
        marks = [{"id": row["id"], **dict.fromkeys(CRITERIA, i < n)} for i, row in enumerate(self.items)]
        # 两位独立评审对前 n 题全项通过；复核和泄漏审阅分别绑定对应材料指纹。
        return ({"reviewer": "甲", "review_sha256": review_sha, "items": [row.copy() for row in marks]},
                {"reviewer": "乙", "review_sha256": review_sha, "items": [row.copy() for row in marks]},
                {"reviewer": "丙", "review_sha256": review_sha, "items": []},
                {"reviewer": "丁", "hits_sha256": hits_sha, "cross_split_clear": True,
                 "cross_split_review_note": "单测模拟说明", "items": []})

    def test_prompts_reject_duplicate_and_overlength(self) -> None:
        """忽略标点的重复与没有留下解码空间的题目都不接受。开发者：Jan。"""
        broken = self.root / "broken.json"
        self.assertEqual(load_prompts(self.promise), self.items)
        # 保持题数和 ID 不变，仅替换末题，分别隔离规范化重复与上下文超长错误。
        for unexpected in (self.items[0]["prompt"] + "！", "字" * 192):
            with self.subTest(unexpected=unexpected[:10]):
                items = [*self.items[:-1], {**self.items[-1], "prompt": unexpected}]
                broken.write_text(json.dumps({"version": 1, "items": items}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_prompts(broken)

    def test_overlap_finds_prompt_in_holdout_and_continuation_in_train(self) -> None:
        """检查忽略标点的短提示和长片段；不把留出集续写命中当作训练记忆。开发者：Jan。"""
        passage = "冰箱上那张旧纸条被风掀起一角才露出昨天忘记买洗衣粉的提醒和一小枚磁铁"
        # 长续写超过 30 字窗口，避免只覆盖短提示的整段匹配路径。
        self.assertGreater(len(passage), 30)
        few = [{**self.items[0], "continuation": passage}]
        # 训练集和测试集放相同续写，验证集只改提示标点，用切分差异区分命中语义。
        for split, text in (("train", passage), ("val", self.items[0]["prompt"].replace("，", "！")),
                            ("test", passage)):
            (self.data / f"{split}.jsonl").write_text(json.dumps({"id": split, "text": text}) + "\n", encoding="utf-8")
        # 续写记忆只对照训练集，留出集中的提示重合仍必须报告。
        self.assertEqual({(row["split"], row["field"]) for row in overlap_hits(self.data, few)},
                         {("train", "continuation"), ("val", "prompt")})

    def test_blind_threshold_and_leak_invalidation(self) -> None:
        """验证 14/20 通过、13/20 不通过，且命中确认及跨集合污染可阻断。开发者：Jan。"""
        a, b, c, leak = self.reviews("r", "h")
        result = score_reviews(self.items, "r", a, b, c, [], "h", leak)
        # 先确认恰好达到通过线，再让一题因确认记忆失去通过资格。
        self.assertTrue(result["blind_gate_passed"])
        self.assertEqual(result["passed_questions"], 14)
        hit = [{"hit_id": "H1", "question": "Q00", "field": "continuation"}]
        leak["items"] = [{"hit_id": "H1", "verdict": "memorized", "reason": "单测中的长段复现"}]
        result = score_reviews(self.items, "r", a, b, c, hit, "h", leak)
        # 被确认的泄漏既减少通过题数，也独立阻断泄漏门槛。
        self.assertEqual(result["passed_questions"], 13)
        self.assertFalse(result["blind_gate_passed"])
        self.assertFalse(result["leak_gate_passed"])
        # 即使没有逐题命中，跨集合审阅不通过也不能放行。
        leak.update(items=[], cross_split_clear=False)
        self.assertFalse(score_reviews(self.items, "r", a, b, c, [], "h", leak)["leak_gate_passed"])

    def test_requires_distinct_reviewers_and_explicit_adjudication(self) -> None:
        """拒绝同一评审、错误评分类型或未完整复核的分歧。开发者：Jan。"""
        a, b, c, leak = self.reviews("r", "h")
        # 依次制造身份重复、整数冒充布尔值、真实评分分歧，三者均须明确拒绝。
        for changed in ({**a}, {**b, "items": [{**b["items"][0], "coherent": 1}, *b["items"][1:]]},
                        {**b, "items": [{**b["items"][0], "coherent": False}, *b["items"][1:]]}):
            with self.assertRaises(ValueError):
                score_reviews(self.items, "r", a, changed, c, [], "h", leak)
        # 沿用循环最后的分歧样本，补齐具名复核理由后才可完成计分。
        c["items"] = [{**a["items"][0], "reason": "模拟复核说明"}]
        self.assertEqual(score_reviews(self.items, "r", a, changed, c, [], "h", leak)["disagreements"], 1)

    def test_stage_refuses_incomplete_training_and_swapped_weights(self) -> None:
        """未花完预算或 best 与断点不一致均不冻结候选。开发者：Jan。"""
        # 预算只差一个有效目标也不能冻结，不能将近似完成视为完成。
        self.checkpoint["progress"]["tokens"] = 19
        self.save_checkpoint()
        with self.assertRaisesRegex(ValueError, "预算"):
            self.stage()
        # 恢复预算后仅改断点最佳权重，隔离导出与断点不一致这一失败原因。
        self.checkpoint["progress"]["tokens"] = 20
        tensor = next(iter(self.checkpoint["best_weights"].values()))
        tensor.fill_(4)
        self.save_checkpoint()
        with self.assertRaisesRegex(ValueError, "断点不符"):
            self.stage()
        # 任何一次验收失败都不能留下看似可发布的候选目录。
        self.assertFalse(self.candidate.exists())

    def test_assess_runs_real_offline_and_detects_tampering(self) -> None:
        """小模型跑真实 NLL 和固定解码，私有评审文件不含模型来源。开发者：Jan。"""
        digest = self.stage()
        result = release.assess(self.candidate, digest, self.data, self.promise, self.results, 1)
        self.assertEqual(result, file_sha256(self.results / "assessment.json"))
        # 评估报告必须标明测试切分，并绑定此次冻结的候选而非其他导出。
        record = read_object(self.results / "test-evaluation.json")
        self.assertEqual(record["split"], "test")
        self.assertEqual(record["candidate_sha256"], digest)
        items = read_object(self.results / "review-items.json")["items"]
        # 盲评条目严格限制为题号、提示和续写，不暴露候选来源等额外字段。
        self.assertEqual(len(items), 20)
        self.assertTrue(all(set(row) == {"id", "prompt", "continuation"} for row in items))
        # 冻结后替换模型字节，读取候选时必须先被完整性校验拦截。
        (self.candidate / "model.pt").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "模型文件已改变"):
            release.read_candidate(self.candidate, digest)

    def test_package_gates_and_runs_isolated_subprocess(self) -> None:
        """模拟达标报告，不模拟打包及重载；不向包中复制私有材料。开发者：Jan。"""
        candidate_sha = self.stage()
        info = release.read_candidate(self.candidate, candidate_sha)
        self.results.mkdir()
        # 令 NLL 改善恰好达到 10% 门槛，其余指纹仍来自实际冻结候选。
        report = {"split": "test", "model_sha256": info["model_sha256"], "candidate_sha256": candidate_sha,
                  "freeze_sha256": self.freeze, "training_record_sha256": info["run_sha256"], "baseline": {"nll": 4.0},
                  "model": {"nll": 3.6}, "window_size": 96, "vocab_size": 14, "relative_nll_reduction": 0.1,
                  "test_nll_gate_passed": True}
        write_json(self.results / "test-evaluation.json", report)
        write_json(self.results / "review-items.json", {"items": self.items})
        write_json(self.results / "leak-hits.json", {"items": []})
        hashes = {name: file_sha256(self.results / name) for name in release.REVIEW_FILES}
        write_json(self.results / "assessment.json", {"version": 1, "candidate_sha256": candidate_sha,
                   "inference_code_sha256": release.inference_hashes(release.ROOT),
                   "sha256": hashes, "decode": {"method": "greedy"}})
        files = [self.root / f"review-{i}.json" for i in range(4)]
        for name, contents in zip(files, self.reviews(hashes["review-items.json"], hashes["leak-hits.json"], n=13)):
            write_json(name, contents)
        notice = self.root / "notice.md"
        # 首轮评审仅 13 题通过，打包失败后不应创建交付目录。
        notice.write_text("单测 NOTICE；无发布授权效力。", encoding="utf-8")
        arguments = (self.candidate, candidate_sha, self.results, file_sha256(self.results / "assessment.json"),
                     *files, notice, file_sha256(notice), self.delivery)
        with self.assertRaisesRegex(ValueError, "盲评或泄漏"):
            release.package(*arguments)
        self.assertFalse(self.delivery.exists())
        for name, contents in zip(files, self.reviews(hashes["review-items.json"], hashes["leak-hits.json"])):
            name.unlink()
            write_json(name, contents)
        evaluation_path = self.results / "test-evaluation.json"
        evaluation_bytes = evaluation_path.read_bytes()
        # JSON 语义未变但多出一个空格，也必须按字节指纹判为篡改。
        evaluation_path.write_bytes(evaluation_bytes + b" ")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            release.package(*arguments)
        # 同步更新报告及外层指纹以通过完整性检查，再验证 NLL 数值门槛不能被标志位绕过。
        evaluation_path.write_text(json.dumps({**report, "model": {"nll": 3.61}}), encoding="utf-8")
        assessment_path = self.results / "assessment.json"
        assessment_bytes = assessment_path.read_bytes()
        failing = read_object(assessment_path)
        failing["sha256"]["test-evaluation.json"] = file_sha256(evaluation_path)
        assessment_path.write_text(json.dumps(failing), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "NLL"):
            release.package(*arguments[:3], file_sha256(assessment_path), *arguments[4:])
        # 恢复原始字节与指纹后执行真实打包，并检查隔离重载的审计结论。
        evaluation_path.write_bytes(evaluation_bytes)
        assessment_path.write_bytes(assessment_bytes)
        digest = release.package(*arguments)
        self.assertEqual(digest, file_sha256(self.delivery / "SHA256SUMS"))
        self.assertTrue(read_object(self.delivery / "audit.json")["offline_reload_passed"])
        self.assertEqual((self.delivery / "LICENSE").read_bytes(), (release.ROOT / "LICENSE").read_bytes())
        self.assertIn(f"{file_sha256(self.delivery / 'LICENSE')}  LICENSE\n", (self.delivery / "SHA256SUMS").read_text())
        # 用完整白名单比较交付文件集合，防止封存题或私有评审材料意外入包。
        self.assertEqual({path.name for path in self.delivery.iterdir()}, {*release.MODEL_FILES, *release.INFERENCE_FILES,
                         "LICENSE", "NOTICE.md", "MODEL_CARD.md", "README.md", "test-evaluation.json", "audit.json", "SHA256SUMS"})


if __name__ == "__main__":
    unittest.main()
