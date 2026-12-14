"""通用单轮 QA 切分校验与清单生成，不依赖特定语料或模型。开发者：Jan。"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

from prepare_data import file_sha256


def query_key(query: str) -> str:
    """为去重做 Unicode 归一、大小写折叠并忽略标点与空白。开发者：Jan。"""
    text = unicodedata.normalize("NFKC", query).casefold()
    return "".join(char for char in text if not char.isspace() and not unicodedata.category(char).startswith("P"))


def check_splits(splits: dict[str, list[dict]]) -> None:
    """拒绝空切分、跨切分共享问法族、规范化问题重叠。开发者：Jan。"""
    keys = set()
    group_split = {}
    for name, rows in splits.items():
        if not rows:
            raise ValueError(f"{name} 为空")
        for row in rows:
            key = query_key(row["query"])
            if not key or key in keys:
                raise ValueError(f"{name} 存在空问题或重复问题")
            keys.add(key)
            group = row.get("group")
            if group and group_split.setdefault(group, name) != name:
                raise ValueError(f"{name} 存在同一问法族跨切分")


def freeze_qa(data: Path) -> Path:
    """校验人工划分的三份 JSONL，独占写入清单并返回路径；不拟合词表。开发者：Jan。"""
    # 仅生成清单时需要扩表工具的字符检查；单独使用去重函数无需加载模型依赖。
    from expand_vocab import training_characters

    splits = {}
    entries = {}
    for name in ("train", "val", "test"):
        path = data / f"{name}.jsonl"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"需要普通切分文件：{path}")
        digest = file_sha256(path)
        training_characters(path, "qa")
        rows = []
        with path.open(encoding="utf-8-sig") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row.get("group"), str) or not row["group"].strip():
                    raise ValueError(f"{name}:{number}: group 必须是非空字符串")
                if any(c in row["query"] + row["response"] for c in "\r\n"):
                    raise ValueError(f"{name}:{number}: query/response 必须是单行")
                rows.append({"query": row["query"], "group": row["group"]})
        splits[name] = rows
        entries[name] = {"file": path.name, "records": len(rows), "sha256": digest}
    check_splits(splits)
    for entry in entries.values():
        if file_sha256(data / entry["file"]) != entry["sha256"]:
            raise ValueError(f"校验期间切分发生变化：{entry['file']}")
    manifest = data / "manifest.json"
    with manifest.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump({"developer": "Jan", "splits": entries}, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return manifest


def main() -> int:
    """为指定的已划分 QA 目录生成清单，拒绝覆盖；失败以非零状态退出。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="含 train/val/test.jsonl 的目录")
    args = parser.parse_args()
    try:
        print(f"已生成 {freeze_qa(args.data)}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"问答清单生成失败：{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
