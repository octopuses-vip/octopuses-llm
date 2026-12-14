"""仅用内置合成样例构造正文和问答开发集，不读取本地实验数据。开发者：Jan。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from prepare_data import prepare_data
from qa_data import freeze_qa


PROSE = (
    "清晨，小路上还有露水。路边的花店打开了门。",
    "午后，窗台上落下一片树叶。小猫伸了个懒腰。",
    "傍晚，湖面上起了风。远处传来一声船笛。",
    "雨停了，孩子穿上雨鞋，跑到院子里踩水。",
    "厨房里飘出面包的香气，烤箱的灯灭了。",
    "图书馆里很安静，只有书页翻动的声音。",
    "周末，爷爷把旧木板钉成了一个小书架。",
    "车站的钟敲了三下，末班车缓缓进站。",
)

QA = {
    "train": (("请计算2+3，只输出数字。", "5"), ("数字一写成阿拉伯数字是什么？", "1"),
              ("一双鞋有几只？只输出数字。", "2"), ("请计算7-4，只输出数字。", "3")),
    "val": (("一个三角形有几条边？只输出数字。", "3"),),
    "test": (("一周有几个星期一？只输出数字。", "1"),),
}


def write_rows(path: Path, rows: list[dict]) -> None:
    """以固定 UTF-8 和 LF 独占写入 JSONL，保留样例生成顺序。开发者：Jan。"""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_demo(output: Path) -> None:
    """在全新目录创建正文和 QA 切分，调用实际数据管线计算词表和校验清单。开发者：Jan。"""
    output.mkdir(parents=True, exist_ok=False)
    raw = output / "raw.jsonl"
    write_rows(raw, [{"id": f"doc-{i}", "group": f"story-{i}", "source": "synthetic-demo",
                      "license": "MIT", "text": text} for i, text in enumerate(PROSE)])
    prepare_data(raw, output / "text", vocab_size=2048, seed=42)
    qa = output / "qa"
    qa.mkdir()
    for split, pairs in QA.items():
        write_rows(qa / f"{split}.jsonl", [{"query": question, "response": answer, "group": f"{split}-{i}"}
                                          for i, (question, answer) in enumerate(pairs)])
    freeze_qa(qa)


def main() -> int:
    """解析新目录参数，生成合成数据并打印可用于本文档示例的两个路径。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="必须尚不存在的目录")
    args = parser.parse_args()
    try:
        make_demo(args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"生成示例失败：{error}\n")
    print(f"正文：{args.output / 'text'}\n问答：{args.output / 'qa'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
