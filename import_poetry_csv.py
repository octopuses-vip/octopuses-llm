"""将 ModelScope 中文诗词训练 CSV 的 text1 列转换为项目原始 JSONL。开发者：Jan。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

from prepare_data import file_sha256

SOURCE = "ModelScope/modelscope/chinese-poetry-collection"
LICENSE = "Apache-2.0（数据集 README 标注，正文权利未独立核验）"


def convert_poetry_csv(source: Path, output: Path) -> int:
    """逐条读取单列 UTF-8 CSV，保留原文并原子提交 JSONL，不覆盖已有文件。开发者：Jan。"""
    if output.exists() or output.is_symlink():  # 提前拒绝覆盖已有文件，也拒绝悬空符号链接。
        raise FileExistsError(f"输出已存在：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None  # 异常清理时区分临时文件是否已经创建。
    count = 0  # 表头不计入正文记录数。
    try:
        with source.open(encoding="utf-8-sig", newline="") as input_handle:  # 兼容首部 BOM，并将换行交给 CSV 解析器处理。
            reader = csv.reader(input_handle, strict=True)  # 严格解析引号和多行字段，不用逐物理行拆分正文。
            try:
                if next(reader, None) != ["text1"]:  # 表头必须恰好一列，不能将别的字段误作正文。
                    raise ValueError(f"{source}: 期望 CSV 表头只有 text1 列")
                # 临时文件放在输出同目录，使最终硬链接提交位于同一文件系统。
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                                 dir=output.parent, prefix=f".{output.name}-",
                                                 delete=False) as output_handle:
                    temp_path = Path(output_handle.name)
                    for count, row in enumerate(reader, 1):  # 按逻辑 CSV 记录编号，而非正文内换行编号。
                        if len(row) != 1 or not row[0].strip():  # 不接受额外列或全空白诗文。
                            raise ValueError(f"{source}:{reader.line_num}: 期望一列非空正文")
                        record_id = f"poetry-{count:06d}"  # 为每篇正文生成稳定 ID，并作为独立来源组。
                        record = {"id": record_id, "group": record_id, "source": SOURCE,
                                  "license": LICENSE, "text": row[0]}
                        output_handle.write(json.dumps(record, ensure_ascii=False) + "\n")  # 正文原样保留，换行由 JSON 转义，不在导入阶段清洗。
            except csv.Error as error:
                raise ValueError(f"{source}:{reader.line_num}: 无效 CSV：{error}") from error  # 报告解析器当前物理行位置。
        if count == 0:  # 只有表头也不能发布空的原始语料文件。
            raise ValueError(f"{source}: CSV 无正文记录")
        # 临时文件与输出同目录；提交时若目标已存在，硬链接会失败而不会覆盖。
        os.link(temp_path, output)  # 临时文件已关闭；原子建立新目录项，但不额外承诺 fsync 级掉电持久性。
        return count
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)  # 成功仅移除临时别名，失败则清理未发布文件。


def main(argv: list[str] | None = None) -> int:
    """转换指定训练 CSV，打印记录数和输入、输出指纹；不访问其他 CSV。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="原始训练 CSV（text1）")
    parser.add_argument("--output", required=True, type=Path, help="新建的原始 JSONL 路径")
    args = parser.parse_args(argv)
    try:
        source_sha256 = file_sha256(args.input)  # 保存实际指定的单份输入 CSV 指纹。
        count = convert_poetry_csv(args.input, args.output)  # 只导入该文件，不额外读取测试 CSV。
        # 转换后再计算输出指纹，绑定可复核的源与目标文件版本。
        result = {"input": str(args.input), "input_sha256": source_sha256, "records": count,
                  "output": str(args.output), "output_sha256": file_sha256(args.output)}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
