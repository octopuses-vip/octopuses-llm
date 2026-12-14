"""按逐文件清单导出或核对公开源码，不读取 Git 历史或递归复制工作区。开发者：Jan。"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
# 新文件须逐项审阅后加入；不根据后缀、Git 状态或目录内容自动扩大公开范围。
PUBLIC_FILES = tuple(sorted("""
.gitattributes .gitignore LICENSE NOTICE.md README.md CONTRIBUTING.md SECURITY.md requirements.txt
config.py dataset.py evaluate.py expand_vocab.py export_source.py formal_batch_preflight.py
formal_corpus.py formal_release.py generate.py import_poetry_csv.py import_storybooks.py
infer.py lora.py make_demo_data.py model.py prepare_data.py pretrain.py qa_data.py
release_audit.py sft.py smoke_test.py tokenizer.py train.py
configs/mini.json configs/small-zh-v1.json
docs/development-guide.md docs/formal-corpus-intake.md docs/formal-release.md
docs/open-source.md docs/training-data-quickstart.md docs/training-parameters.md
tests/test_continued_pretrain.py tests/test_data_pipeline.py tests/test_demo_data.py
tests/test_expand_vocab.py tests/test_export_source.py tests/test_formal_batch_preflight.py
tests/test_formal_corpus.py tests/test_formal_release.py tests/test_import_storybooks.py
tests/test_infer_evaluate.py tests/test_infer_question.py tests/test_pretrain.py tests/test_sft.py
""".split()))


def source_file(root: Path, name: str) -> Path:
    """只返回清单中的普通文件；拒绝路径越界、缺失文件及任何一层的符号链接。开发者：Jan。"""
    relative = Path(name)
    if name not in PUBLIC_FILES or relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f"非法清单项：{name}")
    path = root
    for part in relative.parts:
        path = path / part
        if path.is_symlink():
            raise ValueError(f"不允许符号链接：{name}")
    if not path.is_file():
        raise ValueError(f"缺少普通文件：{name}")
    return path


def verify_export(root: Path, snapshot: Path) -> None:
    """对新快照做全量比对，拒绝额外文件、隐藏目录、链接和字节变化。开发者：Jan。"""
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise ValueError("快照必须是普通目录")
    expected = set(PUBLIC_FILES)
    for name in PUBLIC_FILES:
        expected.update(p.as_posix() for p in Path(name).parents if p != Path('.'))
    for path in snapshot.rglob('*'):
        name = path.relative_to(snapshot).as_posix()
        if path.is_symlink() or name not in expected:
            raise ValueError(f"快照含额外项或链接：{name}")
    for name in PUBLIC_FILES:
        if source_file(root, name).read_bytes() != source_file(snapshot, name).read_bytes():
            raise ValueError(f"快照文件与源码不符：{name}")


def export_source(root: Path, target: Path) -> None:
    """仅复制清单内的 UTF-8 文本，在同级临时目录验证成功后交付新目录。开发者：Jan。"""
    if target.is_symlink() or target.exists():
        raise FileExistsError(f"目标已存在，请选择新目录：{target}")
    for parent in target.parents:
        if parent.is_symlink():
            raise ValueError(f"输出路径不能经过符号链接：{parent}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.source-', dir=target.parent) as temporary:
        staged = Path(temporary) / 'source'
        for name in PUBLIC_FILES:
            payload = source_file(root, name).read_bytes()
            if not payload or b'\x00' in payload:
                raise ValueError(f"拒绝空文件或二进制内容：{name}")
            payload.decode('utf-8')
            dst = staged / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with dst.open('xb') as stream:
                stream.write(payload)
        verify_export(root, staged)
        if target.is_symlink() or target.exists():
            raise FileExistsError(f"目标已存在：{target}")
        staged.rename(target)


def main() -> int:
    """默认仅列出清单；显式指定导出或核对目录，失败时非零退出。开发者：Jan。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--output', type=Path, help='创建全新公开源码目录')
    mode.add_argument('--verify', type=Path, help='在测试、初始化 Git 之前逐字节核对干净目录')
    args = parser.parse_args()
    try:
        if args.output:
            export_source(ROOT, args.output)
        elif args.verify:
            verify_export(ROOT, args.verify)
        else:
            for name in PUBLIC_FILES:
                source_file(ROOT, name)
                print(name)
            return 0
    except (OSError, ValueError) as error:
        parser.exit(1, f"公开源码检查失败：{error}\n")
    print(f"已核对 {len(PUBLIC_FILES)} 个文件：{args.output or args.verify}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
