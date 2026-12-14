"""公开源码边界与快照一致性测试。开发者：Jan。"""

import re
import tempfile
import unittest
from pathlib import Path

from export_source import PUBLIC_FILES, ROOT, export_source, verify_export


class ExportSourceTests(unittest.TestCase):
    """所有负例均在临时副本内创建，不改动真实源码。开发者：Jan。"""

    def setUp(self) -> None:
        """只复制已列明的公开源码，作为每个测试的独立工作区。开发者：Jan。"""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name).resolve()
        self.root = base / 'root'
        self.target = base / 'snapshot'
        export_source(ROOT, self.root)

    def test_only_reviewed_files(self) -> None:
        """模拟未审核的配置和实验文件；它们不应进入快照。开发者：Jan。"""
        for name in ('notes.md', 'scratch.py', 'configs/local.json', 'tests/notes.py', '.env', 'demo.pt'):
            (self.root / name).write_text('local', encoding='utf-8')
        export_source(self.root, self.target)
        verify_export(self.root, self.target)
        files = {file.relative_to(self.target).as_posix() for file in self.target.rglob('*') if file.is_file()}
        self.assertEqual(files, set(PUBLIC_FILES))
        self.assertIn('LICENSE', files)
        self.assertEqual(len(files), len(PUBLIC_FILES))
        with self.assertRaises(FileExistsError):
            export_source(self.root, self.target)

    def test_document_links_resolve_in_snapshot(self) -> None:
        """在仅有公开文件的副本中核对相对链接，避免文档依赖未发布的报告。开发者：Jan。"""
        for name in PUBLIC_FILES:
            if not name.endswith('.md'):
                continue
            page = self.root / name
            text = page.read_text(encoding='utf-8')
            for link in re.findall(r'\]\(([^)]+)\)', text):
                path = link.partition('#')[0]
                if path and '://' not in path:
                    target = (page.parent / path).resolve()
                    with self.subTest(page=name, link=link):
                        self.assertTrue(target.is_relative_to(self.root) and target.exists())

    def test_missing_source_and_link_fail_closed(self) -> None:
        """缺少许可文件或源目录被换为链接时，不留下可误发的半成品。开发者：Jan。"""
        license_file = self.root / 'LICENSE'
        original = license_file.read_bytes()
        license_file.unlink()
        with self.assertRaises(ValueError):
            export_source(self.root, self.target)
        self.assertFalse(self.target.exists())
        license_file.write_bytes(original)
        docs = self.root / 'docs'
        hidden = docs.rename(self.root / 'elsewhere')
        try:
            docs.symlink_to(hidden, target_is_directory=True)
        except OSError as error:
            self.skipTest(f'系统不支持创建链接：{error}')
        with self.assertRaises(ValueError):
            export_source(self.root, self.target)
        self.assertFalse(self.target.exists())

    def test_reject_modified_or_extra_items(self) -> None:
        """快照被改写或混入隐藏文件时，重新核对必须失败。开发者：Jan。"""
        export_source(self.root, self.target)
        extra = self.target / '.extra'
        extra.write_text('local', encoding='utf-8')
        with self.assertRaises(ValueError):
            verify_export(self.root, self.target)
        extra.unlink()
        (self.target / 'README.md').write_text('changed', encoding='utf-8')
        with self.assertRaises(ValueError):
            verify_export(self.root, self.target)
