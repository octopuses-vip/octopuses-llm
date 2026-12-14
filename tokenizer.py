"""确定性的字符级分词器，只依赖 Python 标准库。开发者：Jan。"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path


class CharTokenizer:
    """按 Unicode 码点编码，固定特殊 token 的顺序和文件格式。开发者：Jan。"""

    SPECIAL_TOKENS = ("<pad>", "<unk>", "<eos>", "<bos>")  # 保留 token 的次序同时决定其 ID，不能随普通字符排序。
    pad_token_id, unk_token_id, eos_token_id, bos_token_id = range(4)  # 固定 PAD=0、UNK=1、EOS=2、BOS=3；普通字符从 4 起编号。

    def __init__(self, characters: Iterable[str]) -> None:
        """按给定顺序构建字符与 ID 映射，拒绝重复或非法字符。开发者：Jan。"""
        self._characters = tuple(characters)  # 一次性保存输入顺序，后续校验、编号和保存都使用同一字符序列。
        if any(not isinstance(c, str) or len(c) != 1 or 0xD800 <= ord(c) <= 0xDFFF  # 短路检查类型和单码点长度，再排除代理码点。
               for c in self._characters):  # 逐个检查候选字符，遇到首个非法成员即停止并使构造失败。
            raise ValueError("词表成员必须是单个 Unicode 字符")  # 在生成映射前拒绝不合法的词表成员。
        if len(self._characters) != len(set(self._characters)):  # 重复字符会破坏字符与 ID 的一一对应关系。
            raise ValueError("词表包含重复字符")  # 不静默去重，以免后续字符 ID 偏移。
        self._tokens = self.SPECIAL_TOKENS + self._characters  # 序列下标就是 ID，供反向解码使用，保留 token 始终在最前面。
        self._char_to_id = dict(zip(self._characters, range(len(self.SPECIAL_TOKENS), len(self._tokens))))  # 正向映射使用相同顺序和保留区偏移，与反向索引保持一致。

    @property
    def vocab_size(self) -> int:
        """返回含特殊 token 的实际词表大小。开发者：Jan。"""
        return len(self._tokens)  # 包含四个保留 ID；字符不足时不会人为补足拟合上限。

    @classmethod
    def fit(cls, texts: Iterable[str], vocab_size: int = 4096) -> CharTokenizer:
        """从训练文本拟合上限为 vocab_size 的词表；同频按码点排序，不补空位。开发者：Jan。"""
        if vocab_size <= len(cls.SPECIAL_TOKENS):  # 扣除保留 token 后必须至少留下一个普通字符名额。
            raise ValueError("词表上限必须大于特殊 token 数量 4")  # 拒绝无法容纳普通字符的词表上限。
        # 调用者应仅传入训练集文本；本方法只统计给定迭代器，不判断数据属于哪个切分。
        counts = Counter()  # 累积训练文本中每个 Unicode 码点的出现次数。
        for text in texts:  # 逐篇消费输入，不读取或合并额外数据源。
            counts.update(text)  # 按原样字符计数，包括调用者提供的空白和换行。
        if not counts:  # 没有任何字符时无法选出普通字符词表。
            raise ValueError("训练集无字符，无法构建词表")  # 显式报错而不是产生只有保留 token 的词表。
        ordered = sorted(counts, key=lambda char: (-counts[char], char))  # 先按频次降序，同频按码点升序，消除输入遍历次序对 ID 的影响。
        return cls(ordered[:vocab_size - len(cls.SPECIAL_TOKENS)])  # 只截取普通字符配额，构造器按该顺序分配实际 ID。

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """编码原样文本，未知字符使用 UNK，可选添加首尾边界；不执行清洗。开发者：Jan。"""
        ids = [self.bos_token_id] if add_bos else []  # 仅在请求时以 BOS 开头，不将边界标记当作文本字符拆分。
        ids.extend(self._char_to_id.get(char, self.unk_token_id) for char in text)  # 逐码点查正向映射；缺字使用同一个 UNK ID，不扩词表。
        if add_eos:  # 末尾边界由独立开关控制，与是否添加 BOS 无关。
            ids.append(self.eos_token_id)  # EOS 排在原始文本全部字符之后。
        return ids  # 返回新建 ID 列表，文本内容与词表状态均未被修改。

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = True) -> str:
        """将合法 ID 还原为文本，默认隐藏 PAD/BOS/EOS 并以 � 显示 UNK。开发者：Jan。"""
        decoded = []  # 按输入 ID 的先后顺序收集输出片段。
        for token_id in ids:  # 流式读取 ID，不要求输入必须是列表。
            if type(token_id) is not int or not 0 <= token_id < self.vocab_size:  # 仅接收内置 int（排除 bool），并禁止负索引和越界索引。
                raise ValueError(f"无效 token ID：{token_id!r}")  # 在索引反向词表之前报告具体的非法值。
            if not skip_special_tokens or token_id >= len(self.SPECIAL_TOKENS):  # 普通字符始终输出；关闭跳过时保留 token 也按其标记文本输出。
                decoded.append(self._tokens[token_id])  # 与编码共享同一编号顺序，普通字符由 ID 唯一还原。
            elif token_id == self.unk_token_id:  # 开启跳过时仍为 UNK 留下可见占位，不能恢复其原始字符。
                decoded.append("\ufffd")  # 使用 Unicode 替换字符表示未知字符。
            # 开启跳过时，PAD/BOS/EOS 不匹配上述分支，因此不会进入输出片段。
        return "".join(decoded)  # 直接拼接片段，不插入空格或执行文本清洗。

    def save(self, path: str | Path) -> None:
        """按原有 ID 顺序写入 UTF-8 JSON，父目录须已存在。开发者：Jan。"""
        data = {  # 保存构造映射所需的信息，不另外序列化可能失配的正向字典。
            "type": "character",  # 标识字符级格式，供加载时校验。
            "version": 1,  # 固定格式版本，加载端不接受其他版本。
            "special_tokens": list(self.SPECIAL_TOKENS),  # 保留 token 次序参与 ID 定义，必须完整记录。
            "characters": list(self._characters),  # 按现有 ID 顺序保存普通字符，不能在写入时重新排序。
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # 原样保留非 ASCII 字符并补末尾换行；覆盖目标文件但不创建父目录。

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        """加载并校验版本、保留 ID 与字符表，保持保存时的映射。开发者：Jan。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))  # 仅从指定 JSON 恢复词表，不从其他文本重新拟合。
        if (not isinstance(data, dict) or data.get("type") != "character"  # 先确认对象和格式标识，短路避免在非字典上读取字段。
                or type(data.get("version")) is not int or data["version"] != 1  # 版本必须是整数 1，布尔值和其他版本都不接受。
                or data.get("special_tokens") != list(cls.SPECIAL_TOKENS)  # 连同次序一起校验保留 token，避免已有 ID 被重新解释。
                or not isinstance(data.get("characters"), list)):  # 普通字符必须以有序列表提供，成员合法性留给构造器检查。
            raise ValueError("不支持的字符词表格式、版本或特殊 token 顺序")  # 格式不兼容时拒绝加载，而非自动迁移或调整 ID。
        return cls(data["characters"])  # 沿用保存顺序并复用单字符、代理码点、重复项校验，重建一致的双向映射。
