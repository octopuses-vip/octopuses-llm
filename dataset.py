"""将已切分的文本构造为下一 token 训练样本和 PyTorch 批次。开发者：Jan。"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from tokenizer import CharTokenizer

IGNORE_INDEX = -100  # 填充位置的标签标记，损失端需使用相同的忽略索引排除这些目标。


def _read_texts(path: Path) -> Iterator[str]:
    """从处理后的 JSONL 逐行取出文本，结构错误携带文件与行号。开发者：Jan。"""
    with path.open(encoding="utf-8") as handle:  # 只打开调用者指定的切分文件，退出上下文时关闭句柄。
        for number, line in enumerate(handle, 1):  # 保留从 1 开始的物理行号，空行也参与报错定位。
            if not line.strip():  # 仅用去空白结果判断是否为空行，不改动后续解析的原文。
                continue  # 空行不生成训练文档。
            try:
                record = json.loads(line)  # 每个非空行独立解析为一条 JSON 记录。
                if not isinstance(record, dict) or not isinstance(record.get("text"), str):  # 先验对象类型，再要求 text 字段是字符串。
                    raise ValueError("需要含字符串 text 的 JSON 对象")  # 将字段缺失或类型错误归为结构错误。
            except ValueError as error:  # 同时捕获 JSON 解码错误和上述结构校验错误。
                raise ValueError(f"{path}:{number}: {error}") from error  # 补充文件、行号并保留原始异常链。
            yield record["text"]  # 原样交出文档正文；空白正文是否跳过由数据集构造器决定。


class CausalTextDataset(Dataset):
    """每篇文档独立编码和切块，相邻块重叠一个上下文 token。开发者：Jan。"""

    def __init__(self, texts: Iterable[str], tokenizer: CharTokenizer, block_size: int = 256) -> None:
        """为非空文档添加 BOS/EOS，预编码后记录每块起点，块长至少为 2。开发者：Jan。"""
        if block_size < 2:  # 一个窗口至少容纳上下文和其后目标，步长 block_size - 1 也必须为正。
            raise ValueError("block_size 至少为 2，才能预测下一个 token")  # 拒绝没有下一 token 预测位置的窗口长度。
        self.block_size = block_size  # 记录切片长度上限，末尾不足一块时不在这里补齐。
        self._documents: list[list[int]] = []  # 分别保存各篇文档的完整编码，禁止把文档尾首拼成训练对。
        self._windows: list[tuple[int, int]] = []  # 只保存文档索引与起点，不重复存储每个重叠窗口。
        for text in texts:  # 每篇文档独立编码、独立计算窗口起点。
            if not text.strip():  # 跳过空串和纯空白文档，但不清洗非空文档的实际内容。
                continue  # 被跳过的文档不占文档索引，也不产生窗口。
            ids = tokenizer.encode(text, add_bos=True, add_eos=True)  # 使用既有映射，在每篇文档首尾各加一次边界，不在窗口间重复添加。
            doc_index = len(self._documents)  # 追加前的长度就是当前文档将占用的索引。
            self._documents.append(ids)  # 先保存编码，使所有新增窗口都能引用同一篇文档。
            # 起点严格小于 len(ids) - 1，保证尾窗至少含两个 token，不产生只有 EOS 的窗口。
            # 步长比块长少 1，后一窗复用前一窗的末 token 作上下文；相邻预测对不重复，也不跨文档。
            self._windows.extend((doc_index, start) for start in range(0, len(ids) - 1, block_size - 1))  # 登记当前文档的全部窗口，包括末尾短窗。

    @classmethod
    def from_jsonl(
        cls, path: str | Path, tokenizer: CharTokenizer, block_size: int = 256
    ) -> CausalTextDataset:
        """使用提供的词表读取某个切分，不重新拟合词表或跨文件读取。开发者：Jan。"""
        return cls(_read_texts(Path(path)), tokenizer, block_size)  # 调用者应为各切分传入同一个训练集词表；这里只消费指定文件，缺字仍映射到 UNK。

    def __len__(self) -> int:
        """返回包含至少一个有效预测目标的窗口数量。开发者：Jan。"""
        return len(self._windows)  # 样本数按窗口而不是按文档计，每个窗口至少贡献一个下一 token 目标。

    def __getitem__(self, index: int) -> list[int]:
        """返回一个文档窗口的未填充 token ID，不预移位标签。开发者：Jan。"""
        doc_index, start = self._windows[index]  # 先定位所属文档与文档内起点，不把索引解释为全局 token 偏移。
        return self._documents[doc_index][start:start + self.block_size]  # 右端不包含，切片自动停在文档末尾；返回独立列表且不补 PAD。


@dataclass(frozen=True)
class CausalBatch:
    """保存 CPU 张量 [批量, 时间] 和移位后的有效目标数。开发者：Jan。"""

    input_ids: torch.Tensor  # 右侧补 PAD 后的输入 ID，时间维长度为批内最长窗口长度。
    labels: torch.Tensor  # 与输入同位置对齐的标签，仅将 PAD 改成忽略索引；此处尚未做下一 token 移位。
    attention_mask: torch.Tensor  # 二维有效位置标记：真实 token 为 1、PAD 为 0，不是因果三角掩码本身。
    num_targets: int  # 按每窗原长减 1 求和，统计移位后可用目标，包含 EOS、不含首个上下文 token 和 PAD。


def collate_batch(windows: Sequence[Sequence[int]]) -> CausalBatch:
    """将未填充窗口右补至批内最大长度，PAD 标签设为 -100，mask 的 1 表示保留。开发者：Jan。"""
    if not windows or any(len(ids) < 2 for ids in windows):  # 禁止空批次及不能形成上下文/目标对的短窗。
        raise ValueError("批次不能为空，且每个窗口至少需要两个 token")  # 在求最大长度和统计目标之前拒绝无效输入。
    pad = CharTokenizer.pad_token_id  # 与分词器共享固定的 PAD ID，不另行分配填充值。
    if any(pad in ids for ids in windows):  # 原窗口不得自带 PAD，否则原长与有效长度的对应关系会被破坏。
        raise ValueError("请传入尚未填充的窗口")  # 避免重复填充或将原有 PAD 误计为有效预测目标。
    length = max(map(len, windows))  # 仅补到本批最长窗口，不无条件补到数据集的 block_size。
    rows = [list(ids) + [pad] * (length - len(ids)) for ids in windows]  # 为每行复制内容并在右侧补差额，不修改调用者传入的窗口。
    input_ids = torch.tensor(rows, dtype=torch.long)  # 构造整型输入张量，不指定设备迁移。
    mask = input_ids.ne(pad)  # 对全部非 PAD 位置置真，包括 BOS、EOS 和 UNK。
    # 下一 token 损失需将预测的 [:, :-1] 对齐 labels[:, 1:]；本函数不执行该移位，避免重复移位。
    labels = input_ids.masked_fill(~mask, IGNORE_INDEX)  # 新建标签张量并忽略右侧 PAD；输入 ID 保持不变，EOS 标签仍有效。
    num_targets = sum(len(ids) - 1 for ids in windows)  # 每窗首 token 只作上下文，后续真实 token 各计一个目标，不计填充位置。
    return CausalBatch(input_ids, labels, mask.long(), num_targets)  # 将布尔 mask 转成 0/1 整型，与输入、未移位标签及目标总数一起交出。
