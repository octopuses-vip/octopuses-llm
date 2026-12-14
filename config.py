"""自研大语言模型骨架的架构配置与 JSON 序列化工具。

模型参数规模由配置字段决定，可通过调整字段缩放架构；构造配置本身不执行训练。
预设只描述架构尺寸，不包含已经训练的权重。

开发者：Jan
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class SkeletonConfig:
    """保存架构超参数，并在初始化时派生注意力头维度和 KV 分组数。开发者：Jan。"""

    vocab_size: int = 32000  # 词表大小，规定可表示的 token ID 范围及词表维度。
    hidden_size: int = 512  # 隐藏维度，必须能够被查询头数整除。
    num_hidden_layers: int = 8  # 模型堆叠的隐藏层数量。
    num_attention_heads: int = 8  # 查询头数，也是计算单头维度时的除数。
    num_key_value_heads: int = 2          # GQA 的 KV 头数，不能超过查询头数，且必须整除查询头数。
    intermediate_size: int = 1376         # SwiGLU 前馈网络的中间维度。
    max_position_embeddings: int = 2048  # 配置支持的位置长度上限。
    rope_theta: float = 10000.0  # 旋转位置编码的频率基数。
    rms_norm_eps: float = 1e-6  # RMS 归一化使用的数值稳定项。
    attention_dropout: float = 0.0  # 注意力的 dropout 概率配置。
    tie_word_embeddings: bool = True  # 是否共享词嵌入与输出投影权重的配置开关。
    pad_token_id: int = 0  # 填充 token 的 ID。
    eos_token_id: int = 2  # 序列结束 token 的 ID。
    arch_name: str = "SkeletonForCausalLM"  # 序列化时保留的架构名称。

    def __post_init__(self) -> None:
        """检查注意力头的数量关系，并计算分组数与单头维度。

        异常：
            ValueError：KV 头数超过查询头数、查询头数不能被 KV 头数整除，
                或隐藏维度不能被查询头数整除时抛出。

        开发者：Jan
        """
        if self.num_key_value_heads > self.num_attention_heads:  # 先限制 KV 头数不能多于查询头数。
            raise ValueError("num_key_value_heads must be <= num_attention_heads")  # 拒绝超出分组关系的配置。
        if self.num_attention_heads % self.num_key_value_heads != 0:  # 要求各 KV 头分到相同数量的查询头；此处不另做正数校验。
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")  # 拒绝不能均分查询头的配置。
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads  # 每个 KV 头对应的查询头数，为动态派生属性。
        self.head_dim = self.hidden_size // self.num_attention_heads  # 用整数除法先计算单个查询头的维度。
        if self.head_dim * self.num_attention_heads != self.hidden_size:  # 乘回总维度，检查整数除法是否丢失余数。
            raise ValueError("hidden_size must be divisible by num_attention_heads")  # 隐藏维度不能完整拆分为各头时拒绝配置。

    def to_dict(self) -> dict:
        """将配置转换为仅包含数据类声明字段的字典，不包含动态派生属性。

        返回：
            可用于 JSON 序列化或重新构造配置的字段字典。

        开发者：Jan
        """
        data = asdict(self)  # 仅提取数据类声明字段，动态计算的分组数和单头维度本来就不在其中。
        data.pop("num_key_value_groups", None)  # 兼容性移除分组数字段；键不存在时不报错。
        return data  # 返回配置字段，不序列化动态派生属性。

    @classmethod
    def from_dict(cls, data: dict) -> "SkeletonConfig":
        """从字典创建配置，忽略未声明字段，缺省字段使用数据类默认值。

        参数：
            data：包含架构超参数的字典。

        返回：
            完成初始化检查及派生属性计算的配置实例。

        开发者：Jan
        """
        allowed = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}  # 只接受已声明字段，忽略额外键。
        return cls(**allowed)  # 缺省项沿用默认值，构造时重新执行头数约束检查和派生计算。

    def save(self, path: str) -> None:
        """将配置写入 UTF-8 JSON 文件，覆盖目标文件但不创建父目录。

        参数：
            path：目标 JSON 文件路径。

        返回：
            无；配置通过文件持久化。

        开发者：Jan
        """
        with open(path, "w", encoding="utf-8") as f:  # 覆盖写入指定文件，不负责创建父目录。
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)  # 保存声明字段，保留中文并使用两空格缩进。

    @classmethod
    def load(cls, path: str) -> "SkeletonConfig":
        """读取 JSON 配置文件，并通过 from_dict 重新构造配置。

        参数：
            path：待读取的 UTF-8 JSON 文件路径。

        返回：
            完成初始化检查的配置实例；文件读取、解析或配置错误会向上传递。

        开发者：Jan
        """
        with open(path, "r", encoding="utf-8") as f:  # 按 UTF-8 读取，文件读取错误直接向上传递。
            return cls.from_dict(json.load(f))  # 解析 JSON 后过滤字段，并重新构造、校验配置。


# 参考架构预设：仅用于展示尺寸，不包含任何训练后的权重。
PRESETS = {  # 这里只存字段字典，尚未实例化配置或执行约束检查。
    "tiny": dict(vocab_size=32000, hidden_size=256, num_hidden_layers=4,  # 小架构的词表、隐藏维度与层数。
                 num_attention_heads=4, num_key_value_heads=2,  # 每个 KV 头对应两个查询头，单头维度为 64。
                 intermediate_size=704, max_position_embeddings=1024),  # 小架构的前馈宽度和位置长度配置。
    "7b": dict(vocab_size=152064, hidden_size=4096, num_hidden_layers=32,  # 较大架构的尺寸配置，名称不是权重来源。
               num_attention_heads=32, num_key_value_heads=8,  # 每个 KV 头对应四个查询头，单头维度为 128。
               intermediate_size=11008, max_position_embeddings=131072),  # 较大架构的前馈宽度和位置长度配置。
}
