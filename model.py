"""使用纯 PyTorch 从零实现的 decoder-only Transformer 模型骨架。

架构包含前置 RMSNorm、RoPE、分组查询注意力、SwiGLU 前馈网络及可选权重共享。
构造时仅随机初始化，不执行训练；外部权重注入及保存加载均通过显式方法完成。

开发者：Jan
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import SkeletonConfig


class RMSNorm(nn.Module):
    """沿最后一维执行均方根归一化，并使用可学习权重缩放。开发者：Jan。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        """创建均方根归一化层的缩放参数和数值稳定项。

        参数：
            dim：输入最后一维的长度，也是缩放向量长度。
            eps：加到均方值上的稳定项，用于避免除零。

        开发者：Jan
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))  # 每个特征学习一个缩放系数，初始为 1。
        self.eps = eps  # 保存均方值分母中的稳定项。

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """用 float32 计算均方根，转回输入精度后乘以可学习权重。

        参数：
            x：最后一维与归一化维度一致的输入张量。

        返回：
            与输入形状相同的归一化并缩放后的张量。

        开发者：Jan
        """
        dtype = x.dtype  # 记录输入精度，归一化后恢复。
        x = x.float()  # 用 float32 计算平方与均值，降低低精度累积误差。
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)  # 沿特征维求均方根倒数；保留末维以广播。
        return x.to(dtype) * self.weight  # 恢复输入精度后逐特征缩放，形状不变。


def build_rope_cache(config: SkeletonConfig) -> tuple[torch.Tensor, torch.Tensor]:
    """预计算所有支持位置的 RoPE 余弦表和正弦表。

    参数：
        config：提供 head_dim、最大位置数及 rope_theta 的模型配置。
            此实现要求 head_dim 为偶数，以便将特征分为两半旋转。

    返回：
        (cos, sin) 元组，每张表形状为 [max_position_embeddings, head_dim]。

    开发者：Jan
    """
    dim = config.head_dim  # 旋转作用于每个注意力头内部的特征维。
    inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2).float() / dim))  # 偶数维度对应的逆频率，共 dim/2 项。
    t = torch.arange(config.max_position_embeddings).float()  # 枚举从 0 开始的绝对位置。
    freqs = torch.outer(t, inv_freq)  # 位置乘逆频率，得到 [最大长度, dim/2] 的旋转角。
    emb = torch.cat([freqs, freqs], dim=-1)  # 两半使用相同频率，扩为 [最大长度, dim]。
    return emb.cos(), emb.sin()  # 预计算两张表，前向时按当前绝对位置切片。


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """沿最后一维将特征分成两半，并按 [-后半, 前半] 的顺序拼接。

    参数：
        x：待旋转的特征张量；用于 RoPE 时最后一维应为偶数。

    返回：
        旋转后的张量，形状与输入一致。

    开发者：Jan
    """
    x1, x2 = x.chunk(2, dim=-1)  # 将每个头的特征等分为前、后两半。
    return torch.cat([-x2, x1], dim=-1)  # 对成对特征执行四分之一周旋转，末维长度不变。


def apply_rope(q, k, cos, sin):
    """将旋转位置编码应用于查询和键，并支持对批次及注意力头广播。

    参数：
        q：形状为 [batch, query_heads, time, head_dim] 的查询张量。
        k：形状为 [batch, kv_heads, time, head_dim] 的键张量。
        cos：当前 time 个位置的余弦表；二维 [time, head_dim] 会扩为四维。
        sin：与 cos 形状一致的正弦表。

    返回：
        旋转后的 (q, k) 元组，两者各自的形状保持不变。

    开发者：Jan
    """
    if cos.dim() == 2:  # 二维位置表缺少批次、头维，需要添加广播轴。
        cos = cos.unsqueeze(0).unsqueeze(0)  # [T,D] → [1,1,T,D]，兼容不同查询头数。
        sin = sin.unsqueeze(0).unsqueeze(0)  # 正弦表同样扩维，兼容不同 KV 头数。
    q = q * cos + rotate_half(q) * sin  # 对查询注入当前位置旋转，保持 [B,Hq,T,D]。
    k = k * cos + rotate_half(k) * sin  # 对键使用相同位置旋转，保持 [B,Hkv,T,D]。
    return q, k  # 值张量不参与 RoPE。


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """沿注意力头维度重复键或值，使 KV 头数量匹配查询头数量。

    参数：
        x：形状为 [batch, kv_heads, time, head_dim] 的键或值张量。
        n_rep：每个 KV 头的重复次数，应为正整数。

    返回：
        形状为 [batch, kv_heads * n_rep, time, head_dim] 的张量；
        当 n_rep 为 1 时直接返回原张量。

    开发者：Jan
    """
    if n_rep == 1:  # KV 头与查询头一一对应时无需展开。
        return x  # 直接复用原张量。
    b, n_kv, t, d = x.shape  # 分别取得批量、KV 头数、时间长度和单头维度。
    x = x[:, :, None, :, :].expand(b, n_kv, n_rep, t, d)  # 插入分组轴，使每个 KV 头被同组查询头共享。
    return x.reshape(b, n_kv * n_rep, t, d)  # 合并头与分组轴，变为 [B,Hq,T,D] 供注意力使用。


class Attention(nn.Module):
    """结合 RoPE、分组查询与可选 KV 缓存的注意力层。开发者：Jan。"""

    def __init__(self, config: SkeletonConfig):
        """根据配置创建无偏置的查询、键、值和输出投影。

        参数：
            config：提供隐藏维度、查询头数、KV 头数、分组数及 dropout 的配置。

        开发者：Jan
        """
        super().__init__()
        self.n_heads = config.num_attention_heads  # 查询头数量 Hq。
        self.n_kv = config.num_key_value_heads  # 共享键和值的头数量 Hkv。
        self.n_rep = config.num_key_value_groups  # 每个 KV 头供 Hq/Hkv 个查询头使用。
        self.head_dim = config.head_dim  # 单头维度 D = hidden_size/Hq。
        self.dropout = config.attention_dropout  # 训练态注意力概率的丢弃率。

        self.q_proj = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=False)  # 将隐藏状态投影为全部查询头。
        self.k_proj = nn.Linear(config.hidden_size, self.n_kv * self.head_dim, bias=False)  # 仅生成 Hkv 个键头，减少参数及缓存。
        self.v_proj = nn.Linear(config.hidden_size, self.n_kv * self.head_dim, bias=False)  # 值头数量与键头一致。
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=False)  # 拼接查询头输出后映射回隐藏维。

    def forward(self, x, cos, sin, mask=None, past_kv=None, use_cache=False):
        """计算分组查询注意力，必要时拼接历史键值并返回更新后的缓存。

        参数：
            x：形状为 [batch, time, hidden_size] 的当前输入。
            cos：当前输入位置对应的 RoPE 余弦表。
            sin：当前输入位置对应的 RoPE 正弦表。
            mask：可广播到 [batch, query_heads, time, total_time] 的注意力掩码；
                因果约束由调用方提供，本层不会额外启用内置因果掩码。
            past_kv：可选历史 (k, v)，形状均为 [batch, kv_heads, past_time, head_dim]。
            use_cache：是否返回拼接后且未重复 KV 头的键值缓存。

        返回：
            (output, present) 元组；output 与 x 形状一致，present 为新的 (k, v)
            或 None。total_time 为 past_time 与当前 time 之和。

        开发者：Jan
        """
        b, t, _ = x.shape  # t 只包含本轮输入，不含历史缓存长度。
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)  # [B,T,Hq·D] → [B,Hq,T,D]。
        k = self.k_proj(x).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)  # 当前键为 [B,Hkv,T,D]。
        v = self.v_proj(x).view(b, t, self.n_kv, self.head_dim).transpose(1, 2)  # 当前值为 [B,Hkv,T,D]。

        if past_kv is not None:  # 增量解码时保留历史键值，避免重复投影历史输入。
            pk, pv = past_kv  # 历史键已带 RoPE，历史值未经旋转。
            q, k = apply_rope(q, k, cos, sin)  # 只旋转当前 t 个位置，不能再次旋转历史键。
            k = torch.cat([pk, k], dim=2)  # 沿时间轴拼成 [B,Hkv,历史长度+T,D]。
            v = torch.cat([pv, v], dim=2)  # 值的时间顺序必须与拼接后的键一致。
        else:  # 首轮没有历史，位置表覆盖本轮全部输入。
            q, k = apply_rope(q, k, cos, sin)  # 全量输入的查询、键各旋转一次。

        present = (k.clone(), v.clone()) if use_cache else None  # 在重复头之前保存紧凑的 Hkv 头缓存；clone 不分离梯度。
        k = repeat_kv(k, self.n_rep)  # 将同一个键头展开给对应组内的查询头。
        v = repeat_kv(v, self.n_rep)  # 值按相同分组展开，匹配 Hq 个注意力输出。

        # 计算 softmax(QKᵀ/√D + mask)V；注意力权重为 [B,Hq,T,总长度]，加权输出为 [B,Hq,T,D]。
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,  # 使用调用方结合缓存绝对位置构造的加性掩码。
            dropout_p=self.dropout if self.training else 0.0,  # 评估态显式关闭注意力 dropout。
            is_causal=False,  # 因果约束已由 mask 提供，避免重复或错位遮挡缓存。
        )
        out = out.transpose(1, 2).contiguous().view(b, t, -1)  # [B,Hq,T,D] → [B,T,Hq·D]，合并前先保证内存连续。
        return self.o_proj(out), present  # 返回 [B,T,hidden_size] 及可选紧凑 KV 缓存。


class MLP(nn.Module):
    """使用 SiLU 门控和逐元素乘法的 SwiGLU 前馈网络。开发者：Jan。"""

    def __init__(self, config: SkeletonConfig):
        """创建门控、升维和降维三个无偏置线性投影。

        参数：
            config：提供 hidden_size 和 intermediate_size 的模型配置。

        开发者：Jan
        """
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)  # 门控支路升至中间维度。
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)  # 内容支路使用相同中间维度以便逐元素相乘。
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)  # 将门控后的特征降回隐藏维。

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """将门控分支与升维分支相乘，再投影回隐藏维度。

        参数：
            x：最后一维为 hidden_size 的输入张量。

        返回：
            与 x 形状一致的前馈网络输出。

        开发者：Jan
        """
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))  # SwiGLU = down(SiLU(gate(x)) ⊙ up(x))，保持输入形状。


class DecoderLayer(nn.Module):
    """由前置归一化、注意力、前馈网络及残差连接组成的解码层。开发者：Jan。"""

    def __init__(self, config: SkeletonConfig):
        """创建注意力和前馈子层，以及各自的前置 RMSNorm。

        参数：
            config：当前解码层使用的模型架构配置。

        开发者：Jan
        """
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)  # 注意力之前执行 pre-norm。
        self.self_attn = Attention(config)  # 负责位置编码、分组注意力及本层缓存。
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)  # 前馈之前使用独立的归一化参数。
        self.mlp = MLP(config)  # 对每个位置独立执行门控前馈计算。

    def forward(self, x, cos, sin, mask=None, past_kv=None, use_cache=False):
        """依次执行注意力和前馈计算，并在两个子层输出处添加残差。

        参数：
            x：形状为 [batch, time, hidden_size] 的当前隐藏状态。
            cos：当前输入位置对应的 RoPE 余弦表。
            sin：当前输入位置对应的 RoPE 正弦表。
            mask：传递给注意力子层的因果及可选填充掩码。
            past_kv：本层的历史 (k, v) 缓存，没有缓存时为 None。
            use_cache：是否返回本层更新后的键值缓存。

        返回：
            (hidden_states, present) 元组；隐藏状态形状与 x 一致，present
            为本层的新缓存，未启用缓存时为 None。

        开发者：Jan
        """
        h = self.input_layernorm(x)  # 归一化分支输入，原始 x 留作第一条残差。
        attn_out, present = self.self_attn(h, cos, sin, mask, past_kv, use_cache)  # 计算注意力输出和本层更新后的缓存。
        x = x + attn_out  # 第一条残差连接，[B,T,hidden_size] 逐元素相加。
        x = x + self.mlp(self.post_attention_layernorm(x))  # 对更新后的 x 做前馈 pre-norm，再加第二条残差。
        return x, present  # 隐藏状态交给下一层，缓存交给调用方保存。


class SkeletonModel(nn.Module):
    """包含 token 嵌入、多层解码器和语言模型输出头的完整模型。开发者：Jan。"""

    def __init__(self, config: SkeletonConfig):
        """按配置组装模型、注册非持久化 RoPE 缓冲区并随机初始化权重。

        参数：
            config：模型架构配置；tie_word_embeddings 为 True 时，共享
                token 嵌入和输出头权重。此构造过程不加载预训练权重或执行训练。

        开发者：Jan
        """
        super().__init__()
        self.config = config  # 保存架构及特殊 token ID，供前向边界检查和导出使用。
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)  # 将 [B,T] ID 映射为 [B,T,H]。
        self.layers = nn.ModuleList([DecoderLayer(config) for _ in range(config.num_hidden_layers)])  # 注册有序解码层，使参数参与迁移和保存。
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)  # 输出头之前的最终归一化。
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)  # 将隐藏状态映射为每个词表项的分数。
        if config.tie_word_embeddings:  # 配置允许时共用输入与输出的词表权重。
            self.lm_head.weight = self.embed_tokens.weight  # 共享同一 Parameter，而非复制数值。
        cos, sin = build_rope_cache(config)  # 根据单头维度和最大位置数创建 RoPE 表。
        self.register_buffer("rope_cos", cos, persistent=False)  # 随模型迁移设备，但不写入 state_dict。
        self.register_buffer("rope_sin", sin, persistent=False)  # 正弦表同样在重新构造模型时重建。
        self.apply(self._init_weights)  # 遍历模块初始化；共享权重会受其所在模块的初始化调用影响。

    def _init_weights(self, module):
        """初始化线性层和嵌入层权重，并将嵌入层的填充位置权重清零。

        参数：
            module：由 Module.apply 遍历传入的子模块；其他类型保持不变。

        返回：
            无；符合类型的权重原地采用均值 0、标准差 0.02 的正态分布初始化。

        开发者：Jan
        """
        if isinstance(module, nn.Linear):  # 线性投影按统一的小方差正态分布初始化。
            nn.init.normal_(module.weight, mean=0.0, std=0.02)  # 原地写入权重，共享参数的其他引用也会看到变化。
        elif isinstance(module, nn.Embedding):  # 嵌入表单独处理填充行。
            nn.init.normal_(module.weight, mean=0.0, std=0.02)  # 初始化全部词表行。
            if module.padding_idx is not None:  # 只有定义了 PAD 索引才执行清零。
                with torch.no_grad():  # 初始化赋值不记录到自动微分图。
                    module.weight[module.padding_idx].zero_()  # 此次嵌入初始化清零 PAD 行；后续共享线性层初始化仍可覆盖它。

    @property
    def device(self) -> torch.device:
        """返回 token 嵌入权重所在设备，作为模型当前设备的标识。

        返回：
            嵌入权重对应的 torch.device。

        开发者：Jan
        """
        return self.embed_tokens.weight.device  # 用输入嵌入的设备确定输入张量应放置的位置。

    def num_parameters(self, only_trainable: bool = False) -> int:
        """统计模型参数元素总数，可仅统计允许求梯度的参数。

        参数：
            only_trainable：为 True 时仅统计 requires_grad 为 True 的参数。

        返回：
            参数元素总数；共享参数遵循 Module.parameters 的去重行为。

        开发者：Jan
        """
        # 默认遍历所有去重参数；按需过滤掉 requires_grad=False 的冻结参数。
        params = self.parameters() if not only_trainable else \
            (p for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in params)  # 累加元素数，而不是张量数量。

    def _build_mask(self, t, cache_len, attention_mask, device):
        """构建考虑历史缓存长度的加性因果掩码，并叠加可选填充掩码。

        参数：
            t：当前输入序列长度。
            cache_len：历史 KV 缓存长度。
            attention_mask：可选的二维掩码，0 表示屏蔽，非 0 表示保留；形状为
                [batch, cache_len + t] 或 [batch, t]。后一种情况下默认保留历史位置。
            device：生成掩码所用的设备。

        返回：
            float32 加性掩码，允许位置为 0，屏蔽位置为负无穷；无填充掩码时
            形状为 [1, 1, t, cache_len + t]，否则为 [batch, 1, t, cache_len + t]。

        开发者：Jan
        """
        seq = cache_len + t  # 键长度包含历史缓存和当前输入。
        q_pos = torch.arange(cache_len, seq, device=device)  # 查询使用从缓存末尾开始的绝对位置，共 t 项。
        k_pos = torch.arange(seq, device=device)  # 键从位置 0 覆盖到当前输入末尾。
        causal = k_pos[None, :] <= q_pos[:, None]  # [t,seq]：每个查询只能看到不晚于自己的键。
        mask = torch.zeros(t, seq, device=device, dtype=torch.float32)  # 可见位置加 0，不改变注意力分数。
        mask = mask.masked_fill(~causal, float("-inf"))  # 未来位置加负无穷，使其 softmax 权重为 0。
        mask = mask[None, None, :, :]  # [1,1,t,seq]，沿批次和注意力头广播。
        if attention_mask is not None:  # 可选叠加 PAD 键屏蔽；不单独屏蔽查询行。
            am = attention_mask.to(device)  # 将外部掩码移到注意力计算设备。
            if am.size(1) == t and cache_len > 0:  # 只给当前输入掩码时，为历史键补全可见标记。
                ones = torch.ones(am.size(0), cache_len, device=device, dtype=am.dtype)  # 默认历史缓存没有需屏蔽的 PAD。
                am = torch.cat([ones, am], dim=1)  # [B,t] → [B,seq]；完整掩码则无需补前缀。
            key_mask = torch.zeros_like(am, dtype=torch.float32).masked_fill(am == 0, float("-inf"))  # 0 标记转换为负无穷，其余转换为 0。
            mask = mask + key_mask[:, None, None, :]  # [B,1,t,seq]，同一键屏蔽应用于全部查询及头。
        return mask  # 统一返回加性掩码，供 SDPA 直接加到注意力分数。

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False):
        """执行嵌入、解码器和输出投影，返回各位置的词表 logits 及可选缓存。

        参数：
            input_ids：形状为 [batch, time] 的当前 token ID 张量。
            attention_mask：可选填充掩码；可覆盖完整键序列或仅覆盖当前输入，
                0 表示屏蔽，其余位置保留，具体规则见 _build_mask。
            past_key_values：逐层历史 (k, v) 缓存的序列；首次计算时为 None。
            use_cache：是否收集并返回逐层更新后的缓存。

        返回：
            (logits, past_key_values) 元组；logits 形状为 [batch, time, vocab_size]，
            第二项在启用缓存时为逐层缓存元组，否则为 None。

        异常：
            ValueError：历史与当前输入总长度超过 max_position_embeddings 时抛出。

        开发者：Jan
        """
        b, t = input_ids.shape  # 输入只包含本轮的 B 条序列、每条 t 个 token。
        cache_len = past_key_values[0][0].size(2) if past_key_values else 0  # 从首层键的时间轴取得历史长度，约定各层等长。
        total = cache_len + t  # RoPE 和因果掩码均按包含历史的总长度定位。
        if total > self.config.max_position_embeddings:  # 防止位置表越界，不在模型内部截断上下文。
            raise ValueError(f"sequence length {total} exceeds {self.config.max_position_embeddings}")  # 明确拒绝超过配置的位置预算。

        cos = self.rope_cos[cache_len:total]  # 仅取本轮查询和新键的 t 个绝对位置。
        sin = self.rope_sin[cache_len:total]  # 正弦与余弦切片必须使用相同偏移。
        mask = self._build_mask(t, cache_len, attention_mask, input_ids.device)  # 一次构建所有层共享的因果及 PAD 掩码。

        h = self.embed_tokens(input_ids)  # ID 查表得到 [B,t,hidden_size] 隐藏状态。
        presents = []  # 按层顺序收集本轮缓存，不修改调用方传入的缓存容器。
        for i, layer in enumerate(self.layers):  # 隐藏状态依次通过全部解码层。
            past = past_key_values[i] if past_key_values else None  # 每层只读取自己的历史键值。
            h, present = layer(h, cos, sin, mask, past, use_cache)  # 层内更新隐藏状态并计算新的紧凑缓存。
            if use_cache:  # 未请求缓存时不保留逐层结果。
                presents.append(present)  # 顺序与解码层一一对应，供下一轮复用。
        h = self.norm(h)  # 输出投影前沿隐藏维执行最终归一化。
        logits = self.lm_head(h)  # [B,t,H] → [B,t,vocab_size]；这里不做 softmax 或损失移位。
        return logits, (tuple(presents) if use_cache else None)  # 统一返回分数与可选缓存元组。

    @classmethod
    def from_config(cls, config: SkeletonConfig) -> "SkeletonModel":
        """根据配置创建随机初始化的模型，不加载任何已有权重。

        参数：
            config：用于构造模型的架构配置。

        返回：
            使用给定配置构造的新模型实例。

        开发者：Jan
        """
        return cls(config)  # 复用构造器随机初始化，未读取任何训练权重。

    def load_state_dict_compat(self, state_dict: dict, strict: bool = False):
        """加载外部权重，并在权重共享时兼容缺失的 lm_head.weight。

        参数：
            state_dict：架构匹配的权重字典；启用权重共享且缺少输出头权重时，
                复制字典并用 embed_tokens.weight 补充，不改动传入字典的键。
            strict：是否严格检查状态字典键；张量形状不匹配仍会引发加载错误。

        返回：
            load_state_dict 的结果，包含 missing_keys 和 unexpected_keys。
            本项目 save_pretrained 生成的完整权重可直接严格加载，无需此兼容入口。

        开发者：Jan
        """
        if self.config.tie_word_embeddings and "lm_head.weight" not in state_dict:  # 仅在绑权且外部权重缺少输出头键时补齐。
            state_dict = dict(state_dict)  # 浅复制键映射，避免给调用方字典新增键。
            state_dict["lm_head.weight"] = state_dict["embed_tokens.weight"]  # 用同一嵌入权重张量补全输出头项。
        return self.load_state_dict(state_dict, strict=strict)  # 按指定严格程度检查键，形状不匹配仍会报错。

    def save_pretrained(self, directory: str):
        """保存模型配置和完整状态字典，目标目录不存在时自动创建。

        参数：
            directory：保存目录；配置写入 config.json，权重写入 model.pt，
                同名文件会被覆盖，不保存优化器或训练进度。

        返回：
            无；RoPE 缓冲区不写入状态字典，重新构造模型时会再次生成。

        开发者：Jan
        """
        import os
        os.makedirs(directory, exist_ok=True)  # 创建导出目录；已有目录可复用。
        self.config.save(os.path.join(directory, "config.json"))  # 保存重建架构需要的配置字段。
        torch.save(self.state_dict(), os.path.join(directory, "model.pt"))  # 保存参数和持久化缓冲区，不含非持久化 RoPE 表或优化器状态。

    @classmethod
    def from_pretrained(cls, directory: str, map_location="cpu") -> "SkeletonModel":
        """从本项目格式的配置与权重文件恢复模型，并严格检查状态字典。

        参数：
            directory：包含 config.json 和可信 model.pt 文件的目录。
            map_location：传给 torch.load 的权重存储映射参数；不等同于
                对新模型调用 to()，不会自行迁移模型参数所在设备。

        返回：
            已载入权重的新模型实例；函数不切换为评估模式，推理前应自行 eval()。

        异常：
            文件读取、配置解析或状态字典加载失败时，相应异常直接向上传递。

        开发者：Jan
        """
        import os
        config = SkeletonConfig.load(os.path.join(directory, "config.json"))  # 先恢复架构尺寸、绑权关系及特殊 ID。
        model = cls(config)  # 新建模型并重建 RoPE 表，随后用保存权重覆盖随机值。
        state = torch.load(os.path.join(directory, "model.pt"), map_location=map_location)  # 映射载入张量的存储设备，不等同于迁移 model。
        model.load_state_dict(state, strict=True)  # 要求权重键完整且张量形状匹配当前架构。
        return model  # 保持构造器的训练模式，由推理调用方显式切换 eval。
