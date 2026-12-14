"""支持 KV 缓存与可配置采样策略的自回归生成工具。

开发者：Jan
"""

from __future__ import annotations

import torch

from model import SkeletonModel


@torch.no_grad()  # 生成过程不构建梯度图；评估模式仍由函数内部单独设置。
def generate(
    model: SkeletonModel,
    input_ids: torch.Tensor,
    max_new_tokens: int = 32,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    do_sample: bool = True,
    eos_token_id: int | None = None,
    *,
    suppress_token_ids: tuple[int, ...] = (),
    use_cache: bool = True,
) -> torch.Tensor:
    """利用 KV 缓存逐步生成 token，并将结果拼接到输入序列后。

    参数：
        model：用于前向计算的模型；函数会切换到评估模式且不恢复原模式。
        input_ids：形状为 [batch, prompt_len] 的输入 token ID 张量。
        max_new_tokens：最多生成的新 token 数。
        temperature：采样温度；小于等于 0 时按最大 logit 选择 token。
        top_k：采样时最多保留的高分候选数；小于等于 0 时不做此过滤。
        top_p：核采样阈值；仅在 0 < top_p < 1 时启用。
        do_sample：是否随机采样；为 False 时忽略采样参数并使用贪心选择。
        eos_token_id：可选结束标记；仅当同一步整个批次均生成该标记时停止，
            不会单独冻结已生成结束标记的样本。
        suppress_token_ids：解码时不可选择的 token ID，不影响提示或模型前向。
        use_cache：为 False 时每步重新计算完整前缀，用于设备兼容或数值对照。

    返回：
        形状为 [batch, prompt_len + 实际生成长度] 的 token ID 张量。
        启用缓存时，首步输入完整提示，后续仅输入最新 token；不记录梯度。

    开发者：Jan
    """
    model.eval()  # 切换到评估模式；返回时不恢复调用前的训练状态。
    ids = input_ids  # 起始序列沿用输入张量，之后通过拼接构造延长后的序列。
    past = None  # 首轮尚无 KV 缓存，需要将完整提示送入模型。
    vocab = model.config.vocab_size  # 使用模型词表大小校验待屏蔽的 token ID。
    if (any(not 0 <= token_id < vocab for token_id in suppress_token_ids)  # 任一屏蔽 ID 越界即拒绝。
            or len(set(suppress_token_ids)) == vocab or eos_token_id in suppress_token_ids):  # 也拒绝屏蔽全部候选或 EOS。
        raise ValueError("屏蔽列表须在词表内，不能屏蔽 EOS 或全部候选")  # 不对无效屏蔽配置进行静默修正。

    # 此处只限制新增 token 数；上下文位置预算由调用方在进入生成前检查。
    for _ in range(max_new_tokens):  # 每轮最多为批次中的每条序列追加一个 token。
        logits, past = model(ids if past is None else ids[:, -1:], past_key_values=past, use_cache=use_cache)  # 无缓存传完整前缀，有缓存只传末 token，并接收更新的 KV。
        next_logits = logits[:, -1, :]  # 仅取各序列最后一个位置对下一 token 的词表分数。
        if suppress_token_ids:  # 仅在指定了屏蔽项时处理当前步的候选分数。
            next_logits = next_logits.clone()  # 复制切片，避免原地改动模型返回的 logits。
            next_logits[:, list(suppress_token_ids)] = float("-inf")  # 对整个批次禁选这些 ID，不改写已有提示。

        if not do_sample:  # 贪心分支不应用温度、top-k 或 top-p 过滤。
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)  # 每条序列选择最高分 ID，保留 [batch, 1] 形状。
        else:  # 采样分支将屏蔽后的分数交给统一的过滤与抽样流程。
            next_id = _sample(next_logits, temperature, top_k, top_p)  # 返回与贪心分支形状相同的下一 token ID。

        ids = torch.cat([ids, next_id], dim=1)  # 沿序列维追加结果；本步生成的 EOS 也保留在返回序列中。
        if eos_token_id is not None and (next_id == eos_token_id).all():  # 仅当本步整个批次都生成 EOS 时结束，不单独冻结样本。
            break  # 终止后续解码步骤，不再补齐到 max_new_tokens。

    return ids  # 返回完整提示加实际生成的后缀，而非仅返回新增部分。


def _sample(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """对最后一个位置的 logits 应用温度、top-k 和 top-p 策略后选择 token。

    参数：
        logits：形状为 [batch, vocab_size] 的未归一化分数。
        temperature：温度系数；小于等于 0 时直接返回贪心选择结果。
        top_k：最多保留的候选数量，上限为词表大小；非正值表示禁用。
        top_p：累计概率过滤阈值；不在 (0, 1) 内时禁用核采样。

    返回：
        形状为 [batch, 1] 的 token ID 张量；温度为正时按过滤后的概率抽样。

    开发者：Jan
    """
    if temperature <= 0:  # 非正温度直接退回贪心选择，不进入概率过滤流程。
        return torch.argmax(logits, dim=-1, keepdim=True)  # 每条序列返回一个最高分 ID，并保留末尾单元素维。
    logits = logits.float()  # 转为 float32 后再进行温度缩放与概率计算。
    limits = torch.finfo(logits.dtype)  # 获取该类型的最小正正规数和最大有限值作为缩放边界。
    scale = min(max(temperature, limits.tiny), limits.max)  # 将正温度夹在上述边界内，避免使用零或无限大的除数。
    logits = (logits - logits.amax(dim=-1, keepdim=True)) / scale  # 逐行减最大值再除温度，保持相对分数并调整分布尖锐程度。

    if top_k > 0:  # 仅正值启用 top-k，非正值保留全部当前候选。
        k = min(top_k, logits.size(-1))  # 候选数不超过词表维度，避免 topk 请求越界。
        values, indices = torch.topk(logits, k)  # 取每行最高的 k 个分数及其原始词表索引。
        logits = torch.full_like(logits, float("-inf")).scatter(-1, indices, values)  # 仅回填这 k 个位置，其余位置禁选。

    if 0.0 < top_p < 1.0:  # 仅开区间内的阈值启用核采样；在 top-k 结果上继续过滤。
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)  # 按分数降序排列，并保存还原词表顺序所需的索引。
        sorted_probs = torch.softmax(sorted_logits, dim=-1)  # 将当前未屏蔽候选归一化为概率。
        cum_probs = torch.cumsum(sorted_probs, dim=-1)  # 沿降序候选累计概率，以确定核采样保留范围。
        remove = torch.cat((torch.zeros_like(cum_probs[:, :1]), cum_probs[:, :-1]), dim=-1) >= top_p  # 用当前候选之前的累计值判定删除，保留首项及首次达到阈值的候选。
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))  # 将核采样范围之外的排序后候选置为禁选。
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)  # 把过滤后的分数还原到原始 token ID 顺序。

    probs = torch.softmax(logits, dim=-1)  # 对最终候选重新归一化，供实际随机抽样使用。
    return torch.multinomial(probs, num_samples=1)  # 每行按概率抽取一个原始词表 ID，输出形状为 [batch, 1]。
