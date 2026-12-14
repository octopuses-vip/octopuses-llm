"""安装 PyTorch 后可直接运行的模型结构冒烟验证脚本。

    python smoke_test.py

打印参数量，并检查前向形状、KV 缓存等价性、生成、LoRA 注入与合并、保存加载。
无需预训练权重，保存加载测试使用临时目录。

开发者：Jan
"""

from __future__ import annotations

import tempfile

import torch

from config import SkeletonConfig
from generate import generate
from lora import LoRAConfig, inject_lora, lora_parameters, merge_all_lora
from model import SkeletonModel


def check(cond, msg):
    """对单项验证条件执行断言，通过时打印该检查的说明。

    参数：
        cond：待验证的布尔条件或可转换为布尔值的对象。
        msg：失败异常或成功日志使用的检查说明。

    返回：
        无；成功信息输出到标准输出。

    异常：
        AssertionError：条件不成立时抛出，异常内容为 msg。

    开发者：Jan
    """
    if not cond:  # 条件为假就终止当前验证，不继续报告后续成功。
        raise AssertionError(msg)  # 将该检查的说明作为断言失败信息。
    print(f"  ok  {msg}")  # 只有条件通过后才输出成功标记。


def main():
    """构建小模型并依次运行六组结构及数值一致性检查。

    检查前向输出形状、逐 token 缓存与整段计算的差异、贪心生成长度、
    干净基座的保存加载、LoRA 参数规模与输出有限性，以及合并前后输出差异。
    随机种子固定为 0；LoRA 注入后未经训练，合并检查使用初始零增量，
    不代表对训练后适配器的完整验证。全部成功后打印 ALL CHECKS PASSED。

    返回：
        无；检查结果输出到标准输出，临时保存目录退出上下文时自动清理。

    异常：
        AssertionError：任一检查条件不满足时由 check 抛出。

    开发者：Jan
    """
    cfg = SkeletonConfig(  # 为结构验证构造较小的随机模型配置，而非加载训练权重。
        vocab_size=1000,  # 随机输入的取值上界及输出分类维度。
        hidden_size=128,  # 配合八个查询头得到每头 16 维。
        num_hidden_layers=4,  # 用四层覆盖多层结构下的检查。
        num_attention_heads=8,  # 设置查询头数。
        num_key_value_heads=2,  # 每个 KV 头对应四个查询头，覆盖分组注意力配置。
        intermediate_size=352,  # 设置验证用前馈中间维度。
        max_position_embeddings=256,  # 设置位置长度配置，本例序列明显短于此值。
    )
    torch.manual_seed(0)  # 固定后续初始化与随机输入的种子；不额外启用确定性算法。
    model = SkeletonModel(cfg)  # 创建待检查的随机初始化模型。
    print(f"params: {model.num_parameters():,}")  # 展示模型报告的参数量，便于观察验证规模。

    print("[1] forward pass")  # 第一组只检查整批前向输出的形状。
    ids = torch.randint(0, cfg.vocab_size, (2, 12))  # 构造批量为 2、长度为 12、ID 不超词表的输入。
    logits, _ = model(ids)  # 获取各输入位置的词表分数，忽略第二个返回值。
    check(logits.shape == (2, 12, cfg.vocab_size), f"logits shape {tuple(logits.shape)}")  # 断言批次、时间和词表三维完整保留，不评价预测质量。

    print("[2] KV-cache equivalence")  # 第二组比较整段前向和逐 token 缓存前向的数值。
    full, _ = model(ids)                       # 记录整段参考分数，形状为 [批次, 时间, 词表]。
    step_logits_list = []  # 按时间顺序积累每一步的预测分数。
    past = None  # 第一个 token 没有历史缓存。
    for i in range(ids.size(1)):  # 逐个处理输入位置，覆盖整段序列。
        step_logits, past = model(ids[:, i:i+1], past_key_values=past, use_cache=True)  # 输入当前 token，并用返回缓存更新下一步的历史状态。
        step_logits_list.append(step_logits[:, -1, :])   # 取当前最后位置分数，形状为 [批次, 词表]。
    stepped = torch.stack(step_logits_list, dim=1)      # 沿时间维堆叠，恢复为 [批次, 时间, 词表]。
    diff = (full - stepped).abs().max().item()  # 取所有位置与词表元素中最大的绝对误差。
    check(diff < 1e-3, f"cached vs full max diff {diff:.2e}")  # 断言缓存路径与整段计算的误差低于容差，不要求逐位完全相等。

    print("[3] generation")  # 第三组检查非采样生成后的序列形状。
    gen = generate(model, ids[:, :4], max_new_tokens=6, do_sample=False)  # 以四个 token 为前缀，调用最多生成六个 token 的贪心路径。
    check(gen.shape == (2, 10), f"generated shape {tuple(gen.shape)}")  # 断言本例返回两条长度为 4+6 的序列，不检查生成文本的语义质量。

    print("[4] save / load round-trip (clean base)")  # 第四组在注入 LoRA 之前验证普通基座的保存加载。
    with tempfile.TemporaryDirectory() as d:  # 测试实际运行时才创建临时目录，退出上下文后清理。
        model.save_pretrained(d)  # 将当前尚未包装 LoRA 的模型保存到临时目录。
        loaded = SkeletonModel.from_pretrained(d)  # 从刚保存的位置重新构造并恢复模型。
        l1, _ = model(ids)  # 在原模型上计算同一输入的参考分数。
        l2, _ = loaded(ids)  # 在重新加载的模型上计算对应分数。
        d2 = (l1 - l2).abs().max().item()  # 用最大绝对误差衡量保存加载后的输出偏差。
        check(d2 < 1e-6, f"reload logits diff {d2:.2e}")  # 断言干净基座的往返输出在容差内一致，不覆盖适配器保存加载。

    print("[5] LoRA injection")  # 第五组检查适配器参数规模与注入后的前向数值。
    before = model.num_parameters()  # 记录注入之前的基座参数量，作为比例比较的分母。
    inject_lora(model, LoRAConfig(r=4, alpha=8, target_modules=("q_proj", "v_proj")))  # 对匹配层注入秩 4、缩放 2 的零初始增量适配器。
    trainable = sum(p.numel() for p in lora_parameters(model))  # 只统计可训练 A/B，不是模型全部 requires_grad 参数。
    check(trainable > 0 and trainable < before * 0.1, f"lora trainable {trainable:,} / {before:,}")  # 断言适配器确实存在，且其参数量小于原基座的 10%。
    logits2, _ = model(ids)  # 在注入适配器的模型上再次执行同一输入的前向。
    check(torch.isfinite(logits2).all().item(), "forward finite after LoRA")  # 断言每个分数均非 NaN 或无穷，不证明训练有效或输出与基座相同。

    print("[6] LoRA merge equivalence")  # 第六组比较当前未训练、B 为零的适配器合并前后输出。
    merged_logits, _ = model(ids)  # 虽然变量名含 merged，此处记录的仍是合并前参考分数。
    merge_all_lora(model)  # 将各层增量并入基座并标记已合并，保留包装层和 A/B；这里不执行训练。
    after_merge, _ = model(ids)  # 已合并的包装层只返回其基座 Linear 分支输出。
    mdiff = (merged_logits - after_merge).abs().max().item()  # 计算合并前后所有分数的最大绝对误差。
    check(mdiff < 1e-4, f"pre/post merge diff {mdiff:.2e}")  # 断言本例零增量合并的误差低于容差，不代表训练后非零适配器也已验证。

    print("\nALL CHECKS PASSED")  # 仅在上述所有断言通过后输出汇总成功信息。


if __name__ == "__main__":  # 直接运行脚本才执行检查；解析 AST 或 compile 不会进入此分支。
    main()  # 启动六组运行时验证；断言失败时中止，通过全部检查后打印汇总。
