"""演示因果语言模型监督微调（SFT）的最小训练循环。

包含标签移位损失、单步优化以及全参数或 LoRA 优化器参数选择。
真实训练时需将 main 中的随机示例替换为已经分词的 (input_ids, labels) 数据。

开发者：Jan
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from config import SkeletonConfig
from lora import LoRAConfig, inject_lora, lora_parameters
from model import SkeletonModel


def causal_lm_loss(
    logits: torch.Tensor, labels: torch.Tensor, *, reduction: str = "mean"
) -> torch.Tensor:
    """将预测与标签错开一位，计算下一 token 预测的交叉熵损失。

    参数：
        logits：形状为 [batch, time, vocab_size] 的未归一化预测分数。
        labels：形状为 [batch, time] 的目标 token ID；值为 -100 的位置不计损失。
        reduction：默认取目标平均值；设为 sum 可跨批次按有效目标数归一化。

    返回：
        使用前 time - 1 个预测位置对应后 time - 1 个标签位置，按指定方式归约；
        mean 和 sum 返回标量损失。

    开发者：Jan
    """
    shift_logits = logits[:, :-1, :].contiguous()  # 丢弃最后位置的预测，保留连续内存以便随后展平。
    shift_labels = labels[:, 1:].contiguous()  # 丢弃首标签，使位置 t 的预测对应位置 t+1 的真实 token。
    return F.cross_entropy(  # 直接接收未归一化分数，不需要预先计算 softmax。
        shift_logits.view(-1, shift_logits.size(-1)),  # 合并批次与时间维，保留最后的词表分类维度。
        shift_labels.view(-1),  # 将对应目标展平成一维，与各行预测逐一对齐。
        ignore_index=-100,  # 屏蔽标记为 -100 的目标；这些位置不计入损失。
        reduction=reduction,  # 按调用方要求归约；默认 mean 对未屏蔽目标取平均。
    )


def train_step(model, batch, optimizer, grad_clip=1.0):
    """执行前向、清理梯度、反向传播、梯度裁剪和一次优化器更新。

    参数：
        model：待训练模型；函数会切换到训练模式且不恢复原模式。
        batch：(input_ids, labels) 元组，两者应已放在与模型匹配的设备上。
        optimizer：优化器，决定本步实际更新的参数集合。
        grad_clip：所有 requires_grad 参数梯度的最大整体范数。

    返回：
        本步更新前计算的损失值，类型为 Python 浮点数。

    开发者：Jan
    """
    input_ids, labels = batch  # 解包已由调用方放到合适设备上的输入和监督标签。
    model.train()  # 切换为训练模式，函数结束后不恢复之前的模式。
    logits, _ = model(input_ids)  # 前向取得预测分数，忽略模型返回的第二项。
    loss = causal_lm_loss(logits, labels)  # 用错位一位且屏蔽 -100 标签的交叉熵监督下一 token。
    optimizer.zero_grad()  # 仅清理此优化器登记参数的旧梯度，不负责其他可求梯度参数。
    loss.backward()  # 反向累积所有参与图且允许求梯度的参数梯度，不限于优化器参数。
    torch.nn.utils.clip_grad_norm_(  # 原地限制所选参数梯度的整体范数，而非逐个裁剪梯度值。
        [p for p in model.parameters() if p.requires_grad], grad_clip  # 裁剪范围为全部可求梯度参数，可能大于优化器登记范围。
    )
    optimizer.step()  # 仅更新登记参数及相应优化器状态；未登记参数不会被此步骤更新。
    return loss.item()  # 返回本次参数更新前计算的损失，并转换为 Python 标量。


def build_model(use_lora: bool = False):
    """按演示配置构造随机初始化模型，并选择交给优化器的参数。

    参数：
        use_lora：是否对 q_proj 和 v_proj 注入秩为 8、alpha 为 16 的 LoRA；
            为 True 时仅返回 A/B 适配器参数，未包装层的 requires_grad 状态不变。

    返回：
        (model, params) 元组；model 默认位于 CPU。启用 LoRA 时 params 仅含
        适配器参数，否则包含所有可训练参数。本函数不加载任何预训练权重。

    开发者：Jan
    """
    cfg = SkeletonConfig.from_dict({  # 用演示字段构造配置，同时触发注意力头约束检查。
        "vocab_size": 32000,  # 设置输入和输出的词表维度。
        "hidden_size": 512,  # 配合八个查询头得到每头 64 维。
        "num_hidden_layers": 8,  # 设置隐藏层堆叠数量。
        "num_attention_heads": 8,  # 设置查询头数。
        "num_key_value_heads": 2,  # 每个 KV 头对应四个查询头。
        "intermediate_size": 1376,  # 设置前馈网络的中间宽度。
        "max_position_embeddings": 2048,  # 设置位置长度配置。
    })
    model = SkeletonModel(cfg)  # 按配置随机初始化，不在这里加载预训练权重或迁移设备。
    if use_lora:  # LoRA 分支只改变匹配线性层，并单独选择优化器参数。
        inject_lora(model, LoRAConfig(r=8, alpha=16, target_modules=("q_proj", "v_proj")))  # 注入秩 8、缩放 2 的适配器；仅冻结被包装的基座。
        params = lora_parameters(model)  # 优化器只接收 A/B，其他层仍可能允许求梯度。
    else:  # 不注入适配器时走普通全参数选择逻辑。
        params = [p for p in model.parameters() if p.requires_grad]  # 收集模型中全部允许求梯度的参数。
    return model, params  # 同时返回模型及显式选定的优化器参数集合。


def main():
    """运行五步 LoRA 训练演示，并打印参数量及每一步损失。

    使用形状为 [2, 16] 的随机 token 批次，将前四个标签位置设为 -100，
    以演示提示部分不计入损失的处理方式。同一批数据重复训练五次，
    不读取真实数据、不执行评估，也不自动保存模型或适配器。

    返回：
        无；训练信息输出到标准输出。

    开发者：Jan
    """
    model, params = build_model(use_lora=True)  # 构造演示模型并取得仅含 LoRA A/B 的参数集合。
    print(f"total params: {model.num_parameters():,}")  # 输出模型报告的参数总量。
    print(f"trainable params: {sum(p.numel() for p in params):,}")  # 此处统计的是优化器候选参数，并非模型所有 requires_grad 参数。
    optimizer = torch.optim.AdamW(params, lr=2e-4)  # 后续步骤只对传入参数维护优化状态并执行更新。

    # 演示批次：实际训练时替换为已经分词的 SFT 数据。
    input_ids = torch.randint(0, 1000, (2, 16))  # 生成两个长度为 16 的示例序列，token ID 在 [0, 1000) 内。
    labels = input_ids.clone()  # 独立复制目标，后续屏蔽标签不会改动模型输入。
    labels[:, :4] = -100  # 屏蔽前四个目标位置；移位后原位置 1 至 3 被忽略，位置 4 起参与损失。

    for step in range(5):  # 同一批示例重复更新五次，不在循环内重新采样数据。
        loss = train_step(model, (input_ids, labels), optimizer)  # 每轮完成前向、反向、梯度裁剪和一次优化器更新。
        print(f"step {step + 1}: loss={loss:.4f}")  # 步号从 1 显示，损失保留四位小数。


if __name__ == "__main__":  # 仅直接运行脚本时进入训练演示，导入模块不会自动训练。
    main()  # 运行内置随机批次的五步 LoRA 训练演示。
