"""不依赖 peft 的轻量 LoRA 注入、参数收集、保存加载与权重合并工具。

被包装的线性层会冻结原始权重，并增加可训练的低秩增量；其他层保持原状态。
适配器权重可独立保存和加载，也可合并回原始线性层。

开发者：Jan
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LoRAConfig:
    """定义低秩维度、缩放系数、丢弃率和目标层名称片段。开发者：Jan。"""

    r: int = 8  # A/B 共享的低秩维度，构造线性适配器时用作缩放除数。
    alpha: int = 16  # 与 r 共同确定低秩增量的缩放比例 alpha / r。
    dropout: float = 0.0  # 仅作用于低秩分支输入的 dropout 概率。
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")  # 按直接子层名称的子串匹配注入目标。


class LoRALinear(nn.Module):
    """为冻结的线性层增加可训练的低秩 A/B 矩阵。开发者：Jan。"""

    def __init__(self, base: nn.Linear, cfg: LoRAConfig):
        """包装线性层，初始化低秩矩阵并冻结该层原有的权重和偏置。

        参数：
            base：待包装的原始线性层。
            cfg：LoRA 配置，r 应为正数；增量缩放比例为 alpha / r。
                A 使用 Kaiming 初始化，B 初始化为零，使初始增量为零。

        开发者：Jan
        """
        super().__init__()  # 初始化模块注册机制，以便登记基座、dropout 和适配器参数。
        self.base = base  # 保留原始 Linear 对象作为基座子模块，不复制其权重。
        self.scaling = cfg.alpha / cfg.r  # 增量统一乘 alpha / r；这里不额外校验 r 是否为正。
        self.dropout = nn.Dropout(cfg.dropout)  # 训练时只对增量分支的输入随机丢弃，评估时关闭。
        self.lora_A = nn.Parameter(torch.zeros(cfg.r, base.in_features))  # 创建默认可训练的 A，形状为 [r, 输入维度]。
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, cfg.r))  # 创建默认可训练的 B，形状为 [输出维度, r]。
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)  # 给 A 随机初值，避免 A/B 同时为零造成梯度退化。
        nn.init.zeros_(self.lora_B)  # B 置零，使初始 B @ A 及低秩输出增量均为零。
        self.base.weight.requires_grad_(False)  # 只冻结当前被包装线性层的原始权重，不全局冻结模型。
        if self.base.bias is not None:  # 无偏置的 Linear 不需要额外处理。
            self.base.bias.requires_grad_(False)  # 有偏置时一并冻结，A/B 的可训练状态不受影响。
        self.merged = False  # 初始权重尚未并入低秩增量，前向需要计算两条分支。

    def forward(self, x):
        """计算原始线性层输出，并在未合并时叠加低秩增量。

        参数：
            x：最后一维为原始线性层输入维度的张量。

        返回：
            最后一维为原始线性层输出维度的张量；合并后只走原始层分支，
            避免重复叠加 LoRA 增量。

        开发者：Jan
        """
        base_out = self.base(x)  # 基座分支直接使用原始输入；合并后该权重已经包含低秩增量。
        if self.merged:  # 已合并时不再执行适配器分支，避免同一增量计算两次。
            return base_out  # 前向退回基座的普通 Linear 计算，但 LoRALinear 包装对象仍保留。
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling  # 输入经 dropout 后依次乘 Aᵀ、Bᵀ，再按 alpha / r 缩放。
        return base_out + delta  # 将与基座输出同形状的低秩增量逐元素叠加。

    def merge(self):
        """在无梯度环境中将低秩增量原地加到原始权重，并标记为已合并。

        返回：
            无；重复调用不会再次累加。合并后保留 A/B 参数，前向计算跳过
            增量分支；要比较合并前后输出，应在关闭 dropout 的评估模式下进行。

        开发者：Jan
        """
        if self.merged:  # 根据实例状态防止重复向基座权重累加同一增量。
            return  # 已合并时保持权重和状态不变。
        with torch.no_grad():  # 合并只更新权重数值，不建立反向传播图。
            self.base.weight += (self.lora_B @ self.lora_A) * self.scaling  # B @ A 得到 [输出维度, 输入维度] 增量，缩放后原地加到权重；偏置不变。
        self.merged = True  # 标记后前向只走基座；不删除 A/B，也不替换为新的 nn.Linear 对象。


def inject_lora(model: nn.Module, cfg: LoRAConfig) -> nn.Module:
    """递归原地替换名称匹配的线性子层，未匹配层的可训练状态保持不变。

    参数：
        model：需要注入适配器的模型或子模块。
        cfg：LoRA 配置；当直接子层名称包含任一 target_modules 片段且该层
            为 nn.Linear 时，将其包装为 LoRALinear。

    返回：
        注入后的原模型对象，不创建模型副本。

    开发者：Jan
    """
    for name, child in list(model.named_children()):  # 先取得直接子层快照，再在原模型上逐项替换。
        if isinstance(child, nn.Linear) and any(t in name for t in cfg.target_modules):  # 必须同时满足线性层类型与任一名称片段匹配。
            setattr(model, name, LoRALinear(child, cfg))  # 同名挂回包装层，冻结该基座并注册可训练 A/B。
        else:  # 当前子层不匹配时继续搜索其内部，不修改该子层自身参数的可训练状态。
            inject_lora(child, cfg)  # 对嵌套模块递归执行相同的名称和类型筛选。
    return model  # 返回已原地修改的对象，而非模型副本。


def lora_parameters(model: nn.Module):
    """收集所有 LoRALinear 中仍允许求梯度的 A/B 参数。

    参数：
        model：已经注入 LoRA 的模型。

    返回：
        可直接交给优化器的参数列表；不包含原始层权重或其他未包装层参数，
        也不会修改它们的 requires_grad 状态。

    开发者：Jan
    """
    return [p for m in model.modules() if isinstance(m, LoRALinear)  # 只从 LoRA 包装层收集参数，不收集基座或其他层。
            for p in (m.lora_A, m.lora_B) if p.requires_grad]  # 每层仅保留仍允许求梯度的 A/B，不改变 requires_grad。


def save_lora(model: nn.Module, path: str):
    """将适配器 A/B 权重复制到 CPU 并保存，不保存基座权重或 LoRA 配置。

    参数：
        model：包含 LoRALinear 模块的模型。
        path：目标权重文件路径；父目录须已存在。

    返回：
        保存使用的文件路径。状态字典的键由模块路径和矩阵名称组成。

    开发者：Jan
    """
    state = {}  # 单独收集适配器权重，不包含基座、配置或合并状态。
    for name, m in model.named_modules():  # 遍历模块路径，用路径区分不同层的适配器。
        if isinstance(m, LoRALinear):  # 跳过没有 A/B 参数的普通模块。
            state[f"{name}.lora_A"] = m.lora_A.detach().cpu()  # A 脱离计算图并放到 CPU，以模块路径组成保存键。
            state[f"{name}.lora_B"] = m.lora_B.detach().cpu()  # B 使用相同层路径和独立矩阵后缀保存。
    torch.save(state, path)  # 写出仅含 A/B 的状态字典，父目录需由调用方准备。
    return path  # 返回调用方提供的保存路径。


def load_lora(model: nn.Module, path: str):
    """读取适配器权重，并无梯度地复制到模型现有的 A/B 参数中。

    参数：
        model：已按对应名称和低秩维度注入 LoRA 的模型；函数不负责注入。
        path：由 save_lora 等方式生成的可信权重文件路径。

    返回：
        无；原地更新适配器参数，不重设合并状态或撤销已合并的基座增量。

    异常：
        KeyError：文件缺少某个现有适配器对应的权重键时抛出。

    开发者：Jan
    """
    state = torch.load(path, map_location="cpu")  # 将可信文件中的权重先加载到 CPU，不自动注入适配器。
    for name, m in model.named_modules():  # 按当前模型的模块路径查找对应权重。
        if isinstance(m, LoRALinear):  # 只更新已经存在的 LoRA 包装层。
            with torch.no_grad():  # 原地恢复数值时不记录梯度，也不重设 merged 标志。
                m.lora_A.copy_(state[f"{name}.lora_A"])  # 覆盖现有 A 的数值，缺失键会直接抛出异常。
                m.lora_B.copy_(state[f"{name}.lora_B"])  # 覆盖现有 B；不撤回基座此前可能已合并的增量。


def merge_all_lora(model: nn.Module):
    """遍历模型，将所有 LoRALinear 的低秩增量合并到各自原始权重中。

    参数：
        model：包含待合并适配器的模型。

    返回：
        无；模块包装仍保留，已合并的层会跳过重复合并。需自行切换评估模式
        以关闭 dropout，再比较合并前后的输出。

    开发者：Jan
    """
    for m in model.modules():  # 遍历所有子模块，保留现有模块结构。
        if isinstance(m, LoRALinear):  # 普通层不参与低秩合并。
            m.merge()  # 各层自行防止重复合并；本函数不切换评估模式，也不移除包装层或 A/B。
