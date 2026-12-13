"""
POI 属性特征 与 POI 图结构的融合模块, 对应论文中的 SAIF 模块。
"""

import torch
from torch import nn


class SAIF(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))
        self.beta = nn.Parameter(torch.tensor(0.0))

    def forward(self, z_ae, z_igae, adj):
        # ① 合并同一区域的两份向量
        alpha = torch.sigmoid(self.alpha_logit)
        z_i = alpha * z_ae + (1.0 - alpha) * z_igae  # 对应论文公式(6)

        # ② 沿已有图传播
        z_l = adj @ z_i  # 对应论文公式(7)

        # ③ 按当前区域表示的点积，在全城范围内汇总  
        scores = z_l @ z_l.T
        s = torch.softmax(scores, dim=1)  # 对应论文公式(8)
        z_g = s @ z_l

        # ④ 保留局部结果，再加上全局信息
        return z_l + self.beta * z_g  # 对应论文公式(9)


# 版本 B 的 SAIF 模块：高低频自适应融合
class FrequencySAIF(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()

        # 1. 属性表示和结构表示的融合系数
        self.eta_logit = nn.Parameter(torch.tensor(0.0))  # 这个参数用于控制属性表示和结构表示之间的融合比例

        # 2. 三个通道各自的特征变换矩阵，三个通道的线性变换
        self.low_proj = nn.Linear(latent_dim, latent_dim, bias=False)  # 提取邻居之间的共同特征
        self.high_proj = nn.Linear(latent_dim, latent_dim, bias=False)  # 提取区域之间的差异特征
        self.self_proj = nn.Linear(latent_dim, latent_dim, bias=False)  # 保留当前区域的自身特征

        # 3. 区域级别的自适应通道权重网络
        self.channel_gate = nn.Sequential(
            nn.Linear(3*latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
            nn.Softmax(dim=1)
        )
        """
        输入的是三个通道拼接后的特征, 由于每个通道都是128维, 因此拼接后为384维
        [594, 384]
            ↓ Linear
        [594, 32]
            ↓ ReLU
        [594, 32]
            ↓ Linear
        [594, 3]
            ↓ Softmax
        [594, 3]
        输出：[594,3] 这意味着北京的594个区域, 每一个区域都有自己独立的三个通道权重。
        """

    def forward(self, z_ae, z_igae, adj):
        """
        输入:
        - z_ae: AE属性表示向量, 形状为 [594, 128]
        - z_igae: IGAE结构表示向量, 形状为 [594, 128]
        - adj: 图传播邻接矩阵, 形状为 [594, 594]
        """

        # 1. 属性表示与结构表示的初步融合
        eta = torch.sigmoid(self.eta_logit)
        mixed = eta * z_ae + (1.0 - eta) * z_igae  # 对应 DFCN 论文公式(6), [594, 128]

        # 2. 低通特征提取
        neighbor = adj @ mixed  # 低通特征提取, [594, 128]
        low = self.low_proj(neighbor)  # 低通特征变换, [594, 128]

        # 3. 高通特征提取
        high = self.high_proj(mixed - neighbor)  # 高通特征提取, [594, 128]

        # 4. 自身特征提取
        own = self.self_proj(mixed)  # 自身特征提取, [594, 128]

        # 5. 通道拼接
        features = torch.cat([low, high, own], dim=1)  # [594, 384]

        # 6. 通道权重计算
        weights = self.channel_gate(features)  # [594, 3]

        # 7. 加权融合
        z = weights[:, 0:1] * low + weights[:, 1:2] * high + weights[:, 2:3] * own
        return z  # [594, 128]