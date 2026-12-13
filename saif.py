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