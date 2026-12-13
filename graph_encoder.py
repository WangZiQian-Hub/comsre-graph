"""
IGAE 
"""

import torch
from torch import nn


class GraphLayer(nn.Module):
    def __init__(self, in_dim, out_dim, activate=True):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        nn.init.xavier_uniform_(self.linear.weight)  # 训练开始前，给线性层的权重设一组随机初值
        self.activate = activate

    def forward(self, x, adj):
        """ 图网络消息传递 对应论文 公式(1) """
        # 1. 单独变换每个区域的特征
        support = self.linear(x)

        # 2. 按 DFCN 官方代码的顺序，先激活，再聚合
        if self.activate:
            support = torch.tanh(support)

        # 3. 每个区域按邻接矩阵的权重，汇总邻居变换后的特征
        return adj @ support


# 图编码器 (对应论文中的 IGAE 编码器：图卷积聚合邻居信息)
class GraphEncoder(nn.Module):
    def __init__(self, poi_dim, out_dim=128):
        super().__init__()
        self.layer1 = GraphLayer(poi_dim, 128)
        self.layer2 = GraphLayer(128, 256)
        self.layer3 = GraphLayer(256, out_dim, activate=False)

    def forward(self, x, adj):
        h1 = self.layer1(x, adj)
        h2 = self.layer2(h1, adj)
        graph_emb = self.layer3(h2, adj)
        return graph_emb

# 图解码器 (对应论文中的 IGAE 图解码器：用于特征重建)
class GraphDecoder(nn.Module):
    def __init__(self, poi_dim, latent_dim=128):
        super().__init__()

        self.layer1 = GraphLayer(latent_dim, 256)
        self.layer2 = GraphLayer(256, 128)
        self.layer3 = GraphLayer(128, poi_dim, activate=False)

    def forward(self, graph_emb, adj):
        h1 = self.layer1(graph_emb, adj)
        h2 = self.layer2(h1, adj)
        x_hat = self.layer3(h2, adj)
        return x_hat