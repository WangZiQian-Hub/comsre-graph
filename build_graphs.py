"""
从一个城市的 POI、流出、流入数组构建三张图，输出原始相似边权。
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

if TYPE_CHECKING:
    import torch


class GraphInput(NamedTuple):
    """传给每个图编码分支的节点特征、传播矩阵与两种重构目标。"""
    features: torch.Tensor
    adj: torch.Tensor
    weighted_features: torch.Tensor
    neighbor_prob: torch.Tensor


# 相似图构建
def top_k_graph(similarity, k):
    """第 i 行是区域 i 选中的邻居。零表示没有选这条边。"""
    n = len(similarity)  # 区域数量
    if not 1 <= k < n:
        raise ValueError(f"k 必须在 1 到 {n - 1} 之间")
    np.fill_diagonal(similarity, 0)
    neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :k]  # 每个区域选中的前 k 个邻居索引
    graph = np.zeros_like(similarity)  # 初始化图，所有边权为 0
    weights = np.take_along_axis(similarity, neighbors, axis=1)  # 获取选中邻居的相似度值
    np.put_along_axis(graph, neighbors, weights, axis=1)  # 将选中邻居的相似度写入图
    return graph  # 返回构建的相似图，形状为 (N, N)


# 构建 POI 相似图：按类别构成的余弦相似度连边。
def build_poi_graph(counts, k):  # counts 为每个区域的 POI 特征向量矩阵，形状为 (N, feature_dim)；k 为每个区域选中的邻居数量
    counts = np.asarray(counts, dtype=np.float64)
    # 每个区域一行。先做 L2 归一化，再用点积计算余弦相似度。
    norms = np.linalg.norm(counts, axis=1, keepdims=True)  # 计算每个区域的 L2 范数用于归一化，[660, 1]
    unit = np.divide(counts, norms, out=np.zeros_like(counts), where=norms > 0)  # 归一化后的向量，[660, 154]
    poi_graph = top_k_graph(unit @ unit.T, k)
    # 沿用原项目的 POI 连边规则：任意一方选中，就保留双向边。
    return np.maximum(poi_graph, poi_graph.T)  # 保留双向边，确保图的对称性。得到区域与区域之间的无向加权图


# 构建人流相似图：流出和流入模式相近的区域之间建立边
def build_flow_graph(profile, k):  # profile 为每个区域的流量矩阵，形状为 (N, N)；k 为每个区域选中的邻居数量
    # 流出文件每行是一个区域的去向，流入文件每行是一个区域的来源。
    profile = np.array(profile, dtype=np.float64, copy=True)  # 保留原始数据，以浮点数计算概率
    np.fill_diagonal(profile, 0)  # 将每个区域到自身的流量置为 0
    totals = profile.sum(axis=1, keepdims=True)  # 计算每个区域的总流量，[660, 1]
    prob = np.divide(profile, totals, out=np.zeros_like(profile), where=totals > 0)  # 将流量转换为概率，[660, 660]
    roots = np.sqrt(prob)  # 对概率取平方根，[660, 660]
    flow_graph = top_k_graph(roots @ roots.T, k)  # 构建相似图，[660, 660]
    return np.maximum(flow_graph, flow_graph.T)  # 保留双向边，确保图的对称性。得到区域与区域之间的无向加权图


# 把建好的图变成 IGAE 和 SAIF 能直接使用的 PyTorch 张量。
def normalize_graph(graph, reference):
    adj = torch.as_tensor(
        graph, dtype=reference.dtype, device=reference.device
    )

    # 原始相似图的对角线为 0。传播时加入权重为 1 的自环。
    identity = torch.eye(adj.size(0), dtype=adj.dtype, device=adj.device)  # 创建单位矩阵，表示每个区域的自环
    adj = adj + identity  # 加入自环，自身占比为1，其余区域按原始权重分配

    # 每个区域分配给“自己 + 邻居”的权重之和为 1。
    return adj / adj.sum(dim=1, keepdim=True)  # 把每一行变成总和为 1 的比例
 
















