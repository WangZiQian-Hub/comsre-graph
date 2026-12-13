# ComSRE-Graph B 版：基于高低频自适应图融合的城市区域表征

两个住宅区的居民可能常去同一批产业园，但两个区域的设施数量和人流规模相差很大。**一个区域应该从相似邻居那里学到什么，又该保留哪些自身特征？**

B 版在 **ComSRE** 的共性与特性解耦框架中引入 **DFCN** 的 IGAE 编码器，并借鉴 **ACM-GCN** 的三通道滤波思想设计 FrequencySAIF。每个区域先在流出、流入和 POI 三个视图内分别衡量**邻域信息、局部差异和自身信息**的作用，再通过区域注意力融合三个视图，生成用于预测碳排放量、GDP 和人口的 **128 维区域向量**。

> **运行 B 版请指定 `--fusion frequency`。** [main.py](main.py) 默认使用 A 版的 `--fusion saif`。`--graph_ablation A0` 表示启用全部三张图，两种融合方式都可以使用。

## B 版模型框架

[![B 版框架图：流出、流入和 POI 分别经过 AE 与 IGAE 编码，再经低通、高通、自身三通道融合，最后进行共性对齐、特性解耦和下游预测](docs/figures/comsre-graph-b.png)](docs/figures/comsre-graph-b.png)

图 (a) 展示从三张相似图到共性编码的计算过程。图 (b) 展开其中一个视图的 FrequencySAIF，图 (c)–(e) 展示如何提取特性、联合训练和评估。点击图片可查看原图。

| 权重 | 控制什么 | 学习范围 |
| --- | --- | --- |
| $\eta_v$ | 属性编码与图编码的混合比例 | 每个视图一个标量，该视图内所有区域共用 |
| $\alpha_v^L,\alpha_v^H,\alpha_v^I$ | 低通、高通和自身三个通道的贡献 | 每个区域在每个视图中各有一组权重 |
| $\omega_v$ | 流出、流入和 POI 对共性编码的贡献 | 每个区域一组三视图权重 |

## 三张图分别连接哪些区域？

每个节点代表一个区域。对于同一对区域，三张图从不同角度衡量它们的相似性。

| 视图 | 两个区域因何相似 | 边权计算 | 默认 Top-k |
| --- | --- | --- | ---: |
| 流出 $s$ | 从这里出发的人常去相同的目的地 | 去向分布的巴氏系数 | 3 |
| 流入 $d$ | 来到这里的人常来自相同的区域 | 来源分布的巴氏系数 | 3 |
| POI $a$ | 餐饮、学校、医院等设施的类别构成相近 | POI 类别计数向量的余弦相似度 | 4 |

人流建图时先剔除区内出行，再按行归一化。设 $p_{ir}$ 为区域 $i$ 的第 $r$ 个目的地或来源所占的比例，两个区域的相似度为 $\sum_r \sqrt{p_{ir}p_{jr}}$。出行总量作为节点特征参与编码。

每个区域按相似度选取前 $k$ 个邻居。任一方选中对方，就保留双向的正权重边，因此实际邻居数可能超过 $k$。设对称化后的邻接矩阵为 $A_v$，传播前加入权重为 1 的自环，再按行归一化。若某个区域没有相似邻居，它就只读取自身信息。[建图与归一化实现](build_graphs.py)

$$
P_v=\widetilde D_v^{-1}(A_v+I),\qquad
(\widetilde D_v)_{ii}=\sum_j(A_v+I)_{ij}
$$

## 从框架图读懂 B 版

### (a) 每个视图并行编码属性和图结构

每个视图有独立的属性 AE、IGAE 编码器和 FrequencySAIF。图中 $X_v$ 和 $X_v^g$ 来自同一份数据，进入两个编码器之前的处理如下。$N$ 为城市区域数，$C$ 为 POI 类别数。[输入处理](model.py) · [图编码器](graph_encoder.py)

| 视图 | 属性 AE 输入 $X_v$ | IGAE 节点输入 $X_v^g$ | 输入形状 |
| --- | --- | --- | --- |
| POI | 各类别 POI 计数 | 对每个计数做 $\log(1+x)$ 变换 | $N\times C$ |
| 流出 | 去向比例与流出总量 | 每个比例 $p$ 变换为 $\sqrt{Np}$，总量取 $\log(1+x)$ 后在本城做标准化 | $N\times(N+1)$ |
| 流入 | 来源比例与流入总量 | 对来源比例和流入总量做同样的变换 | $N\times(N+1)$ |

AE 得到属性表示 $E_v$，IGAE 沿 $P_v$ 经过三层图卷积得到结构表示 $G_v$。两者均为 128 维。每个视图学习一个系数 $\eta_v$，初始值为 0.5。

$$
T_v=\eta_v E_v+(1-\eta_v)G_v
$$

### (b) FrequencySAIF 如何为每个区域分配权重？

[FrequencySAIF](saif.py) 先用 $P_vT_v$ 计算包含自身的邻域加权平均，再用三个独立的线性层提取信息。

| 通道 | 计算公式 | 作用 |
| --- | --- | --- |
| 低通 | $L_v=P_vT_vW_v^L$ | 提取相似邻居共享的特征 |
| 高通 | $Q_v=(I-P_v)T_vW_v^H$ | 从本区域与邻域均值的有符号差值中提取特征 |
| 自身 | $R_v=T_vW_v^I$ | 直接变换当前区域的混合表示，跳过本次邻域聚合 |

将三个 128 维向量拼成 384 维，送入门控网络（`384 → 32 → 3 → Softmax`）。每个区域得到三个和为 1 的权重，按行加权后得到 128 维视图表示。

$$
Z_v=\alpha_v^L\odot L_v+\alpha_v^H\odot Q_v+\alpha_v^I\odot R_v
$$

例如，流出视图中某个区域的权重为 `[0.5, 0.3, 0.2]`，则该区域的流出表示由 50% 的低通输出、30% 的高通输出和 20% 的自身通道输出加权得到。流入和 POI 分支分别计算各自的权重。

### (c) 跨视图融合与共性、特性解耦

[模型中的 `encode_a()`](model.py) 先算出三个视图表示，再调用区域注意力。对每个区域，注意力用三个视图表示的均值作为查询，计算各视图的权重。图 (a) 简写了加权求和步骤，代码中还对每个视图做一次共享的值投影 $V$。

$$
Z_{\mathrm{con}}=\sum_{v\in\{s,d,a\}}\omega_v\odot V(Z_v)
$$

共享投影网络将共性表示与各视图表示从 128 维映射到 32 维，得到 $H_{\mathrm{con}}$ 和 $H_v$。每个视图的特性表示为 $U_v=H_v-H_{\mathrm{con}}$。这里比较的是**同一区域的视图与共性**，图 (b) 的高通通道比较的是**同一视图中的区域与邻居**。

### (d) 联合训练

| 训练目标 | 具体计算 |
| --- | --- |
| 原始视图重构 | 将门控融合后的 $Z_v$ 送入对应的 AE 解码器，重构原始输入 $X_v$，取三个视图的平均均方误差。 |
| 视图与共性对齐 | 将同一区域的视图表示与共性表示作为正样本对，其他区域作为负样本。 |
| 差分正交 | 分别约束 POI 与流出、POI 与流入两组特性表示的交叉相关性。 |

$$
\mathcal{L}=\mathcal{L}_{\mathrm{rec}}+\lambda_1\mathcal{L}_{\mathrm{align}}+\lambda_2\mathcal{L}_{\mathrm{orth}}
$$

权重由 [configure.py](configure.py) 中各城市的 `lambda1` 和 `lambda2` 指定。

### (e) 区域表示与预测

按 **共性、POI 特性、流出特性、流入特性** 的顺序拼接四个 32 维向量。以北京为例，594 个区域得到形状为 `[594, 128]` 的表征矩阵。

$$
E_{\mathrm{region}}=[H_{\mathrm{con}}\Vert U_a\Vert U_s\Vert U_d]
$$

模型先用全城无标签数据学习区域表征。下游评估按原数据顺序进行五折岭回归，正则化系数为 1。将各折的预测合并，负预测值截为 0，再计算 MAE、RMSE 和 R²。三个任务的标签仅用于下游评估。[评估实现](tasks.py)

## 运行实验

在项目根目录运行。依赖文件对应 Windows、Python 3.11 和 CPU 版 PyTorch。

```powershell
python -m pip install -r requirement.txt
```

按城市准备数据，目录分别为 `dataset/bj/`（北京）、`dataset/xa/`（西安）和 `dataset/cd/`（成都）。同一城市的所有文件应使用相同的区域顺序。[data_utils.py](data_utils.py) 将人流概率矩阵与对应总量按列拼接。

| 数据 | 每个城市所需的文件 |
| --- | --- |
| POI 类别计数 | `poi_f.npy` |
| 流出去向分布与总量 | `source_matrix_norm.npy`、`source_sum.npy` |
| 流入来源分布与总量 | `destina_matrix_norm.npy`、`destina_sum.npy` |
| 下游任务标签 | `co2_sum.npy`、`gdp_sum.npy`、`population_sum.npy` |

### 三城默认配置

各城市独立训练 200 轮，使用 Adam，权重衰减为 0.001。对齐和正交损失的权重分别对应 $\lambda_1$ 和 $\lambda_2$。[训练配置](configure.py)

| 城市 | 区域数 | POI 类别数 | 学习率 | $\lambda_1$ | $\lambda_2$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 北京（bj） | 594 | 159 | 0.001 | 1 | 0.1 |
| 西安（xa） | 660 | 154 | 0.0001 | 0.1 | 1 |
| 成都（cd） | 836 | 162 | 0.0001 | 10 | 100 |

### 运行 B 版

以北京为例，下面的命令使用随机种子 42，每 50 轮评估一次。将 `--city bj` 改为 `--city xa` 或 `--city cd` 即可切换城市。

```powershell
python main.py --city bj --device cpu --fusion frequency --graph_ablation A0 --seed 42 --print_num 50
```

启动时确认终端显示 `Fusion: frequency` 和 `Graph Ablation: A0`。若要在相同设置下运行 [A 版](docs/figures/comsre-graph-a.png)，将融合方式改为 `--fusion saif`。A 版使用局部聚合、全局自注意力及外层门控残差，B 版直接输出三通道加权结果。

## A0–A3 图结构消融

在上面的命令中替换 `--graph_ablation` 的值即可。四组实验都使用三个视图，区别在于各分支是否沿相似图聚合邻居信息。

| 模式 | POI | 流出 | 流入 | 检验内容 |
| --- | --- | --- | --- | --- |
| **A0** | 相似图 | 相似图 | 相似图 | 三张图全部启用 |
| **A1** | 相似图 | 单位矩阵 | 单位矩阵 | 只使用 POI 邻居 |
| **A2** | 单位矩阵 | 相似图 | 相似图 | 只使用人流邻居 |
| **A3** | 单位矩阵 | 单位矩阵 | 单位矩阵 | 关闭三张相似图上的邻居传播 |

**B 版的 A3 可以用来检查高通实现。** 当 $P_v=I$ 时，$T_v-P_vT_v=0$，无偏置的高通线性层输出也应为零。低通和自身通道分别对 $T_v$ 做独立变换。A3 仍包含图编码器和融合模块，原始 ComSRE 基线需单独运行。

在 PowerShell 中可用同一个种子依次运行北京的四组消融。每组只在第 200 轮输出下游指标，方便按相同轮次比较。

```powershell
foreach ($mode in 'A0', 'A1', 'A2', 'A3') {
    python main.py --city bj --device cpu --fusion frequency --graph_ablation $mode --seed 42 --print_num 200
}
```

## 方法来源

- **ComSRE** 提供多视图注意力、共性对齐和差分正交框架。论文题为 *Multi-View Urban Region Embedding via Commonality-Specificity Disentanglement*。
- **DFCN** 提供属性与图结构并行编码、视图内融合的设计思路。[Deep Fusion Clustering Network，AAAI 2021](https://github.com/WxTu/DFCN)
- **ACM-GCN** 启发了低通、高通和自身三通道的自适应融合。[Revisiting Heterophily for Graph Neural Networks，NeurIPS 2022](https://arxiv.org/abs/2210.07606)
