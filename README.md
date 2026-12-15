# ComSRE-Graph 版本 C（C2）｜显式保留区域规模与 POI 属性

两个区域的出行去向占比都可能是 7:3，但一个区域有 10 次出行，另一个有 1,000 次。C2 在原始 ComSRE 的 128 维语义表示上，显式加入 **POI 总数、流出总量、流入总量** 和 **各类别 POI 数量**，让下游模型直接使用区域的活动规模与设施构成。

**运行入口**为 [run_version_c.py](run_version_c.py)。脚本加载原始 ComSRE 第 200 轮的预训练权重，提取区域表示，随后评估碳排放、GDP 和人口预测。仓库中的 [main.py](main.py) 用于 A/B 版图模型训练。

## C2 如何生成区域表示

```mermaid
flowchart LR
    A["POI 类别计数"] --> H["预训练 ComSRE"]
    B["流出去向分布与总量"] --> H
    C["流入来源分布与总量"] --> H
    A -->|求和| S["三项总量取对数<br/>按城市逐列标准化"]
    B -->|流出总量| S
    C -->|流入总量| S
    A --> F["各类别取 log1p<br/>乘以 0.1"]
    H -->|128 维| Z["按列拼接"]
    S -->|3 维| Z
    F -->|每类 1 维| Z
    Z --> T["五折岭回归<br/>碳排放 · GDP · 人口"]
```

设 $N$ 为城市区域数，$C$ 为 POI 类别数，$X$ 为形状为 $N \times C$ 的 POI 计数矩阵。每一行对应一个区域。函数 `make_c2()` 按以下顺序拼接三组特征。

$$
Z_{\mathrm{C2}}=[H \Vert S \Vert 0.1F] \in \mathbb{R}^{N \times (128+3+C)}
$$

| 特征 | 计算方式 | 每个区域的维度 |
| --- | --- | ---: |
| 语义表示 $H$ | 原始 ComSRE 将共性表示与 POI、流出、流入三个视图的特性表示拼接，每部分 32 维 | 128 |
| 区域规模 $S$ | 对 POI 总数、流出总量、流入总量分别取 $\log(1+x)$，再按全市区域逐列标准化 | 3 |
| 细粒度属性 $0.1F$ | 各类别独立计算 $F_{ic}=\log(1+X_{ic})$，所有区域共用固定系数 0.1 | $C$ |

以区域 $i$ 为例，$n_i^{out}$ 和 $n_i^{in}$ 分别取自流出和流入输入的最后一列。令 $L_i$ 表示三个总量取对数后的向量，$\mu_j$ 和 $\sigma_j$ 表示全市第 $j$ 列的均值与总体标准差。

$$
L_i=\log\left(1+\left[\sum_{c=1}^{C}X_{ic},\ n_i^{out},\ n_i^{in}\right]\right),\qquad
S_{ij}=\frac{L_{ij}-\mu_j}{\max(\sigma_j,10^{-8})}
$$

| 城市 | 城市代码 | 区域数 $N$ | POI 类别数 $C$ | C2 输出形状 |
| --- | --- | ---: | ---: | --- |
| 北京 | `bj` | 594 | 159 | `[594, 290]` |
| 西安 | `xa` | 660 | 154 | `[660, 285]` |
| 成都 | `cd` | 836 | 162 | `[836, 293]` |

## 运行 C2

### 1. 安装依赖

在仓库根目录打开 PowerShell，使用 Python 3.11 环境。依赖文件对应 Windows 和 CPU 版 PyTorch。

```powershell
python -m pip install -r requirement.txt
```

### 2. 准备数据与原始 ComSRE 权重

按以下相对路径放置仓库、城市数据和外部 ComSRE 工程。以北京为例，西安和成都分别将路径中的 `bj` 换成 `xa` 和 `cd`。

```text
工作目录/
├── comsre-graph/
│   ├── run_version_c.py
│   └── dataset/bj/
└── code/model/ComSRE-main/
    ├── model.py
    └── experiments/04_repeated_validation/results/three_cities_300/runs/
        └── bj/seed_42/checkpoints/epoch_200.pth
```

[configure.py](configure.py) 指定各城市的数据路径。[data_utils.py](data_utils.py) 将每个流量总数追加到对应分布的最后一列。同一城市的所有文件和预训练权重应使用相同的区域顺序。

| 数据 | 每座城市所需的文件 |
| --- | --- |
| POI 类别计数 | `poi_f.npy` |
| 流出去向分布和总量 | `source_matrix_norm.npy`、`source_sum.npy` |
| 流入来源分布和总量 | `destina_matrix_norm.npy`、`destina_sum.npy` |
| 下游任务标签 | `co2_sum.npy`、`gdp_sum.npy`、`population_sum.npy` |

### 3. 运行单城或三城评估

```powershell
# 默认运行北京
python run_version_c.py

# 单独运行西安或成都
python run_version_c.py --city xa
python run_version_c.py --city cd

# 依次运行北京、西安、成都
python run_version_c.py --city all
```

当前命令固定读取 **种子 42、第 200 轮**的权重。脚本检查城市、种子和轮数，再校验语义表示的 SHA-256。终端显示 `Original embedding matched: True` 表示本次提取的 $H$ 与权重文件中的历史记录一致。随后每座城市输出三行结果。

## 五个随机种子的实验结果

对每座城市分别加载种子 **42、43、44、45、46** 的第 200 轮权重，逐次提取 $H$ 并计算 C2。下表为五次评估的**均值 ± 样本标准差**，标准差按种子计算，分母为 $5-1$。复算整张表需要五组权重，分别按对应种子读取并校验 `seed_<种子>/checkpoints/epoch_200.pth`。

每次评估先使用全市无标签输入生成区域表示，再按数据原始顺序进行五折岭回归，正则化系数为 1。合并五折的样本外预测后，将负预测值截为 0，再计算各项指标。三个任务的标签仅用于下游评估。[评估实现](tasks.py)

| 城市 | 任务 | MAE ↓ | RMSE ↓ | R² ↑ |
| --- | --- | ---: | ---: | ---: |
| 北京 | 碳排放 | 192.58 ± 3.14 | 474.29 ± 11.36 | 0.3530 ± 0.0309 |
| 北京 | GDP | 120.19 ± 2.08 | 261.05 ± 4.28 | 0.3583 ± 0.0211 |
| 北京 | 人口 | 622.72 ± 13.44 | 1162.94 ± 30.99 | 0.5238 ± 0.0253 |
| 西安 | 碳排放 | 114.89 ± 1.58 | 191.37 ± 2.91 | 0.6657 ± 0.0102 |
| 西安 | GDP | 139.63 ± 2.27 | 244.54 ± 5.93 | 0.5757 ± 0.0207 |
| 西安 | 人口 | 383.93 ± 6.17 | 632.54 ± 15.69 | 0.6853 ± 0.0157 |
| 成都 | 碳排放 | 55.10 ± 2.00 | 109.28 ± 6.93 | 0.4963 ± 0.0642 |
| 成都 | GDP | 149.50 ± 2.63 | 288.48 ± 6.30 | 0.3829 ± 0.0271 |
| 成都 | 人口 | 563.39 ± 22.84 | 1093.85 ± 169.79 | 0.4092 ± 0.1875 |

对每个种子先等权平均三座城市的九项 R²，再汇总五个种子。原始 ComSRE 的平均 R² 为 **0.4290 ± 0.0445**，C2 为 **0.4945 ± 0.0346**。成都人口预测的种子间标准差最大，为 0.1875。

## 基础模型

C2 使用 *Multi-View Urban Region Embedding via Commonality-Specificity Disentanglement*（ComSRE）提取多视图共性与特性表示。
