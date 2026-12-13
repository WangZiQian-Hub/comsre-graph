import csv
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from sklearn.utils import shuffle

import random
from tasks import *

# 新加模块：图构建相关函数
from build_graphs import build_poi_graph, build_flow_graph, normalize_graph
from graph_encoder import GraphEncoder, GraphDecoder
from saif import SAIF, FrequencySAIF


class Autoencoder(nn.Module):
    """AutoEncoder module that projects features to latent space."""

    def __init__(self,
                 encoder_dim,
                 activation='relu',
                 batchnorm=False):
        """Constructor.

        Args:
          encoder_dim: Should be a list of ints, hidden sizes of
            encoder network, the last element is the size of the latent representation.
          activation: Including "sigmoid", "tanh", "relu", "leakyrelu". We recommend to
            simply choose relu.
          batchnorm: if provided should be a bool type. It provided whether to use the
            batchnorm in autoencoders.
        """
        super(Autoencoder, self).__init__()

        self._dim = len(encoder_dim) - 1
        self._activation = activation
        self._batchnorm = batchnorm

        encoder_layers = []
        for i in range(self._dim):
            encoder_layers.append(
                nn.Linear(encoder_dim[i], encoder_dim[i + 1]))

            # 仅在非最后一层添加 BN 和激活，保证 latent 层线性
            if i == self._dim - 1:
                continue

            if self._batchnorm:
                encoder_layers.append(nn.BatchNorm1d(encoder_dim[i + 1]))
            if self._activation == 'sigmoid':
                encoder_layers.append(nn.Sigmoid())
            elif self._activation == 'leakyrelu':
                encoder_layers.append(nn.LeakyReLU(0.2, inplace=True))
            elif self._activation == 'tanh':
                encoder_layers.append(nn.Tanh())
            elif self._activation == 'relu':
                encoder_layers.append(nn.ReLU())
            else:
                raise ValueError('Unknown activation type %s' % self._activation)
        self._encoder = nn.Sequential(*encoder_layers)

        decoder_dim = [i for i in reversed(encoder_dim)]
        decoder_layers = []
        for i in range(self._dim):
            decoder_layers.append(
                    nn.Linear(decoder_dim[i], decoder_dim[i + 1]))

            # 最后一层（输出 x_hat）不添加激活/BN
            if i == self._dim - 1:
                continue
            if self._batchnorm:
                decoder_layers.append(nn.BatchNorm1d(decoder_dim[i + 1]))
            if self._activation == 'sigmoid':
                decoder_layers.append(nn.Sigmoid())
            elif self._activation == 'leakyrelu':
                decoder_layers.append(nn.LeakyReLU(0.2, inplace=True))
            elif self._activation == 'tanh':
                decoder_layers.append(nn.Tanh())
            elif self._activation == 'relu':
                decoder_layers.append(nn.ReLU())
            else:
                raise ValueError('Unknown activation type %s' % self._activation)
        self._decoder = nn.Sequential(*decoder_layers)

    def encoder(self, x):
        """Encode sample features.

            Args:
              x: [num, feat_dim] float tensor.

            Returns:
              latent: [n_nodes, latent_dim] float tensor, representation Z.
        """
        latent = self._encoder(x)
        return latent

    def decoder(self, latent):
        """Decode sample features.

            Args:
              latent: [num, latent_dim] float tensor, representation Z.

            Returns:
              x_hat: [n_nodes, feat_dim] float tensor, reconstruction x.
        """
        x_hat = self._decoder(latent)
        return x_hat

    def forward(self, x):
        """Pass through autoencoder.

            Args:
              x: [num, feat_dim] float tensor.

            Returns:
              latent: [num, latent_dim] float tensor, representation Z.
              x_hat:  [num, feat_dim] float tensor, reconstruction x.
        """
        latent = self.encoder(x)
        x_hat = self.decoder(latent)
        return x_hat, latent


def device_as(t1, t2):
    return t1.to(t2.device)


# 新添加模块：给一个视图使用的一套 IGAE + SAIF
class GraphViewBranch(nn.Module):
    def __init__(self, input_dim, latent_dim, fusion='saif'):
        super().__init__()

        # IGAE 图编码器
        self.encoder = GraphEncoder(input_dim, latent_dim)

        # B 版：高低频自适应融合 SAIF
        if fusion == 'frequency':
            self.saif = FrequencySAIF(latent_dim)
            self.gate_logit = None
        # A 版：原来的 SAIF 与门控残差融合
        elif fusion =='saif':
            self.saif = SAIF()
            self.gate_logit = nn.Parameter(torch.logit(torch.tensor(0.10)))
        else:
            raise ValueError(f'Unknown fusion: {fusion}')
        

    def forward(self, e, graph_x, adj):
        # 1. 通过 IGAE 图编码器得到图表示 G_v
        g = self.encoder(graph_x, adj)   # IGAE 输出 G_v
        # 2. 通过 SAIF 模块融合属性表示和图表示
        z_saif = self.saif(e, g, adj)    # SAIF 输出

        # 3. B版直接输出三通道自适应融合结果
        if self.gate_logit is None:
            return z_saif
        
        # A版：门控残差融合
        gate = torch.sigmoid(self.gate_logit)
        z = (1.0 - gate) * e + gate * z_saif   
        return z


class ComSRE(nn.Module):
    """ReCP module."""

    def __init__(self, config):
        """
        Args:
          config: parameters defined in configure.py.
        """
        super(ComSRE, self).__init__()
        self._config = config
        self.city = config['city']
        self.poi_k = config['training']['poi_k']  # 新添加参数：POI 相似图的邻居数量
        self.flow_k = config['training']['flow_k']  # 新添加参数：流量相似图的邻居数量
        self.embedding_size = config['Autoencoder']['arch1'][-1]

        if self._config['Autoencoder']['arch1'][-1] != self._config['Autoencoder']['arch2'][-1]:
            raise ValueError('Inconsistent latent dim!')

        # View-specific autoencoders
        config['Autoencoder']['arch1'][0] = config[config['city']]['category_num']  # 把encoder的第一个输入维度设置为类别数量
        config['Autoencoder']['arch2'][0] = config[config['city']]['region_num'] + 1  # 把encoder的第一个输入维度设置为区域数量加1
        if 'flow_dim' in config[self.city]:
            config['Autoencoder']['arch2'][0] = config[self.city]['flow_dim']
        
        self.autoencoder_a = Autoencoder(config['Autoencoder']['arch1'],
                                         config['Autoencoder']['activations1'], config['Autoencoder']['batchnorm'])  # POI encoder维度变化 arch1=[159, 256, 128]
        self.autoencoder_s = Autoencoder(config['Autoencoder']['arch2'],
                                         config['Autoencoder']['activations2'], config['Autoencoder']['batchnorm'])  # 人流 encoder维度变化 arch2=[660, 256, 128]
        self.autoencoder_d = Autoencoder(config['Autoencoder']['arch2'],
                                         config['Autoencoder']['activations2'], config['Autoencoder']['batchnorm'])

        self.V = 3
        self.tau_I = 0.5
        self.latent_dim = config['Autoencoder']['arch1'][-1]
        self.con_dim = config['training']['con_dim']

        # 模块2.1 Common Subspace Progection 公共子空间投影
        self.proj = nn.Sequential(
            nn.Linear(self.latent_dim, self.latent_dim),
            nn.ReLU(),
            nn.Linear(self.latent_dim, self.con_dim),
        )

        self.W_k = nn.Linear(self.latent_dim, self.latent_dim)
        self.W_v = nn.Linear(self.latent_dim, self.latent_dim)

        poi_dim = config['Autoencoder']['arch1'][0]  # POI 视图的输入维度, 即类别数量, xa:154
        flow_dim = config['Autoencoder']['arch2'][0]  # 流量视图的输入维度, 即区域数量加1, xa:661

        # 初始化三个视图的图分支模块
        # 获取图融合方式
        fusion = config.get("fusion", "saif")
        # POI 视图
        self.poi_branch = GraphViewBranch(poi_dim, self.latent_dim, fusion)
        # 流出视图
        self.out_branch = GraphViewBranch(flow_dim, self.latent_dim, fusion)
        # 流入视图
        self.in_branch = GraphViewBranch(flow_dim, self.latent_dim, fusion)


    def to_device(self, device):
        """ to cuda if gpu is used """
        self.autoencoder_a.to(device)
        self.autoencoder_s.to(device)
        self.autoencoder_d.to(device)
        self.W_k.to(device)
        self.W_v.to(device)
        self.proj.to(device)


    # 模块1.2 Region-specific Attentive Fusion 区域特定的注意力融合
    def attention_fusion(self, view1, view2, view3):
        N = view1.shape[0]
        Z_list_encoded = [view1, view2, view3]
        Z_stack = torch.stack(Z_list_encoded, dim=1)  # stack 会新增一个维度，专门表示视图。xa:[660 区域, 3 视图, 128 特征]

        # 对三个视图取平均，得到 Query
        q = torch.mean(Z_stack, dim=1)  # xa:(660, 3, 128) → (660, 128)

        scores_list = []
        for v_idx in range(self.V):  # self.V = 3，依次遍历 POI、流出、流入三个视图
            z_v = Z_list_encoded[v_idx]
            z_v_Wk = self.W_k(z_v)  # 使用线性层 W_k，将当前视图表示转换成 Key。 (660, 128)
            score_v = torch.sum(q * z_v_Wk, dim=1) / (self.latent_dim ** 0.5)  # score_v 的形状为 (660,)
            scores_list.append(score_v)  # 将当前视图的660个区域得分加入列表

        # 将三个视图的得分堆叠起来，形成最终的得分矩阵。xa:[660 区域, 3 视图]
        scores = torch.stack(scores_list, dim=1)

        A = F.softmax(scores, dim=1)
        projected_Z_for_c_list = [self.W_v(Z_v) for Z_v in Z_list_encoded]  # 使用线性层 W_v，将每个视图表示转换成 Value。xa:3 份 (660, 128) 的数据
        projected_Z_for_c_stack = torch.stack(projected_Z_for_c_list, dim=1)  # xa:[660 区域, 3 视图, 128 特征] 
        Z_con = torch.sum(A.unsqueeze(2) * projected_Z_for_c_stack, dim=1)  # A.unsqueeze(2)：(660, 3)→(660, 3, 1)
        
        """                       
        权重：       (660, 3,   1)
        Value：      (660, 3, 128)
                        ↓ 相乘    
        加权结果：   (660, 3, 128)
        sum 后：     (660, 128)   
        """                       

        # 最终得到的 Z_con 形状为 (660, 128)
        return Z_con


    # 新增模块：流量图特征提取
    # 对流入、流出数据进行预处理，为 IGAE 准备输入特征。现在的人流数据形状是 [660, 661]
    """
    假设某个区域的数据是：
    [0.01, 0.03, 0.15, ..., 0.02, 15000]
    前面的数值通常小于 1，而最后一个数值可能达到几万。
    直接输入图编码器，可能导致总量对特征变换产生过大的影响。
    """
    @staticmethod
    def flow_graph_features(x):
        profile = x[:, :-1]  # 分离出行比例和流出总量
        volume = x[:, -1:]
    
        # 对出行比例开方并缩放  ，使小概率输入有合适的数值尺度。
        profile_feature = torch.sqrt(profile * profile.size(1))  # profile.size(1)表示矩阵的列数，也就是区域数量N。
        """
        也就是说，只要原始概率行的和为 1，
        无论一个城市有594个区域、660个区域还是836个区域，经过变换后，每行特征的均方根都是1。
        """
    
        # 对流出总量进行处理。压缩总量的长尾，再在本城区域间标准化。
        log_volume = torch.log1p(volume)
        volume_feature = (  # 标准化。使用的是 Z-score 标准化
            (log_volume - log_volume.mean())
            / log_volume.std(unbiased=False).clamp_min(1e-6)
        )
    
        return torch.cat([profile_feature, volume_feature], dim=1)  # 重新拼接，得到最终的节点特征
    """
      原始流出特征 X_out [660, 661]
                   │
            ┌──────┴──────┐
            ↓             ↓
        出行比例         流出总量
        [660,660]       [660,1]
            │             │
         开方缩放       log1p
            │             │
            │          标准化
            ↓             ↓
        [660,660]       [660,1]
            └──────┬──────┘
                    ↓
                按列拼接
                    ↓
         图节点特征 X_out_g [660,661]
                    ↓
                IGAE 编码器
                    ↓
            图表示 G_out [660,128] 
    """


    # 新加模块
    def encode_a(self, xs, graphs):
        x_poi, x_out, x_in = xs
        p_poi, p_out, p_in = graphs

        # ① 原始属性 → 原有 AE 编码器，三个 E_v 都是 [N, 128]
        e_poi = self.autoencoder_a.encoder(x_poi)  # poi
        e_out = self.autoencoder_s.encoder(x_out)  # 流出
        e_in = self.autoencoder_d.encoder(x_in)  # 流入

        # ② 每个视图用自己的图、IGAE 和 SAIF，得到三个 Z_v
        z_poi = self.poi_branch(e_poi, torch.log1p(x_poi), p_poi)
        z_out = self.out_branch(e_out, self.flow_graph_features(x_out), p_out)
        z_in = self.in_branch(e_in, self.flow_graph_features(x_in), p_in)

        # ③ 三个融合后的视图向量 → 原有区域注意力 → 共性
        z_con = self.attention_fusion(z_poi, z_out, z_in)
        h_con = self.proj(z_con)  # [N, 32]

        # ④ 同一个投影网络分别处理三个 Z_v
        views = (z_poi, z_out, z_in)
        h_views = tuple(self.proj(z) for z in views)
        differences = tuple(h_v - h_con for h_v in h_views)

        return views, h_views, h_con, differences  # 返回三个视图向量、投影后的视图向量、共性向量以及每个视图与共性向量的差值


    # 模块2.2 Contrastive Alignment 对比对齐
    def contrastive_loss(self, view1, view2, view3, H_con, temperature=0.1, eps=1e-8):
        views = [view1, view2, view3]
        N = H_con.size(0)

        h_con_norm = F.normalize(H_con, p=2, dim=1)
        info_loss_total = 0.0

        for index, H_v in enumerate(views):
            h_v_norm = F.normalize(H_v, p=2, dim=1)
            similarity = torch.mm(h_con_norm, h_v_norm.t()) / temperature  # [N, N]
            exp_sim = torch.exp(similarity)

            pos = torch.diag(exp_sim)  # [N]
            denom = exp_sim.sum(dim=1)
            info_loss = -torch.mean(torch.log(pos / (denom + eps)))
            info_loss_total += info_loss

        info_loss_total = info_loss_total / len(views)

        return info_loss_total


    # 模块3.2 Multi-view Orthogonality 多视图正交性
    def uniqueness_loss(self, view1, view2, view3, H_con):
        U_list = [view1, view2, view3]
        loss_inter_unique_total = 0
        N = H_con.shape[0]

        for i in range(self.V):
            for j in range(i + 1, self.V):
                if i == 1 and j == 2:
                    continue
                input1 = U_list[i]
                input2 = U_list[j]
                batch_size = input1.size(0)
                input1 = input1.view(batch_size, -1)
                input2 = input2.view(batch_size, -1)

                # Zero mean
                input1_mean = torch.mean(input1, dim=0, keepdims=True)
                input2_mean = torch.mean(input2, dim=0, keepdims=True)
                input1 = input1 - input1_mean
                input2 = input2 - input2_mean

                input1_l2_norm = torch.norm(input1, p=2, dim=1, keepdim=True).detach()
                input1_l2 = input1.div(input1_l2_norm.expand_as(input1) + 1e-6)

                input2_l2_norm = torch.norm(input2, p=2, dim=1, keepdim=True).detach()
                input2_l2 = input2.div(input2_l2_norm.expand_as(input2) + 1e-6)

                diff_loss = torch.mean((input1_l2.t().mm(input2_l2) / N).pow(2))
                loss_inter_unique_total += diff_loss

        loss_inter_unique_total = loss_inter_unique_total / 2

        return loss_inter_unique_total

    def fit(self, config, redata, xs,
              optimizer, device, on_check=None, flow_profiles=None):

        self.train()
        """
        self.train() 会让整个模型进入训练模式，包括：
            - 三个 AE 编码器。
            - 三个 IGAE 编码器。
            - 三个 SAIF 模块。
            - 注意力融合模块。
            - 共享投影网络。
        """
        
        # 1. 新添加模块:构建相似图                                                             
        poi_graph = build_poi_graph(xs[0], self.poi_k)  # 构建 POI 相似图，形状为 (N, N)       
        outflow = xs[1][:, :-1].detach().cpu().numpy()  # 流出矩阵，去掉最后一列的总量         
        outflow_graph = build_flow_graph(outflow if flow_profiles is None else flow_profiles[0], self.flow_k)
        inflow = xs[2][:, :-1].detach().cpu().numpy()                                          
        inflow_graph = build_flow_graph(inflow if flow_profiles is None else flow_profiles[1], self.flow_k)

        # 加自环并进行归一化
        graphs = (                                                                             
            normalize_graph(poi_graph, xs[0]),                                                 
            normalize_graph(outflow_graph, xs[1]),                                     
            normalize_graph(inflow_graph, xs[2]),                                      
        )     

        # 2. 图结构消融实验
        p_poi, p_out, p_in = graphs  # 第一步：将归一化后的图分别赋值给 p_poi, p_out, p_in
        identity = torch.eye(p_poi.size(0), dtype=p_poi.dtype, device=p_poi.device)  # 第二步：单位矩阵

        # 第三步：获取当前消融实验编号
        ablation = config['graph_ablation']

        # 第四步：根据实验编号选择传播矩阵
        if ablation == 'A0':
            # 完整模型
            graphs = (p_poi, p_out, p_in)

        elif ablation == 'A1':
            # 只有 POI 相似图进行邻居传播
            graphs = (p_poi, identity, identity)

        elif ablation == 'A2':
            # 只有流出、流入相似图进行邻居传播
            graphs = (identity, p_out, p_in)

        elif ablation == 'A3':
            # 三个视图均只进行自身传播
            graphs = (identity, identity, identity)

        else:
            raise ValueError(f"Unknown ablation experiment: {ablation}")

        # 第五步：检查当前实际使用的图
        print("=" * 60)
        print("Graph ablation:", ablation)

        for name, p in zip(['POI', 'OUT', 'IN'], graphs):
        
            # 统计非对角线上的正权重数量
            edge_count = (p > 0).sum() - (p.diagonal() > 0).sum()

            # 统计每一行的权重之和
            row_sum = p.sum(dim=1)

            print(
                f"{name} | "
                f"shape = {tuple(p.shape)} | "
                f"edges = {edge_count.item()} | "
                f"row_sum = [{row_sum.min().item():.4f}, "
                f"{row_sum.max().item():.4f}]"
            )

        print("=" * 60)

        
        for epoch in range(config['training']['epoch']):
            # 模块一：Multi-view Representation Learning 多视图表征学习
            # encoder 输入数据，得到各模态的嵌入表示                   
            # 构成：两层 MLP                                           
            ## poi_emb = self.autoencoder_a.encoder(xs[0])  # xa:[660, 128]
            ## s_emb = self.autoencoder_s.encoder(xs[1])  # 流出表示。输入的xs[1]形状[660,661]，最后一行加入了总量。xa:[660, 128]
            ## d_emb = self.autoencoder_d.encoder(xs[2])  # 流入表示。输入的xs[2]形状[660,661]，最后一行加入了总量。xa:[660, 128]

            
            # 模块1.2 Region-specific Attentive Fusion 区域特定的注意力融合
            # 构成：一次 qkv                                               
            ## Z_con = self.attention_fusion(poi_emb, s_emb, d_emb)

            # Contrastive Loss
            ## H_poi = self.proj(poi_emb)
            ## H_s = self.proj(s_emb)
            ## H_d = self.proj(d_emb)      
            ## H_con = self.proj(Z_con)

            # 3. 新添加：前向传播
            views, h_views, h_con, differences = self.encode_a(xs, graphs)
            """
            views 包含: z_poi, z_out, z_in, 用于“重构损失”计算
            h_views 包含: h_poi, h_out, h_in, 用于“对比损失”计算
            h_con 包含: 投影后的共性表示, 用于“对比损失”计算
            differences 包含: u_poi, u_out, u_in, 用于“差分正交损失”计算
            """

            # 拆解
            z_poi, z_out, z_in = views
            h_poi, h_out, h_in = h_views
            u_poi, u_out, u_in = differences

            # 4. 损失计算

            # 损失1：原始重构损失，用原始encoder的特征来计算，Reconstruction Loss
            recon1 = F.mse_loss(self.autoencoder_a.decoder(z_poi), xs[0])      
            recon2 = F.mse_loss(self.autoencoder_s.decoder(z_out), xs[1])        
            recon3 = F.mse_loss(self.autoencoder_d.decoder(z_in), xs[2])        
            recon_loss = (recon1 + recon2 + recon3) / 3                          

            # 损失2：对比学习损失，用 SAIF 后的投影向量计算
            cl_loss = self.contrastive_loss(h_poi, h_out, h_in, h_con)

            # 损失3：差分正交损失，用每个视图与共性向量的差值计算
            loss_inter_unique = self.uniqueness_loss(u_poi, u_out, u_in, h_con)

            # 总损失
            loss = recon_loss + config[self.city]['lambda1'] * cl_loss + config[self.city]['lambda2'] * loss_inter_unique

            # 5. 反向传播与参数更新
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            
            # 6. 评估模型 evalution
            if (epoch + 1) % config['print_num'] == 0:
                if on_check is not None:
                    on_check(epoch + 1, self, graphs)
                    continue

                print(
                    "Epoch : {:.0f}/{:.0f} ===>Loss = {:.4f}, ===>recon Loss = {:.4f}, ===>cl Loss = {:.4f},===>inter_unique Loss = {:.4f}".format(
                        (epoch + 1), config['training']['epoch'], loss, recon_loss, cl_loss,
                        loss_inter_unique))
                self.test(config, xs[0], xs[1], xs[2], graphs)


    # 获取最终区域嵌入向量 [660, 128]
    def region_embeddings(self, attribute_m, source_matrix, destina_matrix, graphs):
        previous_mode = self.training
        self.eval()
        try:
            with torch.no_grad():
                xs = (attribute_m, source_matrix, destina_matrix)
                _, _, h_con, differences = self.encode_a(xs, graphs)
                region_emb = torch.cat([h_con, *differences], dim=1)
                return region_emb.cpu().numpy()
        finally:
            self.train(previous_mode)


    def test(self, config, attribute_m, source_matrix, destina_matrix, graphs):
        region_emb = self.region_embeddings(attribute_m, source_matrix, destina_matrix, graphs)
        return (*self.predictions(region_emb), region_emb)

    def predictions(self, region_emb):
        print("co2_sum Prediction")
        prediction1 = predict_task(emb=region_emb, label=np.load(self._config[self.city]['co2_sum_path']),
                                   name='co2')
        print('==========================================>')
        print("gdp_sum Prediction")
        prediction2 = predict_task(emb=region_emb, label=np.load(self._config[self.city]['gdp_sum_path']),
                                   name='gdp')
        print('==========================================>')
        print("population_sum Prediction")
        prediction3 = predict_task(emb=region_emb, label=np.load(self._config[self.city]['population_sum_path']),
                                   name='popu')
        return prediction1, prediction2, prediction3
