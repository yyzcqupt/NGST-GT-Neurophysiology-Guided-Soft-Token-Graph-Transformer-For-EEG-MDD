"""
model.py - NGST-GT 完整模型
========================================
Neurophysiology-Guided Soft Token Graph Transformer

模块组成:
  ① 可学习频段融合 + 节点特征编码 + 空间位置编码
  ② GNN-based 脑区先验软分配
  ③ Soft Token 生成
  ④ 多频段功能连接投影到Token空间
  ⑤ 频段特异性多头先验 Transformer
  ⑥ 图级读出 + 分类器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class NGST_GT(nn.Module):
    """
    NGST-GT 主模型
    
    参数:
        n_channels: int, 电极数 N
        d_input: int, 输入特征维度 d (如15或12)
        d_h: int, 隐藏维度
        K: int, Token数量
        n_bands: int, 频段数 B (如5或4)
        n_heads: int, Attention Head数 (建议 = n_bands 或其因子)
        n_layers: int, Transformer层数
        ffn_ratio: int, FFN扩展比
        dropout: float, Dropout率
        M_anat: Tensor, 脑区先验偏置矩阵 (N, K)
        coords: Tensor 或 None, 电极3D坐标 (N, 3)，None则不用位置编码
        gamma_init: float, 先验强度γ初始值
        n_classes: int, 类别数
    """
    
    def __init__(self, n_channels, d_input, d_h, K, n_bands, n_heads, n_layers,
                 ffn_ratio, dropout, M_anat, coords=None, gamma_init=0.1, n_classes=2):
        super().__init__()
        
        self.n_channels = n_channels
        self.d_h = d_h
        self.K = K
        self.n_bands = n_bands
        self.n_heads = n_heads
        self.n_layers = n_layers
        
        # ---- 模块① 频段融合 + 节点编码 + 位置编码 ----
        self.band_fusion = BandFusion(n_bands)
        self.node_encoder = NodeEncoder(d_input, d_h, dropout)
        
        # 位置编码（可选）
        self.use_pos_enc = (coords is not None)
        if self.use_pos_enc:
            self.pos_encoder = PositionEncoder(3, d_h)
            self.register_buffer('coords', coords)  # (N, 3) 固定不学习
        
        # ---- 模块② GNN-based 脑区先验软分配 ----
        self.gnn_assignment = GNNAssignment(d_h, K, dropout)
        self.register_buffer('M_anat', M_anat)  # (N, K) 固定不学习
        
        # ---- 模块③ Token生成（无参数，纯计算） ----
        # ---- 模块④ 多频段连接投影（无参数，纯计算） ----
        
        # ---- 模块⑤ 频段特异性多头先验Transformer ----
        self.transformer_layers = nn.ModuleList([
            BandSpecificTransformerBlock(d_h, n_heads, n_bands, ffn_ratio, dropout, gamma_init)
            for _ in range(n_layers)
        ])
        
        # ---- 模块⑥ 分类器 ----
        self.classifier = nn.Linear(d_h, n_classes)
        self.dropout_out = nn.Dropout(dropout)
        
        # ---- 温度系数（连接投影归一化用） ----
        # 每个频段一个可学习温度
        self.log_tau = nn.Parameter(torch.zeros(n_bands))
    
    def forward(self, X, W_bands, use_prior=True, prior_scale=1.0):
        """
        前向传播
        
        参数:
            X: (batch, N, d) 节点特征
            W_bands: (batch, B, N, N) 多频段功能连接
            use_prior: bool, 是否在Attention中加入先验偏置
                       Stage1训练时设为False，Stage2设为True
            prior_scale: float, 先验偏置缩放系数（用于γ warmup）
        
        返回:
            logits: (batch, n_classes) 分类logits
            S: (batch, N, K) 软分配矩阵（用于计算正则损失）
            A_priors: list of (batch, K, K), 每个频段的Token级先验连接
        """
        batch_size = X.shape[0]
        
        # ========== 模块① 频段融合 + 编码 ==========
        
        # 频段融合: (batch, B, N, N) → (batch, N, N)
        W_fused = self.band_fusion(W_bands)
        
        # 节点特征编码: (batch, N, d) → (batch, N, d_h)
        H = self.node_encoder(X)
        
        # 位置编码（如果有）
        if self.use_pos_enc:
            PE = self.pos_encoder(self.coords)  # (N, d_h)
            H = H + PE.unsqueeze(0)  # 广播到batch维
        
        # ========== 模块② GNN软分配 ==========
        
        # S: (batch, N, K)
        S = self.gnn_assignment(H, W_fused, self.M_anat)
        
        # ========== 模块③ Token生成 ==========
        
        # Z = D_S^{-1} S^T H, (batch, K, d_h)
        Z = self._generate_tokens(S, H)
        
        # ========== 模块④ 多频段连接投影 ==========
        
        # A_priors: list of B个 (batch, K, K)
        A_priors = self._project_connectivity(S, W_bands)
        
        # ========== 模块⑤ Transformer ==========
        
        for layer in self.transformer_layers:
            Z = layer(Z, A_priors, use_prior=use_prior, prior_scale=prior_scale)
        
        # ========== 模块⑥ 读出 + 分类 ==========
        
        # 均值池化: (batch, K, d_h) → (batch, d_h)
        h_G = Z.mean(dim=1)
        
        # 分类
        logits = self.classifier(self.dropout_out(h_G))  # (batch, n_classes)
        
        return logits, S, A_priors
    
    def _generate_tokens(self, S, H):
        """
        模块③: Soft Token 生成
        Z = D_S^{-1} S^T H  （归一化加权平均）
        
        S: (batch, N, K)
        H: (batch, N, d_h)
        返回: Z (batch, K, d_h)
        """
        # S^T H: (batch, K, N) × (batch, N, d_h) → (batch, K, d_h)
        ST_H = torch.bmm(S.transpose(1, 2), H)
        
        # 归一化因子: D_S = diag(S^T 1_N)
        # (batch, K) 每个Token收到的总权重
        D_S = S.sum(dim=1) + 1e-6  # (batch, K)
        
        # 归一化
        Z = ST_H / D_S.unsqueeze(-1)  # (batch, K, d_h)
        
        return Z
    
    def _project_connectivity(self, S, W_bands):
        """
        模块④: 多频段功能连接投影到Token空间
        A^{prior,(b)} = S^T W^{(b)} S   对每个频段b
        然后做 log(1+·) 归一化
        
        S: (batch, N, K)
        W_bands: (batch, B, N, N)
        返回: list of B个 (batch, K, K)
        """
        A_priors = []
        tau = F.softplus(self.log_tau) + 0.1  # 温度系数, 确保>0
        
        for b in range(self.n_bands):
            W_b = W_bands[:, b, :, :]  # (batch, N, N)
            
            # S^T W^{(b)}: (batch, K, N) × (batch, N, N) → (batch, K, N)
            ST_W = torch.bmm(S.transpose(1, 2), W_b)
            
            # (batch, K, N) × (batch, N, K) → (batch, K, K)
            A_prior = torch.bmm(ST_W, S)
            
            # 归一化: log(1+·) / tau
            A_prior = torch.log1p(A_prior) / tau[b]
            
            A_priors.append(A_prior)
        
        return A_priors


# =========================================================================
# 子模块定义
# =========================================================================

class BandFusion(nn.Module):
    """
    模块①-a: 可学习频段融合
    W^{fused} = Σ_b w_b · W^{(b)}, w = softmax(u)
    """
    def __init__(self, n_bands):
        super().__init__()
        # 可学习的频段权重（初始化为0，softmax后等权）
        self.u = nn.Parameter(torch.zeros(n_bands))
    
    def forward(self, W_bands):
        """
        W_bands: (batch, B, N, N)
        返回: W_fused (batch, N, N)
        """
        w = F.softmax(self.u, dim=0)  # (B,)
        # w[None, :, None, None] → (1, B, 1, 1) 广播
        W_fused = (W_bands * w[None, :, None, None]).sum(dim=1)  # (batch, N, N)
        return W_fused
    
    def get_weights(self):
        """获取归一化后的频段权重（用于可解释性分析）"""
        return F.softmax(self.u, dim=0).detach().cpu().numpy()


class NodeEncoder(nn.Module):
    """
    模块①-b: 节点特征编码器
    H = LayerNorm(Dropout(GELU(X W1 + b1)) W2 + b2)
    """
    def __init__(self, d_input, d_h, dropout):
        super().__init__()
        self.fc1 = nn.Linear(d_input, d_h)
        self.fc2 = nn.Linear(d_h, d_h)
        self.ln = nn.LayerNorm(d_h)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, X):
        """X: (batch, N, d) → H: (batch, N, d_h)"""
        H = self.dropout(F.gelu(self.fc1(X)))
        H = self.ln(self.fc2(H))
        return H


class PositionEncoder(nn.Module):
    """
    模块①-c: 空间位置编码
    PE = GELU(p W_p1 + b_p1) W_p2 + b_p2
    
    输入电极3D坐标（固定），输出位置编码向量
    """
    def __init__(self, d_coord, d_h):
        super().__init__()
        self.fc1 = nn.Linear(d_coord, d_h)
        self.fc2 = nn.Linear(d_h, d_h)
    
    def forward(self, coords):
        """coords: (N, 3) → PE: (N, d_h)"""
        PE = F.gelu(self.fc1(coords))
        PE = self.fc2(PE)
        return PE


class GNNAssignment(nn.Module):
    """
    模块②: GNN-based 脑区先验软分配
    
    H^{gnn} = GELU(Ŵ H W_gnn)     (1层GCN)
    S = softmax(H^{gnn} W_s + M_anat)
    """
    def __init__(self, d_h, K, dropout):
        super().__init__()
        self.gcn_weight = nn.Linear(d_h, d_h, bias=True)
        self.assign_weight = nn.Linear(d_h, K, bias=True)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, H, W_fused, M_anat):
        """
        H: (batch, N, d_h) 节点特征
        W_fused: (batch, N, N) 融合后的功能连接
        M_anat: (N, K) 脑区先验偏置矩阵
        
        返回: S (batch, N, K) 软分配矩阵
        """
        # ---- 构造归一化邻接矩阵 Ŵ ----
        batch_size, N, _ = H.shape
        
        # 加自环: W̃ = W + I
        I_N = torch.eye(N, device=H.device).unsqueeze(0)  # (1, N, N)
        W_tilde = W_fused + I_N
        
        # 度矩阵: D̃_ii = Σ_j W̃_ij
        D_tilde = W_tilde.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # (batch, N, 1)
        D_inv_sqrt = 1.0 / torch.sqrt(D_tilde)  # (batch, N, 1)
        
        # 对称归一化: Ŵ = D̃^{-1/2} W̃ D̃^{-1/2}
        W_hat = W_tilde * D_inv_sqrt * D_inv_sqrt.transpose(1, 2)
        
        # ---- GCN: H^{gnn} = GELU(Ŵ H W_gnn) ----
        # (batch, N, N) × (batch, N, d_h) → (batch, N, d_h)
        H_agg = torch.bmm(W_hat, H)
        H_gnn = F.gelu(self.gcn_weight(H_agg))
        H_gnn = self.dropout(H_gnn)
        
        # ---- Assignment logits ----
        L_assign = self.assign_weight(H_gnn)  # (batch, N, K)
        
        # ---- 加脑区先验偏置 + softmax ----
        # M_anat: (N, K) → 广播到 (batch, N, K)
        S = F.softmax(L_assign + M_anat.unsqueeze(0), dim=-1)  # (batch, N, K)
        
        return S


class BandSpecificTransformerBlock(nn.Module):
    """
    模块⑤: 频段特异性多头先验 Transformer Block
    
    每个Attention Head由特定频段的功能连接先验引导:
    A_h = softmax(Q_h K_h^T / √d_k + γ_h · Â^{prior,(b(h))})
    
    频段-Head映射策略:
    - 如果 n_heads == n_bands: 一一对应, head h → band h
    - 如果 n_heads != n_bands: 循环分配, head h → band (h % n_bands)
    """
    def __init__(self, d_h, n_heads, n_bands, ffn_ratio, dropout, gamma_init):
        super().__init__()
        self.d_h = d_h
        self.n_heads = n_heads
        self.n_bands = n_bands
        self.d_k = d_h // n_heads
        
        assert d_h % n_heads == 0, f"d_h({d_h}) 必须能被 n_heads({n_heads}) 整除"
        
        # Q, K, V 投影
        self.W_Q = nn.Linear(d_h, d_h, bias=False)
        self.W_K = nn.Linear(d_h, d_h, bias=False)
        self.W_V = nn.Linear(d_h, d_h, bias=False)
        self.W_O = nn.Linear(d_h, d_h, bias=False)
        
        # 可学习的先验强度系数 γ_h（每个head一个）
        self.gamma = nn.Parameter(torch.full((n_heads,), gamma_init))
        
        # 频段-Head映射
        self.band_map = [h % n_bands for h in range(n_heads)]
        
        # FFN
        d_ff = d_h * ffn_ratio
        self.ffn = nn.Sequential(
            nn.Linear(d_h, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_h),
        )
        
        # LayerNorm
        self.ln1 = nn.LayerNorm(d_h)
        self.ln2 = nn.LayerNorm(d_h)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, Z, A_priors, use_prior=True, prior_scale=1.0):
        """
        Z: (batch, K, d_h) Token表示
        A_priors: list of B个 (batch, K, K)
        use_prior: bool, 是否加先验偏置
        
        返回: Z_out (batch, K, d_h)
        """
        batch, K, d_h = Z.shape
        
        # ---- Multi-Head Attention ----
        Q = self.W_Q(Z).view(batch, K, self.n_heads, self.d_k).transpose(1, 2)  # (B, H, K, d_k)
        key = self.W_K(Z).view(batch, K, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(Z).view(batch, K, self.n_heads, self.d_k).transpose(1, 2)
        
        # 数据驱动的Attention logits
        scale = self.d_k ** 0.5
        E = torch.matmul(Q, key.transpose(-2, -1)) / scale  # (B, H, K, K)
        
        # 加入频段特异性先验偏置
        if use_prior and A_priors is not None:
            for h in range(self.n_heads):
                b_idx = self.band_map[h]  # 该head对应的频段
                E[:, h, :, :] = (
                    E[:, h, :, :]
                    + prior_scale * self.gamma[h] * A_priors[b_idx]
                )
        
        A = F.softmax(E, dim=-1)  # (B, H, K, K)
        A = self.dropout(A)
        
        # Attention输出
        O = torch.matmul(A, V)  # (B, H, K, d_k)
        O = O.transpose(1, 2).contiguous().view(batch, K, d_h)  # (B, K, d_h)
        O = self.W_O(O)
        
        # 残差 + LayerNorm
        Z = self.ln1(Z + self.dropout(O))
        
        # FFN + 残差 + LayerNorm
        Z = self.ln2(Z + self.dropout(self.ffn(Z)))
        
        return Z
    
    def get_gamma(self):
        """获取先验强度系数（用于可解释性分析）"""
        return self.gamma.detach().cpu().numpy()


# =========================================================================
# 模型构建辅助函数
# =========================================================================

def build_model(cfg, M_anat, coords=None):
    """
    根据配置构建 NGST-GT 模型
    
    参数:
        cfg: 配置对象（来自configs.py）
        M_anat: Tensor, (N, K) 脑区先验偏置矩阵
        coords: Tensor 或 None, (N, 3) 电极3D坐标
    
    返回:
        model: NGST_GT 实例
    """
    model = NGST_GT(
        n_channels=cfg.n_channels,
        d_input=cfg.d,
        d_h=cfg.d_h,
        K=cfg.K,
        n_bands=cfg.n_bands,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        ffn_ratio=cfg.ffn_ratio,
        dropout=cfg.dropout,
        M_anat=M_anat,
        coords=coords,
        gamma_init=cfg.gamma_init,
        n_classes=2,
    )
    
    # 打印模型信息
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  模型参数量: {n_params:,}")
    print(f"  配置: d_h={cfg.d_h}, K={cfg.K}, n_heads={cfg.n_heads}, "
          f"n_layers={cfg.n_layers}, n_bands={cfg.n_bands}")
    
    return model
