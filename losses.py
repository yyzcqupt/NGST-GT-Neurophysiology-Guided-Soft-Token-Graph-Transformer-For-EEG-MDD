"""
losses.py - 所有损失函数
========================================
总损失 = L_cls + λ1·L_cut + λ2·L_entropy + λ3·L_balance + λ4·L_orth + λ5·L_anat
"""

import torch
import torch.nn.functional as F


def classification_loss(logits, y, sample_weights=None, label_smoothing=0.1):
    """
    分类损失（加权交叉熵 + Label Smoothing）
    
    logits: (batch, C)
    y: (batch,) 标签
    class_weights: Tensor (C,) 类别权重，None则等权
    label_smoothing: float
    """
    per_sample_loss = F.cross_entropy(
        logits,
        y,
        reduction="none",
        label_smoothing=label_smoothing,
    )

    if sample_weights is None:
        return per_sample_loss.mean()

    sample_weights = sample_weights.to(device=logits.device, dtype=per_sample_loss.dtype)
    normalizer = sample_weights.sum().clamp(min=1e-8)
    return (per_sample_loss * sample_weights).sum() / normalizer


def subject_aggregated_classification_loss(
    logits,
    y,
    subject_ids,
    class_weights=None,
    label_smoothing=0.0,
):
    """
    Subject-level aggregated BCE on the mean positive-class probability.

    This aligns the classification objective with subject-level evaluation:
    all segment probabilities from the same subject are averaged first, then
    one BCE term is computed per subject.
    """
    if subject_ids is None:
        raise ValueError("subject_ids are required for subject_aggregated classification loss.")

    if not torch.is_tensor(subject_ids):
        subject_ids = torch.as_tensor(subject_ids, device=logits.device)
    subject_ids = subject_ids.to(device=logits.device)

    pos_prob = torch.softmax(logits, dim=1)[:, 1].clamp(min=1e-6, max=1.0 - 1e-6)
    y_float = y.to(device=logits.device, dtype=pos_prob.dtype)

    unique_subjects, inverse = torch.unique(subject_ids, sorted=True, return_inverse=True)
    n_subjects = unique_subjects.shape[0]

    subj_prob_sum = torch.zeros(n_subjects, device=logits.device, dtype=pos_prob.dtype)
    subj_prob_sum.index_add_(0, inverse, pos_prob)

    subj_label_sum = torch.zeros(n_subjects, device=logits.device, dtype=pos_prob.dtype)
    subj_label_sum.index_add_(0, inverse, y_float)

    subj_counts = torch.zeros(n_subjects, device=logits.device, dtype=pos_prob.dtype)
    subj_counts.index_add_(0, inverse, torch.ones_like(pos_prob))
    subj_prob = subj_prob_sum / subj_counts.clamp(min=1.0)
    subj_target = subj_label_sum / subj_counts.clamp(min=1.0)

    if label_smoothing > 0:
        subj_target = subj_target * (1.0 - label_smoothing) + 0.5 * label_smoothing

    per_subject_loss = F.binary_cross_entropy(subj_prob, subj_target, reduction="none")

    if class_weights is None:
        return per_subject_loss.mean()

    class_weights = class_weights.to(device=logits.device, dtype=per_subject_loss.dtype)
    subj_labels_hard = (subj_label_sum > 0).long()
    subject_weights = class_weights[subj_labels_hard]
    normalizer = subject_weights.sum().clamp(min=1e-8)
    return (per_subject_loss * subject_weights).sum() / normalizer


def mincut_loss(S, W_fused):
    """
    MinCut 聚类损失
    L_cut = - Tr(S^T W S) / Tr(S^T D S)
    
    最大化簇内连接占比（有谱聚类理论保证）
    
    S: (batch, N, K) 软分配矩阵
    W_fused: (batch, N, N) 融合功能连接矩阵
    """
    # 分子: Tr(S^T W S)
    # S^T W: (batch, K, N) × (batch, N, N) → (batch, K, N)
    ST_W = torch.bmm(S.transpose(1, 2), W_fused)
    # (batch, K, N) × (batch, N, K) → (batch, K, K)
    ST_W_S = torch.bmm(ST_W, S)
    numerator = torch.diagonal(ST_W_S, dim1=-2, dim2=-1).sum(dim=-1)  # (batch,)
    
    # 分母: Tr(S^T D S), D是度矩阵
    D = W_fused.sum(dim=-1, keepdim=True)  # (batch, N, 1) 度
    # S^T D: 对每个节点的分配向量乘以度
    ST_D = (S * D).transpose(1, 2)  # (batch, K, N)  广播乘法
    ST_D_S = torch.bmm(ST_D, S)  # (batch, K, K)
    denominator = torch.diagonal(ST_D_S, dim1=-2, dim2=-1).sum(dim=-1)  # (batch,)
    
    # L_cut = -numerator / (denominator + eps)
    loss = -(numerator / (denominator + 1e-6)).mean()
    
    return loss


def entropy_loss(S):
    """
    低熵稀疏约束
    L_entropy = (1/N) Σ_i H(S_i,:)
    
    最小化每个电极分配概率的熵，让分配更尖锐
    
    S: (batch, N, K)
    """
    # H(S_i,:) = -Σ_k S_ik log(S_ik)
    eps = 1e-8
    H = -(S * torch.log(S + eps)).sum(dim=-1)  # (batch, N)
    loss = H.mean()
    return loss


def balance_loss(S):
    """
    均衡约束
    L_balance = || (1/N) S^T 1_N - (1/K) 1_K ||^2
    
    防止Token塌缩（所有电极都挤到同一Token）
    
    S: (batch, N, K)
    """
    N = S.shape[1]
    K = S.shape[2]
    
    # 每个Token的平均负载: (1/N) Σ_i S_ik
    avg_load = S.mean(dim=1)  # (batch, K)
    
    # 目标: 均匀分布 1/K
    target = torch.full_like(avg_load, 1.0 / K)
    
    loss = ((avg_load - target) ** 2).sum(dim=-1).mean()
    return loss


def orthogonal_loss(S):
    """
    正交约束
    L_orth = || S^T S / ||S^T S||_F - I_K / √K ||_F^2
    
    让不同Token的分配模式尽量正交
    
    S: (batch, N, K)
    """
    K = S.shape[2]
    
    # S^T S: (batch, K, K)
    ST_S = torch.bmm(S.transpose(1, 2), S)
    
    # 归一化
    norm = torch.norm(ST_S, dim=(-2, -1), keepdim=True).clamp(min=1e-6)
    ST_S_norm = ST_S / norm
    
    # 目标: I_K / √K
    I_K = torch.eye(K, device=S.device).unsqueeze(0) / (K ** 0.5)
    
    loss = ((ST_S_norm - I_K) ** 2).sum(dim=(-2, -1)).mean()
    return loss


def anatomy_loss(S, P):
    """
    脑区先验约束
    L_anat = (1/NK) Σ_{i,k} C_{ik} · S_{ik}
    
    C_{ik} = 1 - P_{ik}（解剖不合理则C=1，惩罚该分配）
    
    S: (batch, N, K)
    P: (N, K) 合理性矩阵
    """
    C = 1.0 - P.unsqueeze(0)  # (1, N, K) 广播
    loss = (C * S).mean()
    return loss


def compute_total_loss(
    logits,
    y,
    S,
    W_fused,
    P,
    cfg,
    sample_weights=None,
    subject_ids=None,
    subject_class_weights=None,
):
    """
    计算总损失
    
    参数:
        logits: (batch, C) 分类logits
        y: (batch,) 标签
        S: (batch, N, K) 软分配矩阵
        W_fused: (batch, N, N) 融合功能连接
        P: Tensor (N, K) 合理性矩阵
        cfg: 配置对象（包含各损失系数）
        class_weights: Tensor (C,) 类别权重
    
    返回:
        total_loss: 标量
        loss_dict: dict, 各项损失值（用于日志）
    """
    loss_mode = getattr(cfg, "classification_loss_mode", "subject_balanced_segment")
    if loss_mode == "subject_balanced_segment":
        L_cls = classification_loss(logits, y, sample_weights, cfg.label_smoothing)
    elif loss_mode == "subject_aggregated":
        L_cls = subject_aggregated_classification_loss(
            logits,
            y,
            subject_ids,
            class_weights=subject_class_weights,
            label_smoothing=cfg.label_smoothing,
        )
    else:
        raise ValueError(f"Unknown classification_loss_mode: {loss_mode}")
    L_cut = mincut_loss(S, W_fused)
    L_ent = entropy_loss(S)
    L_bal = balance_loss(S)
    L_ort = orthogonal_loss(S)
    L_ana = anatomy_loss(S, P)
    
    total = (L_cls
             + cfg.lambda_cut * L_cut
             + cfg.lambda_entropy * L_ent
             + cfg.lambda_balance * L_bal
             + cfg.lambda_orth * L_ort
             + cfg.lambda_anat * L_ana)
    
    loss_dict = {
        'total': total.item(),
        'cls': L_cls.item(),
        'cut': L_cut.item(),
        'entropy': L_ent.item(),
        'balance': L_bal.item(),
        'orth': L_ort.item(),
        'anat': L_ana.item(),
    }
    
    return total, loss_dict
