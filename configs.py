"""
configs.py - 三个数据集的超参数配置
========================================
每个数据集一套独立的超参数，核心架构（GNN Assignment + 脑区先验 + 频段特异性多头先验Attention）保持一致。
修改超参数只需改这个文件。
"""

class BaseConfig:
    """所有数据集共享的基础配置"""
    # ---- 特征 ----
    n_bands = 5           # 频段数：5频段模式（δ,θ,α,β,γ）
    n_features_per_band = 3  # 每个频段 PSD+DE+SE = 3个特征
    d = 15                # 节点特征维度 = n_bands * n_features_per_band

    # ---- 训练 ----
    optimizer = "AdamW"
    lr = 1e-3
    batch_size = 32
    max_epochs = 100
    patience = 20         # Early Stopping 耐心值
    label_smoothing = 0.1
    gamma_init = 0.1      # 先验强度γ的初始值
    lambda_m = 2.0        # 脑区先验偏置强度

    # ---- 损失系数 ----
    lambda_cut = 1.0      # MinCut聚类损失
    lambda_entropy = 0.01 # 稀疏约束
    lambda_balance = 0.1  # 均衡约束
    lambda_orth = 0.1     # 正交约束
    lambda_anat = 0.05    # 脑区先验约束

    # ---- 两阶段训练 ----
    stage1_epochs = 30    # Stage1: 不加先验Attention偏置
    gamma_warmup = 10     # Stage2: γ线性预热epoch数

    # ---- 数据增强 ----
    noise_std = 0.01       # 高斯噪声标准差
    channel_dropout = 0.1  # 通道Dropout比例

    # ---- 设备 ----
    device = "cuda"  # 改成 "cpu" 如果没有GPU

    # ---- 4频段组备选配置 ----
    # 如果要用4频段组模式，把下面的值覆盖到实例上
    # n_bands_4group = 4
    # d_4group = 12


    holdout_test_size = 0.3
    holdout_val_ratio = 0.1
    holdout_random_state = 42
    kfold_val_ratio = 0.1
    oracle_checkpoint_split = "none"
    oracle_threshold_split = "validation"
    track_test_per_epoch = False
    force_no_prior = False
    snapshot_ensemble_size = 1
    snapshot_selection_split = "validation"
    snapshot_threshold_split = "validation"
    snapshot_min_epoch = 1
    classification_loss_mode = "subject_balanced_segment"
    subject_agg_subjects_per_batch = 1
    threshold_strategy = "max_bac"
    threshold_plateau_tolerance = 0.0
    threshold_fixed_value = 0.5


class MODMAConfig(BaseConfig):
    """MODMA 数据集配置 (128通道, 53被试, LOSO)"""
    dataset_name = "MODMA"
    data_path = "data/MODMA/processed/modma_5band.pt"  # 修改为你的路径

    # ---- 数据 ----
    n_channels = 128      # EGI 128导联（去除外围后实际使用数量由你决定）
    sampling_rate = 250   # Hz
    segment_length = 4    # 秒

    # ---- 模型 ----
    d_h = 30              # 隐藏维度（5频段时需被n_heads整除，30/5=6）
    K = 8                 # Token数（功能模块数）
    n_heads = 5           # 统一使用5频段时，设为5个head
    n_layers = 1          # Transformer层数
    ffn_ratio = 2         # FFN扩展比
    dropout = 0.6         # Dropout（强正则）
    weight_decay = 0.1    # Weight Decay（强正则）

    # ---- 交叉验证 ----
    cv_method = "LOSO"    # Leave-One-Subject-Out
    n_folds = None        # LOSO不需要折数

    # ---- 说明 ----
    # MODMA只有53人，过拟合风险高，使用更紧凑的5频段配置 + 强正则
    # 5频段统一配置下，只要 d_h 能被5整除即可，30比40更紧凑


class PREDCTConfig(BaseConfig):
    """PRED+CT 数据集配置 (66通道, 122被试, 5折)"""
    dataset_name = "PREDCT"
    data_path = "data/PREDCT/processed/predct_5band.pt"

    # ---- 数据 ----
    n_channels = 66
    sampling_rate = 500   # 会重采样到250Hz
    segment_length = 4

    # ---- 模型 ----
    d_h = 40
    K = 8
    n_heads = 5           # 5频段 = 5个head（40/5=8）
    n_layers = 2
    ffn_ratio = 2
    dropout = 0.5
    weight_decay = 0.05

    # ---- 交叉验证 ----
    cv_method = "KFold"
    n_folds = 5


class TDBRAINConfig(BaseConfig):
    """TDBRAIN 数据集配置 (26通道, 380被试, 5折)"""
    dataset_name = "TDBRAIN"
    data_path = "data/TDBRAIN/processed/tdbrain_5band.pt"

    # ---- 数据 ----
    n_channels = 26
    sampling_rate = 250
    segment_length = 4

    # ---- 模型 ----
    d_h = 40
    K = 6
    n_heads = 5
    n_layers = 2
    ffn_ratio = 2
    dropout = 0.4
    weight_decay = 0.05

    # ---- 交叉验证 ----
    cv_method = "KFold"
    n_folds = 5


# ============ 配置获取函数 ============
def get_config(dataset_name):
    """根据数据集名称返回对应配置"""
    configs = {
        "MODMA": MODMAConfig,
        "PREDCT": PREDCTConfig,
        "TDBRAIN": TDBRAINConfig,
    }
    if dataset_name not in configs:
        raise ValueError(f"未知数据集: {dataset_name}，可选: {list(configs.keys())}")
    return configs[dataset_name]()
