"""
brain_regions.py - 脑区先验定义
========================================
为三个数据集分别定义：
  1. 通道名列表
  2. 每个Token对应的脑区名称
  3. 每个通道属于哪个Token（合理性矩阵 P）
  4. 脑区先验偏置矩阵 M_anat 的生成函数

【重要】如果你的数据集通道顺序或名称不同，需要修改这里的映射。
"""

import torch
import numpy as np


# =========================================================================
# MODMA: 128通道 EGI HydroCel Geodesic Sensor Net
# =========================================================================
# EGI系统用数字命名(E1-E128)，这里给出标准10-10位置对应的EGI通道号
# 你需要根据你实际使用的通道子集来修改

# --- EGI 128 → 标准10-10 映射表（常用通道） ---
# 如果你保留全部128通道，下面是一个参考映射
# 如果你只保留部分通道（如去除外围通道后~92个），请对应修改

EGI128_TO_1010 = {
    # 标准10-20位置
    'Fp1': 'E22',  'Fp2': 'E9',   'F7': 'E33',  'F3': 'E24',
    'Fz': 'E11',   'F4': 'E124',  'F8': 'E122', 'T7': 'E45',
    'C3': 'E36',   'Cz': 'E129',  'C4': 'E104', 'T8': 'E108',
    'P7': 'E58',   'P3': 'E52',   'Pz': 'E62',  'P4': 'E92',
    'P8': 'E96',   'O1': 'E70',   'O2': 'E83',
    # 扩展10-10位置
    'AF3': 'E23',  'AF4': 'E3',   'AF7': 'E26', 'AF8': 'E2',
    'FC1': 'E13',  'FC2': 'E112', 'FC3': 'E28', 'FC4': 'E117',
    'FC5': 'E34',  'FC6': 'E116', 'FT7': 'E38', 'FT8': 'E121',
    'CP1': 'E53',  'CP2': 'E87',  'CP3': 'E42', 'CP4': 'E93',
    'CP5': 'E47',  'CP6': 'E98',  'TP7': 'E50', 'TP8': 'E101',
    'PO3': 'E60',  'PO4': 'E85',  'PO7': 'E65', 'PO8': 'E90',
    'Oz': 'E75',   'POz': 'E72',  'CPz': 'E55', 'FCz': 'E6',
    'F1': 'E19',   'F2': 'E4',    'F5': 'E27',  'F6': 'E123',
    'P1': 'E60',   'P2': 'E85',   'P5': 'E51',  'P6': 'E97',
    'C1': 'E30',   'C2': 'E105',  'C5': 'E41',  'C6': 'E103',
}

def get_modma_region_config(channel_names, K=8):
    """
    MODMA 脑区配置
    
    参数:
        channel_names: list, 你实际使用的通道名列表
                       如果你保留了EGI原始编号，传入类似 ['E1','E2',...,'E128']
                       如果你已经映射到10-10名称，传入类似 ['Fp1','Fp2',...]
        K: int, Token数量
    
    返回:
        token_names: list, 每个Token的脑区名称
        P: np.array, 合理性矩阵 (N, K)
    
    【说明】
    由于MODMA是128通道且命名为E1-E128，脑区划分需要根据你实际保留的通道来定义。
    下面提供两种方案：
    
    方案1（推荐）：如果你将EGI通道映射到了标准10-10名称
    方案2：如果你直接使用EGI原始编号
    
    这里给出方案1（通道名已映射到标准名称）的实现。
    如果你使用原始E编号，请参照 EGI128_TO_1010 做映射。
    """
    N = len(channel_names)
    
    # K=8 的Token定义
    if K == 8:
        token_names = [
            'Left-Prefrontal',    # T0: 左前额
            'Right-Prefrontal',   # T1: 右前额
            'Left-Frontal',       # T2: 左额中
            'Right-Frontal',      # T3: 右额中
            'Central',            # T4: 中央
            'Temporal',           # T5: 颞叶
            'Parietal',           # T6: 顶叶
            'Occipital',          # T7: 枕叶
        ]
        
        # 每个Token包含的通道名集合
        # 【重要】根据你实际的通道名修改这里
        token_channels = {
            0: {'Fp1', 'AF3', 'AF7'},                          # 左前额
            1: {'Fp2', 'AF4', 'AF8'},                          # 右前额
            2: {'F3', 'F5', 'F7', 'FC3', 'FC5', 'FT7', 'F1'}, # 左额中
            3: {'F4', 'F6', 'F8', 'FC4', 'FC6', 'FT8', 'F2'}, # 右额中
            4: {'Fz', 'FCz', 'Cz', 'C1', 'C2', 'C3', 'C4', 'CPz', 'Pz'}, # 中央
            5: {'T7', 'T8', 'TP7', 'TP8', 'P7', 'P8', 'C5', 'C6'},       # 颞叶
            6: {'P3', 'P4', 'CP3', 'CP4', 'CP1', 'CP2', 'CP5', 'CP6',
                'P1', 'P2', 'P5', 'P6', 'POz'},               # 顶叶
            7: {'O1', 'O2', 'Oz', 'PO3', 'PO4', 'PO7', 'PO8'}, # 枕叶
        }
    elif K == 6:
        token_names = [
            'Left-Frontal',  'Right-Frontal', 'Central',
            'Temporal',      'Parietal',      'Occipital',
        ]
        token_channels = {
            0: {'Fp1', 'AF3', 'AF7', 'F3', 'F5', 'F7', 'FC3', 'FC5', 'FT7', 'F1'},
            1: {'Fp2', 'AF4', 'AF8', 'F4', 'F6', 'F8', 'FC4', 'FC6', 'FT8', 'F2'},
            2: {'Fz', 'FCz', 'Cz', 'C1', 'C2', 'C3', 'C4', 'CPz', 'Pz'},
            3: {'T7', 'T8', 'TP7', 'TP8', 'P7', 'P8', 'C5', 'C6'},
            4: {'P3', 'P4', 'CP3', 'CP4', 'CP1', 'CP2', 'CP5', 'CP6', 'P1', 'P2', 'P5', 'P6', 'POz'},
            5: {'O1', 'O2', 'Oz', 'PO3', 'PO4', 'PO7', 'PO8'},
        }
    else:
        raise ValueError(f"MODMA不支持 K={K}，请用 6 或 8")
    
    # 构造合理性矩阵 P
    P = _build_P_matrix(channel_names, token_channels, K)
    return token_names, P


# =========================================================================
# PRED+CT: 66通道, 扩展10-10系统
# =========================================================================

# PRED+CT 的66个通道名（你需要确认实际通道名并在此修改）
PREDCT_CHANNELS_66 = [
    'Fp1', 'Fpz', 'Fp2',
    'AF7', 'AF3', 'AFz', 'AF4', 'AF8',
    'F7', 'F5', 'F3', 'F1', 'Fz', 'F2', 'F4', 'F6', 'F8',
    'FT7', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'FT8',
    'T7', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6', 'T8',
    'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'TP8',
    'P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8',
    'PO7', 'PO3', 'POz', 'PO4', 'PO8',
    'O1', 'Oz', 'O2',
    'CB1', 'CB2',  # 小脑电极（如果有的话）
    'TP9', 'TP10', # 耳后参考附近
]
# 【重要】上面的66通道名是一个参考模板，你必须根据你数据的实际通道名进行修改！

def get_predct_region_config(channel_names, K=8):
    """
    PRED+CT 脑区配置
    参数和返回值同 get_modma_region_config
    """
    N = len(channel_names)
    
    if K == 8:
        token_names = [
            'Left-Prefrontal',  'Right-Prefrontal',
            'Left-Frontal',     'Right-Frontal',
            'Central',          'Temporal',
            'Parietal',         'Occipital',
        ]
        token_channels = {
            0: {'Fp1', 'AF3', 'AF7', 'Fpz'},
            1: {'Fp2', 'AF4', 'AF8'},
            2: {'F3', 'F5', 'F7', 'F1', 'FC3', 'FC5', 'FC1', 'FT7'},
            3: {'F4', 'F6', 'F8', 'F2', 'FC4', 'FC6', 'FC2', 'FT8'},
            4: {'Fz', 'AFz', 'FCz', 'Cz', 'C1', 'C2', 'C3', 'C4', 'CPz', 'Pz'},
            5: {'T7', 'T8', 'TP7', 'TP8', 'C5', 'C6', 'TP9', 'TP10'},
            6: {'P3', 'P4', 'P1', 'P2', 'P5', 'P6', 'P7', 'P8',
                'CP3', 'CP4', 'CP1', 'CP2', 'CP5', 'CP6', 'POz'},
            7: {'O1', 'O2', 'Oz', 'PO3', 'PO4', 'PO7', 'PO8', 'CB1', 'CB2'},
        }
    elif K == 6:
        token_names = [
            'Left-Frontal', 'Right-Frontal', 'Central',
            'Temporal',     'Parietal',      'Occipital',
        ]
        token_channels = {
            0: {'Fp1', 'AF3', 'AF7', 'F3', 'F5', 'F7', 'F1', 'FC3', 'FC5', 'FC1', 'FT7', 'Fpz'},
            1: {'Fp2', 'AF4', 'AF8', 'F4', 'F6', 'F8', 'F2', 'FC4', 'FC6', 'FC2', 'FT8'},
            2: {'Fz', 'AFz', 'FCz', 'Cz', 'C1', 'C2', 'C3', 'C4', 'CPz', 'Pz'},
            3: {'T7', 'T8', 'TP7', 'TP8', 'C5', 'C6', 'TP9', 'TP10'},
            4: {'P3', 'P4', 'P1', 'P2', 'P5', 'P6', 'P7', 'P8',
                'CP3', 'CP4', 'CP1', 'CP2', 'CP5', 'CP6', 'POz'},
            5: {'O1', 'O2', 'Oz', 'PO3', 'PO4', 'PO7', 'PO8', 'CB1', 'CB2'},
        }
    else:
        raise ValueError(f"PREDCT不支持 K={K}")
    
    P = _build_P_matrix(channel_names, token_channels, K)
    return token_names, P


# =========================================================================
# TDBRAIN: 26通道, 10-10系统
# =========================================================================

# TDBRAIN 的26个通道名（已确认）
TDBRAIN_CHANNELS_26 = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8',
    'FC3', 'FCz', 'FC4',
    'T7', 'C3', 'Cz', 'C4', 'T8',
    'CP3', 'CPz', 'CP4',
    'P7', 'P3', 'Pz', 'P4', 'P8',
    'O1', 'Oz', 'O2',
]

def get_tdbrain_region_config(channel_names=None, K=6):
    """
    TDBRAIN 脑区配置
    """
    if channel_names is None:
        channel_names = TDBRAIN_CHANNELS_26
    N = len(channel_names)
    
    if K == 6:
        token_names = [
            'Left-Frontal',   # T0: 左额叶
            'Right-Frontal',  # T1: 右额叶
            'Central',        # T2: 中央区
            'Temporal',       # T3: 颞叶
            'Parietal',       # T4: 顶叶
            'Occipital',      # T5: 枕叶
        ]
        token_channels = {
            0: {'Fp1', 'F3', 'F7', 'FC3'},         # 左额叶
            1: {'Fp2', 'F4', 'F8', 'FC4'},         # 右额叶
            2: {'Fz', 'FCz', 'C3', 'Cz', 'C4'},   # 中央区
            3: {'T7', 'T8', 'P7', 'P8'},           # 颞叶
            4: {'CPz', 'CP3', 'CP4', 'P3', 'Pz', 'P4'},  # 顶叶
            5: {'O1', 'Oz', 'O2'},                  # 枕叶
        }
    elif K == 8:
        token_names = [
            'Left-Prefrontal', 'Right-Prefrontal',
            'Left-Central',    'Right-Central',
            'Midline',         'Temporal',
            'Parietal',        'Occipital',
        ]
        token_channels = {
            0: {'Fp1', 'F3', 'F7'},
            1: {'Fp2', 'F4', 'F8'},
            2: {'FC3', 'C3', 'CP3'},
            3: {'FC4', 'C4', 'CP4'},
            4: {'Fz', 'FCz', 'Cz', 'CPz', 'Pz'},
            5: {'T7', 'T8', 'P7', 'P8'},
            6: {'P3', 'P4'},
            7: {'O1', 'Oz', 'O2'},
        }
    else:
        raise ValueError(f"TDBRAIN不支持 K={K}")
    
    P = _build_P_matrix(channel_names, token_channels, K)
    return token_names, P


# =========================================================================
# 工具函数
# =========================================================================

def _build_P_matrix(channel_names, token_channels, K):
    """
    构造合理性矩阵 P ∈ {0,1}^{N×K}
    
    P[i,k] = 1 表示通道i属于Token k的脑区（解剖合理）
    P[i,k] = 0 表示通道i不属于Token k的脑区（解剖不合理）
    
    如果某个通道不在任何Token的定义中（未被分配），它会被均匀分配到所有Token
    （即P的该行全为1），这样softmax后它等概率属于每个Token，模型会自己学。
    """
    N = len(channel_names)
    P = np.zeros((N, K), dtype=np.float32)
    
    unassigned = []
    for i, ch_name in enumerate(channel_names):
        assigned = False
        for k, ch_set in token_channels.items():
            if ch_name in ch_set:
                P[i, k] = 1.0
                assigned = True
        if not assigned:
            # 该通道不在任何脑区定义中，设为全1（均匀先验）
            P[i, :] = 1.0
            unassigned.append(ch_name)
    
    if unassigned:
        print(f"  [脑区先验警告] 以下 {len(unassigned)} 个通道未被分配到任何脑区，"
              f"将使用均匀先验（不约束）: {unassigned[:10]}{'...' if len(unassigned)>10 else ''}")
    
    return P


def build_M_anat(P, lambda_m=2.0):
    """
    根据合理性矩阵P构造脑区先验偏置矩阵 M_anat
    
    M_anat[i,k] = 0           如果 P[i,k]=1（解剖合理，不惩罚）
    M_anat[i,k] = -lambda_m   如果 P[i,k]=0（解剖不合理，惩罚）
    
    参数:
        P: np.array 或 torch.Tensor, 形状 (N, K)
        lambda_m: float, 先验偏置强度
    
    返回:
        M_anat: torch.Tensor, 形状 (N, K)
    """
    if isinstance(P, np.ndarray):
        P = torch.from_numpy(P).float()
    M_anat = -lambda_m * (1.0 - P)
    return M_anat


def get_region_config(dataset_name, channel_names, K, lambda_m=2.0):
    """
    统一接口：根据数据集名称获取脑区先验配置
    
    返回:
        token_names: list, Token脑区名称
        P: np.array, 合理性矩阵 (N, K)
        M_anat: torch.Tensor, 先验偏置矩阵 (N, K)
    """
    if dataset_name == "MODMA":
        token_names, P = get_modma_region_config(channel_names, K)
    elif dataset_name == "PREDCT":
        token_names, P = get_predct_region_config(channel_names, K)
    elif dataset_name == "TDBRAIN":
        token_names, P = get_tdbrain_region_config(channel_names, K)
    else:
        raise ValueError(f"未知数据集: {dataset_name}")
    
    M_anat = build_M_anat(P, lambda_m=lambda_m)
    print(f"  脑区先验: {dataset_name}, N={len(channel_names)}, K={K}")
    print(f"  lambda_m: {lambda_m}")
    print(f"  Token定义: {token_names}")
    print(f"  合理性矩阵P中非零比例: {P.sum()/(P.shape[0]*P.shape[1]):.2%}")
    
    return token_names, P, M_anat
