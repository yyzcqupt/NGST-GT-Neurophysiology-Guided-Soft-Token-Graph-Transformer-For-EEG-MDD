"""
preprocess.py - EEG 预处理模板
========================================
将原始EEG数据处理为模型输入格式。

【重要】这是一个模板脚本，你需要根据自己的数据路径和格式进行修改。
主要修改的地方已用 ★★★ 标注。

预处理流程:
1. 加载原始EEG → 2. 带通滤波(1-45Hz) → 3. 陷波滤波(50Hz) → 
4. 重采样到250Hz → 5. 重参考(平均参考) → 6. 分段(4s无重叠) → 
7. 伪迹剔除(±100μV) → 8. 提取特征(PSD/DE/SE + wPLI)

输出: 一个 .pt 文件，格式见 README.md
"""

import os
import numpy as np
import torch
import mne
from scipy.signal import welch, hilbert
from scipy.signal import butter, sosfiltfilt
from scipy.stats import entropy as sp_entropy


# =========================================================================
# 频段定义
# =========================================================================

# 5频段模式
BANDS_5 = {
    'delta': (1, 4),
    'theta': (4, 8),
    'alpha': (8, 12),
    'beta':  (12, 30),
    'gamma': (30, 45),
}

SE_HIST_BINS = 50

# 4频段组模式（备选）
BANDS_4 = {
    'slow':  (1, 8),    # δ+θ 合并
    'alpha': (8, 13),
    'beta':  (13, 30),
    'gamma': (30, 45),
}


# =========================================================================
# 特征提取函数
# =========================================================================

def compute_psd_features(segment, sfreq, bands, se_hist_bins=SE_HIST_BINS):
    """
    计算PSD、DE、SE特征
    
    参数:
        segment: np.array, 形状 (N, T), N个通道、T个时间点的一个段
        sfreq: float, 采样率
        bands: dict, 频段定义 如 {'delta': (1,4), 'theta': (4,8), ...}
    
    返回:
        features: np.array, 形状 (N, 3*B), 每个通道每个频段的 [PSD, DE, SE]
    """
    N, T = segment.shape
    B = len(bands)
    features = np.zeros((N, 3 * B), dtype=np.float32)

    # 频域特征统一基于 Welch 功率谱
    freqs, pxx = welch(
        segment,
        fs=sfreq,
        nperseg=min(T, int(sfreq * 2)),
        noverlap=min(T // 2, int(sfreq)),
        axis=1,
    )  # pxx: (N, F)

    for b_idx, (_, (fmin, fmax)) in enumerate(bands.items()):
        idx_band = np.where((freqs >= fmin) & (freqs < fmax))[0]
        if len(idx_band) == 0:
            continue

        pxx_band = pxx[:, idx_band]  # (N, F_band)
        freqs_band = freqs[idx_band]

        # PSD: 频段内积分功率谱密度
        psd_val = np.trapz(pxx_band, freqs_band, axis=1)
        features[:, b_idx] = psd_val.astype(np.float32)

        # DE: 先带通到该频段，再用时域方差计算 0.5 * log(2πeσ²)
        sos = butter(4, [fmin, fmax], btype='bandpass', fs=sfreq, output='sos')
        segment_band = sosfiltfilt(sos, segment, axis=1)
        sigma2 = np.var(segment_band, axis=1) + 1e-12
        de_val = 0.5 * np.log(2 * np.pi * np.e * sigma2)
        features[:, B + b_idx] = de_val.astype(np.float32)

        # SE: 带通后时域振幅的直方图 Shannon entropy，使用 log2
        se_val = np.zeros(N, dtype=np.float32)
        for ch_idx in range(N):
            hist, _ = np.histogram(segment_band[ch_idx], bins=se_hist_bins)
            prob = hist.astype(np.float64)
            prob_sum = prob.sum()
            if prob_sum > 0:
                prob /= prob_sum
                prob = prob[prob > 0]
                se_val[ch_idx] = float(-np.sum(prob * np.log2(prob)))
        features[:, 2 * B + b_idx] = se_val

    return features


def compute_wpli(segment, sfreq, bands):
    """
    计算多频段 wPLI (weighted Phase Lag Index) 功能连接矩阵
    
    参数:
        segment: np.array, 形状 (N, T)
        sfreq: float, 采样率
        bands: dict, 频段定义
    
    返回:
        W_bands: np.array, 形状 (B, N, N), B个频段的wPLI矩阵
    """
    N, T = segment.shape
    B = len(bands)
    W_bands = np.zeros((B, N, N), dtype=np.float32)
    
    for b_idx, (band_name, (fmin, fmax)) in enumerate(bands.items()):
        # 对当前频段带通滤波
        filtered = mne.filter.filter_data(
            segment.astype(np.float64), sfreq, fmin, fmax,
            method='fir', fir_window='hamming', verbose=False
        )
        
        # Hilbert变换提取解析信号
        analytic = hilbert(filtered, axis=1)
        
        # 计算所有通道对的wPLI
        for i in range(N):
            for j in range(i + 1, N):
                # 互谱密度的虚部
                cross_spec = analytic[i] * np.conj(analytic[j])
                imag_cross = np.imag(cross_spec)
                
                # wPLI 公式
                numerator = np.abs(np.mean(imag_cross))
                denominator = np.mean(np.abs(imag_cross))
                if denominator > np.finfo(np.float64).eps:
                    wpli_val = numerator / denominator
                else:
                    wpli_val = 0.0
                
                W_bands[b_idx, i, j] = wpli_val
                W_bands[b_idx, j, i] = wpli_val  # 对称
    
    return W_bands


# =========================================================================
# 主预处理流程
# =========================================================================

def preprocess_dataset(
    raw_data_dir,     # ★★★ 原始数据目录
    output_path,      # ★★★ 输出 .pt 文件路径
    channel_names,    # ★★★ 你要使用的通道名列表
    sfreq_target=250, # 目标采样率
    segment_sec=4,    # 段长（秒）
    artifact_threshold=100e-6,  # 伪迹阈值（微伏→伏特）
    bands=None,       # 频段定义，默认5频段
    band_mode='5band', # '5band' 或 '4band'
    apply_segment_zscore=False,  # 原始片段z-score默认关闭，避免改变PSD/DE物理含义
):
    """
    预处理一个数据集
    
    ★★★ 你需要修改 load_raw_eeg() 函数来适配你的数据格式 ★★★
    """
    if bands is None:
        bands = BANDS_5 if band_mode == '5band' else BANDS_4
    
    B = len(bands)
    d = 3 * B  # 特征维度
    N = len(channel_names)
    
    all_X = []       # 所有段的节点特征
    all_W = []       # 所有段的功能连接矩阵
    all_y = []       # 所有段的标签
    all_subj = []    # 所有段的被试编号
    
    # ★★★ 这里你需要自己实现数据加载逻辑 ★★★
    # 下面是一个示例框架，你需要根据你的数据格式修改
    
    subjects = get_subject_list(raw_data_dir)  # ★★★ 获取被试列表
    
    for subj_idx, subj_info in enumerate(subjects):
        print(f"  处理被试 {subj_idx+1}/{len(subjects)}: {subj_info['id']}")
        
        # ★★★ 加载原始EEG数据 ★★★
        raw = load_raw_eeg(subj_info)  # 返回 mne.io.Raw 对象
        
        # 选取指定通道
        raw.pick_channels(channel_names, ordered=True)
        
        # 带通滤波 1-45 Hz
        raw.filter(1, 45, method='fir', fir_window='hamming', verbose=False)
        
        # 陷波滤波 50 Hz（如果你的数据是60Hz工频环境则改为60）
        raw.notch_filter(50, verbose=False)
        
        # 重采样到目标采样率
        if raw.info['sfreq'] != sfreq_target:
            raw.resample(sfreq_target, verbose=False)
        
        # 重参考到平均参考
        raw.set_eeg_reference('average', verbose=False)
        
        # 获取数据 (N, T_total)
        data = raw.get_data()  # 单位: 伏特
        
        # 分段（4秒，无重叠）
        n_samples_per_seg = int(sfreq_target * segment_sec)
        n_segments = data.shape[1] // n_samples_per_seg
        
        for seg_idx in range(n_segments):
            start = seg_idx * n_samples_per_seg
            end = start + n_samples_per_seg
            segment = data[:, start:end]  # (N, T_seg)
            
            # 伪迹剔除：如果任意通道的振幅超过阈值，丢弃该段
            if np.max(np.abs(segment)) > artifact_threshold:
                continue
            
            # 提取节点特征
            feature_segment = segment
            if apply_segment_zscore:
                seg_mean = segment.mean(axis=1, keepdims=True)
                seg_std = segment.std(axis=1, keepdims=True) + 1e-10
                feature_segment = (segment - seg_mean) / seg_std

            X_seg = compute_psd_features(feature_segment, sfreq_target, bands)  # (N, d)
            
            # 提取功能连接矩阵
            W_seg = compute_wpli(segment, sfreq_target, bands)  # (B, N, N)
            
            all_X.append(X_seg)
            all_W.append(W_seg)
            all_y.append(subj_info['label'])  # ★★★ 0=NC, 1=MDD
            all_subj.append(subj_idx)
    
    # 转换为Tensor并保存
    data_dict = {
        'X': torch.FloatTensor(np.stack(all_X)),           # (总段数, N, d)
        'W_bands': torch.FloatTensor(np.stack(all_W)),     # (总段数, B, N, N)
        'y': torch.LongTensor(all_y),                       # (总段数,)
        'subject_ids': torch.LongTensor(all_subj),          # (总段数,)
        'n_channels': N,
        'channel_names': channel_names,
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(data_dict, output_path)
    
    print(f"\n  保存完成: {output_path}")
    print(f"  总段数: {len(all_y)}, NC段数: {sum(1 for y in all_y if y==0)}, "
          f"MDD段数: {sum(1 for y in all_y if y==1)}")
    print(f"  被试数: {len(subjects)}, X形状: {data_dict['X'].shape}, "
          f"W形状: {data_dict['W_bands'].shape}")
    return data_dict


# =========================================================================
# ★★★ 以下函数需要你根据自己的数据格式实现 ★★★
# =========================================================================

def get_subject_list(raw_data_dir):
    """
    ★★★ 获取被试列表 ★★★
    
    返回: list of dict, 每个dict包含:
        - 'id': str, 被试ID
        - 'label': int, 0=NC, 1=MDD
        - 'file_path': str, 数据文件路径
    
    示例:
    return [
        {'id': 'sub001', 'label': 1, 'file_path': '/path/to/sub001.set'},
        {'id': 'sub002', 'label': 0, 'file_path': '/path/to/sub002.set'},
        ...
    ]
    """
    raise NotImplementedError(
        "请实现 get_subject_list() 函数！\n"
        "该函数需要返回被试列表，每个元素包含 id, label, file_path 等信息。\n"
        "参考上方注释中的示例格式。"
    )


def load_raw_eeg(subj_info):
    """
    ★★★ 加载单个被试的原始EEG数据 ★★★
    
    参数:
        subj_info: dict, 包含被试信息（从get_subject_list返回）
    
    返回:
        raw: mne.io.Raw 对象
    
    示例（根据你的数据格式选一个）:
    
    # .set 文件 (EEGLAB格式)
    raw = mne.io.read_raw_eeglab(subj_info['file_path'], preload=True)
    
    # .edf 文件
    raw = mne.io.read_raw_edf(subj_info['file_path'], preload=True)
    
    # .fif 文件
    raw = mne.io.read_raw_fif(subj_info['file_path'], preload=True)
    
    # .bdf 文件
    raw = mne.io.read_raw_bdf(subj_info['file_path'], preload=True)
    
    return raw
    """
    raise NotImplementedError(
        "请实现 load_raw_eeg() 函数！\n"
        "该函数需要返回一个 mne.io.Raw 对象。\n"
        "参考上方注释中的示例代码。"
    )


# =========================================================================
# 命令行入口（可选）
# =========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("EEG 预处理脚本")
    print("=" * 60)
    print()
    print("请先实现 get_subject_list() 和 load_raw_eeg() 函数，")
    print("然后调用 preprocess_dataset() 进行预处理。")
    print()
    print("示例调用:")
    print("  preprocess_dataset(")
    print("      raw_data_dir='path/to/MODMA/raw/',")
    print("      output_path='data/MODMA/processed/modma_5band.pt',")
    print("      channel_names=['E22','E9','E33',...],  # 你的通道名")
    print("      band_mode='5band',")
    print("  )")
