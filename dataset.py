"""
dataset.py - PyTorch Dataset 类
========================================
加载预处理后的 .pt 数据文件，支持数据增强。
"""

import torch
from torch.utils.data import Dataset
import numpy as np


class EEGDataset(Dataset):
    """
    EEG 抑郁症识别数据集
    
    参数:
        X: Tensor, (样本数, N, d) 节点特征
        W_bands: Tensor, (样本数, B, N, N) 多频段功能连接
        y: Tensor, (样本数,) 标签
        subject_ids: Tensor, (样本数,) 被试编号
        augment: bool, 是否做数据增强（仅训练时开启）
        noise_std: float, 高斯噪声标准差
        channel_dropout: float, 通道Dropout比例
    """
    
    def __init__(self, X, W_bands, y, subject_ids,
                 augment=False, noise_std=0.01, channel_dropout=0.1):
        self.X = X
        self.W_bands = W_bands
        self.y = y
        self.subject_ids = subject_ids
        self.augment = augment
        self.noise_std = noise_std
        self.channel_dropout = channel_dropout
    
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        x = self.X[idx].clone()           # (N, d)
        w = self.W_bands[idx].clone()      # (B, N, N)
        y = self.y[idx]
        subj = self.subject_ids[idx]
        
        if self.augment:
            # 数据增强1: 高斯噪声
            if self.noise_std > 0:
                x = x + torch.randn_like(x) * self.noise_std
            
            # 数据增强2: 通道Dropout（随机把部分电极特征置零）
            N = x.shape[0]
            N = x.shape[0]
            if self.channel_dropout > 0:
                n_drop = int(N * self.channel_dropout)
                if n_drop > 0:
                    drop_idx = torch.randperm(N)[:n_drop]
                    x[drop_idx] = 0.0
        
        return x, w, y, subj
    
    @staticmethod
    def load_from_pt(pt_path):
        """
        从 .pt 文件加载数据
        
        返回:
            data_dict: dict, 包含 X, W_bands, y, subject_ids 等
        """
        print(f"  加载数据: {pt_path}")
        data = torch.load(pt_path, map_location='cpu')
        
        print(f"  X: {data['X'].shape}, W_bands: {data['W_bands'].shape}")
        print(f"  标签分布: NC={int((data['y']==0).sum())}, MDD={int((data['y']==1).sum())}")
        print(f"  被试数: {len(torch.unique(data['subject_ids']))}")
        
        return data


def make_datasets(data_dict, train_indices, val_indices, test_indices, cfg):
    """
    根据样本索引创建训练/验证/测试 Dataset
    
    参数:
        data_dict: dict, 从 .pt 文件加载的数据
        train_indices: list/array, 训练样本索引
        val_indices: list/array, 验证样本索引（可以为空列表）
        test_indices: list/array, 测试样本索引
        cfg: 配置对象
    
    返回:
        train_dataset, val_dataset, test_dataset
    """
    X, W, y, subj = data_dict['X'], data_dict['W_bands'], data_dict['y'], data_dict['subject_ids']
    
    train_ds = EEGDataset(
        X[train_indices], W[train_indices], y[train_indices], subj[train_indices],
        augment=True, noise_std=cfg.noise_std, channel_dropout=cfg.channel_dropout,
    )
    
    val_ds = None
    if len(val_indices) > 0:
        val_ds = EEGDataset(
            X[val_indices], W[val_indices], y[val_indices], subj[val_indices],
            augment=False,
        )
    
    test_ds = EEGDataset(
        X[test_indices], W[test_indices], y[test_indices], subj[test_indices],
        augment=False,
    )
    
    return train_ds, val_ds, test_ds
