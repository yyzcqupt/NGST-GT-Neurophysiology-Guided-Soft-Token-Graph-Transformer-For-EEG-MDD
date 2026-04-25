"""
main.py - 主入口
========================================
用法:
    python main.py --dataset MODMA
    python main.py --dataset PREDCT
    python main.py --dataset TDBRAIN
    
    # 指定GPU
    python main.py --dataset MODMA --device cuda:0
    
    # 使用CPU
    python main.py --dataset MODMA --device cpu
"""

import argparse
import torch
import numpy as np
import random

from configs import get_config
from dataset import EEGDataset
from train import run_experiment


def set_seed(seed=42):
    """固定随机种子，保证可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    # ---- 解析命令行参数 ----
    parser = argparse.ArgumentParser(description='NGST-GT: EEG抑郁症识别')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=['MODMA', 'PREDCT', 'TDBRAIN'],
                        help='数据集名称')
    parser.add_argument('--device', type=str, default=None,
                        help='设备 (cuda/cpu)，默认使用配置文件中的设置')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    args = parser.parse_args()
    
    # ---- 固定随机种子 ----
    set_seed(args.seed)
    
    # ---- 加载配置 ----
    cfg = get_config(args.dataset)
    if args.device is not None:
        cfg.device = args.device
    
    print("=" * 60)
    print(f"  NGST-GT - {cfg.dataset_name}")
    print(f"  CV方法: {cfg.cv_method}")
    print(f"  设备: {cfg.device}")
    print("=" * 60)
    
    # ---- 加载数据 ----
    data_dict = EEGDataset.load_from_pt(cfg.data_path)
    
    # 检查数据与配置是否匹配
    actual_N = data_dict['X'].shape[1]
    actual_d = data_dict['X'].shape[2]
    actual_B = data_dict['W_bands'].shape[1]
    
    print(f"\n  数据检查:")
    print(f"    通道数 N: 配置={cfg.n_channels}, 数据={actual_N}")
    print(f"    特征维度 d: 配置={cfg.d}, 数据={actual_d}")
    print(f"    频段数 B: 配置={cfg.n_bands}, 数据={actual_B}")
    
    # 自动调整配置以匹配数据
    if actual_N != cfg.n_channels:
        print(f"    [自动调整] n_channels: {cfg.n_channels} → {actual_N}")
        cfg.n_channels = actual_N
    if actual_d != cfg.d:
        print(f"    [自动调整] d: {cfg.d} → {actual_d}")
        cfg.d = actual_d
    if actual_B != cfg.n_bands:
        print(f"    [自动调整] n_bands: {cfg.n_bands} → {actual_B}")
        cfg.n_bands = actual_B
        # 如果频段数变了，可能需要调整head数
        if cfg.d_h % actual_B == 0:
            cfg.n_heads = actual_B
            print(f"    [自动调整] n_heads: → {cfg.n_heads}")
    
    # 检查 d_h 是否能被 n_heads 整除
    if cfg.d_h % cfg.n_heads != 0:
        old_dh = cfg.d_h
        # 找一个能整除的d_h
        cfg.d_h = cfg.n_heads * (cfg.d_h // cfg.n_heads)
        if cfg.d_h == 0:
            cfg.d_h = cfg.n_heads * 8
        print(f"    [自动调整] d_h: {old_dh} → {cfg.d_h} (确保能被n_heads={cfg.n_heads}整除)")
    
    # ---- 运行实验 ----
    results = run_experiment(data_dict, cfg)
    
    print("\n" + "=" * 60)
    print("  实验完成!")
    print("=" * 60)
    
    return results


if __name__ == "__main__":
    main()
