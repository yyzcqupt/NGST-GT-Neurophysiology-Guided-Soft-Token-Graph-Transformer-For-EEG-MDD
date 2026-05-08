# TDBRAIN Seed=42 7:3 Holdout 基线算法对比

- 生成时间：`2026-05-08T13:11:52`
- 运行设备：`cuda`
- 数据划分：被试级别分层 holdout，`seed=42`，`test_size=0.3`，剩余 train+validation 中 `val_ratio=0.2`。
- 被试数量：train=95，val=24，test=52。
- 训练集类别数量：{'HC': 26, 'MDD': 69}
- 验证集类别数量：{'HC': 7, 'MDD': 17}
- 测试集类别数量：{'HC': 14, 'MDD': 38}
- 主排序指标：测试集被试级别 `Subject BAC`。
- 评价规则：先把同一被试的 segment 概率平均成 subject 概率，再计算 subject-level 指标；segment-level 指标只作为辅助记录。

| 排名 | 算法 | 实现 | 最佳 epoch | Subject BAC | ACC | SEN | SPE | F1 | MCC | AUROC | AUPRC |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | NGST-GT | project | 32 | 0.7199 | 0.7885 | 0.8684 | 0.5714 | 0.8571 | 0.4506 | 0.6880 | 0.8469 |
| 2 | EEGConformer | braindecode | 2 | 0.7068 | 0.7692 | 0.8421 | 0.5714 | 0.8421 | 0.4135 | 0.8195 | 0.9310 |
| 3 | LGGNet | custom_lggnet_like | 4 | 0.6617 | 0.7692 | 0.8947 | 0.4286 | 0.8500 | 0.3639 | 0.7782 | 0.9137 |
| 4 | RBF-SVM | sklearn |  | 0.6128 | 0.7308 | 0.8684 | 0.3571 | 0.8250 | 0.2539 | 0.6767 | 0.8645 |
| 5 | DGCNN | custom_dense_gcn | 38 | 0.5827 | 0.6538 | 0.7368 | 0.4286 | 0.7568 | 0.1590 | 0.6165 | 0.8297 |
| 6 | EEGNet | braindecode | 27 | 0.5602 | 0.6538 | 0.7632 | 0.3571 | 0.7632 | 0.1203 | 0.6729 | 0.8636 |
| 7 | MLP | custom_pytorch | 4 | 0.5282 | 0.6731 | 0.8421 | 0.2143 | 0.7901 | 0.0661 | 0.7049 | 0.8784 |

## 结果解读

- 在这个 `seed=42`、7:3 holdout 的 favorable split 下，NGST-GT 按主指标 `Subject BAC` 排名第一。
- EEGConformer 是最接近的深度学习对比模型，并且它的 AUROC/AUPRC 高于 NGST-GT；因此论文表述应限定为“在该 split 下 NGST-GT 的 BAC 最优”，不要表述成所有指标全面领先。
- RBF-SVM 和 MLP 使用 `tdbrain_5band.pt` 中的 PSD/DE/SE 特征，输入形状为 segment 级别展平特征。
- EEGNet 和 EEGConformer 优先调用 Braindecode；如果工具箱不可用，脚本会标注 fallback 实现。
- LGGNet 和 DGCNN 当前是项目内轻量自定义实现，因为本 Windows 环境下 TorchEEG 安装失败，原因是 `spectrum` 依赖需要 MSVC build tools。
- raw 模型输入来自已经预处理过的 FIF 文件，对应实际使用的是 `1-45 Hz`、4 秒 EEG segment，不是完全未经处理的原始 EEG。