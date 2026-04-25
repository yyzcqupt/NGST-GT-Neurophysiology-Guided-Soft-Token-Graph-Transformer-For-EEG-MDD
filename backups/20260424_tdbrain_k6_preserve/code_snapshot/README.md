# NGST-GT: Neurophysiology-Guided Soft Token Graph Transformer
# 神经生理引导的软Token图Transformer —— EEG抑郁症识别

## 项目结构
```
ngst_gt_project/
├── README.md              # 本说明文件
├── configs.py             # 三个数据集的配置（超参数、路径等）
├── brain_regions.py       # 脑区先验定义（三个数据集各一套）
├── preprocess.py          # 预处理脚本（从原始EEG到模型输入）
├── dataset.py             # PyTorch Dataset 类
├── model.py               # NGST-GT 完整模型
├── losses.py              # 所有损失函数
├── metrics.py             # 所有评估指标
├── train.py               # 训练与评估逻辑
├── main.py                # 主入口（一键运行）
└── data/                  # 预处理后的数据存放目录（需自行创建）
    ├── MODMA/
    │   └── processed/     # 存放 .pt 文件
    ├── PREDCT/
    │   └── processed/
    └── TDBRAIN/
        └── processed/
```

## 数据准备流程

### Step 1: 预处理原始EEG（用preprocess.py或自行处理）

预处理后，每个数据集需要生成一个 `.pt` 文件（PyTorch格式），包含以下内容：

```python
{
    "X":          torch.FloatTensor,  # 形状 (总段数, N, d)       节点特征
    "W_bands":    torch.FloatTensor,  # 形状 (总段数, B, N, N)    多频段功能连接
    "y":          torch.LongTensor,   # 形状 (总段数,)            标签 0=NC, 1=MDD
    "subject_ids": torch.LongTensor,  # 形状 (总段数,)            被试编号(0,1,2,...)
    "n_channels": int,                # 通道数 N
    "channel_names": list,            # 通道名列表 ['Fp1','Fp2',...]
}
```

### 各字段说明

- **X**: 每个4秒段、每个电极的特征向量
  - 5频段模式 (d=15): [PSD_δ, PSD_θ, PSD_α, PSD_β, PSD_γ, DE_δ, DE_θ, DE_α, DE_β, DE_γ, SE_δ, SE_θ, SE_α, SE_β, SE_γ]
  - 4频段组模式 (d=12): [PSD_slow, PSD_α, PSD_β, PSD_γ, DE_slow, DE_α, DE_β, DE_γ, SE_slow, SE_α, SE_β, SE_γ]

- **W_bands**: 每个4秒段、每个频段的 wPLI 功能连接矩阵
  - 5频段模式 (B=5): [W_δ, W_θ, W_α, W_β, W_γ]
  - 4频段组模式 (B=4): [W_slow, W_α, W_β, W_γ]
  - 每个矩阵对称、对角线为0、取值[0,1]

- **y**: 0=正常对照(NC), 1=抑郁症(MDD)

- **subject_ids**: 每个段属于哪个被试（整数编号从0开始），用于被试级交叉验证

### Step 2: 将 .pt 文件放到对应目录

例如：`data/MODMA/processed/modma_5band.pt`

### Step 3: 修改 configs.py 中的路径

修改 `data_path` 指向你的 .pt 文件。

### Step 4: 运行

```bash
# 训练 MODMA（LOSO）
python main.py --dataset MODMA

# 训练 PRED+CT（5折）
python main.py --dataset PREDCT

# 训练 TDBRAIN（5折）
python main.py --dataset TDBRAIN
```

## 频段定义

### 5频段模式（默认）
| 编号 | 名称 | 频率范围 |
|------|------|----------|
| 0 | δ (delta) | 1-4 Hz |
| 1 | θ (theta) | 4-8 Hz |
| 2 | α (alpha) | 8-13 Hz |
| 3 | β (beta) | 13-30 Hz |
| 4 | γ (gamma) | 30-45 Hz |

### 4频段组模式（备选）
| 编号 | 名称 | 频率范围 | 说明 |
|------|------|----------|------|
| 0 | Slow (δ+θ) | 1-8 Hz | 合并delta和theta |
| 1 | α (alpha) | 8-13 Hz | |
| 2 | β (beta) | 13-30 Hz | |
| 3 | γ (gamma) | 30-45 Hz | |

## 依赖库
```
torch >= 1.12
numpy
scipy
scikit-learn
mne (仅预处理需要)
```
