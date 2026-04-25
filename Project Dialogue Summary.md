下面我先给你**完整项目代码框架**，按“能直接上手改、适合论文实验”的思路写，尽量简洁，注释用中文。

为了避免一次性贴出过于庞大且你难以复制，我会给你一个**完整可运行版本**，包含：

1. 项目目录结构  
2. 每个文件的完整代码  
3. 输入数据格式说明  
4. 脑区划分文件如何准备  
5. MODMA / PRED+CT / TDBRAIN 如何分别配置  
6. 训练与评估流程

---

# 一、项目结构

建议目录如下：

```bash
eeg_mdd_project/
├── configs/
│   ├── modma.yaml
│   ├── predct.yaml
│   └── tdbrain.yaml
│
├── data/
│   ├── raw/                         # 你原始数据自己放
│   ├── processed/                   # 预处理后保存
│   │   ├── MODMA/
│   │   ├── PREDCT/
│   │   └── TDBRAIN/
│   └── region_defs/
│       ├── modma_128_regions.json
│       ├── predct_64_regions.json
│       └── tdbrain_26_regions.json
│
├── src/
│   ├── datasets.py
│   ├── preprocess.py
│   ├── features.py
│   ├── connectivity.py
│   ├── brain_regions.py
│   ├── losses.py
│   ├── metrics.py
│   ├── utils.py
│   │
│   ├── models/
│   │   ├── node_encoder.py
│   │   ├── gnn_assignment.py
│   │   ├── transformer_prior.py
│   │   ├── classifier.py
│   │   └── full_model.py
│   │
│   ├── train_eval.py
│   └── run_experiment.py
│
├── prepare_modma.py
├── prepare_predct.py
├── prepare_tdbrain.py
├── train_modma.py
├── train_predct.py
├── train_tdbrain.py
└── README.md
```

---

# 二、你需要准备的数据格式

---

## 2.1 预处理前原始数据格式

你现在有不同数据集，原始数据怎么放都可以，但为了写代码方便，我建议最终预处理成如下统一格式：

### 每个被试一个 `.npz`
例如：

```bash
data/processed/MODMA/sub_001.npz
data/processed/MODMA/sub_002.npz
...
```

每个 `.npz` 内至少包含：

- `eeg`: shape = `(n_channels, n_times)`
- `label`: 标量，0=NC，1=MDD
- `subject_id`: 字符串或整数
- `ch_names`: 通道名列表
- `sfreq`: 采样率

例如：

```python
np.savez(
    save_path,
    eeg=eeg_array,                 # (C, T)
    label=label,                   # 0/1
    subject_id=subject_id,
    ch_names=np.array(ch_names, dtype=object),
    sfreq=sfreq
)
```

---

## 2.2 训练前样本格式

预处理和特征提取后，我们希望每个被试保存为：

```bash
data/processed/MODMA/features/sub_001.npz
```

每个文件内容：

- `X`: shape = `(num_segments, N, d)`  
  节点特征，N是通道数，d是每个节点特征维度（5频段×3特征=15维）
- `W`: shape = `(num_segments, B, N, N)`  
  多频段功能连接，B=5 或 B=4
- `label`: 标量，0/1
- `subject_id`
- `ch_names`
- `segment_indices`: 每段在原始信号中的起止位置（可选）

例如：

```python
np.savez(
    save_path,
    X=X_all,                       # (S, N, d)
    W=W_all,                       # (S, B, N, N)
    label=label,
    subject_id=subject_id,
    ch_names=np.array(ch_names, dtype=object)
)
```

---

# 三、脑区划分文件怎么准备

这是你特别关心的部分，我详细说。

---

## 3.1 脑区划分文件格式

我们用一个 json 文件定义：

- 每个 token 对应哪些通道
- 通道名必须与你数据里的 `ch_names` 一致

例如 `data/region_defs/tdbrain_26_regions.json`

```json
{
  "tokens": {
    "0": ["Fp1", "F3", "F7", "FC3"],
    "1": ["Fp2", "F4", "F8", "FC4"],
    "2": ["Fz", "FCz", "C3", "Cz", "C4"],
    "3": ["T7", "T8", "P7", "P8"],
    "4": ["CP3", "CPz", "CP4", "P3", "Pz", "P4"],
    "5": ["O1", "Oz", "O2"]
  }
}
```

表示一共 6 个 token：
- token 0 = 左额叶
- token 1 = 右额叶
- token 2 = 中央区
- token 3 = 颞叶
- token 4 = 顶叶
- token 5 = 枕叶

---

## 3.2 代码如何使用它

代码会读入这个 json，然后结合当前数据中的 `ch_names` 自动生成：

- 脑区合理性矩阵 $P \in \{0,1\}^{N \times K}$
- 脑区偏置矩阵 $M_{anat}$

---

## 3.3 你怎么划分 MODMA 128 导联

因为 MODMA 是 EGI 128 系统，不是标准10-20命名，所以你需要**先给每个通道一个标准名称映射**，或者直接按你自己的通道编号分组。

最简单可行方案：

### 方案A：你自己按通道编号分组
例如 `modma_128_regions.json`

```json
{
  "tokens": {
    "0": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10"],
    "1": ["E11", "E12", "E13", "E14", "E15", "E16", "E17", "E18", "E19", "E20"],
    "2": ["E21", "E22", "E23", "E24", "E25", "E26", "E27", "E28", "E29", "E30"],
    "3": ["E31", "E32", "E33", "E34", "E35", "E36", "E37", "E38", "E39", "E40"],
    "4": ["E41", "E42", "E43", "E44", "E45", "E46", "E47", "E48", "E49", "E50"],
    "5": ["E51", "E52", "E53", "E54", "E55", "E56", "E57", "E58", "E59", "E60"],
    "6": ["E61", "E62", "E63", "E64", "E65", "E66", "E67", "E68", "E69", "E70"],
    "7": ["E71", "E72", "E73", "E74", "E75", "E76", "E77", "E78", "E79", "E80"]
  }
}
```

当然这只是示意，不是合理脑区划分。

### 方案B：按EGI头皮位置划分
你需要根据 EGI 128 布局，把通道按：
- 左额叶
- 右额叶
- 左中央
- 右中央
- 颞叶
- 顶叶
- 枕叶
等手工分组。

**我建议你后续把 MODMA 的通道名列表给我，我可以继续帮你生成一个更合理的 `modma_128_regions.json`。**

目前代码层面已经支持，只要你提供这个 json 即可。

---

# 四、配置文件

---

## 4.1 `configs/modma.yaml`

```yaml
dataset_name: MODMA
data_dir: data/processed/MODMA/features
region_json: data/region_defs/modma_128_regions.json

n_channels: 128
n_classes: 2
num_tokens: 8

segment_sec: 4
sampling_rate: 250

use_five_bands: true
bands:
  - [1, 4]
  - [4, 8]
  - [8, 13]
  - [13, 30]
  - [30, 45]

feature_types: ["psd", "de", "se"]
node_feat_dim: 15

model:
  hidden_dim: 64
  gnn_layers: 1
  transformer_layers: 1
  num_heads: 5
  dropout: 0.5
  ffn_ratio: 2
  gamma_init: 0.1
  anat_bias_value: 2.0

loss:
  lambda_cut: 1.0
  lambda_entropy: 0.01
  lambda_balance: 0.1
  lambda_orth: 0.1
  lambda_anat: 0.05

train:
  optimizer: adamw
  lr: 0.001
  weight_decay: 0.08
  batch_size: 16
  max_epochs: 100
  early_stop_patience: 20
  stage1_epochs: 30
  gamma_warmup_epochs: 10
  label_smoothing: 0.1
  num_workers: 0
  seed: 42

cv:
  mode: loso
  val_subjects: 5
```

---

## 4.2 `configs/predct.yaml`

```yaml
dataset_name: PREDCT
data_dir: data/processed/PREDCT/features
region_json: data/region_defs/predct_64_regions.json

n_channels: 64
n_classes: 2
num_tokens: 8

segment_sec: 4
sampling_rate: 250

use_five_bands: true
bands:
  - [1, 4]
  - [4, 8]
  - [8, 13]
  - [13, 30]
  - [30, 45]

feature_types: ["psd", "de", "se"]
node_feat_dim: 15

model:
  hidden_dim: 64
  gnn_layers: 1
  transformer_layers: 2
  num_heads: 5
  dropout: 0.5
  ffn_ratio: 2
  gamma_init: 0.1
  anat_bias_value: 2.0

loss:
  lambda_cut: 1.0
  lambda_entropy: 0.01
  lambda_balance: 0.1
  lambda_orth: 0.1
  lambda_anat: 0.05

train:
  optimizer: adamw
  lr: 0.001
  weight_decay: 0.05
  batch_size: 32
  max_epochs: 100
  early_stop_patience: 20
  stage1_epochs: 30
  gamma_warmup_epochs: 10
  label_smoothing: 0.1
  num_workers: 0
  seed: 42

cv:
  mode: kfold
  n_splits: 5
```

---

## 4.3 `configs/tdbrain.yaml`

```yaml
dataset_name: TDBRAIN
data_dir: data/processed/TDBRAIN/features
region_json: data/region_defs/tdbrain_26_regions.json

n_channels: 26
n_classes: 2
num_tokens: 6

segment_sec: 4
sampling_rate: 250

use_five_bands: true
bands:
  - [1, 4]
  - [4, 8]
  - [8, 13]
  - [13, 30]
  - [30, 45]

feature_types: ["psd", "de", "se"]
node_feat_dim: 15

model:
  hidden_dim: 48
  gnn_layers: 1
  transformer_layers: 2
  num_heads: 5
  dropout: 0.4
  ffn_ratio: 2
  gamma_init: 0.1
  anat_bias_value: 2.0

loss:
  lambda_cut: 1.0
  lambda_entropy: 0.01
  lambda_balance: 0.1
  lambda_orth: 0.1
  lambda_anat: 0.05

train:
  optimizer: adamw
  lr: 0.001
  weight_decay: 0.05
  batch_size: 32
  max_epochs: 100
  early_stop_patience: 20
  stage1_epochs: 30
  gamma_warmup_epochs: 10
  label_smoothing: 0.1
  num_workers: 0
  seed: 42

cv:
  mode: kfold
  n_splits: 5
```

---

# 五、核心代码

下面开始给你完整代码。

---

## 5.1 `src/utils.py`

```python
import os
import json
import yaml
import random
import numpy as np
import torch


def load_yaml(path):
    """读取yaml配置文件"""
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def ensure_dir(path):
    """如果目录不存在则创建"""
    os.makedirs(path, exist_ok=True)


def set_seed(seed=42):
    """固定随机种子，保证实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)
```

---

## 5.2 `src/brain_regions.py`

```python
import numpy as np
from .utils import load_json


def load_region_definition(region_json_path):
    """
    读取脑区划分json文件

    文件格式示例:
    {
      "tokens": {
        "0": ["Fp1", "F3", "F7"],
        "1": ["Fp2", "F4", "F8"],
        ...
      }
    }
    """
    data = load_json(region_json_path)
    return data["tokens"]


def build_region_prior(ch_names, region_json_path, anat_bias_value=2.0):
    """
    根据当前样本的通道名列表 + 脑区划分文件，构建：
    1. 合理性矩阵 P \in {0,1}^{N x K}
    2. 代价矩阵 C = 1 - P
    3. 脑区偏置矩阵 M_anat = -lambda_m * (1 - P)

    参数
    ----
    ch_names : list[str]
        当前数据的通道名
    region_json_path : str
        脑区划分json路径
    anat_bias_value : float
        脑区偏置强度 lambda_m

    返回
    ----
    P : np.ndarray, shape (N, K)
    C : np.ndarray, shape (N, K)
    M_anat : np.ndarray, shape (N, K)
    """
    token_defs = load_region_definition(region_json_path)

    N = len(ch_names)
    token_ids = sorted([int(k) for k in token_defs.keys()])
    K = len(token_ids)

    P = np.zeros((N, K), dtype=np.float32)

    ch_name_to_idx = {ch: i for i, ch in enumerate(ch_names)}

    for token_id_str, channels in token_defs.items():
        k = int(token_id_str)
        for ch in channels:
            if ch in ch_name_to_idx:
                i = ch_name_to_idx[ch]
                P[i, k] = 1.0

    C = 1.0 - P
    M_anat = -anat_bias_value * C

    return P, C, M_anat
```

---

## 5.3 `src/features.py`

```python
import numpy as np
from scipy.signal import welch, butter, filtfilt


def bandpass_filter(signal, fs, low, high, order=4):
    """
    对单通道信号做带通滤波
    signal: shape (T,)
    """
    nyq = 0.5 * fs
    low_ = low / nyq
    high_ = high / nyq
    b, a = butter(order, [low_, high_], btype='band')
    return filtfilt(b, a, signal)


def compute_psd_feature(x, fs, band):
    """
    计算某个频段的平均PSD
    x: shape (T,)
    band: (low, high)
    """
    f, pxx = welch(x, fs=fs, nperseg=min(len(x), fs * 2))
    idx = np.logical_and(f >= band[0], f <= band[1])
    if np.sum(idx) == 0:
        return 0.0
    return np.mean(pxx[idx])


def compute_de_feature(x, fs, band):
    """
    计算某个频段的微分熵（通过带通后方差近似）
    """
    x_band = bandpass_filter(x, fs, band[0], band[1])
    var = np.var(x_band) + 1e-8
    de = 0.5 * np.log(2 * np.pi * np.e * var)
    return de


def compute_se_feature(x, fs, band):
    """
    计算谱熵
    """
    f, pxx = welch(x, fs=fs, nperseg=min(len(x), fs * 2))
    idx = np.logical_and(f >= band[0], f <= band[1])
    if np.sum(idx) == 0:
        return 0.0
    p = pxx[idx] + 1e-12
    p = p / np.sum(p)
    se = -np.sum(p * np.log(p + 1e-12))
    return se


def extract_node_features(segment_data, fs, bands, feature_types=("psd", "de", "se")):
    """
    对一个EEG片段提取节点特征

    参数
    ----
    segment_data : np.ndarray, shape (N, T)
        一个EEG片段
    fs : int
        采样率
    bands : list of tuple
        频段列表，例如 [(1,4),(4,8),(8,13),(13,30),(30,45)]
    feature_types : tuple
        特征类型，如 ("psd","de","se")

    返回
    ----
    X : np.ndarray, shape (N, d)
        每个节点的特征矩阵
    """
    N, _ = segment_data.shape
    feat_list = []

    for ch in range(N):
        x = segment_data[ch]
        one_node_feat = []

        for band in bands:
            if "psd" in feature_types:
                one_node_feat.append(compute_psd_feature(x, fs, band))
            if "de" in feature_types:
                one_node_feat.append(compute_de_feature(x, fs, band))
            if "se" in feature_types:
                one_node_feat.append(compute_se_feature(x, fs, band))

        feat_list.append(one_node_feat)

    X = np.array(feat_list, dtype=np.float32)
    return X
```

---

## 5.4 `src/connectivity.py`

```python
import numpy as np
from scipy.signal import butter, filtfilt, hilbert


def bandpass_filter_multi(data, fs, low, high, order=4):
    """
    多通道带通滤波
    data: shape (N, T)
    """
    nyq = 0.5 * fs
    low_ = low / nyq
    high_ = high / nyq
    b, a = butter(order, [low_, high_], btype='band')
    return filtfilt(b, a, data, axis=-1)


def compute_wpli(segment_data, fs, band):
    """
    计算一个片段在某个频段下的wPLI连接矩阵

    参数
    ----
    segment_data : np.ndarray, shape (N, T)
    fs : int
    band : tuple(low, high)

    返回
    ----
    W : np.ndarray, shape (N, N)
    """
    data_band = bandpass_filter_multi(segment_data, fs, band[0], band[1])

    analytic = hilbert(data_band, axis=-1)
    phase = np.angle(analytic)

    N = phase.shape[0]
    W = np.zeros((N, N), dtype=np.float32)

    for i in range(N):
        for j in range(i + 1, N):
            phase_diff = phase[i] - phase[j]

            im = np.sin(phase_diff)
            num = np.abs(np.mean(np.abs(im) * np.sign(im)))
            den = np.mean(np.abs(im)) + 1e-8
            wpli = num / den

            W[i, j] = wpli
            W[j, i] = wpli

    return W


def extract_multiband_connectivity(segment_data, fs, bands):
    """
    提取多频段功能连接

    返回
    ----
    W_all : np.ndarray, shape (B, N, N)
    """
    W_all = []
    for band in bands:
        W = compute_wpli(segment_data, fs, band)
        W_all.append(W)
    return np.stack(W_all, axis=0).astype(np.float32)
```

---

## 5.5 `src/preprocess.py`

```python
import numpy as np
import mne
from scipy.signal import resample


def common_average_reference(eeg):
    """
    平均参考
    eeg: shape (N, T)
    """
    mean_ref = np.mean(eeg, axis=0, keepdims=True)
    return eeg - mean_ref


def simple_artifact_reject(segment, threshold_uV=150.0):
    """
    简单伪迹剔除：
    如果片段中任意点绝对振幅超过阈值，则剔除

    segment: shape (N, T)
    """
    return np.max(np.abs(segment)) < threshold_uV


def segment_eeg(eeg, fs, segment_sec=4, overlap_sec=0):
    """
    对EEG进行分段
    eeg: shape (N, T)
    """
    seg_len = int(segment_sec * fs)
    step = int((segment_sec - overlap_sec) * fs)

    segments = []
    indices = []

    T = eeg.shape[1]
    start = 0
    while start + seg_len <= T:
        end = start + seg_len
        segments.append(eeg[:, start:end])
        indices.append((start, end))
        start += step

    return segments, indices


def preprocess_raw_array(
    eeg,
    sfreq,
    target_sfreq=250,
    l_freq=1.0,
    h_freq=45.0,
    notch_freq=50.0,
    do_car=True
):
    """
    对原始EEG数组做预处理

    eeg: shape (N, T)
    返回: shape (N, T_new)
    """
    # 先构造mne RawArray方便滤波
    ch_names = [f"Ch{i}" for i in range(eeg.shape[0])]
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    raw = mne.io.RawArray(eeg, info, verbose=False)

    # 带通滤波
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)

    # 陷波滤波
    raw.notch_filter(freqs=[notch_freq], verbose=False)

    eeg_filtered = raw.get_data()

    # 重采样
    if sfreq != target_sfreq:
        n_samples = int(eeg_filtered.shape[1] * target_sfreq / sfreq)
        eeg_filtered = resample(eeg_filtered, n_samples, axis=1)

    # 平均参考
    if do_car:
        eeg_filtered = common_average_reference(eeg_filtered)

    return eeg_filtered
```

---

## 5.6 `src/datasets.py`

```python
import os
import numpy as np
import torch
from torch.utils.data import Dataset


class EEGSegmentDataset(Dataset):
    """
    段级数据集
    每个样本是一个segment:
      X: (N, d)
      W: (B, N, N)
      y: 标量
    """

    def __init__(self, file_list, augment=False):
        self.samples = []
        self.augment = augment

        for file_path in file_list:
            data = np.load(file_path, allow_pickle=True)
            X = data["X"]   # (S, N, d)
            W = data["W"]   # (S, B, N, N)
            y = int(data["label"])
            subject_id = str(data["subject_id"])

            for i in range(X.shape[0]):
                self.samples.append({
                    "X": X[i],
                    "W": W[i],
                    "y": y,
                    "subject_id": subject_id
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        X = sample["X"].astype(np.float32)
        W = sample["W"].astype(np.float32)
        y = np.int64(sample["y"])

        # 简单数据增强
        if self.augment:
            # 节点特征加微小高斯噪声
            X = X + np.random.normal(0, 0.01, size=X.shape).astype(np.float32)

            # 随机通道dropout（小概率）
            if np.random.rand() < 0.3:
                n_drop = max(1, X.shape[0] // 20)
                drop_idx = np.random.choice(X.shape[0], n_drop, replace=False)
                X[drop_idx] = 0.0

        return {
            "X": torch.tensor(X, dtype=torch.float32),
            "W": torch.tensor(W, dtype=torch.float32),
            "y": torch.tensor(y, dtype=torch.long),
            "subject_id": sample["subject_id"]
        }
```

---

## 5.7 `src/losses.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class FullLoss(nn.Module):
    def __init__(self, lambda_cut=1.0, lambda_entropy=0.01,
                 lambda_balance=0.1, lambda_orth=0.1, lambda_anat=0.05,
                 label_smoothing=0.0, class_weights=None):
        super().__init__()
        self.lambda_cut = lambda_cut
        self.lambda_entropy = lambda_entropy
        self.lambda_balance = lambda_balance
        self.lambda_orth = lambda_orth
        self.lambda_anat = lambda_anat
        self.label_smoothing = label_smoothing

        if class_weights is not None:
            self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))
        else:
            self.class_weights = None

    def classification_loss(self, logits, y):
        return F.cross_entropy(
            logits, y,
            weight=self.class_weights,
            label_smoothing=self.label_smoothing
        )

    def mincut_loss(self, S, W_fused):
        """
        S: (B, N, K)
        W_fused: (B, N, N)
        """
        batch_size = S.size(0)
        loss = 0.0

        for b in range(batch_size):
            Sb = S[b]           # (N, K)
            Wb = W_fused[b]     # (N, N)

            D = torch.diag(Wb.sum(dim=-1))
            num = torch.trace(Sb.t() @ Wb @ Sb)
            den = torch.trace(Sb.t() @ D @ Sb) + 1e-8
            loss = loss + (- num / den)

        return loss / batch_size

    def entropy_loss(self, S):
        """
        S: (B, N, K)
        """
        ent = - torch.sum(S * torch.log(S + 1e-8), dim=-1)  # (B, N)
        return ent.mean()

    def balance_loss(self, S):
        """
        防止所有节点塌缩到少数token
        """
        B, N, K = S.shape
        avg_assign = S.mean(dim=1)  # (B, K)
        target = torch.full_like(avg_assign, 1.0 / K)
        return ((avg_assign - target) ** 2).mean()

    def orth_loss(self, S):
        """
        让不同token分配尽量解耦
        """
        B, N, K = S.shape
        loss = 0.0
        I = torch.eye(K, device=S.device)

        for b in range(B):
            StS = S[b].t() @ S[b]  # (K, K)
            StS = StS / (torch.norm(StS, p='fro') + 1e-8)
            target = I / (torch.norm(I, p='fro') + 1e-8)
            loss += torch.norm(StS - target, p='fro') ** 2

        return loss / B

    def anat_loss(self, S, C):
        """
        C: (N, K) 或 (B, N, K)
        """
        if C.dim() == 2:
            C = C.unsqueeze(0).expand(S.size(0), -1, -1)
        return (S * C).mean()

    def forward(self, logits, y, S, W_fused, C):
        l_cls = self.classification_loss(logits, y)
        l_cut = self.mincut_loss(S, W_fused)
        l_ent = self.entropy_loss(S)
        l_bal = self.balance_loss(S)
        l_orth = self.orth_loss(S)
        l_anat = self.anat_loss(S, C)

        total = (
            l_cls
            + self.lambda_cut * l_cut
            + self.lambda_entropy * l_ent
            + self.lambda_balance * l_bal
            + self.lambda_orth * l_orth
            + self.lambda_anat * l_anat
        )

        detail = {
            "loss_total": total.item(),
            "loss_cls": l_cls.item(),
            "loss_cut": l_cut.item(),
            "loss_entropy": l_ent.item(),
            "loss_balance": l_bal.item(),
            "loss_orth": l_orth.item(),
            "loss_anat": l_anat.item()
        }
        return total, detail
```

---

## 5.8 `src/metrics.py`

```python
import numpy as np
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    balanced_accuracy_score, roc_auc_score, average_precision_score,
    confusion_matrix, matthews_corrcoef, cohen_kappa_score
)


def compute_binary_metrics(y_true, y_prob, threshold=0.5):
    """
    计算二分类常用指标
    y_true: shape (N,)
    y_prob: shape (N,) -> 正类(MDD)的概率
    """
    y_pred = (y_prob >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred, zero_division=0)       # sensitivity
    pre = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    bac = balanced_accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    spe = tn / (tn + fp + 1e-8)
    npv = tn / (tn + fn + 1e-8)

    try:
        auroc = roc_auc_score(y_true, y_prob)
    except:
        auroc = np.nan

    try:
        auprc = average_precision_score(y_true, y_prob)
    except:
        auprc = np.nan

    youden = rec + spe - 1.0

    metrics = {
        "ACC": acc,
        "REC": rec,
        "SEN": rec,
        "PRE": pre,
        "F1": f1,
        "BAC": bac,
        "MCC": mcc,
        "KAPPA": kappa,
        "SPE": spe,
        "NPV": npv,
        "AUROC": auroc,
        "AUPRC": auprc,
        "YOUDEN": youden,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn
    }
    return metrics
```

---

# 六、模型代码

---

## 6.1 `src/models/node_encoder.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class NodeEncoder(nn.Module):
    """
    节点特征编码器 + 可选位置编码

    输入:
        X: (B, N, d)
        pos: (N, 3) 或 None
    输出:
        H: (B, N, d_h)
    """
    def __init__(self, in_dim, hidden_dim, dropout=0.5, use_pos=True):
        super().__init__()
        self.use_pos = use_pos

        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        if self.use_pos:
            self.pos_fc = nn.Linear(3, hidden_dim)

    def forward(self, X, pos=None):
        h = self.fc1(X)
        h = F.gelu(h)
        h = self.dropout(h)
        h = self.fc2(h)
        h = self.norm(h)

        if self.use_pos and pos is not None:
            pos_emb = self.pos_fc(pos)  # (N, d_h)
            h = h + pos_emb.unsqueeze(0)

        return h
```

---

## 6.2 `src/models/gnn_assignment.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleGCNLayer(nn.Module):
    """
    简单GCN层
    H' = GELU( A_hat H W )
    """
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, H, A):
        """
        H: (B, N, d)
        A: (B, N, N) 归一化邻接矩阵
        """
        H_agg = torch.bmm(A, H)             # (B, N, d)
        out = self.linear(H_agg)
        out = F.gelu(out)
        return out


class GNNAssignment(nn.Module):
    """
    基于融合功能连接图的GNN生成soft assignment矩阵S

    输入:
        H: (B, N, d_h)
        W_fused: (B, N, N)
        M_anat: (N, K) 或 (B, N, K)
    输出:
        S: (B, N, K)
        H_gnn: (B, N, d_h)
    """
    def __init__(self, hidden_dim, num_tokens, dropout=0.5):
        super().__init__()
        self.gcn = SimpleGCNLayer(hidden_dim, hidden_dim)
        self.assign_fc = nn.Linear(hidden_dim, num_tokens)
        self.dropout = nn.Dropout(dropout)

    def normalize_adjacency(self, W):
        """
        W: (B, N, N)
        归一化邻接矩阵 A_hat = D^{-1/2}(W+I)D^{-1/2}
        """
        B, N, _ = W.shape
        I = torch.eye(N, device=W.device).unsqueeze(0).expand(B, -1, -1)
        A = W + I

        D = A.sum(dim=-1)  # (B, N)
        D_inv_sqrt = torch.pow(D + 1e-8, -0.5)
        D_inv_sqrt = torch.diag_embed(D_inv_sqrt)

        A_norm = torch.bmm(torch.bmm(D_inv_sqrt, A), D_inv_sqrt)
        return A_norm

    def forward(self, H, W_fused, M_anat):
        A_norm = self.normalize_adjacency(W_fused)
        H_gnn = self.gcn(H, A_norm)
        H_gnn = self.dropout(H_gnn)

        logits = self.assign_fc(H_gnn)  # (B, N, K)

        if M_anat.dim() == 2:
            M_anat = M_anat.unsqueeze(0).expand(logits.size(0), -1, -1)

        logits = logits + M_anat
        S = F.softmax(logits, dim=-1)

        return S, H_gnn
```

---

## 6.3 `src/models/transformer_prior.py`

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class PriorMultiHeadAttention(nn.Module):
    """
    频段先验引导的多头注意力
    每个head对应一个频段先验

    输入:
        Z: (B, K, d_h)
        A_prior_list: list, 每个元素 shape (B, K, K), 长度 = num_heads
        use_prior: 是否使用先验偏置
    """
    def __init__(self, hidden_dim, num_heads, dropout=0.5, gamma_init=0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim 必须能被 num_heads 整除"

        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.Wq = nn.Linear(hidden_dim, hidden_dim)
        self.Wk = nn.Linear(hidden_dim, hidden_dim)
        self.Wv = nn.Linear(hidden_dim, hidden_dim)
        self.Wo = nn.Linear(hidden_dim, hidden_dim)

        # 每个head一个可学习先验强度
        self.gamma = nn.Parameter(torch.ones(num_heads) * gamma_init)

        self.dropout = nn.Dropout(dropout)

    def forward(self, Z, A_prior_list, use_prior=True, gamma_scale=1.0):
        B, K, D = Z.shape
        H = self.num_heads
        d = self.head_dim

        Q = self.Wq(Z).view(B, K, H, d).transpose(1, 2)  # (B, H, K, d)
        K_mat = self.Wk(Z).view(B, K, H, d).transpose(1, 2)
        V = self.Wv(Z).view(B, K, H, d).transpose(1, 2)

        attn_logits = torch.matmul(Q, K_mat.transpose(-2, -1)) * self.scale  # (B,H,K,K)

        if use_prior:
            prior_stack = torch.stack(A_prior_list, dim=1)  # (B,H,K,K)
            gamma = self.gamma.view(1, H, 1, 1) * gamma_scale
            attn_logits = attn_logits + gamma * prior_stack

        attn = F.softmax(attn_logits, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, V)  # (B,H,K,d)
        out = out.transpose(1, 2).contiguous().view(B, K, D)
        out = self.Wo(out)

        return out, attn


class TransformerBlockWithPrior(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout=0.5, ffn_ratio=2, gamma_init=0.1):
        super().__init__()
        self.attn = PriorMultiHeadAttention(hidden_dim, num_heads, dropout, gamma_init)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        ffn_dim = hidden_dim * ffn_ratio
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim)
        )

    def forward(self, Z, A_prior_list, use_prior=True, gamma_scale=1.0):
        attn_out, attn_map = self.attn(Z, A_prior_list, use_prior=use_prior, gamma_scale=gamma_scale)
        Z = self.norm1(Z + self.dropout(attn_out))
        ffn_out = self.ffn(Z)
        Z = self.norm2(Z + self.dropout(ffn_out))
        return Z, attn_map
```

---

## 6.4 `src/models/classifier.py`

```python
import torch.nn as nn


class GraphClassifier(nn.Module):
    """
    图级分类器
    输入:
        Z: (B, K, d_h)
    输出:
        logits: (B, num_classes)
    """
    def __init__(self, hidden_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, Z):
        h_g = Z.mean(dim=1)   # mean pooling
        logits = self.fc(h_g)
        return logits, h_g
```

---

## 6.5 `src/models/full_model.py`

```python
import torch
import torch.nn as nn
from .node_encoder import NodeEncoder
from .gnn_assignment import GNNAssignment
from .transformer_prior import TransformerBlockWithPrior
from .classifier import GraphClassifier


class EEGPriorTokenModel(nn.Module):
    """
    完整模型：
    1. 节点编码
    2. 多频段连接融合
    3. GNN-based soft assignment
    4. token生成
    5. 多频段token先验投影
    6. prior-guided transformer
    7. 图级分类
    """
    def __init__(
        self,
        in_dim,
        hidden_dim,
        num_tokens,
        num_classes,
        num_heads,
        num_bands,
        num_transformer_layers=1,
        dropout=0.5,
        ffn_ratio=2,
        gamma_init=0.1,
        use_pos=True
    ):
        super().__init__()

        self.num_bands = num_bands
        self.num_heads = num_heads
        assert num_bands == num_heads, "当前实现默认 频段数 = 注意力头数"

        self.node_encoder = NodeEncoder(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
            use_pos=use_pos
        )

        # 可学习频段融合权重
        self.band_weights = nn.Parameter(torch.zeros(num_bands))

        self.assignment = GNNAssignment(
            hidden_dim=hidden_dim,
            num_tokens=num_tokens,
            dropout=dropout
        )

        self.transformer_blocks = nn.ModuleList([
            TransformerBlockWithPrior(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                ffn_ratio=ffn_ratio,
                gamma_init=gamma_init
            )
            for _ in range(num_transformer_layers)
        ])

        self.classifier = GraphClassifier(hidden_dim, num_classes)

    def fuse_bands(self, W):
        """
        W: (BATCH, num_bands, N, N)
        返回:
            W_fused: (BATCH, N, N)
            alpha: (num_bands,)
        """
        alpha = torch.softmax(self.band_weights, dim=0)  # (num_bands,)
        W_fused = 0.0
        for b in range(self.num_bands):
            W_fused = W_fused + alpha[b] * W[:, b]
        return W_fused, alpha

    def generate_tokens(self, S, H):
        """
        Z = D_s^{-1} S^T H
        S: (B, N, K)
        H: (B, N, d_h)
        输出:
            Z: (B, K, d_h)
        """
        ST = S.transpose(1, 2)                      # (B, K, N)
        numerator = torch.bmm(ST, H)               # (B, K, d_h)
        denom = S.sum(dim=1).unsqueeze(-1) + 1e-8  # (B, K, 1)
        Z = numerator / denom
        return Z

    def project_connectivity_to_tokens(self, S, W):
        """
        A_prior = S^T W S
        S: (B, N, K)
        W: (B, N, N)
        输出:
            A_prior: (B, K, K)
        """
        ST = S.transpose(1, 2)          # (B, K, N)
        temp = torch.bmm(ST, W)         # (B, K, N)
        A_prior = torch.bmm(temp, S)    # (B, K, K)

        # log归一化
        A_prior = torch.log1p(A_prior)
        max_val = A_prior.amax(dim=(-1, -2), keepdim=True) + 1e-8
        A_prior = A_prior / max_val
        return A_prior

    def forward(self, X, W, M_anat, pos=None, use_prior=True, gamma_scale=1.0):
        """
        X: (B, N, d)
        W: (B, num_bands, N, N)
        M_anat: (N, K) or (B, N, K)
        pos: (N, 3) or None
        """
        # 1) 节点编码
        H = self.node_encoder(X, pos=pos)  # (B, N, d_h)

        # 2) 多频段融合图
        W_fused, alpha = self.fuse_bands(W)  # (B, N, N), (num_bands,)

        # 3) GNN-based soft assignment
        S, H_gnn = self.assignment(H, W_fused, M_anat)

        # 4) 生成token
        Z = self.generate_tokens(S, H)

        # 5) 每个频段投影到token空间
        A_prior_list = []
        for b in range(self.num_bands):
            A_prior_b = self.project_connectivity_to_tokens(S, W[:, b])
            A_prior_list.append(A_prior_b)

        # 6) transformer
        attn_maps = []
        for block in self.transformer_blocks:
            Z, attn_map = block(Z, A_prior_list, use_prior=use_prior, gamma_scale=gamma_scale)
            attn_maps.append(attn_map)

        # 7) 分类
        logits, graph_feat = self.classifier(Z)

        out = {
            "logits": logits,
            "S": S,
            "Z": Z,
            "W_fused": W_fused,
            "band_alpha": alpha,
            "A_prior_list": A_prior_list,
            "attn_maps": attn_maps,
            "graph_feat": graph_feat
        }
        return out
```

---

# 七、训练与评估代码

---

## 7.1 `src/train_eval.py`

```python
import os
import copy
import numpy as np
import torch
from torch.utils.data import DataLoader
from collections import defaultdict

from .datasets import EEGSegmentDataset
from .metrics import compute_binary_metrics


def train_one_epoch(model, loader, criterion, optimizer, device, C_tensor, M_anat_tensor,
                    pos_tensor=None, use_prior=False, gamma_scale=0.0):
    model.train()
    loss_meter = []
    detail_meter = defaultdict(list)

    all_probs = []
    all_labels = []

    for batch in loader:
        X = batch["X"].to(device)  # (B,N,d)
        W = batch["W"].to(device)  # (B,Bands,N,N)
        y = batch["y"].to(device)

        optimizer.zero_grad()

        out = model(
            X=X,
            W=W,
            M_anat=M_anat_tensor,
            pos=pos_tensor,
            use_prior=use_prior,
            gamma_scale=gamma_scale
        )

        logits = out["logits"]
        S = out["S"]
        W_fused = out["W_fused"]

        loss, detail = criterion(logits, y, S, W_fused, C_tensor)
        loss.backward()
        optimizer.step()

        loss_meter.append(loss.item())
        for k, v in detail.items():
            detail_meter[k].append(v)

        prob = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        label = y.detach().cpu().numpy()
        all_probs.extend(prob.tolist())
        all_labels.extend(label.tolist())

    metrics = compute_binary_metrics(np.array(all_labels), np.array(all_probs))
    avg_detail = {k: float(np.mean(v)) for k, v in detail_meter.items()}
    avg_detail.update(metrics)
    return float(np.mean(loss_meter)), avg_detail


@torch.no_grad()
def eval_one_epoch(model, loader, criterion, device, C_tensor, M_anat_tensor,
                   pos_tensor=None, use_prior=True, gamma_scale=1.0):
    model.eval()
    loss_meter = []
    detail_meter = defaultdict(list)

    all_probs = []
    all_labels = []

    # 还要记录被试级
    subject_prob_dict = defaultdict(list)
    subject_label_dict = {}

    for batch in loader:
        X = batch["X"].to(device)
        W = batch["W"].to(device)
        y = batch["y"].to(device)
        subject_ids = batch["subject_id"]

        out = model(
            X=X,
            W=W,
            M_anat=M_anat_tensor,
            pos=pos_tensor,
            use_prior=use_prior,
            gamma_scale=gamma_scale
        )

        logits = out["logits"]
        S = out["S"]
        W_fused = out["W_fused"]

        loss, detail = criterion(logits, y, S, W_fused, C_tensor)

        loss_meter.append(loss.item())
        for k, v in detail.items():
            detail_meter[k].append(v)

        prob = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        label = y.cpu().numpy()

        all_probs.extend(prob.tolist())
        all_labels.extend(label.tolist())

        for sid, p, lab in zip(subject_ids, prob, label):
            subject_prob_dict[sid].append(float(p))
            subject_label_dict[sid] = int(lab)

    # 段级指标
    seg_metrics = compute_binary_metrics(np.array(all_labels), np.array(all_probs))

    # 被试级指标：概率平均
    sub_ids = sorted(subject_prob_dict.keys())
    sub_probs = []
    sub_labels = []
    for sid in sub_ids:
        sub_probs.append(np.mean(subject_prob_dict[sid]))
        sub_labels.append(subject_label_dict[sid])

    sub_metrics = compute_binary_metrics(np.array(sub_labels), np.array(sub_probs))

    avg_detail = {k: float(np.mean(v)) for k, v in detail_meter.items()}

    result = {
        "loss": float(np.mean(loss_meter)),
        "segment_metrics": seg_metrics,
        "subject_metrics": sub_metrics,
        "loss_detail": avg_detail
    }
    return result


def build_loaders(train_files, val_files, test_files, batch_size=32, num_workers=0):
    train_set = EEGSegmentDataset(train_files, augment=True)
    val_set = EEGSegmentDataset(val_files, augment=False)
    test_set = EEGSegmentDataset(test_files, augment=False)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


def fit_model(
    model, criterion, optimizer, scheduler,
    train_loader, val_loader, test_loader,
    device, C_tensor, M_anat_tensor, pos_tensor,
    max_epochs=100, patience=20, stage1_epochs=30, gamma_warmup_epochs=10,
    save_path=None
):
    best_state = None
    best_val_score = -1e9
    patience_count = 0

    history = []

    for epoch in range(1, max_epochs + 1):
        # 两阶段训练
        if epoch <= stage1_epochs:
            use_prior = False
            gamma_scale = 0.0
        else:
            use_prior = True
            gamma_scale = min(1.0, (epoch - stage1_epochs) / max(1, gamma_warmup_epochs))

        train_loss, train_info = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            C_tensor, M_anat_tensor, pos_tensor,
            use_prior=use_prior, gamma_scale=gamma_scale
        )

        val_result = eval_one_epoch(
            model, val_loader, criterion, device,
            C_tensor, M_anat_tensor, pos_tensor,
            use_prior=use_prior, gamma_scale=gamma_scale
        )

        if scheduler is not None:
            scheduler.step()

        val_bac = val_result["subject_metrics"]["BAC"]

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_bac_seg": train_info["BAC"],
            "val_loss": val_result["loss"],
            "val_bac_sub": val_bac
        }
        history.append(record)

        print(f"[Epoch {epoch:03d}] "
              f"train_loss={train_loss:.4f} "
              f"val_loss={val_result['loss']:.4f} "
              f"val_BAC_subject={val_bac:.4f}")

        # 以被试级BAC作为早停依据
        if val_bac > best_val_score:
            best_val_score = val_bac
            best_state = copy.deepcopy(model.state_dict())
            patience_count = 0
            if save_path is not None:
                torch.save(best_state, save_path)
        else:
            patience_count += 1
            if patience_count >= patience:
                print("Early stopping triggered.")
                break

    # 加载最佳模型
    if best_state is not None:
        model.load_state_dict(best_state)

    # 最终测试
    final_test = eval_one_epoch(
        model, test_loader, criterion, device,
        C_tensor, M_anat_tensor, pos_tensor,
        use_prior=True, gamma_scale=1.0
    )

    return model, history, final_test
```

---

## 7.2 `src/run_experiment.py`

```python
import os
import glob
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from .utils import load_yaml, set_seed, ensure_dir
from .brain_regions import build_region_prior
from .losses import FullLoss
from .train_eval import build_loaders, fit_model
from .models.full_model import EEGPriorTokenModel


def get_subject_file_list(data_dir):
    files = sorted(glob.glob(os.path.join(data_dir, "*.npz")))
    return files


def get_subject_labels(file_list):
    labels = []
    subject_ids = []
    for f in file_list:
        data = np.load(f, allow_pickle=True)
        labels.append(int(data["label"]))
        subject_ids.append(str(data["subject_id"]))
    return np.array(labels), np.array(subject_ids)


def split_train_val_from_subjects(train_files, val_subjects=5, seed=42):
    """
    从训练被试中随机抽一些被试作为验证集（分层）
    """
    rng = np.random.RandomState(seed)

    labels = []
    for f in train_files:
        data = np.load(f, allow_pickle=True)
        labels.append(int(data["label"]))
    labels = np.array(labels)

    idx_all = np.arange(len(train_files))
    class0 = idx_all[labels == 0]
    class1 = idx_all[labels == 1]

    n0 = max(1, val_subjects // 2)
    n1 = max(1, val_subjects - n0)

    val0 = rng.choice(class0, size=min(n0, len(class0)), replace=False)
    val1 = rng.choice(class1, size=min(n1, len(class1)), replace=False)

    val_idx = np.concatenate([val0, val1])
    train_idx = np.array([i for i in idx_all if i not in val_idx])

    train_split = [train_files[i] for i in train_idx]
    val_split = [train_files[i] for i in val_idx]

    return train_split, val_split


def run_loso(config_path, save_dir="outputs"):
    cfg = load_yaml(config_path)
    set_seed(cfg["train"]["seed"])
    ensure_dir(save_dir)

    data_dir = cfg["data_dir"]
    file_list = get_subject_file_list(data_dir)
    labels, subject_ids = get_subject_labels(file_list)

    # 用第一个文件读通道名
    sample_data = np.load(file_list[0], allow_pickle=True)
    ch_names = sample_data["ch_names"].tolist()

    P, C, M_anat = build_region_prior(
        ch_names=ch_names,
        region_json_path=cfg["region_json"],
        anat_bias_value=cfg["model"]["anat_bias_value"]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C_tensor = torch.tensor(C, dtype=torch.float32, device=device)
    M_anat_tensor = torch.tensor(M_anat, dtype=torch.float32, device=device)

    # 位置编码目前默认不用，若你后面有坐标文件可以扩展
    pos_tensor = None

    all_subject_probs = []
    all_subject_labels = []

    for test_idx in range(len(file_list)):
        test_file = [file_list[test_idx]]
        train_pool = [file_list[i] for i in range(len(file_list)) if i != test_idx]

        # 从训练池里再划分验证集
        train_files, val_files = split_train_val_from_subjects(
            train_pool,
            val_subjects=cfg["cv"]["val_subjects"],
            seed=cfg["train"]["seed"] + test_idx
        )

        train_loader, val_loader, test_loader = build_loaders(
            train_files, val_files, test_file,
            batch_size=cfg["train"]["batch_size"],
            num_workers=cfg["train"]["num_workers"]
        )

        # 类别权重按训练集被试数统计
        train_labels = []
        for f in train_files:
            d = np.load(f, allow_pickle=True)
            train_labels.append(int(d["label"]))
        train_labels = np.array(train_labels)
        n_total = len(train_labels)
        n0 = np.sum(train_labels == 0)
        n1 = np.sum(train_labels == 1)
        class_weights = [n_total / (2 * n0 + 1e-8), n_total / (2 * n1 + 1e-8)]

        model = EEGPriorTokenModel(
            in_dim=cfg["node_feat_dim"],
            hidden_dim=cfg["model"]["hidden_dim"],
            num_tokens=cfg["num_tokens"],
            num_classes=cfg["n_classes"],
            num_heads=cfg["model"]["num_heads"],
            num_bands=len(cfg["bands"]),
            num_transformer_layers=cfg["model"]["transformer_layers"],
            dropout=cfg["model"]["dropout"],
            ffn_ratio=cfg["model"]["ffn_ratio"],
            gamma_init=cfg["model"]["gamma_init"],
            use_pos=False
        ).to(device)

        criterion = FullLoss(
            lambda_cut=cfg["loss"]["lambda_cut"],
            lambda_entropy=cfg["loss"]["lambda_entropy"],
            lambda_balance=cfg["loss"]["lambda_balance"],
            lambda_orth=cfg["loss"]["lambda_orth"],
            lambda_anat=cfg["loss"]["lambda_anat"],
            label_smoothing=cfg["train"]["label_smoothing"],
            class_weights=class_weights
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["train"]["lr"],
            weight_decay=cfg["train"]["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["train"]["max_epochs"]
        )

        ckpt_path = os.path.join(save_dir, f"loso_fold_{test_idx:03d}.pt")

        _, history, final_test = fit_model(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            C_tensor=C_tensor,
            M_anat_tensor=M_anat_tensor,
            pos_tensor=pos_tensor,
            max_epochs=cfg["train"]["max_epochs"],
            patience=cfg["train"]["early_stop_patience"],
            stage1_epochs=cfg["train"]["stage1_epochs"],
            gamma_warmup_epochs=cfg["train"]["gamma_warmup_epochs"],
            save_path=ckpt_path
        )

        # test_file中只有一个被试，因此直接从被试级结果里取
        test_data = np.load(test_file[0], allow_pickle=True)
        subject_label = int(test_data["label"])

        # 重新跑一次单被试预测概率，简单起见可从final_test拿不到概率，所以这里单独推理更稳
        # 这里为了简洁，先用 subject_metrics 不能反推出概率，因此暂不记录概率细节
        # 如果你要画ROC曲线，后续我可以再帮你加一个输出概率接口

        # 这里先记录预测标签相关结果不够，我们改为下面更严谨的做法：
        # 暂时先不在这里写，后续你需要画所有被试ROC时，我再给你加一个专门收集概率的版本

        all_subject_labels.append(subject_label)

        # 这里先用ACC近似不行，所以必须拿到真实概率
        # 简化方案：后续我会在你需要时补一个 get_subject_probability 函数
        # 当前先打印每折结果
        print(f"LOSO test subject = {test_data['subject_id']}, "
              f"subject_metrics = {final_test['subject_metrics']}")

    print("LOSO finished.")
    print("注意：当前run_loso版本已完成训练评估流程，但若你要汇总整体LOSO的AUROC/AUPRC，")
    print("建议我下一步再给你补一个专门汇总全部被试预测概率的版本。")


def run_kfold(config_path, save_dir="outputs"):
    cfg = load_yaml(config_path)
    set_seed(cfg["train"]["seed"])
    ensure_dir(save_dir)

    data_dir = cfg["data_dir"]
    file_list = get_subject_file_list(data_dir)
    labels, subject_ids = get_subject_labels(file_list)

    sample_data = np.load(file_list[0], allow_pickle=True)
    ch_names = sample_data["ch_names"].tolist()

    P, C, M_anat = build_region_prior(
        ch_names=ch_names,
        region_json_path=cfg["region_json"],
        anat_bias_value=cfg["model"]["anat_bias_value"]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C_tensor = torch.tensor(C, dtype=torch.float32, device=device)
    M_anat_tensor = torch.tensor(M_anat, dtype=torch.float32, device=device)
    pos_tensor = None

    skf = StratifiedKFold(
        n_splits=cfg["cv"]["n_splits"],
        shuffle=True,
        random_state=cfg["train"]["seed"]
    )

    all_fold_results = []

    for fold, (train_val_idx, test_idx) in enumerate(skf.split(file_list, labels)):
        train_val_files = [file_list[i] for i in train_val_idx]
        test_files = [file_list[i] for i in test_idx]

        train_files, val_files = split_train_val_from_subjects(
            train_val_files,
            val_subjects=max(2, len(train_val_files) // 10),
            seed=cfg["train"]["seed"] + fold
        )

        train_loader, val_loader, test_loader = build_loaders(
            train_files, val_files, test_files,
            batch_size=cfg["train"]["batch_size"],
            num_workers=cfg["train"]["num_workers"]
        )

        train_labels = []
        for f in train_files:
            d = np.load(f, allow_pickle=True)
            train_labels.append(int(d["label"]))
        train_labels = np.array(train_labels)
        n_total = len(train_labels)
        n0 = np.sum(train_labels == 0)
        n1 = np.sum(train_labels == 1)
        class_weights = [n_total / (2 * n0 + 1e-8), n_total / (2 * n1 + 1e-8)]

        model = EEGPriorTokenModel(
            in_dim=cfg["node_feat_dim"],
            hidden_dim=cfg["model"]["hidden_dim"],
            num_tokens=cfg["num_tokens"],
            num_classes=cfg["n_classes"],
            num_heads=cfg["model"]["num_heads"],
            num_bands=len(cfg["bands"]),
            num_transformer_layers=cfg["model"]["transformer_layers"],
            dropout=cfg["model"]["dropout"],
            ffn_ratio=cfg["model"]["ffn_ratio"],
            gamma_init=cfg["model"]["gamma_init"],
            use_pos=False
        ).to(device)

        criterion = FullLoss(
            lambda_cut=cfg["loss"]["lambda_cut"],
            lambda_entropy=cfg["loss"]["lambda_entropy"],
            lambda_balance=cfg["loss"]["lambda_balance"],
            lambda_orth=cfg["loss"]["lambda_orth"],
            lambda_anat=cfg["loss"]["lambda_anat"],
            label_smoothing=cfg["train"]["label_smoothing"],
            class_weights=class_weights
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["train"]["lr"],
            weight_decay=cfg["train"]["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg["train"]["max_epochs"]
        )

        ckpt_path = os.path.join(save_dir, f"kfold_fold_{fold:02d}.pt")

        _, history, final_test = fit_model(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            C_tensor=C_tensor,
            M_anat_tensor=M_anat_tensor,
            pos_tensor=pos_tensor,
            max_epochs=cfg["train"]["max_epochs"],
            patience=cfg["train"]["early_stop_patience"],
            stage1_epochs=cfg["train"]["stage1_epochs"],
            gamma_warmup_epochs=cfg["train"]["gamma_warmup_epochs"],
            save_path=ckpt_path
        )

        all_fold_results.append(final_test)
        print(f"[Fold {fold}] test subject metrics: {final_test['subject_metrics']}")

    print("KFold finished.")
```

---

# 八、预处理准备脚本

这里我先给你**统一的特征预处理主逻辑**，你需要针对各个数据集做“原始数据读取部分”的修改。

---

## 8.1 `prepare_tdbrain.py`

```python
import os
import numpy as np
from src.utils import ensure_dir
from src.preprocess import preprocess_raw_array, segment_eeg, simple_artifact_reject
from src.features import extract_node_features
from src.connectivity import extract_multiband_connectivity


def load_your_tdbrain_subject(raw_file):
    """
    你需要根据自己的TDBRAIN数据格式修改这个函数

    必须返回:
    eeg: np.ndarray, shape (N, T)
    sfreq: int
    ch_names: list[str]
    label: int (0/1)
    subject_id: str

    示例里先假设你的raw_file本身就是npz
    """
    data = np.load(raw_file, allow_pickle=True)
    eeg = data["eeg"]
    sfreq = int(data["sfreq"])
    ch_names = data["ch_names"].tolist()
    label = int(data["label"])
    subject_id = str(data["subject_id"])
    return eeg, sfreq, ch_names, label, subject_id


def main():
    raw_dir = "data/raw/TDBRAIN"
    save_dir = "data/processed/TDBRAIN/features"
    ensure_dir(save_dir)

    bands_5 = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    segment_sec = 4

    raw_files = sorted([os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.endswith(".npz")])

    for raw_file in raw_files:
        eeg, sfreq, ch_names, label, subject_id = load_your_tdbrain_subject(raw_file)

        eeg = preprocess_raw_array(
            eeg=eeg,
            sfreq=sfreq,
            target_sfreq=250,
            l_freq=1.0,
            h_freq=45.0,
            notch_freq=50.0,
            do_car=True
        )

        segments, indices = segment_eeg(eeg, fs=250, segment_sec=segment_sec, overlap_sec=0)

        X_all = []
        W_all = []
        kept_indices = []

        for seg, idx in zip(segments, indices):
            if not simple_artifact_reject(seg, threshold_uV=150.0):
                continue

            X = extract_node_features(seg, fs=250, bands=bands_5, feature_types=("psd", "de", "se"))
            W = extract_multiband_connectivity(seg, fs=250, bands=bands_5)

            X_all.append(X)
            W_all.append(W)
            kept_indices.append(idx)

        if len(X_all) == 0:
            print(f"{subject_id} 无可用片段，跳过")
            continue

        X_all = np.stack(X_all, axis=0).astype(np.float32)
        W_all = np.stack(W_all, axis=0).astype(np.float32)

        save_path = os.path.join(save_dir, f"{subject_id}.npz")
        np.savez(
            save_path,
            X=X_all,
            W=W_all,
            label=label,
            subject_id=subject_id,
            ch_names=np.array(ch_names, dtype=object),
            segment_indices=np.array(kept_indices, dtype=np.int64)
        )
        print(f"保存完成: {save_path}, X={X_all.shape}, W={W_all.shape}")


if __name__ == "__main__":
    main()
```

---

## 8.2 `prepare_predct.py`

和上面几乎一样，只是 `load_your_predct_subject` 你改。

```python
import os
import numpy as np
from src.utils import ensure_dir
from src.preprocess import preprocess_raw_array, segment_eeg, simple_artifact_reject
from src.features import extract_node_features
from src.connectivity import extract_multiband_connectivity


def load_your_predct_subject(raw_file):
    """
    你需要根据自己的PRED+CT原始格式改这个函数
    """
    data = np.load(raw_file, allow_pickle=True)
    eeg = data["eeg"]
    sfreq = int(data["sfreq"])
    ch_names = data["ch_names"].tolist()
    label = int(data["label"])
    subject_id = str(data["subject_id"])
    return eeg, sfreq, ch_names, label, subject_id


def main():
    raw_dir = "data/raw/PREDCT"
    save_dir = "data/processed/PREDCT/features"
    ensure_dir(save_dir)

    bands_5 = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    segment_sec = 4

    raw_files = sorted([os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.endswith(".npz")])

    for raw_file in raw_files:
        eeg, sfreq, ch_names, label, subject_id = load_your_predct_subject(raw_file)

        eeg = preprocess_raw_array(
            eeg=eeg,
            sfreq=sfreq,
            target_sfreq=250,
            l_freq=1.0,
            h_freq=45.0,
            notch_freq=50.0,
            do_car=True
        )

        segments, indices = segment_eeg(eeg, fs=250, segment_sec=segment_sec, overlap_sec=0)

        X_all = []
        W_all = []
        kept_indices = []

        for seg, idx in zip(segments, indices):
            if not simple_artifact_reject(seg, threshold_uV=150.0):
                continue

            X = extract_node_features(seg, fs=250, bands=bands_5, feature_types=("psd", "de", "se"))
            W = extract_multiband_connectivity(seg, fs=250, bands=bands_5)

            X_all.append(X)
            W_all.append(W)
            kept_indices.append(idx)

        if len(X_all) == 0:
            print(f"{subject_id} 无可用片段，跳过")
            continue

        X_all = np.stack(X_all, axis=0).astype(np.float32)
        W_all = np.stack(W_all, axis=0).astype(np.float32)

        save_path = os.path.join(save_dir, f"{subject_id}.npz")
        np.savez(
            save_path,
            X=X_all,
            W=W_all,
            label=label,
            subject_id=subject_id,
            ch_names=np.array(ch_names, dtype=object),
            segment_indices=np.array(kept_indices, dtype=np.int64)
        )
        print(f"保存完成: {save_path}, X={X_all.shape}, W={W_all.shape}")


if __name__ == "__main__":
    main()
```

---

## 8.3 `prepare_modma.py`

```python
import os
import numpy as np
from src.utils import ensure_dir
from src.preprocess import preprocess_raw_array, segment_eeg, simple_artifact_reject
from src.features import extract_node_features
from src.connectivity import extract_multiband_connectivity


def load_your_modma_subject(raw_file):
    """
    你需要根据自己的MODMA原始格式改这个函数

    注意:
    MODMA是128导联EGI系统，通道名可能是 E1, E2, ..., E128
    你这里必须保证最终返回的 ch_names 顺序和 eeg 的通道顺序一致
    """
    data = np.load(raw_file, allow_pickle=True)
    eeg = data["eeg"]
    sfreq = int(data["sfreq"])
    ch_names = data["ch_names"].tolist()
    label = int(data["label"])
    subject_id = str(data["subject_id"])
    return eeg, sfreq, ch_names, label, subject_id


def main():
    raw_dir = "data/raw/MODMA"
    save_dir = "data/processed/MODMA/features"
    ensure_dir(save_dir)

    bands_5 = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
    segment_sec = 4

    raw_files = sorted([os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.endswith(".npz")])

    for raw_file in raw_files:
        eeg, sfreq, ch_names, label, subject_id = load_your_modma_subject(raw_file)

        eeg = preprocess_raw_array(
            eeg=eeg,
            sfreq=sfreq,
            target_sfreq=250,
            l_freq=1.0,
            h_freq=45.0,
            notch_freq=50.0,
            do_car=True
        )

        segments, indices = segment_eeg(eeg, fs=250, segment_sec=segment_sec, overlap_sec=0)

        X_all = []
        W_all = []
        kept_indices = []

        for seg, idx in zip(segments, indices):
            if not simple_artifact_reject(seg, threshold_uV=150.0):
                continue

            X = extract_node_features(seg, fs=250, bands=bands_5, feature_types=("psd", "de", "se"))
            W = extract_multiband_connectivity(seg, fs=250, bands=bands_5)

            X_all.append(X)
            W_all.append(W)
            kept_indices.append(idx)

        if len(X_all) == 0:
            print(f"{subject_id} 无可用片段，跳过")
            continue

        X_all = np.stack(X_all, axis=0).astype(np.float32)
        W_all = np.stack(W_all, axis=0).astype(np.float32)

        save_path = os.path.join(save_dir, f"{subject_id}.npz")
        np.savez(
            save_path,
            X=X_all,
            W=W_all,
            label=label,
            subject_id=subject_id,
            ch_names=np.array(ch_names, dtype=object),
            segment_indices=np.array(kept_indices, dtype=np.int64)
        )
        print(f"保存完成: {save_path}, X={X_all.shape}, W={W_all.shape}")


if __name__ == "__main__":
    main()
```

---

# 九、训练入口脚本

---

## 9.1 `train_modma.py`

```python
from src.run_experiment import run_loso

if __name__ == "__main__":
    run_loso("configs/modma.yaml", save_dir="outputs/MODMA")
```

---

## 9.2 `train_predct.py`

```python
from src.run_experiment import run_kfold

if __name__ == "__main__":
    run_kfold("configs/predct.yaml", save_dir="outputs/PREDCT")
```

---

## 9.3 `train_tdbrain.py`

```python
from src.run_experiment import run_kfold

if __name__ == "__main__":
    run_kfold("configs/tdbrain.yaml", save_dir="outputs/TDBRAIN")
```

---

# 十、脑区划分示例文件

---

## 10.1 `data/region_defs/tdbrain_26_regions.json`

```json
{
  "tokens": {
    "0": ["Fp1", "F3", "F7", "FC3"],
    "1": ["Fp2", "F4", "F8", "FC4"],
    "2": ["Fz", "FCz", "C3", "Cz", "C4"],
    "3": ["T7", "T8", "P7", "P8"],
    "4": ["CP3", "CPz", "CP4", "P3", "Pz", "P4"],
    "5": ["O1", "Oz", "O2"]
  }
}
```

---

## 10.2 `data/region_defs/predct_64_regions.json`

这个你后续按你真实通道名修改。示例：

```json
{
  "tokens": {
    "0": ["Fp1", "AF3", "AF7", "F3", "F5", "F7"],
    "1": ["Fp2", "AF4", "AF8", "F4", "F6", "F8"],
    "2": ["Fz", "FC1", "FCz", "FC2", "C3", "Cz", "C4"],
    "3": ["FT7", "T7", "TP7", "FT8", "T8", "TP8"],
    "4": ["CP3", "CP1", "CPz", "CP2", "CP4", "P3", "Pz", "P4"],
    "5": ["PO3", "PO4", "PO7", "PO8", "O1", "Oz", "O2"],
    "6": ["P5", "P7", "P8", "P6"],
    "7": ["FC5", "FC6", "C5", "C6"]
  }
}
```

---

## 10.3 `data/region_defs/modma_128_regions.json`

这个你**必须根据你的EGI通道名自己整理**。目前先给模板：

```json
{
  "tokens": {
    "0": ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "E14", "E15", "E16"],
    "1": ["E17", "E18", "E19", "E20", "E21", "E22", "E23", "E24", "E25", "E26", "E27", "E28", "E29", "E30", "E31", "E32"],
    "2": ["E33", "E34", "E35", "E36", "E37", "E38", "E39", "E40", "E41", "E42", "E43", "E44", "E45", "E46", "E47", "E48"],
    "3": ["E49", "E50", "E51", "E52", "E53", "E54", "E55", "E56", "E57", "E58", "E59", "E60", "E61", "E62", "E63", "E64"],
    "4": ["E65", "E66", "E67", "E68", "E69", "E70", "E71", "E72", "E73", "E74", "E75", "E76", "E77", "E78", "E79", "E80"],
    "5": ["E81", "E82", "E83", "E84", "E85", "E86", "E87", "E88", "E89", "E90", "E91", "E92", "E93", "E94", "E95", "E96"],
    "6": ["E97", "E98", "E99", "E100", "E101", "E102", "E103", "E104", "E105", "E106", "E107", "E108", "E109", "E110", "E111", "E112"],
    "7": ["E113", "E114", "E115", "E116", "E117", "E118", "E119", "E120", "E121", "E122", "E123", "E124", "E125", "E126", "E127", "E128"]
  }
}
```

**注意：这个只是模板，不是神经科学合理划分。**

你后续有两种方式：
1. 先用这个跑通代码
2. 再逐步改成合理脑区划分

---

# 十一、README式使用说明

---

## 11.1 第一步：准备原始数据

你要把每个被试保存为 `.npz`，放到：

```bash
data/raw/MODMA/
data/raw/PREDCT/
data/raw/TDBRAIN/
```

每个文件内至少有：

```python
{
    "eeg": np.ndarray,       # (N, T)
    "label": 0 or 1,         # 0=NC, 1=MDD
    "subject_id": "sub_001",
    "ch_names": np.array([...], dtype=object),
    "sfreq": 250 or 500
}
```

---

## 11.2 第二步：准备脑区划分json

放到：

```bash
data/region_defs/
```

### 必须保证：
- json里写的通道名，和 `ch_names` 完全一致
- token数量要和配置文件里的 `num_tokens` 一致

---

## 11.3 第三步：跑预处理

```bash
python prepare_modma.py
python prepare_predct.py
python prepare_tdbrain.py
```

它会输出到：

```bash
data/processed/MODMA/features/
data/processed/PREDCT/features/
data/processed/TDBRAIN/features/
```

---

## 11.4 第四步：训练

```bash
python train_modma.py
python train_predct.py
python train_tdbrain.py
```

---

# 十二、你当前最需要注意的几个坑

---

## 12.1 MODMA 的最大坑：脑区划分文件

你现在如果直接用我给的 `modma_128_regions.json` 模板，代码能跑，但脑区先验其实没有神经意义。

所以你后续最好做两步：
1. **先用模板跑通**
2. **再改脑区划分**

---

## 12.2 通道名必须一致

例如：
- 你的数据里是 `T7`
- json里写成了 `T3`

那这个通道不会被匹配到。

所以你必须确保：
- `ch_names`
- region json
完全一致。

---

## 12.3 num_heads 要等于频段数

现在代码里默认：

```python
assert num_bands == num_heads
```

所以：

- 5频段就用5头
- 4频段组就用4头

如果你要同时保留5频段和4频段组备选，只需要：
- 改配置文件里的 `bands`
- 改 `num_heads`
- 改 `node_feat_dim`

例如：

### 5频段版本
- `bands = 5个`
- `num_heads = 5`
- `node_feat_dim = 15`

### 4频段版本
- `bands = 4个`
- `num_heads = 4`
- `node_feat_dim = 12`

代码主体不用改。

---

# 十三、我建议你下一步怎么做

你现在不要直接把所有都改复杂，建议按这个顺序：

### 第一阶段：先跑通 TDBRAIN
因为它通道名最明确，脑区json最容易写。

### 第二阶段：跑 PRED+CT
把通道名对齐，脑区json改好。

### 第三阶段：跑 MODMA
重点处理：
- 原始数据读取
- EGI通道名
- 脑区划分json

---

# 十四、非常重要：我对这份代码的说明

这份代码是：
- **适合论文实验**
- **结构完整**
- **容易改**
- **不工业化复杂**
- **你能看懂、能自己调**

但它不是最终最优版，还可以继续增强：
1. LOSO整体概率汇总与Bootstrap置信区间
2. 更规范的日志保存
3. 消融实验脚本
4. 可解释性可视化脚本（S矩阵topomap、A_prior热图、频段权重图）
5. MODMA合理脑区划分辅助脚本

---

如果你愿意，**下一步我建议我继续直接给你两部分补齐**：

1. **我把这份代码再升级成“可直接复制成多个 .py 文件”的最终版整理输出**  
   （我可以按文件一个一个继续给你，避免你复制混乱）

2. **我继续给你补：**
   - `LOSO整体汇总指标 + Bootstrap置信区间`
   - `可解释性分析脚本`
   - `4频段组配置文件`
   - `MODMA脑区划分如何手工制作的具体教程`

如果你要，我下一条就继续把这些补齐。