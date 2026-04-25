

```markdown
# 基于神经生理先验引导的软聚类图Transformer的EEG抑郁症识别研究

## 项目技术文档 (Research Technical Specification)

---

## 目录

1. [研究背景与动机](#1-研究背景与动机)
2. [现有研究进展与不足](#2-现有研究进展与不足)
3. [本研究的核心贡献](#3-本研究的核心贡献)
4. [整体方法概述](#4-整体方法概述)
5. [数据集与预处理规范](#5-数据集与预处理规范)
6. [模型架构详细说明](#6-模型架构详细说明)
7. [损失函数设计](#7-损失函数设计)
8. [训练策略](#8-训练策略)
9. [评估指标体系](#9-评估指标体系)
10. [完整数据流表（Agent参考）](#10-完整数据流表agent参考)
11. [三数据集独立配置表](#11-三数据集独立配置表)
12. [模块优化与改进分析](#12-模块优化与改进分析)
13. [消融实验设计](#13-消融实验设计)
14. [总结](#14-总结)

---

## 1. 研究背景与动机

### 1.1 临床问题

抑郁症（Major Depressive Disorder, MDD）是全球最常见的精神障碍之一。当前临床诊断主要依赖量表和医生主观判断，缺乏客观生物标志物。脑电图（EEG）因其高时间分辨率、无创性、低成本的优势，被广泛研究用于辅助抑郁症客观诊断。

### 1.2 技术挑战

EEG信号具有以下特点，给自动化识别带来挑战：

- **高维度、低信噪比**：多通道EEG信号含大量噪声和伪迹
- **空间拓扑性**：电极在头皮上的物理位置构成天然图结构
- **功能网络性**：大脑功能通过不同区域间的相位同步形成动态网络
- **频段特异性**：不同频段（δ、θ、α、β、γ）承载不同的神经信息
- **个体差异大**：同一疾病在不同被试间表现差异显著
- **样本量小**：医学数据获取困难，标注样本稀缺

### 1.3 为什么选择图学习

EEG的多通道特性天然适合图表示：
- **节点**：每个电极通道
- **边**：通道间的功能连接（如相位同步指标）
- **节点特征**：每个通道的频域/时域特征

图神经网络（GNN）和图Transformer可以自然地建模这种空间-功能关系。

---

## 2. 现有研究进展与不足

### 2.1 现有方法分类

| 类别 | 代表方法 | 核心思路 | 局限性 |
|------|--------|--------|--------|
| **电极级GNN** | DGCNN, EEG-GCN, RGNN | 每个电极作为一个图节点，直接在电极图上做消息传递 | 节点数多（64-128），计算量大；难以捕捉高阶功能模块交互 |
| **固定脑区图** | BrainNetCNN, 部分fMRI工作 | 按解剖学将电极硬划分为固定脑区，在脑区级建图 | 脑区划分完全固定，不能适应个体差异；边界上的电极强制归入某一区域 |
| **Agent节点图** | TFAGL (A Novel Agent Graph) | 按脑区生成agent节点，做局部-全局图交互 | Agent的生成依赖固定的脑区划分；缺乏功能连接的动态利用 |
| **Transformer** | EEG-Conformer, 部分ViT改编 | 将电极/patches作为token做self-attention | 忽略了EEG的图结构先验；token数=电极数，对长序列不高效 |

### 2.2 核心不足总结

1. **图构建问题**：大多数方法使用固定的邻接矩阵（基于距离或相关性），无法捕捉样本特异性的功能网络
2. **粒度问题**：电极级建模过于细粒度，固定脑区级建模过于粗粒度，缺乏"可学习的中间粒度"
3. **先验利用不足**：解剖学脑区知识和功能连接信息通常只被用于图构建的某一环节，没有被系统性地融合到模型各阶段
4. **频段信息丢失**：多数方法在特征层面考虑了频段，但在图结构和交互建模层面忽略了频段差异
5. **可解释性弱**：难以告诉临床医生"哪些脑区功能模块及其交互模式"与抑郁症相关

### 2.3 本研究要解决的具体问题

| 问题 | 本研究的解决方案 |
|------|------------|
| 固定脑区划分无法适应个体差异 | 脑区先验**引导**（而非决定）的可学习软聚类 |
| 功能连接只用于图构建的单一环节 | 功能连接在Assignment生成（GNN图结构）和Token交互（Attention偏置）中**双重利用** |
| 忽略频段差异 | **频段特异性多头先验注意力**：每个Head由不同频段的连接引导 |
| 电极级与脑区级之间缺乏中间表示 | 软聚类Token作为**可学习的功能模块**，粒度介于电极和脑区之间 |
| 可解释性弱 | 可分析Token的空间分布、频段权重、Token间连接异常 |

---

## 3. 本研究的核心贡献

### 3.1 一句话概括

> 在解剖脑区先验约束下，利用图神经网络在多频段功能连接图上生成拓扑感知的软聚类分配，将电极聚合为可学习的功能模块Token；再将各频段功能连接分别投影到Token空间，通过频段特异性多头先验注意力机制建模模块间交互，最终学习抑郁症相关的异常功能网络模式。

### 3.2 四个核心创新点

| 编号 | 创新点 | 技术内容 | 对应解决的问题 |
|------|--------|--------|------------|
| **C1** | GNN-based Region-Prior Soft Assignment | 用图卷积在功能连接图上生成分配矩阵，并通过脑区先验偏置引导分配方向 | 解决固定划分 vs 无约束学习的矛盾 |
| **C2** | 功能连接的双重利用 | 功能连接既作为GNN消息传递的图结构，又通过S投影为Token级先验 | 解决功能连接利用不充分 |
| **C3** | 频段特异性多头先验注意力 | 不同Attention Head由不同频段的功能连接先验引导 | 解决频段信息在交互建模中丢失 |
| **C4** | 统一可解释框架 | 解剖先验+功能连接+可学习聚类在同一框架内协同 | 提供多层次可解释性 |

---

## 4. 整体方法概述

### 4.1 方法流程（文字描述）

```
输入：
  - 每个EEG样本的多通道频域特征 X ∈ R^{N×d}
  - 该样本在多个频段上的功能连接矩阵 W^{(b)} ∈ R^{N×N}，b=1,...,B
  - 电极3D坐标（固定先验）p_i ∈ R^3
  - 脑区先验偏置矩阵（固定先验）M_anat ∈ R^{N×K}

处理流程：
  Step 1：频段融合 → 可学习加权平均多频段连接 → W^fused
  Step 2：节点编码 → MLP编码特征 + 空间位置编码 → H
  Step 3：GNN消息传递 → 在W^fused图上做1层图卷积 → H^gnn
  Step 4：软分配生成 → H^gnn线性映射 + 脑区先验偏置 + softmax → S
  Step 5：Token生成 → 用S软聚合H → Z（K个功能模块Token）
  Step 6：多频段连接投影 → 每个频段 S^T W^(b) S → A^{prior,(b)}
  Step 7：频段特异性多头先验Transformer → 每个Head用不同频段先验 → Z'
  Step 8：图级读出 → 均值池化 → h_G
  Step 9：分类 → MLP → 预测标签ŷ

输出：
  - 预测标签 ŷ ∈ R^C
  - 软分配矩阵 S（可解释性：每个Token覆盖哪些电极）
  - 频段融合权重 w_b（可解释性：哪些频段主导模块划分）
  - 先验强度 γ_h（可解释性：哪些频段的连接先验更有用）
  - Token级连接 A^{prior,(b)}（可解释性：Token间连接异常分析）
```

### 4.2 流程图（ASCII格式）

```
    原始 EEG 信号
         │
    ┌────┴────┐
    ↓         ↓
频域特征提取    多频段功能连接计算
X∈R^{N×d}    W^(1),...,W^(B)∈R^{N×N}
    │              │
    │         ┌────┴────┐
    │         ↓         ↓
    │    可学习频段融合    各频段W^(b)保留
    │    W^fused         （后续投影用）
    │         │
    ↓         ↓
  ┌──────────────────────┐
  │  模块①：节点特征编码   │
  │  + 空间位置编码        │
  │  H = MLP(X) + PE(p)  │
  │  输出：H∈R^{N×d_h}    │
  └──────────┬───────────┘
             ↓
  ┌──────────────────────┐
  │  模块②：GNN-based    │
  │  脑区先验软分配        │
  │  H^gnn = GCN(H,W^f)  │
  │  S = softmax(H^gnn·W │
  │    + M_anat)          │
  │  输出：S∈R^{N×K}      │
  └──────────┬───────────┘
             ↓
  ┌──────────────────────────────────────┐
  │  模块③：Soft Token 生成              │
  │  Z = D_S^{-1} · S^T · H             │
  │  输出：Z∈R^{K×d_h}                   │
  └──────────┬───────────────────────────┘
             ↓
  ┌──────────────────────────────────────┐
  │  模块④：多频段连接投影到Token空间      │
  │  A^{prior,(b)} = S^T · W^(b) · S    │
  │  归一化：log(1+·) / τ                │
  │  输出：Â^{prior,(b)}∈R^{K×K}, b=1..B│
  └──────────┬───────────────────────────┘
             ↓
  ┌──────────────────────────────────────┐
  │  模块⑤：频段特异性多头先验Transformer │
  │  每个Head h用第b(h)个频段先验：       │
  │  A_h = softmax(QK^T/√d_k            │
  │        + γ_h · Â^{prior,(b(h))})     │
  │  × L层堆叠                           │
  │  输出：Z'∈R^{K×d_h}                  │
  └──────────┬───────────────────────────┘
             ↓
  ┌──────────────────────────────────────┐
  │  模块⑥：图级读出 + 分类器            │
  │  h_G = mean(Z')                      │
  │  ŷ = Linear(h_G)                     │
  │  输出：ŷ∈R^C                         │
  └──────────────────────────────────────┘
```

---

## 5. 数据集与预处理规范

### 5.1 数据集概览

| 属性 | MODMA | PRED+CT | TDBRAIN |
|------|-------|---------|---------|
| NC被试数 | 29 | 76 | 248 |
| MDD被试数 | 24 | 46 | 132 |
| 总被试数 | 53 | 122 | 380 |
| 采样率 | 250 Hz | 500 Hz | 500 Hz |
| 通道数 | 128 (EGI HCGSN) | 66 (扩展10-20/10-10) | 26 (10-10) |
| 记录时长 | 5 min | 6 min | 2 min |
| 参考电极 | Cz | 待确认 | 待确认 |
| NC:MDD比 | 1.21:1 | 1.65:1 | 1.88:1 |

### 5.2 预处理流程

对所有数据集执行以下统一预处理（采样率统一到250Hz）：

```
Step 1: 加载原始EEG → raw对象
Step 2: 带通滤波 1-45 Hz (FIR滤波器)
Step 3: 陷波滤波 50 Hz (去除工频干扰，如数据中有)
Step 4: 重采样到 250 Hz（PRED+CT和TDBRAIN需要从500降到250）
Step 5: 重参考到平均参考 (Common Average Reference, CAR)
Step 6: 分段：4秒无重叠（每段 = 4×250 = 1000个采样点）
Step 7: 伪迹剔除：振幅超过 ±100μV 的段丢弃
Step 8: 对每个合格段提取特征（见下节）
```

### 5.3 特征提取

#### 5.3.1 频段定义

**主方案：5频段**

| 频段编号 | 名称 | 频率范围 |
|--------|------|--------|
| 1 | δ (delta) | 1-4 Hz |
| 2 | θ (theta) | 4-8 Hz |
| 3 | α (alpha) | 8-13 Hz |
| 4 | β (beta) | 13-30 Hz |
| 5 | γ (gamma) | 30-45 Hz |

**备选方案：4频段组（合并δ+θ）**

| 频段组编号 | 名称 | 频率范围 | 对应Attention Head |
|---------|------|--------|-------------------|
| 1 | Slow (δ+θ) | 1-8 Hz | Head 1 |
| 2 | Alpha (α) | 8-13 Hz | Head 2 |
| 3 | Beta (β) | 13-30 Hz | Head 3 |
| 4 | Gamma (γ) | 30-45 Hz | Head 4 |

> **注**：以下文档以**5频段**为主方案说明。使用4频段组时，频段数B从5变为4，Attention Head数n_h从5变为4，d_h需能被n_h整除。

#### 5.3.2 节点特征（每个电极、每个段）

对每个段、每个电极、每个频段计算3种特征：

**1. 功率谱密度 (PSD)**

使用Welch方法估计功率谱，然后对每个频段取带内平均功率：

$$PSD_b(i) = \frac{1}{f_{b,high} - f_{b,low}} \int_{f_{b,low}}^{f_{b,high}} P_{xx}^{(i)}(f) \, df$$

其中 $P_{xx}^{(i)}(f)$ 是电极 $i$ 的功率谱密度函数。

**2. 微分熵 (DE)**

假设频段内信号近似高斯分布：

$$DE_b(i) = \frac{1}{2} \log(2\pi e \cdot \sigma_b^2(i))$$

其中 $\sigma_b^2(i)$ 是电极 $i$ 在频段 $b$ 的带通滤波后信号的方差。实际计算中，DE等价于对PSD取对数后加常数。

**3. 谱熵 (SE)**

$$SE_b(i) = -\sum_{f \in \text{band}_b} \tilde{P}_f^{(i)} \log(\tilde{P}_f^{(i)} + \epsilon)$$

其中 $\tilde{P}_f^{(i)} = \frac{P_{xx}^{(i)}(f)}{\sum_{f' \in \text{band}_b} P_{xx}^{(i)}(f')}$ 是归一化功率谱。

**最终节点特征向量**：将3种特征在B个频段上拼接：

$$x_i = [PSD_1(i), ..., PSD_B(i), DE_1(i), ..., DE_B(i), SE_1(i), ..., SE_B(i)] \in \mathbb{R}^{3B}$$

- 5频段时：$d = 3 \times 5 = 15$
- 4频段组时：$d = 3 \times 4 = 12$

**节点特征矩阵**：$X \in \mathbb{R}^{N \times d}$

#### 5.3.3 功能连接矩阵（每个段）

对每个频段 $b$，计算所有电极对之间的 **加权相位滞后指数（wPLI）**：

**Step 1**：对原始4s段信号进行带通滤波到频段 $b$ 的范围

**Step 2**：Hilbert变换提取解析信号，得到瞬时相位 $\phi_i(t)$

**Step 3**：计算互谱密度的虚部：

$$\text{Im}(C_{ij}^{(b)}) = \text{Im}\left(\sum_t e^{j(\phi_i^{(b)}(t) - \phi_j^{(b)}(t))}\right)$$

**Step 4**：计算wPLI：

$$wPLI_{ij}^{(b)} = \frac{|\langle |\text{Im}(C_{ij}^{(b)})| \cdot \text{sgn}(\text{Im}(C_{ij}^{(b)})) \rangle|}{\langle |\text{Im}(C_{ij}^{(b)})| \rangle}$$

wPLI 取值范围 $[0, 1]$，值越大表示两个电极在该频段的相位同步越强。

**功能连接矩阵**：$W^{(b)} \in \mathbb{R}^{N \times N}$，对角线置零，保证对称。

#### 5.3.4 预处理输出格式

每个EEG段最终产生以下数据：

```python
{
    'X': np.ndarray,          # shape: (N, d)，节点特征矩阵
    'W': np.ndarray,          # shape: (B, N, N)，B个频段的功能连接矩阵
    'y': int,                 # 标签，0=NC, 1=MDD
    'subject_id': int/str,    # 被试编号（用于被试级CV划分）
}
```

| 字段 | 含义 | 数据类型 | 形状 |
|------|------|--------|------|
| `X` | 节点特征 | float32 | `(N, d)` |
| `W` | 多频段功能连接 | float32 | `(B, N, N)` |
| `y` | 标签 | int | 标量，0或1 |
| `subject_id` | 被试编号 | int/str | 标量 |

对于不同数据集：

| | N | d (5频段) | B (5频段) | W形状 |
|--|---|---------|---------|------|
| MODMA | 128 | 15 | 5 | (5, 128, 128) |
| PRED+CT | 66 | 15 | 5 | (5, 66, 66) |
| TDBRAIN | 26 | 15 | 5 | (5, 26, 26) |

### 5.4 电极3D坐标

每个电极的标准3D坐标 $p_i \in \mathbb{R}^3$ 可以从MNE-Python的标准montage获取：

```python
import mne
# 10-20系统
montage = mne.channels.make_standard_montage('standard_1020')
# EGI系统
montage = mne.channels.make_standard_montage('GSN-HydroCel-128')
```

3D坐标矩阵：$P_{coords} \in \mathbb{R}^{N \times 3}$，每个数据集固定不变。

### 5.5 分段后样本量估计

| 数据集 | 每人段数 (4s无重叠) | NC总段 | MDD总段 | 总段数 |
|--------|---------------|-------|--------|------|
| MODMA | 75 | 2,175 | 1,800 | ~3,975 |
| PRED+CT | 90 | 6,840 | 4,140 | ~10,980 |
| TDBRAIN | 30 | 7,440 | 3,960 | ~11,400 |

> 实际数量因伪迹剔除可能略少。

---

## 6. 模型架构详细说明

### 6.0 全局符号表

| 符号 | 含义 | 典型值 |
|------|------|-------|
| $N$ | 电极数 | 128 / 66 / 26 |
| $d$ | 原始特征维度 | 15（5频段）或 12（4频段组） |
| $d_h$ | 隐藏维度 | 数据集相关 |
| $K$ | Token数（功能模块数） | 数据集相关 |
| $B$ | 频段数 | 5 或 4 |
| $n_h$ | Attention Head数 | = B |
| $d_k$ | 每Head维度 | $d_h / n_h$ |
| $L$ | Transformer层数 | 1 或 2 |
| $C$ | 类别数 | 2 (NC vs MDD) |

---

### 6.1 模块①：节点特征编码 + 空间位置编码

#### 6.1.1 目的

将低维原始频域特征（$d=15$维）映射到更高维的隐空间（$d_h$维），同时注入电极的空间位置信息。

#### 6.1.2 节点特征编码

输入：$X \in \mathbb{R}^{N \times d}$

$$H^{(0)} = \text{LayerNorm}\big(\text{Dropout}(\text{GELU}(X W_1 + b_1)) W_2 + b_2\big) \in \mathbb{R}^{N \times d_h}$$

- $W_1 \in \mathbb{R}^{d \times d_h}$，$b_1 \in \mathbb{R}^{d_h}$：第一层线性变换
- $W_2 \in \mathbb{R}^{d_h \times d_h}$，$b_2 \in \mathbb{R}^{d_h}$：第二层线性变换
- GELU：激活函数，$\text{GELU}(x) = x \cdot \Phi(x)$
- Dropout：训练时随机丢弃神经元（防过拟合）
- LayerNorm：层归一化（稳定训练）

#### 6.1.3 空间位置编码

输入：$P_{coords} \in \mathbb{R}^{N \times 3}$（电极3D坐标，固定不变）

$$PE = \text{GELU}(P_{coords} W_{p1} + b_{p1}) W_{p2} + b_{p2} \in \mathbb{R}^{N \times d_h}$$

- $W_{p1} \in \mathbb{R}^{3 \times d_h}$，$W_{p2} \in \mathbb{R}^{d_h \times d_h}$

或更简单的**单层线性版本**（推荐用于小数据集以减少参数）：

$$PE = P_{coords} W_{p} + b_{p} \in \mathbb{R}^{N \times d_h}$$

- $W_p \in \mathbb{R}^{3 \times d_h}$，$b_p \in \mathbb{R}^{d_h}$

#### 6.1.4 融合

$$H = H^{(0)} + PE \in \mathbb{R}^{N \times d_h}$$

加法融合：特征编码和位置编码在同一维度上相加。

#### 6.1.5 模块输入输出

| | 形状 | 说明 |
|--|------|------|
| **输入** $X$ | $(N, d)$ | 节点特征 |
| **输入** $P_{coords}$ | $(N, 3)$ | 3D坐标 (固定) |
| **输出** $H$ | $(N, d_h)$ | 编码后的节点特征 |

#### 6.1.6 参数量

- 两层MLP编码器：$d \times d_h + d_h + d_h \times d_h + d_h + 2 \times d_h$ (LayerNorm)
- 位置编码（单层）：$3 \times d_h + d_h$

---

### 6.2 模块②：GNN-based 脑区先验软分配

#### 6.2.1 目的

学习一个软分配矩阵 $S \in \mathbb{R}^{N \times K}$，将 $N$ 个电极"软分配"到 $K$ 个功能模块Token中。分配过程同时受到：
- **数据驱动**（GNN在功能连接图上做消息传递）
- **先验引导**（脑区先验偏置矩阵 $M_{anat}$）

两方面的共同影响。

#### 6.2.2 Step A：可学习频段融合

将 $B$ 个频段的功能连接矩阵融合为统一图结构：

$$\mathbf{w} = \text{softmax}(\mathbf{u}), \quad \mathbf{u} \in \mathbb{R}^B \text{ (可学习参数，初始化为全0)}$$

$$W^{fused} = \sum_{b=1}^{B} w_b \cdot W^{(b)} \in \mathbb{R}^{N \times N}$$

softmax确保 $w_b \geq 0$ 且 $\sum_b w_b = 1$，初始状态为等权平均。

#### 6.2.3 Step B：图卷积消息传递

在 $W^{fused}$ 图上做 **1层GCN**（Graph Convolutional Network, Kipf & Welling 2017）：

**构造归一化邻接矩阵：**

$$\tilde{W} = W^{fused} + I_N \quad \text{（加自环）}$$

$$\hat{W} = \tilde{D}^{-1/2} \tilde{W} \tilde{D}^{-1/2} \quad \text{（对称归一化）}$$

其中 $\tilde{D}_{ii} = \sum_j \tilde{W}_{ij}$ 是度矩阵。

**图卷积操作：**

$$H^{gnn} = \text{GELU}\big(\hat{W} H W_{gnn} + b_{gnn}\big) \in \mathbb{R}^{N \times d_h}$$

- $W_{gnn} \in \mathbb{R}^{d_h \times d_h}$，$b_{gnn} \in \mathbb{R}^{d_h}$

**含义（逐节点展开）：**

$$H^{gnn}_i = \text{GELU}\left(\sum_{j=1}^{N} \hat{W}_{ij} \cdot H_j \cdot W_{gnn} + b_{gnn}\right)$$

电极 $i$ 的新特征 = 其所有邻居（含自身）特征的加权聚合 → 线性变换 → 非线性激活。权重 $\hat{W}_{ij}$ 由归一化功能连接强度决定。

**效果**：功能连接强的电极在GCN后特征更相似，后续Assignment时自然倾向于分到同一个Token。

**只用1层GCN的原因**：
- 1层覆盖1-hop邻居，足够捕捉直接连接关系
- 多层会导致过平滑（over-smoothing），所有节点特征趋同
- EEG电极数少（19-128），1层已足够

#### 6.2.4 Step C：Assignment Logits

$$L_{assign} = H^{gnn} W_s + b_s \in \mathbb{R}^{N \times K}$$

- $W_s \in \mathbb{R}^{d_h \times K}$，$b_s \in \mathbb{R}^{K}$

#### 6.2.5 Step D：脑区先验偏置矩阵 $M_{anat}$

**构造方法：**

对于每个数据集，需要预定义一个**电极-Token合理性矩阵** $P \in \{0, 1\}^{N \times K}$：

$$P_{ik} = \begin{cases} 1, & \text{如果电极 } i \text{ 属于Token } k \text{ 对应的脑区（解剖合理）} \\ 0, & \text{否则} \end{cases}$$

$P$ 矩阵的构造依赖于两个映射：
1. **电极→脑区映射**：每个电极根据其解剖位置归属某个粗脑区
2. **Token→脑区映射**：每个Token预设对应某个粗脑区（允许一个脑区对应多个Token）

**偏置矩阵：**

$$M_{anat} = -\lambda_m \cdot (\mathbf{1}_{N \times K} - P)$$

- $\lambda_m > 0$：控制先验强度的超参数（建议2.0）
- 当 $P_{ik} = 1$（解剖合理）时，$M_{anat}(i,k) = 0$（无惩罚）
- 当 $P_{ik} = 0$（解剖不合理）时，$M_{anat}(i,k) = -\lambda_m$（softmax前减去 $\lambda_m$，使概率变小）

$M_{anat}$ 是一个**固定矩阵**，不参与梯度计算。每个数据集的 $P$ 矩阵需要预先定义。

**TDBRAIN（26通道）的 $P$ 矩阵示例（$K=6$）：**

```
电极名     T1(左额) T2(右额) T3(中央) T4(颞叶) T5(顶叶) T6(枕叶)
Fp1          1        0        0        0        0        0
Fp2          0        1        0        0        0        0
F7           1        0        0        0        0        0
F3           1        0        0        0        0        0
Fz           0        0        1        0        0        0
F4           0        1        0        0        0        0
F8           0        1        0        0        0        0
FC3          1        0        0        0        0        0
FCz          0        0        1        0        0        0
FC4          0        1        0        0        0        0
T7           0        0        0        1        0        0
C3           0        0        1        0        0        0
Cz           0        0        1        0        0        0
C4           0        0        1        0        0        0
T8           0        0        0        1        0        0
CP3          0        0        0        0        1        0
CPz          0        0        1        0        0        0
CP4          0        0        0        0        1        0
P7           0        0        0        1        0        0
P3           0        0        0        0        1        0
Pz           0        0        0        0        1        0
P4           0        0        0        0        1        0
P8           0        0        0        1        0        0
O1           0        0        0        0        0        1
Oz           0        0        0        0        0        1
O2           0        0        0        0        0        1
```

> **对于MODMA和PRED+CT**，需要类似地根据其通道名和脑区划分构造 $P$ 矩阵。通道数更多时，Token数K也可更大（如K=8或10），但每个电极仍然只在P矩阵中标记为属于一个脑区。

#### 6.2.6 Step E：Softmax生成分配矩阵

$$S = \text{softmax}(L_{assign} + M_{anat}) \in \mathbb{R}^{N \times K}$$

softmax沿第二维度（K维）操作：

$$S_{ik} = \frac{\exp(L_{assign}(i,k) + M_{anat}(i,k))}{\sum_{k'=1}^{K} \exp(L_{assign}(i,k') + M_{anat}(i,k'))}$$

性质：
- $S_{ik} \geq 0$
- $\sum_{k=1}^{K} S_{ik} = 1$（每个电极的分配概率和为1）
- $S_{ik}$ 表示电极 $i$ 属于Token $k$ 的概率

#### 6.2.7 模块输入输出

| | 形状 | 说明 |
|--|------|------|
| **输入** $H$ | $(N, d_h)$ | 编码后节点特征 |
| **输入** $W^{(b)}$ | $(B, N, N)$ | 多频段功能连接 |
| **输入** $M_{anat}$ | $(N, K)$ | 脑区先验偏置 (固定) |
| **输出** $S$ | $(N, K)$ | 软分配矩阵 |
| **副产物** $W^{fused}$ | $(N, N)$ | 融合后的功能连接 |
| **副产物** $\mathbf{w}$ | $(B,)$ | 频段融合权重 (可解释性) |

---

### 6.3 模块③：Soft Token 生成

#### 6.3.1 目的

利用软分配矩阵 $S$ 将 $N$ 个电极的特征聚合为 $K$ 个Token的表示。

#### 6.3.2 公式

$$Z = D_S^{-1} S^\top H \in \mathbb{R}^{K \times d_h}$$

其中归一化因子：

$$D_S = \text{diag}(S^\top \mathbf{1}_N + \epsilon) \in \mathbb{R}^{K \times K}$$

- $(D_S)_{kk} = \sum_{i=1}^{N} S_{ik} + \epsilon$：Token $k$ 接收到的总权重
- $\epsilon = 10^{-8}$：防止除零
- $\mathbf{1}_N \in \mathbb{R}^N$：全1向量

展开来看，第 $k$ 个Token的表示为：

$$Z_k = \frac{\sum_{i=1}^{N} S_{ik} \cdot H_i}{\sum_{i=1}^{N} S_{ik} + \epsilon}$$

即所有电极特征的**概率加权平均**。

#### 6.3.3 为什么要归一化

不同Token管辖的电极数不同（如额叶Token可能包含更多电极），不归一化会导致某些Token的表示模长偏大。归一化后变为加权平均，各Token尺度一致。

#### 6.3.4 模块输入输出

| | 形状 | 说明 |
|--|------|------|
| **输入** $S$ | $(N, K)$ | 软分配矩阵 |
| **输入** $H$ | $(N, d_h)$ | 编码后节点特征 |
| **输出** $Z$ | $(K, d_h)$ | Token表示 |

---

### 6.4 模块④：多频段功能连接投影到Token空间

#### 6.4.1 目的

将电极级的功能连接（$N \times N$）投影到Token级（$K \times K$），得到Token之间的功能连接先验。每个频段分别投影，保留频段特异性信息。

#### 6.4.2 投影公式

对每个频段 $b = 1, \ldots, B$：

$$A^{prior,(b)} = S^\top W^{(b)} S \in \mathbb{R}^{K \times K}$$

展开：

$$A^{prior,(b)}_{pq} = \sum_{i=1}^{N} \sum_{j=1}^{N} S_{ip} \cdot W^{(b)}_{ij} \cdot S_{jq}$$

**含义**：Token $p$ 和 Token $q$ 在频段 $b$ 的连接强度 = 各自成员电极之间在该频段功能连接的加权和。

#### 6.4.3 归一化

投影后的值域不确定，需要归一化为适合作为Attention偏置的形式：

$$\hat{A}^{prior,(b)} = \frac{\log(1 + A^{prior,(b)})}{\tau_b + \epsilon}$$

温度系数 $\tau_b$ 可以是：
- **固定值**：$\tau_b = \max_{p,q}(\log(1 + A^{prior,(b)}_{pq})) + \epsilon$（最大值归一化到[0,1]）
- **可学习值**：$\tau_b = \text{softplus}(t_b)$，$t_b$ 为可学习参数

建议初版使用**固定温度**（最大值归一化），更简单稳定。

#### 6.4.4 为什么这一步很关键

这是将"脑区先验 + Soft Clustering + 功能连接先验"三者串联的**桥梁**：

- $S$ 由GNN在功能连接图上生成，且受脑区先验约束
- $W^{(b)}$ 是样本特异性的原始功能连接
- $A^{prior,(b)} = S^\top W^{(b)} S$ 将两者在Token空间统一

投影前：$W^{(b)}$ 是电极级连接 → 维度 $N \times N$，无法直接用于Token级Attention
投影后：$A^{prior,(b)}$ 是Token级连接 → 维度 $K \times K$，可直接作为Attention偏置

#### 6.4.5 模块输入输出

| | 形状 | 说明 |
|--|------|------|
| **输入** $S$ | $(N, K)$ | 软分配矩阵 |
| **输入** $W^{(b)}$ | $(B, N, N)$ | 多频段功能连接 |
| **输出** $\hat{A}^{prior,(b)}$ | $(B, K, K)$ | 归一化后的Token级先验 |

---

### 6.5 模块⑤：频段特异性多头先验引导Transformer

#### 6.5.1 目的

在Token空间中建模功能模块之间的交互。每个Attention Head由特定频段的功能连接先验引导，使不同Head学习不同频段视角下的模块交互模式。

#### 6.5.2 设计思想

标准多头Attention中，不同Head学习不同的"交互模式"，但这些模式纯数据驱动，缺乏语义差异。

本设计：**Head $h$ 由第 $b(h)$ 个频段的功能连接先验引导**。

5频段主方案时 ($n_h = 5$)：

| Head | 频段 | 神经科学含义 |
|------|------|---------|
| Head 1 | δ (1-4Hz) | 深层睡眠/病理活动 |
| Head 2 | θ (4-8Hz) | 情绪调节/记忆编码 |
| Head 3 | α (8-13Hz) | 皮层抑制/额叶不对称 |
| Head 4 | β (13-30Hz) | 认知加工/焦虑 |
| Head 5 | γ (30-45Hz) | 高级认知整合 |

4频段组备选时 ($n_h = 4$)：

| Head | 频段组 | 神经科学含义 |
|------|-------|---------|
| Head 1 | Slow (δ+θ, 1-8Hz) | 深层情绪/记忆 |
| Head 2 | Alpha (α, 8-13Hz) | 抑制/放松/不对称 |
| Head 3 | Beta (β, 13-30Hz) | 认知/焦虑 |
| Head 4 | Gamma (γ, 30-45Hz) | 高级认知 |

#### 6.5.3 数学公式

**输入**：$Z^{(l)} \in \mathbb{R}^{K \times d_h}$（第 $l$ 层的Token表示，$l=0$ 时为模块③输出的 $Z$）

**Step 1：每个Head的Q/K/V投影**

$$Q_h = Z^{(l)} W_h^Q, \quad K_h = Z^{(l)} W_h^K, \quad V_h = Z^{(l)} W_h^V$$

- $W_h^Q, W_h^K, W_h^V \in \mathbb{R}^{d_h \times d_k}$
- $d_k = d_h / n_h$（每个Head的维度）
- $Q_h, K_h, V_h \in \mathbb{R}^{K \times d_k}$

**Step 2：数据驱动的Attention Logits**

$$E_h = \frac{Q_h K_h^\top}{\sqrt{d_k}} \in \mathbb{R}^{K \times K}$$

**Step 3：加入频段特异性先验偏置**

$$A_h = \text{softmax}\Big(E_h + \gamma_h \cdot \hat{A}^{prior,(b(h))}\Big) \in \mathbb{R}^{K \times K}$$

- $b(h)$：Head $h$ 对应的频段编号
- $\gamma_h$：第 $h$ 个Head的**可学习标量**先验强度系数
- 初始化 $\gamma_h = 0.1$

**$\gamma_h$ 的含义**：
- $\gamma_h$ 大 → 该Head更依赖功能连接先验
- $\gamma_h$ 小 → 该Head更依赖数据驱动的Attention
- 训练结束后检查各 $\gamma_h$ 的值，可以了解**哪个频段的连接先验对分类最有帮助**

**Step 4：每个Head的输出**

$$O_h = A_h V_h \in \mathbb{R}^{K \times d_k}$$

**Step 5：多头拼接 + 线性变换**

$$\text{MHA}(Z^{(l)}) = [O_1; O_2; \ldots; O_{n_h}] W^O \in \mathbb{R}^{K \times d_h}$$

- $[; ; \ldots ;]$ 表示列方向拼接
- $W^O \in \mathbb{R}^{d_h \times d_h}$

#### 6.5.4 完整Transformer Block

**Sub-layer 1：先验引导多头注意力 + 残差 + LayerNorm**

$$\tilde{Z}^{(l)} = \text{LayerNorm}\Big(Z^{(l)} + \text{Dropout}\big(\text{MHA}(Z^{(l)})\big)\Big)$$

**Sub-layer 2：前馈网络 + 残差 + LayerNorm**

$$Z^{(l+1)} = \text{LayerNorm}\Big(\tilde{Z}^{(l)} + \text{Dropout}\big(\text{FFN}(\tilde{Z}^{(l)})\big)\Big)$$

$$\text{FFN}(x) = \text{GELU}(x W_3 + b_3) W_4 + b_4$$

- $W_3 \in \mathbb{R}^{d_h \times (r \cdot d_h)}$，$W_4 \in \mathbb{R}^{(r \cdot d_h) \times d_h}$
- $r$：FFN扩展比（建议2）

#### 6.5.5 多层堆叠

$$Z^{(l+1)} = \text{TransformerBlock}(Z^{(l)}, \{\hat{A}^{prior,(b)}\}_{b=1}^B), \quad l = 0, \ldots, L-1$$

所有层共享同一组 $\hat{A}^{prior,(b)}$（因为它们来自同一个 $S$ 和 $W$）。

#### 6.5.6 模块输入输出

| | 形状 | 说明 |
|--|------|------|
| **输入** $Z^{(0)}$ | $(K, d_h)$ | Token表示 |
| **输入** $\hat{A}^{prior,(b)}$ | $(B, K, K)$ | 多频段Token级先验 |
| **输出** $Z^{(L)}$ | $(K, d_h)$ | Transformer后的Token表示 |

---

### 6.6 模块⑥：图级读出与分类器

#### 6.6.1 图级读出

对最后一层Transformer输出的Token做均值池化：

$$h_G = \frac{1}{K} \sum_{k=1}^{K} Z_k^{(L)} \in \mathbb{R}^{d_h}$$

#### 6.6.2 分类器

$$\hat{y} = W_c h_G + b_c \in \mathbb{R}^{C}$$

- $W_c \in \mathbb{R}^{d_h \times C}$，$b_c \in \mathbb{R}^{C}$
- $C = 2$（NC vs MDD）

预测概率：$\hat{p} = \text{softmax}(\hat{y})$

#### 6.6.3 模块输入输出

| | 形状 | 说明 |
|--|------|------|
| **输入** $Z^{(L)}$ | $(K, d_h)$ | Transformer输出 |
| **输出** $\hat{y}$ | $(C,)$ | 分类logits |
| **输出** $\hat{p}$ | $(C,)$ | 分类概率 |

---

## 7. 损失函数设计

### 7.1 总损失

$$\mathcal{L} = \mathcal{L}_{cls} + \lambda_1 \mathcal{L}_{cut} + \lambda_2 \mathcal{L}_{entropy} + \lambda_3 \mathcal{L}_{balance} + \lambda_4 \mathcal{L}_{orth} + \lambda_5 \mathcal{L}_{anat}$$

### 7.2 各项详解

#### 7.2.1 分类损失 $\mathcal{L}_{cls}$

加权交叉熵 + Label Smoothing：

$$\mathcal{L}_{cls} = -\sum_{c=1}^{C} w_c \cdot \tilde{y}_c \cdot \log \hat{p}_c$$

- $w_c = \frac{N_{total}}{C \cdot N_c}$：逆频率类别权重
- $\tilde{y}_c = (1 - \alpha_{ls}) \cdot y_c + \alpha_{ls} / C$：Label Smoothing后的标签
- $\alpha_{ls}$：Label Smoothing系数（建议0.1-0.15）

#### 7.2.2 MinCut聚类损失 $\mathcal{L}_{cut}$

$$\mathcal{L}_{cut} = -\frac{\text{Tr}(S^\top W^{fused} S)}{\text{Tr}(S^\top D^{fused} S) + \epsilon}$$

- $D^{fused}$ 是 $W^{fused}$ 的度矩阵：$D^{fused}_{ii} = \sum_j W^{fused}_{ij}$
- 分子 $\text{Tr}(S^\top W^{fused} S) = \sum_k \sum_{i,j} S_{ik} W^{fused}_{ij} S_{jk}$：簇内连接总强度
- 分母 $\text{Tr}(S^\top D^{fused} S)$：归一化项
- 取负号：最小化损失 = 最大化簇内连接占比

**理论基础**：MinCut损失是归一化图切割（Normalized Cut）的连续松弛形式，与谱聚类直接对应。

#### 7.2.3 低熵稀疏约束 $\mathcal{L}_{entropy}$

$$\mathcal{L}_{entropy} = \frac{1}{N} \sum_{i=1}^{N} H(S_{i,:}) = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} S_{ik} \log(S_{ik} + \epsilon)$$

**目的**：让每个电极的分配概率尽量集中（低熵），主要属于1-2个Token。防止退化为均匀分配。

#### 7.2.4 均衡约束 $\mathcal{L}_{balance}$

$$\mathcal{L}_{balance} = \left\|\frac{1}{N} S^\top \mathbf{1}_N - \frac{1}{K} \mathbf{1}_K\right\|_2^2$$

**目的**：让每个Token接收到大致相等的总权重，防止Token塌缩（所有电极挤入同一Token）。

与 $\mathcal{L}_{entropy}$ 协同：
- $\mathcal{L}_{entropy}$ 让每个电极集中到少数Token → 可能导致所有电极集中到同一Token
- $\mathcal{L}_{balance}$ 让Token负载均衡 → 防止上述塌缩

#### 7.2.5 正交约束 $\mathcal{L}_{orth}$

$$\mathcal{L}_{orth} = \left\|\frac{S^\top S}{\|S^\top S\|_F} - \frac{I_K}{\sqrt{K}}\right\|_F^2$$

**目的**：让不同Token的分配模式尽量正交（不重叠），减少冗余。

#### 7.2.6 脑区先验约束 $\mathcal{L}_{anat}$

$$\mathcal{L}_{anat} = \frac{1}{NK} \sum_{i=1}^{N} \sum_{k=1}^{K} C_{ik} \cdot S_{ik}$$

- $C = \mathbf{1}_{N \times K} - P$（代价矩阵）
- 解剖合理 $\Rightarrow C_{ik} = 0$，不惩罚
- 解剖不合理 $\Rightarrow C_{ik} = 1$，惩罚 $S_{ik}$

**与 $M_{anat}$ 的关系**：
- $M_{anat}$：softmax前的偏置（前置引导）
- $\mathcal{L}_{anat}$：softmax后的惩罚（后置约束）
- 双重约束确保先验有效但不过强

### 7.3 损失系数推荐值

| 损失 | 符号 | MODMA | PRED+CT | TDBRAIN |
|------|------|-------|---------|---------|
| 分类 | — | 1.0 | 1.0 | 1.0 |
| MinCut | $\lambda_1$ | 1.0 | 1.0 | 1.0 |
| 稀疏 | $\lambda_2$ | 0.01 | 0.01 | 0.01 |
| 均衡 | $\lambda_3$ | 0.1 | 0.1 | 0.1 |
| 正交 | $\lambda_4$ | 0.1 | 0.1 | 0.1 |
| 脑区 | $\lambda_5$ | 0.05 | 0.05 | 0.05 |

---

## 8. 训练策略

### 8.1 两阶段训练

| 阶段 | Epoch范围 | Attention偏置 | 损失 | 目标 |
|------|---------|-------------|------|------|
| **Stage 1** | 1 ~ $E_1$ | $\gamma_h = 0$（不使用先验偏置） | 全部损失 | 先让S稳定收敛 |
| **Stage 2** | $E_1$+1 ~ $E_{max}$ | $\gamma_h$ 逐步增大 | 全部损失 | 引入先验，微调全模型 |

**Stage 2中 $\gamma_h$ 预热：**

$$\gamma_h^{(e)} = \gamma_h \cdot \min\left(1, \frac{e - E_1}{E_{warmup}}\right)$$

### 8.2 交叉验证策略

| 数据集 | CV方式 | 验证集 | 说明 |
|--------|-------|------|------|
| MODMA | **LOSO** (53次) | 每次从训练的52人中抽5人 | 最大化利用小数据 |
| PRED+CT | **5折被试级CV** | 每折从训练集抽10%被试 | 标准做法 |
| TDBRAIN | **5折被试级CV** | 每折从训练集抽10%被试 | 标准做法 |

**LOSO流程：**

```
predictions = []
labels = []

for i in range(53):  # 每个被试
    test_subjects = [subject_i]
    remaining = all_subjects - {subject_i}   # 52人
    val_subjects = random_sample(remaining, 5, stratified=True)
    train_subjects = remaining - val_subjects  # 47人
    
    # 训练
    model = train(train_data, val_data, config)
    
    # 预测（被试i的所有段）
    probs = model.predict(test_data_subject_i)  # shape: (n_segments, 2)
    subject_prob = probs.mean(axis=0)  # 段级概率平均
    subject_pred = subject_prob.argmax()
    
    predictions.append(subject_prob)
    labels.append(subject_i.label)

# 计算所有指标
metrics = compute_all_metrics(labels, predictions)
```

### 8.3 超参数

| 参数 | 说明 | MODMA | PRED+CT | TDBRAIN |
|------|------|-------|---------|---------|
| 优化器 | | AdamW | AdamW | AdamW |
| 初始LR | | 1e-3 | 1e-3 | 1e-3 |
| LR调度 | | CosineAnnealing | CosineAnnealing | CosineAnnealing |
| Weight Decay | | 0.1 | 5e-2 | 5e-2 |
| Dropout | | 0.6 | 0.5 | 0.4 |
| Batch Size | | 32 | 32 | 32 |
| Max Epochs | $E_{max}$ | 100 | 100 | 100 |
| Stage 1 Epochs | $E_1$ | 30 | 30 | 30 |
| $\gamma$ Warmup | $E_{warmup}$ | 10 | 10 | 10 |
| Early Stopping Patience | | 20 | 20 | 20 |
| Label Smoothing | $\alpha_{ls}$ | 0.15 | 0.1 | 0.1 |
| 梯度裁剪 | max_norm | 1.0 | 1.0 | 1.0 |

### 8.4 数据增强（训练时）

| 策略 | 具体做法 | 适用 |
|------|--------|------|
| 节点特征噪声 | $X' = X + \mathcal{N}(0, 0.01)$ | 所有数据集 |
| 通道Dropout | 随机将10%的电极特征置零 | 所有数据集 |
| 功能连接扰动 | $W' = \text{clip}(W + \mathcal{N}(0, 0.02), 0, 1)$ | 仅MODMA |

### 8.5 被试级预测聚合

每个被试有多个段，最终被试级预测：

$$\hat{p}_{subject} = \frac{1}{|\mathcal{S}_{subject}|} \sum_{s \in \mathcal{S}_{subject}} \hat{p}_s$$

$$\hat{y}_{subject} = \arg\max(\hat{p}_{subject})$$

---

## 9. 评估指标体系

### 9.1 基础指标

| 指标 | 公式 | 含义 |
|------|------|------|
| 准确率 ACC | $(TP+TN)/(TP+TN+FP+FN)$ | 整体正确率 |
| 灵敏度 SEN | $TP/(TP+FN)$ | MDD检出率 |
| 特异度 SPE | $TN/(TN+FP)$ | NC排除率 |
| 精确率 PRE | $TP/(TP+FP)$ | 预测MDD中真MDD比例 |
| 阴性预测值 NPV | $TN/(TN+FN)$ | 预测NC中真NC比例 |
| F1分数 | $2 \cdot PRE \cdot REC / (PRE + REC)$ | 精确率和召回率调和平均 |

约定：MDD为阳性(Positive)，NC为阴性(Negative)。

### 9.2 不平衡鲁棒指标

| 指标 | 公式 | 说明 |
|------|------|------|
| 平衡精度 BAC | $(SEN + SPE) / 2$ | 两类召回率平均 |
| MCC | $(TP \cdot TN - FP \cdot FN) / \sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}$ | 最全面的单一指标 |
| Cohen's $\kappa$ | $(p_o - p_e) / (1 - p_e)$ | 排除随机一致性 |

### 9.3 阈值无关指标

| 指标 | 说明 |
|------|------|
| AUROC | ROC曲线下面积 |
| AUPRC | 精确率-召回率曲线下面积（对不平衡更敏感） |

### 9.4 报告方式

- **MODMA (LOSO)**：报告一组指标 + Bootstrap 95%置信区间
- **PRED+CT / TDBRAIN (5折)**：报告 均值 ± 标准差

### 9.5 推荐突出的主指标

$$\boxed{\text{BAC}} + \boxed{\text{F1}} + \boxed{\text{AUROC}}$$

辅助：MCC + AUPRC + SEN + SPE

---

## 10. 完整数据流表（Agent参考）

### 10.1 单样本前向传播全流程

以下表格描述了一个样本从输入到输出的完整数据流。**这是Agent实现代码时的核心参考。**

#### 主方案：5频段

| 步骤 | 操作 | 输入 | 输出 | 输入形状 | 输出形状 | 关键公式 | 可学习参数 |
|------|------|------|------|--------|--------|--------|---------|
| 0a | 频域特征提取 (预处理) | 原始EEG段 | $X$ | $(N, 1000)$ | $(N, 15)$ | PSD+DE+SE | 无 |
| 0b | wPLI计算 (预处理) | 原始EEG段 | $\{W^{(b)}\}$ | $(N, 1000)$ | $(5, N, N)$ | wPLI公式 | 无 |
| **1a** | **频段融合** | $\{W^{(b)}\}$, $\mathbf{u}$ | $W^{fused}$ | $(5, N, N)$, $(5,)$ | $(N, N)$ | $W^f = \sum w_b W^{(b)}$ | $\mathbf{u} \in \mathbb{R}^5$ |
| **1b** | **节点编码** | $X$ | $H^{(0)}$ | $(N, 15)$ | $(N, d_h)$ | $\text{LN}(\text{Drop}(\text{GELU}(XW_1))W_2)$ | $W_1, b_1, W_2, b_2, \text{LN}$ |
| **1c** | **位置编码** | $P_{coords}$ | $PE$ | $(N, 3)$ | $(N, d_h)$ | $P \cdot W_p + b_p$ | $W_p, b_p$ |
| **1d** | **融合** | $H^{(0)}, PE$ | $H$ | $(N,d_h)$×2 | $(N, d_h)$ | $H = H^{(0)} + PE$ | 无 |
| **2a** | **图归一化** | $W^{fused}$ | $\hat{W}$ | $(N, N)$ | $(N, N)$ | $\hat{W} = \tilde{D}^{-1/2}\tilde{W}\tilde{D}^{-1/2}$ | 无 |
| **2b** | **GCN** | $H, \hat{W}$ | $H^{gnn}$ | $(N,d_h),(N,N)$ | $(N, d_h)$ | $\text{GELU}(\hat{W}HW_{gnn})$ | $W_{gnn}, b_{gnn}$ |
| **2c** | **Assignment logits** | $H^{gnn}$ | $L_{assign}$ | $(N, d_h)$ | $(N, K)$ | $H^{gnn}W_s + b_s$ | $W_s, b_s$ |
| **2d** | **加偏置+softmax** | $L_{assign}, M_{anat}$ | $S$ | $(N,K),(N,K)$ | $(N, K)$ | $\text{softmax}(L + M)$ | 无（$M$固定） |
| **3** | **Token生成** | $S, H$ | $Z$ | $(N,K),(N,d_h)$ | $(K, d_h)$ | $Z = D_S^{-1}S^\top H$ | 无 |
| **4** | **连接投影** | $S, \{W^{(b)}\}$ | $\{\hat{A}^{prior,(b)}\}$ | $(N,K),(5,N,N)$ | $(5, K, K)$ | $\hat{A}^{(b)} = \text{norm}(S^\top W^{(b)}S)$ | 无（或$\tau_b$可学习） |
| **5** | **先验Transformer** | $Z, \{\hat{A}^{prior,(b)}\}$ | $Z'$ | $(K,d_h),(5,K,K)$ | $(K, d_h)$ | 见6.5节公式 | QKV, $W^O$, FFN, LN, $\gamma_h$ |
| **6a** | **均值池化** | $Z'$ | $h_G$ | $(K, d_h)$ | $(d_h,)$ | $h_G = \frac{1}{K}\sum_k Z'_k$ | 无 |
| **6b** | **分类** | $h_G$ | $\hat{y}$ | $(d_h,)$ | $(C,)$ | $\hat{y} = W_c h_G + b_c$ | $W_c, b_c$ |

### 10.2 Batch处理时的形状

实际训练时输入是一个batch。设batch_size = $B_{sz}$：

| 张量 | 单样本形状 | Batch形状 |
|------|---------|----------|
| $X$ | $(N, d)$ | $(B_{sz}, N, d)$ |
| $W^{(b)}$ | $(B_{bands}, N, N)$ | $(B_{sz}, B_{bands}, N, N)$ |
| $H$ | $(N, d_h)$ | $(B_{sz}, N, d_h)$ |
| $S$ | $(N, K)$ | $(B_{sz}, N, K)$ |
| $Z$ | $(K, d_h)$ | $(B_{sz}, K, d_h)$ |
| $\hat{A}^{prior,(b)}$ | $(B_{bands}, K, K)$ | $(B_{sz}, B_{bands}, K, K)$ |
| $Z'$ | $(K, d_h)$ | $(B_{sz}, K, d_h)$ |
| $h_G$ | $(d_h,)$ | $(B_{sz}, d_h)$ |
| $\hat{y}$ | $(C,)$ | $(B_{sz}, C)$ |

### 10.3 固定输入（不随样本变化）

| 张量 | 形状 | 来源 | 说明 |
|------|------|------|------|
| $P_{coords}$ | $(N, 3)$ | MNE标准montage | 电极3D坐标 |
| $M_{anat}$ | $(N, K)$ | 预定义脑区映射 | 脑区先验偏置 |
| $P$ | $(N, K)$ | 预定义脑区映射 | 电极-Token合理性矩阵 |
| $C$ | $(N, K)$ | $C = 1 - P$ | 代价矩阵（用于$\mathcal{L}_{anat}$） |

---

## 11. 三数据集独立配置表

### 11.1 MODMA配置

| 参数 | 值 | 说明 |
|------|------|------|
| $N$ | 128 | EGI HCGSN 128通道 |
| $d$ | 15 | 5频段×3特征 |
| $d_h$ | 30 | $d_h$须被$n_h=5$整除; 128通道→过拟合风险高→极紧凑 |
| $K$ | 8 | 128通道可支撑8个Token |
| $B$ | 5 | 5频段 |
| $n_h$ | 5 | =频段数 |
| $d_k$ | 6 | $30/5=6$ |
| $L$ | 1 | 1层Transformer |
| FFN扩展比 $r$ | 2 | 紧凑 |
| Dropout | 0.6 | 强正则 |
| Weight Decay | 0.1 | 强正则 |
| Label Smoothing | 0.15 | |
| $\lambda_m$ | 2.0 | 脑区偏置 |
| $\gamma_h$ init | 0.1 | 先验强度 |
| CV | LOSO | 53次 |
| 预估参数量 | **~8,000** | |

### 11.2 PRED+CT配置

| 参数 | 值 | 说明 |
|------|------|------|
| $N$ | 66 | 扩展10-20/10-10 |
| $d$ | 15 | |
| $d_h$ | 40 | 数据量较充足 |
| $K$ | 8 | |
| $B$ | 5 | |
| $n_h$ | 5 | |
| $d_k$ | 8 | $40/5=8$ |
| $L$ | 2 | 数据量支持 |
| FFN扩展比 $r$ | 2 | |
| Dropout | 0.5 | |
| Weight Decay | 5e-2 | |
| Label Smoothing | 0.1 | |
| $\lambda_m$ | 2.0 | |
| $\gamma_h$ init | 0.1 | |
| CV | 5折被试级 | |
| 预估参数量 | **~24,000** | |

### 11.3 TDBRAIN配置

| 参数 | 值 | 说明 |
|------|------|------|
| $N$ | 26 | 10-10系统 |
| $d$ | 15 | |
| $d_h$ | 40 | |
| $K$ | 6 | 26通道→6个Token |
| $B$ | 5 | |
| $n_h$ | 5 | |
| $d_k$ | 8 | $40/5=8$ |
| $L$ | 2 | 数据量最充足 |
| FFN扩展比 $r$ | 2 | |
| Dropout | 0.4 | 数据最多，可适当降 |
| Weight Decay | 5e-2 | |
| Label Smoothing | 0.1 | |
| $\lambda_m$ | 2.0 | |
| $\gamma_h$ init | 0.1 | |
| CV | 5折被试级 | |
| 预估参数量 | **~20,000** | |

### 11.4 备选方案：4频段组

将上述配置中的 $B=5$, $n_h=5$ 改为 $B=4$, $n_h=4$，并调整 $d_h$ 为能被4整除的值：

| 数据集 | $d_h$ (5频段) | $d_h$ (4频段组) | $n_h$ | $d_k$ |
|--------|-------------|--------------|-------|-------|
| MODMA | 30 | 24 或 32 | 4 | 6 或 8 |
| PRED+CT | 40 | 32 或 40 | 4 | 8 或 10 |
| TDBRAIN | 40 | 32 或 40 | 4 | 8 或 10 |

> 代码中应支持通过配置文件切换5频段和4频段组两种模式。

---

## 12. 模块优化与改进分析

### 12.1 模块①：节点特征编码器

| 改进方向 | 具体做法 | 优点 | 缺点/风险 | 优先级 |
|---------|--------|------|---------|--------|
| 加入时域特征 | 均值、方差、峰度、零交叉率等拼接到$X$ | 特征更丰富 | $d$增大，过拟合风险增加 | P3(可选) |
| 1D-CNN端到端特征提取 | 用1D-CNN从原始时间序列提取特征替代手工特征 | 端到端学习，可能发现手工特征遗漏的信息 | 需要更多数据，训练更难，失去频域可解释性 | P4(远期) |
| BatchNorm替代LayerNorm | 对batch维度做归一化 | 某些场景下更稳定 | batch size小时BN效果差 | P3(可选) |
| 去除位置编码 | 移除PE，只保留$M_{anat}$做空间先验 | 减少参数 | 可能损失精细空间信息 | 需消融验证 |

### 12.2 模块②：GNN-based Soft Assignment

| 改进方向 | 具体做法 | 优点 | 缺点/风险 | 优先级 |
|---------|--------|------|---------|--------|
| 退回到MLP Assignment | 去掉GCN，用纯MLP生成S | 减少参数，更简单 | 丢失拓扑感知能力（创新点C1的核心） | 仅作消融对比 |
| 2层GCN | 增加GNN深度 | 更大感受野 | 过平滑风险，参数增加 | P3(不推荐) |
| GAT替代GCN | 用注意力机制替代固定权重 | 更灵活的邻居聚合 | 参数更多，GAT在小图上可能过拟合 | P2(备选) |
| 可学习$\lambda_m$ | 将脑区偏置强度$\lambda_m$设为可学习参数 | 自适应调整先验强度 | 可能学成0（先验失效）或太大（过度约束） | P2(可尝试) |
| $M_{anat}$使用距离编码 | 用电极到脑区中心的距离构造连续$M_{anat}$而非二值 | 更平滑的先验过渡 | 需要定义脑区中心 | P3(可选) |
| 不同频段分别做GCN | 每个频段一个GCN生成各自的Assignment | 频段特异性更强 | 参数翻倍，且会产生$B$个$S$矩阵不好融合 | P4(不推荐) |

### 12.3 模块③：Token生成

| 改进方向 | 具体做法 | 优点 | 缺点/风险 | 优先级 |
|---------|--------|------|---------|--------|
| 注意力加权聚合 | Token $k$ 的表示不只是加权平均，而是用注意力进一步精炼 | 更强的表达能力 | 参数增加，复杂度上升 | P3(可选) |
| 加入CLS Token | 加入一个可学习的全局Token | 更强的图级表示 | 增加参数，可能冗余 | P2(可尝试) |

### 12.4 模块④：连接投影

| 改进方向 | 具体做法 | 优点 | 缺点/风险 | 优先级 |
|---------|--------|------|---------|--------|
| 可学习温度 $\tau_b$ | 温度系数作为可学习参数 | 自适应缩放 | 增加少量参数 | P2(可尝试) |
| 投影后加非线性 | $A^{prior} = \sigma(S^\top W S)$ | 更灵活 | 可能破坏连接语义 | P3(谨慎) |

### 12.5 模块⑤：Transformer

| 改进方向 | 具体做法 | 优点 | 缺点/风险 | 优先级 |
|---------|--------|------|---------|--------|
| 门控融合替代加性偏置 | $A = (1-\alpha)A^{data} + \alpha\hat{A}^{prior}$，$\alpha$自适应 | 每个样本自动决定先验权重 | 增加参数和计算 | P2(推荐做消融) |
| 3D坐标构造几何先验 | 用电极3D距离构造额外的attention bias | 同时利用几何和功能先验 | 与位置编码PE可能冗余 | P3(可选) |
| 不同层用不同先验 | 第1层用$\hat{A}^{prior}$，第2层不用 | 减少深层的先验依赖 | 实现更复杂 | P3(可选) |

### 12.6 模块⑥：分类器

| 改进方向 | 具体做法 | 优点 | 缺点/风险 | 优先级 |
|---------|--------|------|---------|--------|
| 两层MLP分类头 | 加一个隐藏层 | 更强的判别能力 | 参数增加，过拟合 | P3(小数据集不推荐) |
| 对比学习辅助损失 | 增加监督对比损失 | 增强特征判别性 | 实现复杂，需要更多内存 | P2(后期可考虑) |
| 注意力读出 | 加权池化替代均值池化 | 突出重要Token | 增加参数 | P2(可尝试) |

### 12.7 损失函数

| 改进方向 | 具体做法 | 优点 | 缺点/风险 | 优先级 |
|---------|--------|------|---------|--------|
| Focal Loss替代CE | 对困难样本增加权重 | 对不平衡可能更好 | 引入新超参数$\gamma$ | P2(可尝试) |
| 用$\mathcal{L}_{conn}$替代$\mathcal{L}_{cut}$ | $\text{Tr}(S^\top LS)$ | 实现更简单 | 无归一化，理论性弱 | 仅作消融对比 |
| 去除$\mathcal{L}_{anat}$ | 只保留$M_{anat}$不加损失约束 | 减少约束强度 | 先验可能不够强 | 需消融验证 |

### 12.8 整体架构

| 改进方向 | 具体做法 | 优点 | 缺点/风险 | 优先级 |
|---------|--------|------|---------|--------|
| 层次化Token (两层pooling) | 电极→子区域→脑区 | 多尺度表示 | 复杂度大增，需要更多数据 | P4(远期) |
| 时间窗动态建模 | 多个时间窗分别做，再用时序模型（LSTM/Transformer）建模动态 | 捕捉时间演化 | 复杂度大增 | P4(远期) |
| 跨数据集联合训练 | 统一通道→共享模型 | 增加数据量 | 域偏移问题 | P4(最后考虑) |

---

## 13. 消融实验设计

### 13.1 实验分组

| 组 | 编号 | 实验名称 | 修改内容 | 验证问题 |
|---|------|--------|--------|---------|
| **A** | A1 | MLP-Assignment | 去掉GCN，用MLP生成S | GNN是否必要 |
| **A** | A2 | No-Region-Prior | 去掉$M_{anat}$和$\mathcal{L}_{anat}$ | 脑区先验是否有用 |
| **A** | A3 | Hard-Region | 硬划分（S固定为one-hot） | 软聚类是否优于硬划分 |
| **B** | B1 | No-Prior-Bias | $\gamma_h=0$固定（不用先验偏置） | 先验Attention偏置是否有用 |
| **B** | B2 | Single-Band-Prior | 全频段平均W替代多频段 | 多频段分离是否有用 |
| **B** | B3 | Shared-Prior | 所有Head共享同一个平均先验 | 频段特异性设计是否有用 |
| **C** | C1 | L_conn代替L_cut | 用拉普拉斯正则替代MinCut | 哪种聚类损失更好 |
| **C** | C2 | No-L_entropy | 去掉$\mathcal{L}_{entropy}$ | 稀疏约束是否必要 |
| **C** | C3 | No-L_balance | 去掉$\mathcal{L}_{balance}$ | 均衡约束是否必要 |
| **D** | D1-D5 | K变化 | K=4,6,8,10,12 | 最优Token数 |
| **D** | D6 | No-Position-Encoding | 去掉PE | 位置编码是否有用 |
| **D** | D7-D8 | L变化 | L=1,2 | 最优Transformer层数 |
| **D** | D9 | Gate-Fusion | 门控融合替代加性偏置 | 哪种融合方式更好 |

### 13.2 消融实验报告格式

每个消融在每个数据集上报告 BAC, F1, AUROC 三个主指标即可。

---

## 14. 总结

### 14.1 方法核心

本研究提出了一种**神经生理先验引导的软聚类图Transformer**用于EEG抑郁症识别。核心思路是：

1. **不做固定脑区划分**，而是在脑区先验**引导**下学习可适应的功能模块Token
2. **不丢弃功能连接信息**，而是在模块划分和模块交互两个层面**双重利用**
3. **不混淆频段信息**，而是通过频段特异性多头Attention保留频段语义

### 14.2 预期的可解释性输出

| 输出 | 含义 | 临床价值 |
|------|------|--------|
| $S$ 矩阵的列 | 每个Token覆盖哪些电极（空间分布） | 发现MDD相关的异常功能模块 |
| 频段融合权重 $w_b$ | 哪些频段主导了模块划分 | 频段层面的生物标志物 |
| 先验强度 $\gamma_h$ | 哪些频段的连接先验对分类最重要 | 频段交互层面的生物标志物 |
| $A^{prior,(b)}$ 的MDD vs HC对比 | 哪些Token对之间的连接异常 | 网络层面的生物标志物 |
| $A_h$ (Attention权重) | 最终学到的Token交互模式 | 功能模块交互模式分析 |

### 14.3 潜在风险与缓解

| 风险 | 严重程度 | 缓解措施 |
|------|--------|--------|
| 小样本过拟合（尤其MODMA） | 🔴 高 | 极紧凑参数、强正则、LOSO |
| Token塌缩（所有电极挤入1-2个Token） | 🟡 中 | $\mathcal{L}_{entropy}$ + $\mathcal{L}_{balance}$ + $\mathcal{L}_{orth}$ |
| S不稳定（不同初始化结果不同） | 🟡 中 | 两阶段训练、脑区先验约束 |
| 功能连接估计噪声（4秒窗口短） | 🟡 中 | wPLI本身对噪声鲁棒、连接扰动增强 |
| 频段先验对某些频段无意义 | 🟢 低 | 可学习$\gamma_h$会自动调低无用频段权重 |

### 14.4 Agent实现清单

实现本模型需要以下核心组件：

```
□ 预处理Pipeline
  □ 滤波 + 重采样 + 重参考
  □ 分段（4s无重叠）
  □ 伪迹剔除
  □ PSD / DE / SE 特征提取
  □ 多频段wPLI计算

□ 脑区先验定义
  □ 每个数据集的通道→脑区映射
  □ 每个数据集的Token→脑区映射
  □ P矩阵和M_anat矩阵

□ 模型
  □ 模块①：节点编码器 + 位置编码
  □ 模块②：频段融合 + GCN + Assignment + M_anat偏置
  □ 模块③：Token生成（归一化加权聚合）
  □ 模块④：多频段连接投影 + 归一化
  □ 模块⑤：频段特异性多头先验Transformer
  □ 模块⑥：均值池化 + 线性分类器

□ 损失函数
  □ 加权交叉熵 + Label Smoothing
  □ MinCut损失
  □ 熵约束 + 均衡约束 + 正交约束 + 脑区约束

□ 训练
  □ 两阶段训练（Stage1无偏置→Stage2有偏置+warmup）
  □ LOSO / 5折被试级CV
  □ 嵌套验证集 + Early Stopping
  □ 数据增强（噪声、通道dropout、连接扰动）
  □ 被试级预测聚合

□ 评估
  □ 全部指标计算
  □ Bootstrap置信区间（LOSO）
  □ 统计检验（对比实验）
```

---

*文档版本：v1.0*
*最后更新：2025年*
*适用模型：Neurophysiology-Guided Soft Token Graph Transformer (NGST-GT)*
```