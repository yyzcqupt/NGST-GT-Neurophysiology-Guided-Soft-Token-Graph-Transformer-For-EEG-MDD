"""
metrics.py - 所有评估指标
========================================
段级 + 被试级指标计算

指标:
  ACC, SEN(Recall), SPE, PRE, NPV, F1, BAC, MCC, Cohen's κ, AUROC, AUPRC
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, matthews_corrcoef, cohen_kappa_score,
)


def compute_metrics(y_true, y_pred, y_prob=None):
    """
    计算所有评估指标
    
    参数:
        y_true: np.array, 真实标签 (0 or 1)
        y_pred: np.array, 预测标签 (0 or 1)
        y_prob: np.array 或 None, 预测为阳性(MDD=1)的概率
    
    返回:
        metrics: dict, 所有指标
    """
    # 混淆矩阵: MDD=1为阳性
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    metrics = {}
    
    # 基础指标
    metrics['ACC'] = accuracy_score(y_true, y_pred)
    metrics['SEN'] = recall_score(y_true, y_pred, zero_division=0)       # 灵敏度 = TP/(TP+FN)
    metrics['SPE'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0           # 特异度 = TN/(TN+FP)
    metrics['PRE'] = precision_score(y_true, y_pred, zero_division=0)    # 精确率 = TP/(TP+FP)
    metrics['NPV'] = tn / (tn + fn) if (tn + fn) > 0 else 0.0           # 阴性预测值
    metrics['F1'] = f1_score(y_true, y_pred, zero_division=0)
    
    # 不平衡鲁棒指标
    metrics['BAC'] = balanced_accuracy_score(y_true, y_pred)             # 平衡精度
    metrics['MCC'] = matthews_corrcoef(y_true, y_pred)                   # 马修斯相关系数
    metrics['Kappa'] = cohen_kappa_score(y_true, y_pred)                 # Cohen's κ
    
    # 阈值无关指标（需要概率）
    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics['AUROC'] = roc_auc_score(y_true, y_prob)
        metrics['AUPRC'] = average_precision_score(y_true, y_prob)
    else:
        metrics['AUROC'] = 0.0
        metrics['AUPRC'] = 0.0
    
    # 医学指标
    metrics['Youden_J'] = metrics['SEN'] + metrics['SPE'] - 1.0
    
    return metrics


def aggregate_subject_predictions(y_true_segments, y_prob_segments, subject_ids_segments, threshold=0.5):
    """
    将段级预测聚合为被试级预测（概率平均法）
    
    参数:
        y_true_segments: np.array, 段级真实标签
        y_prob_segments: np.array, 段级预测概率
        subject_ids_segments: np.array, 段级被试编号
    
    返回:
        subj_y_true: np.array, 被试级真实标签
        subj_y_pred: np.array, 被试级预测标签
        subj_y_prob: np.array, 被试级预测概率
    """
    unique_subjects = np.unique(subject_ids_segments)
    subj_y_true = []
    subj_y_prob = []
    
    for subj in unique_subjects:
        mask = (subject_ids_segments == subj)
        # 该被试的真实标签（所有段相同）
        subj_y_true.append(y_true_segments[mask][0])
        # 该被试的预测概率 = 所有段概率的平均
        subj_y_prob.append(y_prob_segments[mask].mean())
    
    subj_y_true = np.array(subj_y_true)
    subj_y_prob = np.array(subj_y_prob)
    subj_y_pred = (subj_y_prob >= threshold).astype(int)
    
    return subj_y_true, subj_y_pred, subj_y_prob


def print_metrics(metrics, prefix=""):
    """格式化打印指标"""
    print(f"  {prefix}ACC={metrics['ACC']:.4f}  BAC={metrics['BAC']:.4f}  "
          f"F1={metrics['F1']:.4f}  SEN={metrics['SEN']:.4f}  SPE={metrics['SPE']:.4f}  "
          f"MCC={metrics['MCC']:.4f}  AUROC={metrics['AUROC']:.4f}  AUPRC={metrics['AUPRC']:.4f}")


def summarize_fold_results(all_metrics_list, level="segment"):
    """
    汇总多折结果（均值 ± 标准差）
    
    参数:
        all_metrics_list: list of dict, 每折的指标字典
        level: str, "segment" 或 "subject"
    
    返回:
        summary: dict, {metric_name: (mean, std)}
    """
    if len(all_metrics_list) == 0:
        return {}
    
    keys = all_metrics_list[0].keys()
    summary = {}
    
    print(f"\n{'='*60}")
    print(f"  {level}级汇总结果 ({len(all_metrics_list)} 折/次)")
    print(f"{'='*60}")
    
    for key in keys:
        values = [m[key] for m in all_metrics_list]
        mean_val = np.mean(values)
        std_val = np.std(values)
        summary[key] = (mean_val, std_val)
        print(f"  {key:>8s}: {mean_val:.4f} ± {std_val:.4f}")
    
    return summary
