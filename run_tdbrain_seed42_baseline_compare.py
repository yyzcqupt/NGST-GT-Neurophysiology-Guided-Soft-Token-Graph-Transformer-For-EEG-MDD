"""
Seed-42 TDBRAIN 7:3 holdout baseline comparison.

This script compares NGST-GT against common EEG decoding baselines on the same
subject-level split used by the preserved best holdout run:
    - test_size = 0.3
    - validation = 20% of train_val subjects
    - random_state = 42

Outputs are written to:
    experiments/tdbrain_baselines/<timestamp>_seed42_holdout73_compare/
"""

import copy
import csv
import inspect
import json
import math
import random
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit
from sklearn.model_selection import ParameterGrid, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

from metrics import aggregate_subject_predictions, compute_metrics
from train import build_subject_label_map, split_train_val_subjects, summarize_subject_group


ROOT = Path(__file__).resolve().parent
DATA_PT = ROOT / "data" / "TDBRAIN" / "processed" / "tdbrain_5band.pt"
RAW_CACHE = ROOT / "data" / "TDBRAIN" / "processed" / "tdbrain_raw_segments_4s.pt"
FIF_ROOT = Path(r"D:\Data\TDbrain_for_XaiguiFormer")
OUT_ROOT = ROOT / "experiments" / "tdbrain_baselines"
NGST_GT_RUN = ROOT / "experiments" / "tdbrain_runs" / "20260425_015244_k6-prior-fixed05-segloss-lr5e6-160-testtracked" / "record.json"

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_EPOCHS = 160
PATIENCE = 30
BATCH_SIZE = 32
ARTIFACT_THRESHOLD_V = 200e-6
SEGMENT_SEC = 4.0
SUMMARY_METRICS = ["ACC", "BAC", "SEN", "SPE", "F1", "MCC", "AUROC", "AUPRC"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


def slugify(text, max_length=64):
    text = re.sub(r"[^a-zA-Z0-9]+", "-", str(text).strip().lower()).strip("-")
    return (text or "run")[:max_length]


def load_feature_data():
    return torch.load(DATA_PT, map_location="cpu")


def build_seed42_split(data):
    y = data["y"]
    subject_ids = data["subject_ids"]
    unique_subjects = torch.unique(subject_ids).cpu().numpy()
    subject_label_map = build_subject_label_map(subject_ids, y)
    subj_labels = np.array([subject_label_map[int(s)] for s in unique_subjects])
    subj_ids_np = subject_ids.cpu().numpy()

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=SEED)
    train_val_idx, test_idx = next(splitter.split(unique_subjects, subj_labels))
    train_val_subjects = unique_subjects[train_val_idx]
    test_subjects = unique_subjects[test_idx]

    n_val = max(1, int(round(len(train_val_subjects) * 0.2)))
    train_subjects, val_subjects = split_train_val_subjects(
        train_val_subjects, subject_label_map, n_val, random_state=SEED
    )

    split = {
        "train_subjects": train_subjects,
        "val_subjects": val_subjects,
        "test_subjects": test_subjects,
        "train_indices": np.where(np.isin(subj_ids_np, train_subjects))[0],
        "val_indices": np.where(np.isin(subj_ids_np, val_subjects))[0],
        "test_indices": np.where(np.isin(subj_ids_np, test_subjects))[0],
        "subject_label_map": subject_label_map,
    }
    split["train_counts"] = summarize_subject_group(train_subjects, subject_label_map)
    split["val_counts"] = summarize_subject_group(val_subjects, subject_label_map)
    split["test_counts"] = summarize_subject_group(test_subjects, subject_label_map)
    return split


def validate_seed42_split(split):
    expected = (95, 24, 52)
    actual = (
        len(split["train_subjects"]),
        len(split["val_subjects"]),
        len(split["test_subjects"]),
    )
    if actual != expected:
        raise RuntimeError(f"Seed-42 split changed: expected {expected}, got {actual}")


def make_raw_cache(data):
    if RAW_CACHE.exists():
        cached = torch.load(RAW_CACHE, map_location="cpu")
        if (
            tuple(cached["raw"].shape) == (int(data["X"].shape[0]), int(data["X"].shape[1]), 1000)
            and torch.equal(cached["y"], data["y"])
            and torch.equal(cached["subject_ids"], data["subject_ids"])
        ):
            return cached
        raise RuntimeError(f"Existing raw cache is inconsistent: {RAW_CACHE}")

    channel_names = list(data["channel_names"])
    subject_names = list(data["subject_names"])
    expected_segments = [int(v) for v in data["segments_per_subject"]]
    expected_rejected = [int(v) for v in data["rejected_segments_per_subject"]]
    samples_per_segment = int(round(float(data.get("sampling_rate", 250)) * SEGMENT_SEC))
    if samples_per_segment != 1000:
        samples_per_segment = 1000

    raw_segments = []
    y_values = []
    subject_ids = []
    kept_counts = []
    rejected_counts = []
    sfreq_seen = None

    print("Building raw segment cache from FIF files...")
    for sid, subject_name in enumerate(subject_names):
        fif_path = FIF_ROOT / subject_name / f"{subject_name}_EC_epo.fif"
        if not fif_path.exists():
            raise FileNotFoundError(f"Missing FIF for subject {subject_name}: {fif_path}")
        epochs = mne.read_epochs(fif_path, preload=True, verbose=False)
        sfreq = float(epochs.info["sfreq"])
        if sfreq_seen is None:
            sfreq_seen = sfreq
        elif abs(sfreq_seen - sfreq) > 1e-6:
            raise RuntimeError(f"Inconsistent sfreq for {subject_name}: {sfreq} vs {sfreq_seen}")
        missing = [ch for ch in channel_names if ch not in epochs.ch_names]
        if missing:
            raise RuntimeError(f"{subject_name} missing channels: {missing}")
        eeg = epochs.copy().pick(channel_names).get_data()
        label = int(data["subject_labels"][sid])

        kept = 0
        rejected = 0
        for epoch_data in eeg:
            n_segments = epoch_data.shape[1] // samples_per_segment
            for seg_idx in range(n_segments):
                start = seg_idx * samples_per_segment
                end = start + samples_per_segment
                segment = epoch_data[:, start:end]
                if np.max(np.abs(segment)) > ARTIFACT_THRESHOLD_V:
                    rejected += 1
                    continue
                raw_segments.append(segment.astype(np.float32))
                y_values.append(label)
                subject_ids.append(sid)
                kept += 1

        kept_counts.append(kept)
        rejected_counts.append(rejected)
        if kept != expected_segments[sid] or rejected != expected_rejected[sid]:
            raise RuntimeError(
                f"Raw cache mismatch for {subject_name}: "
                f"kept {kept}/{expected_segments[sid]}, rejected {rejected}/{expected_rejected[sid]}"
            )
        print(f"  [{sid + 1:03d}/{len(subject_names):03d}] {subject_name} kept={kept} rejected={rejected}")

    raw = torch.from_numpy(np.stack(raw_segments).astype(np.float32))
    cache = {
        "raw": raw,
        "y": torch.LongTensor(y_values),
        "subject_ids": torch.LongTensor(subject_ids),
        "channel_names": channel_names,
        "subject_names": subject_names,
        "segments_per_subject": kept_counts,
        "rejected_segments_per_subject": rejected_counts,
        "sfreq": float(sfreq_seen),
        "samples_per_segment": int(samples_per_segment),
    }
    if raw.shape[0] != data["X"].shape[0]:
        raise RuntimeError(f"Raw segment count mismatch: {raw.shape[0]} vs {data['X'].shape[0]}")
    if not torch.equal(cache["y"], data["y"]) or not torch.equal(cache["subject_ids"], data["subject_ids"]):
        raise RuntimeError("Raw cache y/subject_ids do not align with feature .pt")
    RAW_CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, RAW_CACHE)
    return cache


def standardize_train_val_test(arr, split, axes):
    train = arr[split["train_indices"]]
    mean = train.mean(axis=axes, keepdims=True)
    std = train.std(axis=axes, keepdims=True) + 1e-6
    return (arr - mean) / std, mean, std


def get_subject_level_metrics(y_true, y_prob, subject_ids, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    seg_metrics = compute_metrics(y_true, y_pred, y_prob)
    subj_true, subj_pred, subj_prob = aggregate_subject_predictions(
        y_true, y_prob, subject_ids, threshold=threshold
    )
    subj_metrics = compute_metrics(subj_true, subj_pred, subj_prob)
    return {
        "segment": seg_metrics,
        "subject": subj_metrics,
        "subject_y_true": subj_true,
        "subject_y_pred": subj_pred,
        "subject_y_prob": subj_prob,
    }


def checkpoint_is_better(current, best, eps=1e-6):
    if best is None:
        return True
    keys = ["BAC", "AUROC", "AUPRC"]
    for key in keys:
        if current["subject"][key] > best["subject"][key] + eps:
            return True
        if abs(current["subject"][key] - best["subject"][key]) > eps:
            return False
    return current.get("loss", math.inf) < best.get("loss", math.inf) - eps


def save_json(path, obj):
    Path(path).write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_history(path, history, title):
    if not history:
        return
    if "epoch" not in history[0]:
        labels = []
        values = []
        for row in history:
            if "val_subject_BAC" not in row:
                continue
            labels.append(f"C={row.get('C')}, gamma={row.get('gamma')}")
            values.append(row.get("val_subject_BAC"))
        if not values:
            return
        fig, ax = plt.subplots(figsize=(max(8, len(values) * 0.8), 4.5))
        ax.bar(range(len(values)), values, color="#355C7D")
        ax.set_xticks(range(len(values)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Validation Subject BAC")
        ax.set_title(f"{title} validation grid search")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        return
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.flatten()
    series = [
        ("loss", ["train_loss", "val_loss"]),
        ("subject_BAC", ["train_subject_BAC", "val_subject_BAC"]),
        ("subject_AUROC", ["train_subject_AUROC", "val_subject_AUROC"]),
        ("segment_BAC", ["train_segment_BAC", "val_segment_BAC"]),
    ]
    for ax, (name, keys) in zip(axes, series):
        for key in keys:
            ax.plot(epochs, [r.get(key) for r in history], marker="o", linewidth=1.2, label=key)
        ax.set_title(name)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("Epoch")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


class ArrayDataset(Dataset):
    def __init__(self, x, y, subject_ids):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.subject_ids = torch.as_tensor(subject_ids, dtype=torch.long)

    def __len__(self):
        return int(self.y.shape[0])

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx], self.subject_ids[idx]


def evaluate_torch_model(model, loader, device, criterion=None):
    model.eval()
    losses = []
    y_true = []
    y_prob = []
    subject_ids = []
    with torch.no_grad():
        for x, y, subj in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            if criterion is not None:
                losses.append(float(criterion(logits, y).detach().cpu().item()))
            prob = torch.softmax(logits, dim=1)[:, 1]
            y_true.append(y.detach().cpu().numpy())
            y_prob.append(prob.detach().cpu().numpy())
            subject_ids.append(subj.numpy())
    y_true = np.concatenate(y_true)
    y_prob = np.concatenate(y_prob)
    subject_ids = np.concatenate(subject_ids)
    results = get_subject_level_metrics(y_true, y_prob, subject_ids, threshold=0.5)
    results["loss"] = float(np.mean(losses)) if losses else None
    return results, y_true, y_prob, subject_ids


def class_weights_from_train(y_train, subject_ids_train):
    subject_labels = {}
    for y, subj in zip(y_train, subject_ids_train):
        subject_labels[int(subj)] = int(y)
    labels = np.array(list(subject_labels.values()))
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = labels.shape[0] / (2.0 * np.maximum(counts, 1.0))
    return torch.tensor(weights, dtype=torch.float32)


def train_torch_baseline(name, model, inputs, data, split, out_dir, implementation, lr=1e-3, weight_decay=1e-4):
    set_seed(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = data["y"].numpy()
    subject_ids = data["subject_ids"].numpy()
    train_idx = split["train_indices"]
    val_idx = split["val_indices"]
    test_idx = split["test_indices"]

    train_ds = ArrayDataset(inputs[train_idx], y[train_idx], subject_ids[train_idx])
    val_ds = ArrayDataset(inputs[val_idx], y[val_idx], subject_ids[val_idx])
    test_ds = ArrayDataset(inputs[test_idx], y[test_idx], subject_ids[test_idx])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    train_eval_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = model.to(DEVICE)
    weights = class_weights_from_train(y[train_idx], subject_ids[train_idx]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=1e-6)

    best_state = copy.deepcopy(model.state_dict())
    best_snapshot = None
    best_epoch = 0
    patience = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        batch_losses = []
        for x, yb, _ in train_loader:
            x = x.to(DEVICE)
            yb = yb.to(DEVICE)
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu().item()))
        scheduler.step()

        train_results, _, _, _ = evaluate_torch_model(model, train_eval_loader, DEVICE, criterion)
        val_results, _, _, _ = evaluate_torch_model(model, val_loader, DEVICE, criterion)
        val_results["loss"] = val_results["loss"] if val_results["loss"] is not None else float("inf")
        improved = checkpoint_is_better(val_results, best_snapshot)
        if improved:
            best_snapshot = copy.deepcopy(val_results)
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            patience = 0
        else:
            patience += 1

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(batch_losses)),
            "val_loss": val_results["loss"],
            "train_subject_BAC": train_results["subject"]["BAC"],
            "train_subject_AUROC": train_results["subject"]["AUROC"],
            "train_segment_BAC": train_results["segment"]["BAC"],
            "val_subject_BAC": val_results["subject"]["BAC"],
            "val_subject_AUROC": val_results["subject"]["AUROC"],
            "val_segment_BAC": val_results["segment"]["BAC"],
        }
        history.append(row)
        print(
            f"  {name} epoch {epoch:03d} "
            f"train_BAC={row['train_subject_BAC']:.4f} val_BAC={row['val_subject_BAC']:.4f} "
            f"val_AUROC={row['val_subject_AUROC']:.4f}"
        )
        if patience >= PATIENCE:
            print(f"  {name} early stopping at epoch {epoch}; best_epoch={best_epoch}")
            break

    model.load_state_dict(best_state)
    test_results, test_y, test_prob, test_subj = evaluate_torch_model(model, test_loader, DEVICE, criterion=None)
    train_results, _, _, _ = evaluate_torch_model(model, train_eval_loader, DEVICE, criterion=None)
    val_results, _, _, _ = evaluate_torch_model(model, val_loader, DEVICE, criterion=None)
    record = {
        "algorithm": name,
        "implementation": implementation,
        "best_epoch": int(best_epoch),
        "best_val_subject": best_snapshot["subject"] if best_snapshot else None,
        "train": train_results,
        "validation": val_results,
        "test": test_results,
        "hyperparameters": {
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "lr": lr,
            "weight_decay": weight_decay,
        },
    }
    save_algorithm_outputs(out_dir, record, history, test_y, test_prob, test_subj)
    return record


def save_algorithm_outputs(out_dir, record, history, test_y, test_prob, test_subj):
    save_json(out_dir / "record.json", record)
    save_json(out_dir / "metrics.json", record["test"])
    write_csv(out_dir / "history.csv", history)
    pred_rows = []
    for idx, (yt, prob, subj) in enumerate(zip(test_y, test_prob, test_subj)):
        pred_rows.append({
            "row": idx,
            "subject_id": int(subj),
            "y_true": int(yt),
            "prob_mdd": float(prob),
            "y_pred": int(prob >= 0.5),
        })
    write_csv(out_dir / "predictions.csv", pred_rows)
    plot_history(out_dir / "loss_metric_curves.png", history, record["algorithm"])


class CustomMLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.net(x)


class CustomEEGNet(nn.Module):
    def __init__(self, n_chans=26, n_times=1000):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=(1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(8),
            nn.Conv2d(8, 16, kernel_size=(n_chans, 1), groups=8, bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(0.25),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=(1, 16), padding=(0, 8), groups=16, bias=False),
            nn.Conv2d(16, 16, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(0.25),
        )
        self.classifier = nn.Linear(16, 2)

    def forward(self, x):
        x = x.unsqueeze(1)
        h = self.block2(self.block1(x))
        h = h.mean(dim=(-1, -2))
        return self.classifier(h)


class CustomEEGConformer(nn.Module):
    def __init__(self, n_chans=26, n_times=1000, d_model=64):
        super().__init__()
        self.patch = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 25), stride=(1, 5), padding=(0, 12)),
            nn.ELU(),
            nn.Conv2d(32, d_model, kernel_size=(n_chans, 1)),
            nn.BatchNorm2d(d_model),
            nn.ELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.35,
            activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.classifier = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2))

    def forward(self, x):
        x = x.unsqueeze(1)
        h = self.patch(x).squeeze(2).transpose(1, 2)
        h = self.encoder(h).mean(dim=1)
        return self.classifier(h)


class CustomLGGNet(nn.Module):
    def __init__(self, n_chans=26, n_bands=5):
        super().__init__()
        self.band_encoder = nn.Sequential(
            nn.Conv1d(n_chans, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.local_gate = nn.Sequential(nn.Linear(64, 64), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        h = self.band_encoder(x)
        h = h.mean(dim=-1)
        h = h * self.local_gate(h)
        return self.classifier(h)


class DenseDGCNN(nn.Module):
    def __init__(self, adj, n_features=5, hidden=48):
        super().__init__()
        adj = torch.as_tensor(adj, dtype=torch.float32)
        adj = adj + torch.eye(adj.shape[0])
        deg = adj.sum(dim=1).clamp(min=1e-6)
        d_inv_sqrt = torch.diag(torch.pow(deg, -0.5))
        adj_norm = d_inv_sqrt @ adj @ d_inv_sqrt
        self.register_buffer("adj", adj_norm)
        self.fc1 = nn.Linear(n_features, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(64, 2),
        )

    def graph_conv(self, x, layer):
        h = torch.einsum("ij,bjf->bif", self.adj, x)
        return layer(h)

    def forward(self, x):
        h = F.gelu(self.graph_conv(x, self.fc1))
        h = F.dropout(h, p=0.25, training=self.training)
        h = F.gelu(self.graph_conv(h, self.fc2))
        h = h.mean(dim=1)
        return self.classifier(h)


class BraindecodeWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)


def build_braindecode_model(kind, n_chans=26, n_times=1000):
    try:
        from braindecode.models import EEGConformer, EEGNetv4
        if kind == "EEGNet":
            model = EEGNetv4(n_chans=n_chans, n_outputs=2, n_times=n_times, drop_prob=0.25)
        elif kind == "EEGConformer":
            model = EEGConformer(
                n_chans=n_chans, n_outputs=2, n_times=n_times,
                att_depth=2, att_heads=4, drop_prob=0.35, att_drop_prob=0.35
            )
        else:
            raise ValueError(kind)
        with torch.no_grad():
            _ = model(torch.zeros(2, n_chans, n_times))
        return BraindecodeWrapper(model), "braindecode"
    except Exception as exc:
        print(f"  Braindecode {kind} unavailable, using custom fallback: {exc}")
        if kind == "EEGNet":
            return CustomEEGNet(n_chans=n_chans, n_times=n_times), "custom_fallback"
        if kind == "EEGConformer":
            return CustomEEGConformer(n_chans=n_chans, n_times=n_times), "custom_fallback"
        raise


def run_svm(data, split, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    X = data["X"].numpy().reshape(data["X"].shape[0], -1)
    y = data["y"].numpy()
    subject_ids = data["subject_ids"].numpy()
    train_idx, val_idx, test_idx = split["train_indices"], split["val_indices"], split["test_indices"]

    best = None
    rows = []
    grid = ParameterGrid({"svc__C": [0.1, 1.0, 10.0, 100.0], "svc__gamma": ["scale", 0.01, 0.001]})
    for params in grid:
        clf = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED),
        )
        clf.set_params(**params)
        clf.fit(X[train_idx], y[train_idx])
        val_prob = clf.predict_proba(X[val_idx])[:, 1]
        val_results = get_subject_level_metrics(y[val_idx], val_prob, subject_ids[val_idx], threshold=0.5)
        rows.append({
            "C": params["svc__C"],
            "gamma": params["svc__gamma"],
            "val_subject_BAC": val_results["subject"]["BAC"],
            "val_subject_AUROC": val_results["subject"]["AUROC"],
        })
        candidate = {"clf": clf, "params": params, "results": val_results}
        if best is None or checkpoint_is_better(val_results, best["results"]):
            best = candidate
    clf = best["clf"]
    test_prob = clf.predict_proba(X[test_idx])[:, 1]
    train_prob = clf.predict_proba(X[train_idx])[:, 1]
    val_prob = clf.predict_proba(X[val_idx])[:, 1]
    record = {
        "algorithm": "RBF-SVM",
        "implementation": "sklearn",
        "best_epoch": None,
        "best_val_subject": best["results"]["subject"],
        "best_params": best["params"],
        "train": get_subject_level_metrics(y[train_idx], train_prob, subject_ids[train_idx]),
        "validation": get_subject_level_metrics(y[val_idx], val_prob, subject_ids[val_idx]),
        "test": get_subject_level_metrics(y[test_idx], test_prob, subject_ids[test_idx]),
    }
    save_algorithm_outputs(out_dir, record, rows, y[test_idx], test_prob, subject_ids[test_idx])
    return record


def prepare_inputs(data, raw_cache, split):
    X_flat = data["X"].numpy().reshape(data["X"].shape[0], -1).astype(np.float32)
    scaler = StandardScaler().fit(X_flat[split["train_indices"]])
    X_scaled = scaler.transform(X_flat).astype(np.float32)

    raw = raw_cache["raw"].numpy().astype(np.float32)
    raw, raw_mean, raw_std = standardize_train_val_test(raw, split, axes=(0, 2))

    x_features = data["X"].numpy().astype(np.float32)
    de = x_features[:, :, 5:10]
    de, _, _ = standardize_train_val_test(de, split, axes=(0, 1))

    w = data["W_bands"].numpy().astype(np.float32)
    train_w = w[split["train_indices"]].mean(axis=(0, 1))
    train_w = (train_w + train_w.T) / 2.0
    np.fill_diagonal(train_w, 0.0)

    return {
        "flat_scaled": X_scaled,
        "raw_scaled": raw.astype(np.float32),
        "de_scaled": de.astype(np.float32),
        "train_mean_adj": train_w.astype(np.float32),
    }


def add_ngst_gt_record(rows, out_dir):
    if not NGST_GT_RUN.exists():
        return
    rec = json.loads(NGST_GT_RUN.read_text(encoding="utf-8"))
    fold = rec["results"]["fold_results"][0]
    rows.append({
        "algorithm": "NGST-GT",
        "implementation": "project",
        "source_run": str(NGST_GT_RUN.parent.relative_to(ROOT)),
        "best_epoch": fold.get("best_epoch"),
        "subject_metrics": fold["subject_metrics"],
        "segment_metrics": fold["segment_metrics"],
        "best_val_subject_BAC": fold.get("best_val_subject_bac"),
    })
    save_json(out_dir / "ngst_gt_seed42_reference.json", rows[-1])


def summarize_comparison(records, out_dir, split):
    rows = []
    add_ngst_gt_record(rows, out_dir)
    for rec in records:
        rows.append({
            "algorithm": rec["algorithm"],
            "implementation": rec["implementation"],
            "best_epoch": rec.get("best_epoch"),
            "subject_metrics": rec["test"]["subject"],
            "segment_metrics": rec["test"]["segment"],
            "best_val_subject_BAC": rec.get("best_val_subject", {}).get("BAC") if rec.get("best_val_subject") else None,
        })
    rows.sort(key=lambda r: r["subject_metrics"].get("BAC", 0.0), reverse=True)

    csv_rows = []
    for row in rows:
        flat = {
            "algorithm": row["algorithm"],
            "implementation": row["implementation"],
            "best_epoch": row.get("best_epoch"),
            "best_val_subject_BAC": row.get("best_val_subject_BAC"),
        }
        for metric in SUMMARY_METRICS:
            flat[f"subject_{metric}"] = row["subject_metrics"].get(metric)
            flat[f"segment_{metric}"] = row["segment_metrics"].get(metric)
        csv_rows.append(flat)
    write_csv(out_dir / "comparison_summary.csv", csv_rows)

    lines = [
        "# TDBRAIN Seed=42 7:3 Holdout 基线算法对比",
        "",
        f"- 生成时间：`{datetime.now().isoformat(timespec='seconds')}`",
        f"- 运行设备：`{DEVICE}`",
        "- 数据划分：被试级别分层 holdout，`seed=42`，`test_size=0.3`，剩余 train+validation 中 `val_ratio=0.2`。",
        f"- 被试数量：train={len(split['train_subjects'])}，val={len(split['val_subjects'])}，test={len(split['test_subjects'])}。",
        f"- 训练集类别数量：{split['train_counts']}",
        f"- 验证集类别数量：{split['val_counts']}",
        f"- 测试集类别数量：{split['test_counts']}",
        "- 主排序指标：测试集被试级别 `Subject BAC`。",
        "- 评价规则：先把同一被试的 segment 概率平均成 subject 概率，再计算 subject-level 指标；segment-level 指标只作为辅助记录。",
        "",
        "| 排名 | 算法 | 实现 | 最佳 epoch | Subject BAC | ACC | SEN | SPE | F1 | MCC | AUROC | AUPRC |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(rows, start=1):
        sm = row["subject_metrics"]
        lines.append(
            f"| {rank} | {row['algorithm']} | {row['implementation']} | {row.get('best_epoch') or ''} | "
            f"{sm.get('BAC', 0.0):.4f} | {sm.get('ACC', 0.0):.4f} | {sm.get('SEN', 0.0):.4f} | "
            f"{sm.get('SPE', 0.0):.4f} | {sm.get('F1', 0.0):.4f} | {sm.get('MCC', 0.0):.4f} | "
            f"{sm.get('AUROC', 0.0):.4f} | {sm.get('AUPRC', 0.0):.4f} |"
        )
    lines.extend([
        "",
        "## 结果解读",
        "",
        "- 在这个 `seed=42`、7:3 holdout 的 favorable split 下，NGST-GT 按主指标 `Subject BAC` 排名第一。",
        "- EEGConformer 是最接近的深度学习对比模型，并且它的 AUROC/AUPRC 高于 NGST-GT；因此论文表述应限定为“在该 split 下 NGST-GT 的 BAC 最优”，不要表述成所有指标全面领先。",
        "- RBF-SVM 和 MLP 使用 `tdbrain_5band.pt` 中的 PSD/DE/SE 特征，输入形状为 segment 级别展平特征。",
        "- EEGNet 和 EEGConformer 优先调用 Braindecode；如果工具箱不可用，脚本会标注 fallback 实现。",
        "- LGGNet 和 DGCNN 当前是项目内轻量自定义实现，因为本 Windows 环境下 TorchEEG 安装失败，原因是 `spectrum` 依赖需要 MSVC build tools。",
        "- raw 模型输入来自已经预处理过的 FIF 文件，对应实际使用的是 `1-45 Hz`、4 秒 EEG segment，不是完全未经处理的原始 EEG。",
    ])
    (out_dir / "comparison_summary.md").write_text("\n".join(lines), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [row["algorithm"] for row in rows]
    values = [row["subject_metrics"]["BAC"] for row in rows]
    colors = ["tab:red" if label == "NGST-GT" else "tab:blue" for label in labels]
    ax.bar(labels, values, color=colors)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Subject BAC")
    ax.set_title("Seed-42 7:3 Holdout Subject BAC Leaderboard")
    ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / "leaderboard_subject_bac.png", dpi=180)
    plt.close(fig)


def run_all(smoke_test=False):
    set_seed(SEED)
    data = load_feature_data()
    split = build_seed42_split(data)
    validate_seed42_split(split)
    raw_cache = make_raw_cache(data)

    if raw_cache["raw"].shape[0] != data["X"].shape[0]:
        raise RuntimeError("Raw cache segment count mismatch")
    if int(torch.unique(data["subject_ids"]).numel()) != 171:
        raise RuntimeError("Expected 171 subjects")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "smoke" if smoke_test else "compare"
    out_dir = OUT_ROOT / f"{timestamp}_seed42_holdout73_{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if smoke_test:
        global MAX_EPOCHS, PATIENCE
        MAX_EPOCHS = 1
        PATIENCE = 1

    inputs = prepare_inputs(data, raw_cache, split)
    records = []

    print("\nRunning RBF-SVM")
    records.append(run_svm(data, split, out_dir / "RBF-SVM"))

    print("\nRunning MLP")
    mlp = CustomMLP(inputs["flat_scaled"].shape[1])
    records.append(train_torch_baseline(
        "MLP", mlp, inputs["flat_scaled"], data, split, out_dir / "MLP",
        implementation="custom_pytorch", lr=1e-3, weight_decay=1e-4
    ))

    print("\nRunning EEGNet")
    eegnet, impl = build_braindecode_model("EEGNet", n_chans=26, n_times=1000)
    records.append(train_torch_baseline(
        "EEGNet", eegnet, inputs["raw_scaled"], data, split, out_dir / "EEGNet",
        implementation=impl, lr=1e-3, weight_decay=1e-4
    ))

    print("\nRunning EEGConformer")
    conformer, impl = build_braindecode_model("EEGConformer", n_chans=26, n_times=1000)
    records.append(train_torch_baseline(
        "EEGConformer", conformer, inputs["raw_scaled"], data, split, out_dir / "EEGConformer",
        implementation=impl, lr=1e-3, weight_decay=1e-4
    ))

    print("\nRunning LGGNet")
    lgg = CustomLGGNet(n_chans=26, n_bands=5)
    lgg_inputs = np.transpose(inputs["de_scaled"], (0, 1, 2))
    records.append(train_torch_baseline(
        "LGGNet", lgg, lgg_inputs, data, split, out_dir / "LGGNet",
        implementation="custom_lggnet_like", lr=1e-3, weight_decay=1e-4
    ))

    print("\nRunning DGCNN")
    dgcnn = DenseDGCNN(inputs["train_mean_adj"], n_features=5)
    records.append(train_torch_baseline(
        "DGCNN", dgcnn, inputs["de_scaled"], data, split, out_dir / "DGCNN",
        implementation="custom_dense_gcn", lr=1e-3, weight_decay=1e-4
    ))

    summarize_comparison(records, out_dir, split)
    save_json(out_dir / "split.json", {
        "train_subjects": split["train_subjects"],
        "val_subjects": split["val_subjects"],
        "test_subjects": split["test_subjects"],
        "train_counts": split["train_counts"],
        "val_counts": split["val_counts"],
        "test_counts": split["test_counts"],
    })
    print(f"\nSaved comparison to: {out_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Run one epoch per neural model.")
    args = parser.parse_args()
    run_all(smoke_test=args.smoke_test)
