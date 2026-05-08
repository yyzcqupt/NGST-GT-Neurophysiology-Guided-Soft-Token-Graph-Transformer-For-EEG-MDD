"""
Training and evaluation utilities.

This module enforces subject-level data splitting for both LOSO and K-fold
evaluation. Validation selection is also done at the subject level so early
stopping is based on subject-level BAC instead of segment-level BAC.
"""

import copy

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import BatchSampler, DataLoader

from brain_regions import get_region_config
from dataset import EEGDataset, make_datasets
from losses import compute_total_loss
from metrics import (
    aggregate_subject_predictions,
    compute_metrics,
    print_metrics,
    summarize_fold_results,
)
from model import build_model


LOSS_KEYS = ("total", "cls", "cut", "entropy", "balance", "orth", "anat")


def build_subject_label_map(subj_ids, y):
    """Build a subject_id -> label mapping."""
    subj_ids_np = subj_ids.cpu().numpy() if isinstance(subj_ids, torch.Tensor) else np.asarray(subj_ids)
    y_np = y.cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)

    label_map = {}
    for subj in np.unique(subj_ids_np):
        mask = subj_ids_np == subj
        label_map[int(subj)] = int(y_np[mask][0])
    return label_map


def compute_subject_class_weights(subj_ids, y):
    """Inverse-frequency class weights computed at the subject level."""
    subject_label_map = build_subject_label_map(subj_ids, y)
    subject_labels = torch.tensor(list(subject_label_map.values()), dtype=torch.long)
    classes, counts = torch.unique(subject_labels, return_counts=True)
    weights = torch.ones(int(classes.max().item()) + 1, dtype=torch.float32)
    n_total = subject_labels.shape[0]
    n_classes = len(classes)
    weights[classes] = n_total / (n_classes * counts.float())
    return weights


def build_subject_segment_weight_map(subj_ids, y, class_weights=None):
    """
    Build per-subject sample weights for subject-balanced segment loss.

    Each subject contributes the same total weight regardless of how many
    retained segments it has. Optional class weights are applied at the
    subject level, then distributed uniformly across that subject's segments.
    """
    subj_ids_np = subj_ids.cpu().numpy() if isinstance(subj_ids, torch.Tensor) else np.asarray(subj_ids)
    subject_label_map = build_subject_label_map(subj_ids, y)
    unique_subjects, segment_counts = np.unique(subj_ids_np, return_counts=True)

    weight_map = {}
    for subj, n_segments in zip(unique_subjects, segment_counts):
        label = subject_label_map[int(subj)]
        class_weight = 1.0
        if class_weights is not None:
            class_weight = float(class_weights[int(label)])
        weight_map[int(subj)] = class_weight / float(n_segments)
    return weight_map


def make_batch_sample_weights(subj_batch, subject_weight_map, device):
    """Expand a subject weight map into per-segment weights for one batch."""
    if subj_batch is None or subject_weight_map is None:
        return None
    subj_np = subj_batch.detach().cpu().numpy() if isinstance(subj_batch, torch.Tensor) else np.asarray(subj_batch)
    weights = [subject_weight_map[int(subj)] for subj in subj_np]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def split_train_val_subjects(train_subjects, subject_label_map, n_val, random_state):
    """
    Split training subjects into train/validation subjects.

    Prefer stratified subject-level splitting. Fall back to random subject split
    only when class counts are too small to stratify safely.
    """
    train_subjects = np.asarray(train_subjects)
    n_total = len(train_subjects)
    if n_total < 2:
        raise ValueError("At least two training subjects are required for a train/val split.")

    n_val = max(1, min(int(n_val), n_total - 1))
    labels = np.array([subject_label_map[int(s)] for s in train_subjects])

    unique_labels, label_counts = np.unique(labels, return_counts=True)
    can_stratify = (
        len(unique_labels) > 1
        and n_val >= len(unique_labels)
        and (n_total - n_val) >= len(unique_labels)
        and np.all(label_counts >= 2)
    )

    if can_stratify:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=random_state)
        train_idx, val_idx = next(splitter.split(train_subjects, labels))
    else:
        rng = np.random.default_rng(random_state)
        perm = rng.permutation(n_total)
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]

    return train_subjects[train_idx], train_subjects[val_idx]


def summarize_subject_group(subjects, subject_label_map):
    """Return subject counts per class for a split."""
    labels = np.array([subject_label_map[int(subject)] for subject in np.asarray(subjects)])
    return {
        "HC": int((labels == 0).sum()),
        "MDD": int((labels == 1).sum()),
    }


def unpack_batch(batch):
    """Support datasets returning either 3-tuple or 4-tuple batches."""
    if len(batch) == 4:
        return batch
    if len(batch) == 3:
        x_batch, w_batch, y_batch = batch
        return x_batch, w_batch, y_batch, None
    raise ValueError(f"Unexpected batch format of length {len(batch)}")


class SubjectBatchSampler(BatchSampler):
    """Batch sampler that keeps all segments from the same subject together."""

    def __init__(self, subject_ids, subjects_per_batch=1, shuffle=False, drop_last=False, seed=42):
        self.subject_ids = (
            subject_ids.detach().cpu().numpy()
            if isinstance(subject_ids, torch.Tensor)
            else np.asarray(subject_ids)
        )
        self.subjects_per_batch = max(1, int(subjects_per_batch))
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.epoch = 0

        self.unique_subjects = np.unique(self.subject_ids).tolist()
        self.subject_to_indices = {
            int(subject): np.where(self.subject_ids == subject)[0].tolist()
            for subject in self.unique_subjects
        }

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __iter__(self):
        subject_order = list(self.unique_subjects)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch)
            rng.shuffle(subject_order)

        batch_subjects = []
        for subject in subject_order:
            batch_subjects.append(int(subject))
            if len(batch_subjects) >= self.subjects_per_batch:
                batch_indices = []
                for batch_subject in batch_subjects:
                    batch_indices.extend(self.subject_to_indices[batch_subject])
                yield batch_indices
                batch_subjects = []

        if batch_subjects and not self.drop_last:
            batch_indices = []
            for batch_subject in batch_subjects:
                batch_indices.extend(self.subject_to_indices[batch_subject])
            yield batch_indices

    def __len__(self):
        n_subjects = len(self.unique_subjects)
        if self.drop_last:
            return n_subjects // self.subjects_per_batch
        return (n_subjects + self.subjects_per_batch - 1) // self.subjects_per_batch


def uses_subject_aggregated_loss(cfg):
    return str(getattr(cfg, "classification_loss_mode", "subject_balanced_segment")).strip().lower() == "subject_aggregated"


def make_loader(dataset, cfg, shuffle=False, seed=42):
    """Create a loader that stays backward-compatible with old experiments."""
    if dataset is None:
        return None

    if uses_subject_aggregated_loss(cfg):
        batch_sampler = SubjectBatchSampler(
            dataset.subject_ids,
            subjects_per_batch=getattr(cfg, "subject_agg_subjects_per_batch", 1),
            shuffle=shuffle,
            drop_last=False,
            seed=seed,
        )
        return DataLoader(dataset, batch_sampler=batch_sampler)

    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=shuffle, drop_last=False)


def init_loss_meter():
    """Initialize a weighted loss accumulator."""
    return {key: 0.0 for key in LOSS_KEYS}


def update_loss_meter(loss_meter, loss_dict, weight):
    """Accumulate weighted loss values."""
    for key in LOSS_KEYS:
        loss_meter[key] += float(loss_dict[key]) * weight


def finalize_loss_meter(loss_meter, total_weight):
    """Convert weighted sums into averages."""
    if total_weight <= 0:
        return {key: 0.0 for key in LOSS_KEYS}
    return {key: loss_meter[key] / total_weight for key in LOSS_KEYS}


def get_loss_meter_weight(cfg, subj_batch, batch_size):
    """Keep logged cls-loss weighting aligned with the active classification loss mode."""
    if uses_subject_aggregated_loss(cfg) and subj_batch is not None:
        subj_np = (
            subj_batch.detach().cpu().numpy()
            if isinstance(subj_batch, torch.Tensor)
            else np.asarray(subj_batch)
        )
        return float(len(np.unique(subj_np)))
    return float(batch_size)


def collect_predictions(model, loader, device, use_prior=True, prior_scale=1.0):
    """Collect segment-level targets, probabilities, and subject ids from a loader."""
    model.eval()
    all_y_true = []
    all_y_prob = []
    all_subj = []
    has_subject_ids = True

    with torch.no_grad():
        for batch in loader:
            x_batch, w_batch, y_batch, subj_batch = unpack_batch(batch)
            x_batch = x_batch.to(device)
            w_batch = w_batch.to(device)

            logits, _, _ = model(
                x_batch, w_batch, use_prior=use_prior, prior_scale=prior_scale
            )
            probs = torch.softmax(logits, dim=1)[:, 1]

            all_y_true.append(y_batch.cpu().numpy())
            all_y_prob.append(probs.cpu().numpy())
            if subj_batch is None:
                has_subject_ids = False
            else:
                all_subj.append(subj_batch.cpu().numpy())

    y_true = np.concatenate(all_y_true)
    y_prob = np.concatenate(all_y_prob)
    subject_ids = np.concatenate(all_subj) if has_subject_ids and len(all_subj) > 0 else None
    return y_true, y_prob, subject_ids


def evaluate_loader(
    model,
    loader,
    device,
    P_tensor,
    cfg,
    sample_weight_map=None,
    subject_class_weights=None,
    use_prior=True,
    prior_scale=1.0,
    threshold=None,
):
    """
    Evaluate a loader with both metrics and the full loss decomposition.

    When `threshold` is None, a subject-level threshold is selected from this
    loader by maximizing subject-level BAC.
    """
    model.eval()
    loss_meter = init_loss_meter()
    total_samples = 0.0
    all_y_true = []
    all_y_prob = []
    all_subj = []
    has_subject_ids = True

    with torch.no_grad():
        for batch in loader:
            x_batch, w_batch, y_batch, subj_batch = unpack_batch(batch)
            x_batch = x_batch.to(device)
            w_batch = w_batch.to(device)
            y_batch = y_batch.to(device)

            logits, s_assign, _ = model(
                x_batch, w_batch, use_prior=use_prior, prior_scale=prior_scale
            )
            w_fused = model.band_fusion(w_batch)
            batch_sample_weights = make_batch_sample_weights(subj_batch, sample_weight_map, device)
            _, loss_dict = compute_total_loss(
                logits,
                y_batch,
                s_assign,
                w_fused,
                P_tensor,
                cfg,
                batch_sample_weights,
                subject_ids=subj_batch,
                subject_class_weights=subject_class_weights,
            )

            batch_size = x_batch.shape[0]
            loss_weight = get_loss_meter_weight(cfg, subj_batch, batch_size)
            update_loss_meter(loss_meter, loss_dict, loss_weight)
            total_samples += loss_weight

            probs = torch.softmax(logits, dim=1)[:, 1]
            all_y_true.append(y_batch.cpu().numpy())
            all_y_prob.append(probs.cpu().numpy())
            if subj_batch is None:
                has_subject_ids = False
            else:
                all_subj.append(subj_batch.cpu().numpy())

    y_true = np.concatenate(all_y_true)
    y_prob = np.concatenate(all_y_prob)
    subject_ids = np.concatenate(all_subj) if has_subject_ids and len(all_subj) > 0 else None
    loss_results = finalize_loss_meter(loss_meter, total_samples)

    if threshold is None:
        selected_threshold, eval_results = find_best_subject_threshold(
            y_true,
            y_prob,
            subject_ids,
            strategy=getattr(cfg, "threshold_strategy", "max_bac"),
            plateau_tolerance=getattr(cfg, "threshold_plateau_tolerance", 0.0),
            fixed_value=getattr(cfg, "threshold_fixed_value", 0.5),
        )
    else:
        selected_threshold = float(threshold)
        eval_results = build_eval_results(y_true, y_prob, subject_ids, threshold=selected_threshold)

    eval_results["loss"] = loss_results
    eval_results["y_true"] = y_true
    eval_results["y_prob"] = y_prob
    eval_results["subject_ids"] = subject_ids
    eval_results["threshold"] = float(selected_threshold)
    return eval_results


def build_eval_results(y_true, y_prob, subject_ids=None, threshold=0.5):
    """Build segment-level and subject-level metrics at a fixed threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    seg_metrics = compute_metrics(y_true, y_pred, y_prob)

    if subject_ids is not None:
        subj_y_true, subj_y_pred, subj_y_prob = aggregate_subject_predictions(
            y_true, y_prob, subject_ids, threshold=threshold
        )
        subj_metrics = compute_metrics(subj_y_true, subj_y_pred, subj_y_prob)
    else:
        subj_y_true, subj_y_pred, subj_y_prob = None, None, None
        subj_metrics = seg_metrics.copy()

    return {
        "threshold": float(threshold),
        "segment": seg_metrics,
        "subject": subj_metrics,
        "subject_y_true": subj_y_true,
        "subject_y_pred": subj_y_pred,
        "subject_y_prob": subj_y_prob,
    }


def find_best_subject_threshold(
    y_true,
    y_prob,
    subject_ids,
    strategy="max_bac",
    plateau_tolerance=0.0,
    fixed_value=0.5,
):
    """
    Select a subject-level probability threshold using validation BAC.

    The threshold is chosen only from validation subjects, then frozen for test.
    """
    strategy = str(strategy).strip().lower()
    fixed_value = float(np.clip(fixed_value, 0.0, 1.0))

    if strategy in ("fixed", "fixed_0.5", "fixed_05"):
        return fixed_value, build_eval_results(y_true, y_prob, subject_ids, threshold=fixed_value)

    if subject_ids is None:
        return 0.5, build_eval_results(y_true, y_prob, None, threshold=0.5)

    subj_y_true, _, subj_y_prob = aggregate_subject_predictions(
        y_true, y_prob, subject_ids, threshold=0.5
    )

    unique_probs = np.unique(subj_y_prob)
    if len(unique_probs) == 1:
        candidates = np.array([0.5, float(unique_probs[0])], dtype=np.float64)
    else:
        midpoints = (unique_probs[:-1] + unique_probs[1:]) / 2.0
        candidates = np.concatenate(([0.0], unique_probs, midpoints, [0.5], [1.0]))
    candidates = np.unique(np.clip(candidates, 0.0, 1.0))

    plateau_tolerance = max(0.0, float(plateau_tolerance))

    candidate_results = []
    for threshold in candidates:
        results = build_eval_results(y_true, y_prob, subject_ids, threshold=float(threshold))
        candidate_results.append((float(threshold), results))

    if strategy == "max_bac":
        best_threshold = 0.5
        best_results = build_eval_results(y_true, y_prob, subject_ids, threshold=0.5)
        best_score = best_results["subject"]["BAC"]
        for threshold, results in candidate_results:
            score = results["subject"]["BAC"]
            if score > best_score + 1e-12:
                best_score = score
                best_threshold = float(threshold)
                best_results = results
            elif abs(score - best_score) <= 1e-12 and abs(float(threshold) - 0.5) < abs(best_threshold - 0.5):
                best_threshold = float(threshold)
                best_results = results
        return best_threshold, best_results

    if strategy == "stable_bac":
        best_bac = max(results["subject"]["BAC"] for _, results in candidate_results)
        eligible = [
            (threshold, results)
            for threshold, results in candidate_results
            if results["subject"]["BAC"] >= best_bac - plateau_tolerance - 1e-12
        ]
        best_threshold, best_results = min(
            eligible,
            key=lambda item: (
                abs(item[1]["subject"]["SEN"] - item[1]["subject"]["SPE"]),
                abs(float(item[0]) - 0.5),
                -item[1]["subject"]["BAC"],
            ),
        )
        return float(best_threshold), best_results

    raise ValueError(f"Unknown threshold strategy: {strategy}")


def clone_state_dict_to_cpu(model):
    """Clone a model state dict onto CPU so it can be reused after training."""
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def normalize_selection_split_name(split_name):
    """Normalize user-facing split names to epoch-record prefixes."""
    normalized = str(split_name).strip().lower()
    if normalized in ("validation", "val"):
        return "val"
    if normalized in ("test", "oracle"):
        return "oracle"
    if normalized in ("none", ""):
        return "none"
    raise ValueError(f"Unknown selection split: {split_name}")


def build_selection_snapshot(eval_results, epoch):
    """Convert evaluation results into a comparable checkpoint snapshot."""
    return {
        "bac": float(eval_results["subject"]["BAC"]),
        "auroc": float(eval_results["subject"]["AUROC"]),
        "auprc": float(eval_results["subject"]["AUPRC"]),
        "cls_loss": float(eval_results["loss"]["cls"]),
        "epoch": int(epoch),
    }


def is_better_validation_result(val_results, best_snapshot, epoch, eps=1e-6):
    """
    Compare validation checkpoints with stable tie-breaks.

    Priority:
    1. Subject-level BAC
    2. Subject-level AUROC
    3. Subject-level AUPRC
    4. Validation classification loss (lower is better)
    5. Later epoch, so stage-2 checkpoints can replace equally good stage-1 ones
    """
    current = build_selection_snapshot(val_results, epoch)

    if best_snapshot is None:
        return True, current

    if current["bac"] > best_snapshot["bac"] + eps:
        return True, current
    if abs(current["bac"] - best_snapshot["bac"]) > eps:
        return False, best_snapshot

    if current["auroc"] > best_snapshot["auroc"] + eps:
        return True, current
    if abs(current["auroc"] - best_snapshot["auroc"]) > eps:
        return False, best_snapshot

    if current["auprc"] > best_snapshot["auprc"] + eps:
        return True, current
    if abs(current["auprc"] - best_snapshot["auprc"]) > eps:
        return False, best_snapshot

    if current["cls_loss"] < best_snapshot["cls_loss"] - eps:
        return True, current
    if abs(current["cls_loss"] - best_snapshot["cls_loss"]) > eps:
        return False, best_snapshot

    if current["epoch"] > best_snapshot["epoch"]:
        return True, current
    return False, best_snapshot


def selection_sort_key(snapshot):
    """Sortable key for descending metric selection with later epochs last tie-break."""
    return (
        snapshot["bac"],
        snapshot["auroc"],
        snapshot["auprc"],
        -snapshot["cls_loss"],
        snapshot["epoch"],
    )


def select_topk_epoch_records(epoch_records, split_name, topk=1, min_epoch=1):
    """Select top-k epoch records by validation or oracle metrics."""
    split_name = normalize_selection_split_name(split_name)
    if split_name == "none":
        return []
    subject_key = f"{split_name}_subject"
    loss_key = f"{split_name}_loss"
    candidates = []
    for epoch_record in epoch_records:
        if int(epoch_record["epoch"]) < int(min_epoch):
            continue
        if not epoch_record.get(subject_key) or not epoch_record.get(loss_key):
            continue
        snapshot = {
            "bac": float(epoch_record[subject_key]["BAC"]),
            "auroc": float(epoch_record[subject_key]["AUROC"]),
            "auprc": float(epoch_record[subject_key]["AUPRC"]),
            "cls_loss": float(epoch_record[loss_key]["cls"]),
            "epoch": int(epoch_record["epoch"]),
        }
        candidates.append((selection_sort_key(snapshot), int(epoch_record["epoch"])))

    candidates.sort(reverse=True)
    selected_epochs = []
    for _, epoch in candidates:
        if epoch not in selected_epochs:
            selected_epochs.append(epoch)
        if len(selected_epochs) >= int(topk):
            break
    return selected_epochs


def collect_predictions_for_state(model, state_dict, loader, device, use_prior, prior_scale):
    """Load one checkpoint and collect predictions on a loader."""
    model.load_state_dict(state_dict)
    return collect_predictions(
        model, loader, device, use_prior=use_prior, prior_scale=prior_scale
    )


def evaluate_checkpoint_ensemble(
    model,
    checkpoint_records,
    reference_loader,
    device,
    threshold_split_loader=None,
    threshold_strategy="max_bac",
    threshold_plateau_tolerance=0.0,
    threshold_fixed_value=0.5,
):
    """
    Average probabilities across multiple checkpoints, then score the ensemble.

    Threshold is selected from `threshold_split_loader` when provided, otherwise
    from `reference_loader`.
    """
    if len(checkpoint_records) == 0:
        raise ValueError("checkpoint_records must not be empty.")

    ref_true = None
    ref_subject_ids = None
    ref_prob_list = []
    for checkpoint in checkpoint_records:
        y_true, y_prob, subject_ids = collect_predictions_for_state(
            model,
            checkpoint["state_dict"],
            reference_loader,
            device,
            use_prior=checkpoint["use_prior"],
            prior_scale=checkpoint["prior_scale"],
        )
        if ref_true is None:
            ref_true = y_true
            ref_subject_ids = subject_ids
        ref_prob_list.append(y_prob)
    ref_prob_mean = np.mean(np.stack(ref_prob_list, axis=0), axis=0)

    threshold_loader = threshold_split_loader if threshold_split_loader is not None else reference_loader
    thr_true = None
    thr_subject_ids = None
    thr_prob_list = []
    for checkpoint in checkpoint_records:
        y_true, y_prob, subject_ids = collect_predictions_for_state(
            model,
            checkpoint["state_dict"],
            threshold_loader,
            device,
            use_prior=checkpoint["use_prior"],
            prior_scale=checkpoint["prior_scale"],
        )
        if thr_true is None:
            thr_true = y_true
            thr_subject_ids = subject_ids
        thr_prob_list.append(y_prob)
    thr_prob_mean = np.mean(np.stack(thr_prob_list, axis=0), axis=0)

    threshold, _ = find_best_subject_threshold(
        thr_true,
        thr_prob_mean,
        thr_subject_ids,
        strategy=threshold_strategy,
        plateau_tolerance=threshold_plateau_tolerance,
        fixed_value=threshold_fixed_value,
    )
    eval_results = build_eval_results(ref_true, ref_prob_mean, ref_subject_ids, threshold=threshold)
    return {
        "threshold": float(threshold),
        "segment": eval_results["segment"],
        "subject": eval_results["subject"],
        "selected_epochs": [int(checkpoint["epoch"]) for checkpoint in checkpoint_records],
    }


def evaluate(model, loader, device, use_prior=True, prior_scale=1.0, threshold=0.5):
    """
    Evaluate on a loader and return both segment-level and subject-level metrics.
    """
    y_true, y_prob, subject_ids = collect_predictions(
        model, loader, device, use_prior=use_prior, prior_scale=prior_scale
    )
    return build_eval_results(y_true, y_prob, subject_ids, threshold=threshold)


def evaluate_full(model, loader, device, use_prior=True, prior_scale=1.0, threshold=0.5):
    """
    Full evaluation with detailed segment outputs and subject-level aggregation.
    """
    y_true, y_prob, subject_ids = collect_predictions(
        model, loader, device, use_prior=use_prior, prior_scale=prior_scale
    )
    results = build_eval_results(y_true, y_prob, subject_ids, threshold=threshold)
    return results["segment"], results["subject"], y_true, y_prob, subject_ids


def train_one_fold(
    model,
    train_loader,
    train_eval_loader,
    val_loader,
    cfg,
    P_tensor,
    device,
    oracle_loader=None,
    oracle_checkpoint_split="none",
    oracle_threshold_split="validation",
):
    """
    Train one fold / one LOSO iteration.

    Early stopping is driven by validation subject-level BAC by default.
    Optional oracle modes are available only for exploratory upper-bound runs.
    """
    model = model.to(device)
    P_tensor = P_tensor.to(device)
    train_class_weights = compute_subject_class_weights(
        train_loader.dataset.subject_ids,
        train_loader.dataset.y,
    )
    train_sample_weight_map = build_subject_segment_weight_map(
        train_loader.dataset.subject_ids,
        train_loader.dataset.y,
        class_weights=train_class_weights,
    )
    train_eval_sample_weight_map = build_subject_segment_weight_map(
        train_eval_loader.dataset.subject_ids,
        train_eval_loader.dataset.y,
        class_weights=train_class_weights,
    )
    val_sample_weight_map = None
    if val_loader is not None:
        val_sample_weight_map = build_subject_segment_weight_map(
            val_loader.dataset.subject_ids,
            val_loader.dataset.y,
            class_weights=train_class_weights,
        )
    oracle_sample_weight_map = None
    if oracle_loader is not None:
        oracle_sample_weight_map = build_subject_segment_weight_map(
            oracle_loader.dataset.subject_ids,
            oracle_loader.dataset.y,
            class_weights=train_class_weights,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.max_epochs, eta_min=1e-6
    )

    best_val_bac = -1.0
    best_val_snapshot = None
    best_selection_snapshot = None
    best_threshold = 0.5
    best_model_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_use_prior = True
    best_prior_scale = 1.0
    patience_counter = 0
    checkpoint_history = []
    train_history = {
        "epochs": [],
        "selection_mode": oracle_checkpoint_split,
        "threshold_mode": oracle_threshold_split,
    }

    for epoch in range(1, cfg.max_epochs + 1):
        if hasattr(train_loader, "batch_sampler") and hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)

        use_prior = epoch > cfg.stage1_epochs
        prior_scale = 0.0
        if getattr(cfg, "force_no_prior", False):
            use_prior = False
            prior_scale = 0.0
        elif use_prior:
            prior_scale = min(1.0, (epoch - cfg.stage1_epochs) / max(1, cfg.gamma_warmup))

        model.train()
        train_batch_loss_meter = init_loss_meter()
        train_batch_samples = 0.0

        for batch in train_loader:
            x_batch, w_batch, y_batch, subj_batch = unpack_batch(batch)
            x_batch = x_batch.to(device)
            w_batch = w_batch.to(device)
            y_batch = y_batch.to(device)
            batch_sample_weights = make_batch_sample_weights(subj_batch, train_sample_weight_map, device)

            logits, s_assign, _ = model(
                x_batch, w_batch, use_prior=use_prior, prior_scale=prior_scale
            )
            w_fused = model.band_fusion(w_batch)

            loss, loss_dict = compute_total_loss(
                logits,
                y_batch,
                s_assign,
                w_fused,
                P_tensor,
                cfg,
                batch_sample_weights,
                subject_ids=subj_batch,
                subject_class_weights=train_class_weights,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            batch_size = x_batch.shape[0]
            loss_weight = get_loss_meter_weight(cfg, subj_batch, batch_size)
            update_loss_meter(train_batch_loss_meter, loss_dict, loss_weight)
            train_batch_samples += loss_weight

        scheduler.step()
        train_batch_losses = finalize_loss_meter(train_batch_loss_meter, train_batch_samples)
        current_lr = float(optimizer.param_groups[0]["lr"])
        stage = "S1" if not use_prior else "S2"

        if val_loader is None:
            epoch_record = {
                "epoch": int(epoch),
                "stage": stage,
                "prior_scale": float(prior_scale),
                "lr": current_lr,
                "train_batch_loss": train_batch_losses,
                "train_eval_loss": None,
                "val_loss": None,
                "train_eval_segment": None,
                "train_eval_subject": None,
                "val_segment": None,
                "val_subject": None,
                "oracle_loss": None,
                "oracle_segment": None,
                "oracle_subject": None,
                "val_threshold": float(best_threshold),
                "oracle_threshold": None,
            }
            train_history["epochs"].append(epoch_record)
            print(
                f"    Epoch {epoch:3d} [{stage}] "
                f"train_total={train_batch_losses['total']:.4f} "
                f"train_cls={train_batch_losses['cls']:.4f} "
                f"prior_scale={prior_scale:.2f}"
            )
            if int(getattr(cfg, "snapshot_ensemble_size", 1)) > 1:
                checkpoint_history.append(
                    {
                        "epoch": int(epoch),
                        "use_prior": bool(use_prior),
                        "prior_scale": float(prior_scale),
                        "state_dict": clone_state_dict_to_cpu(model),
                    }
                )
            best_model_state = copy.deepcopy(model.state_dict())
            continue

        val_results = evaluate_loader(
            model, val_loader, device, P_tensor, cfg, val_sample_weight_map, train_class_weights,
            use_prior=use_prior, prior_scale=prior_scale, threshold=None
        )
        selected_threshold = val_results["threshold"]

        train_eval_results = evaluate_loader(
            model, train_eval_loader, device, P_tensor, cfg, train_eval_sample_weight_map, train_class_weights,
            use_prior=use_prior, prior_scale=prior_scale, threshold=selected_threshold
        )

        val_subject_bac = val_results["subject"]["BAC"]
        oracle_results = None
        oracle_threshold = None
        if oracle_loader is not None:
            oracle_threshold_arg = None if oracle_threshold_split == "test" else selected_threshold
            oracle_results = evaluate_loader(
                model, oracle_loader, device, P_tensor, cfg, oracle_sample_weight_map, train_class_weights,
                use_prior=use_prior, prior_scale=prior_scale, threshold=oracle_threshold_arg
            )
            oracle_threshold = float(oracle_results["threshold"])

        epoch_record = {
            "epoch": int(epoch),
            "stage": stage,
            "prior_scale": float(prior_scale),
            "lr": current_lr,
            "train_batch_loss": train_batch_losses,
            "train_eval_loss": train_eval_results["loss"],
            "val_loss": val_results["loss"],
            "train_eval_segment": train_eval_results["segment"],
            "train_eval_subject": train_eval_results["subject"],
            "val_segment": val_results["segment"],
            "val_subject": val_results["subject"],
            "oracle_loss": oracle_results["loss"] if oracle_results is not None else None,
            "oracle_segment": oracle_results["segment"] if oracle_results is not None else None,
            "oracle_subject": oracle_results["subject"] if oracle_results is not None else None,
            "val_threshold": float(selected_threshold),
            "oracle_threshold": oracle_threshold,
        }
        train_history["epochs"].append(epoch_record)
        if int(getattr(cfg, "snapshot_ensemble_size", 1)) > 1:
            checkpoint_history.append(
                {
                    "epoch": int(epoch),
                    "use_prior": bool(use_prior),
                    "prior_scale": float(prior_scale),
                    "state_dict": clone_state_dict_to_cpu(model),
                }
            )

        val_improved, best_val_snapshot_candidate = is_better_validation_result(
            val_results, best_val_snapshot, epoch
        )
        if val_improved:
            best_val_snapshot = best_val_snapshot_candidate
            best_val_bac = val_subject_bac

        selection_results = val_results
        selection_threshold = selected_threshold
        if oracle_checkpoint_split == "test" and oracle_results is not None:
            selection_results = oracle_results
            selection_threshold = oracle_threshold

        improved, best_selection_snapshot_candidate = is_better_validation_result(
            selection_results, best_selection_snapshot, epoch
        )
        if improved:
            best_threshold = selected_threshold
            if selection_threshold is not None:
                best_threshold = float(selection_threshold)
            best_model_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_use_prior = bool(use_prior)
            best_prior_scale = float(prior_scale)
            best_selection_snapshot = best_selection_snapshot_candidate
            patience_counter = 0
        elif use_prior:
            patience_counter += 1

        print(
            f"    Epoch {epoch:3d} [{stage}] "
            f"train_total={train_batch_losses['total']:.4f} "
            f"train_eval_BAC={train_eval_results['subject']['BAC']:.4f} "
            f"val_BAC={val_subject_bac:.4f} "
            f"val_AUROC={val_results['subject']['AUROC']:.4f} "
            f"{'oracle_BAC=' + format(oracle_results['subject']['BAC'], '.4f') + ' ' if oracle_results is not None else ''}"
            f"thr={selected_threshold:.4f} "
            f"prior_scale={prior_scale:.2f}"
        )

        if use_prior and patience_counter >= cfg.patience:
            print(f"    Early stopping at epoch {epoch}, best val subject BAC={best_val_bac:.4f}")
            break
    train_history["best_epoch"] = int(best_epoch)
    train_history["best_val_subject_bac"] = float(best_val_bac)
    train_history["best_threshold"] = float(best_threshold)
    train_history["best_use_prior"] = bool(best_use_prior)
    train_history["best_prior_scale"] = float(best_prior_scale)
    if best_selection_snapshot is not None:
        train_history["best_selection_subject_bac"] = float(best_selection_snapshot["bac"])
        train_history["best_selection_subject_auroc"] = float(best_selection_snapshot["auroc"])
        train_history["best_selection_subject_auprc"] = float(best_selection_snapshot["auprc"])
    return best_model_state, train_history, best_threshold, checkpoint_history


def run_loso(data_dict, cfg):
    """Leave-one-subject-out evaluation."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 60}")
    print(f"  LOSO - {cfg.dataset_name}")
    print(f"  Device: {device}")
    print(f"{'=' * 60}")

    y = data_dict["y"]
    subj_ids = data_dict["subject_ids"]
    channel_names = data_dict["channel_names"]
    unique_subjects = torch.unique(subj_ids).cpu().numpy()
    subject_label_map = build_subject_label_map(subj_ids, y)
    n_subjects = len(unique_subjects)
    print(f"  Subjects: {n_subjects}")

    _, P, M_anat = get_region_config(
        cfg.dataset_name, channel_names, cfg.K, lambda_m=cfg.lambda_m
    )
    P_tensor = torch.from_numpy(P).float()
    coords = data_dict.get("coords", None)
    if coords is not None and isinstance(coords, np.ndarray):
        coords = torch.from_numpy(coords).float()

    all_subj_y_true = []
    all_subj_y_prob = []
    all_seg_y_true = []
    all_seg_y_prob = []
    loso_results = []

    subj_ids_np = subj_ids.cpu().numpy()

    for i, test_subj in enumerate(unique_subjects):
        print(f"\n  --- LOSO {i + 1}/{n_subjects}, test_subject={test_subj} ---")

        test_indices = np.where(subj_ids_np == test_subj)[0]
        train_val_subjects = unique_subjects[unique_subjects != test_subj]
        n_val_subjs = min(5, len(train_val_subjects) - 1)
        train_subjects, val_subjects = split_train_val_subjects(
            train_val_subjects, subject_label_map, n_val_subjs, random_state=i
        )

        train_indices = np.where(np.isin(subj_ids_np, train_subjects))[0]
        val_indices = np.where(np.isin(subj_ids_np, val_subjects))[0]

        train_ds, val_ds, test_ds = make_datasets(
            data_dict, train_indices, val_indices, test_indices, cfg
        )
        train_eval_ds = EEGDataset(
            data_dict["X"][train_indices],
            data_dict["W_bands"][train_indices],
            data_dict["y"][train_indices],
            data_dict["subject_ids"][train_indices],
            augment=False,
        )

        train_loader = make_loader(train_ds, cfg, shuffle=True, seed=i)
        train_eval_loader = make_loader(train_eval_ds, cfg, shuffle=False, seed=i)
        val_loader = make_loader(val_ds, cfg, shuffle=False, seed=i)
        test_loader = make_loader(test_ds, cfg, shuffle=False, seed=i)

        model = build_model(cfg, M_anat, coords=coords)

        best_state, history, best_threshold, _ = train_one_fold(
            model, train_loader, train_eval_loader, val_loader, cfg, P_tensor, device
        )

        model.load_state_dict(best_state)
        best_use_prior = history.get("best_use_prior", True)
        best_prior_scale = history.get("best_prior_scale", 1.0)
        seg_metrics, _, seg_y_true, seg_y_prob, test_subj_ids = evaluate_full(
            model, test_loader, device,
            use_prior=best_use_prior,
            prior_scale=best_prior_scale,
            threshold=best_threshold,
        )
        subj_y_true_fold, subj_y_pred_fold, subj_y_prob_fold = aggregate_subject_predictions(
            seg_y_true, seg_y_prob, test_subj_ids, threshold=best_threshold
        )

        all_subj_y_true.extend(subj_y_true_fold.tolist())
        all_subj_y_prob.extend(subj_y_prob_fold.tolist())
        all_seg_y_true.extend(seg_y_true.tolist())
        all_seg_y_prob.extend(seg_y_prob.tolist())

        print(
            f"    test_subject={test_subj}: "
            f"true={int(subj_y_true_fold[0])}, pred={int(subj_y_pred_fold[0])}, "
            f"prob={subj_y_prob_fold[0]:.4f}"
        )

        loso_results.append(
            {
                "test_subject": int(test_subj),
                "train_subjects": int(len(train_subjects)),
                "val_subjects": int(len(val_subjects)),
                "test_segments": int(len(test_indices)),
                "segment_metrics": seg_metrics,
                "best_threshold": float(best_threshold),
                "history": history,
                "band_weights": model.band_fusion.get_weights().tolist(),
                "gamma_by_layer": [layer.get_gamma().tolist() for layer in model.transformer_layers],
                "subject_true": int(subj_y_true_fold[0]),
                "subject_pred": int(subj_y_pred_fold[0]),
                "subject_prob": float(subj_y_prob_fold[0]),
                "best_val_subject_bac": history.get("best_val_subject_bac"),
                "best_use_prior": bool(best_use_prior),
                "best_prior_scale": float(best_prior_scale),
            }
        )

    all_subj_y_true = np.array(all_subj_y_true)
    all_subj_y_prob = np.array(all_subj_y_prob)
    all_subj_y_pred = (all_subj_y_prob >= 0.5).astype(int)
    subj_metrics = compute_metrics(all_subj_y_true, all_subj_y_pred, all_subj_y_prob)

    all_seg_y_true = np.array(all_seg_y_true)
    all_seg_y_prob = np.array(all_seg_y_prob)
    all_seg_y_pred = (all_seg_y_prob >= 0.5).astype(int)
    seg_metrics = compute_metrics(all_seg_y_true, all_seg_y_pred, all_seg_y_prob)

    print(f"\n{'=' * 60}")
    print("  LOSO final results")
    print_metrics(subj_metrics, "Subject ")
    print_metrics(seg_metrics, "Segment ")

    return {
        "subject": subj_metrics,
        "segment": seg_metrics,
        "loso_results": loso_results,
        "evaluation_protocol": "subject-level LOSO",
    }


def run_kfold(data_dict, cfg):
    """Subject-level stratified K-fold evaluation."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 60}")
    print(f"  {cfg.n_folds}-fold subject-level CV - {cfg.dataset_name}")
    print(f"  Device: {device}")
    print(f"{'=' * 60}")

    y = data_dict["y"]
    subj_ids = data_dict["subject_ids"]
    channel_names = data_dict["channel_names"]

    unique_subjects = torch.unique(subj_ids).cpu().numpy()
    subject_label_map = build_subject_label_map(subj_ids, y)
    subj_labels = np.array([subject_label_map[int(s)] for s in unique_subjects])
    subj_ids_np = subj_ids.cpu().numpy()

    _, P, M_anat = get_region_config(
        cfg.dataset_name, channel_names, cfg.K, lambda_m=cfg.lambda_m
    )
    P_tensor = torch.from_numpy(P).float()
    coords = data_dict.get("coords", None)
    if coords is not None and isinstance(coords, np.ndarray):
        coords = torch.from_numpy(coords).float()

    skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=42)

    all_fold_seg_metrics = []
    all_fold_subj_metrics = []
    fold_results = []

    for fold_idx, (train_subj_idx, test_subj_idx) in enumerate(skf.split(unique_subjects, subj_labels)):
        print(f"\n  --- Fold {fold_idx + 1}/{cfg.n_folds} ---")

        train_subjects_all = unique_subjects[train_subj_idx]
        test_subjects = unique_subjects[test_subj_idx]

        kfold_val_ratio = float(getattr(cfg, "kfold_val_ratio", 0.1))
        n_val = max(1, int(round(len(train_subjects_all) * kfold_val_ratio)))
        train_subjects, val_subjects = split_train_val_subjects(
            train_subjects_all, subject_label_map, n_val, random_state=fold_idx
        )

        train_indices = np.where(np.isin(subj_ids_np, train_subjects))[0]
        val_indices = np.where(np.isin(subj_ids_np, val_subjects))[0]
        test_indices = np.where(np.isin(subj_ids_np, test_subjects))[0]

        train_counts = summarize_subject_group(train_subjects, subject_label_map)
        val_counts = summarize_subject_group(val_subjects, subject_label_map)
        test_counts = summarize_subject_group(test_subjects, subject_label_map)

        print(
            f"    train: {len(train_subjects)} subjects / {len(train_indices)} segments  "
            f"val: {len(val_subjects)} subjects / {len(val_indices)} segments  "
            f"test: {len(test_subjects)} subjects / {len(test_indices)} segments"
        )
        print(
            "    class balance: "
            f"train={train_counts['HC']} HC / {train_counts['MDD']} MDD  "
            f"val={val_counts['HC']} HC / {val_counts['MDD']} MDD  "
            f"test={test_counts['HC']} HC / {test_counts['MDD']} MDD"
        )

        train_ds, val_ds, test_ds = make_datasets(
            data_dict, train_indices, val_indices, test_indices, cfg
        )
        train_eval_ds = EEGDataset(
            data_dict["X"][train_indices],
            data_dict["W_bands"][train_indices],
            data_dict["y"][train_indices],
            data_dict["subject_ids"][train_indices],
            augment=False,
        )

        train_loader = make_loader(train_ds, cfg, shuffle=True, seed=fold_idx)
        train_eval_loader = make_loader(train_eval_ds, cfg, shuffle=False, seed=fold_idx)
        val_loader = make_loader(val_ds, cfg, shuffle=False, seed=fold_idx)
        test_loader = make_loader(test_ds, cfg, shuffle=False, seed=fold_idx)

        model = build_model(cfg, M_anat, coords=coords)
        need_oracle_epoch_eval = (
            bool(getattr(cfg, "track_test_per_epoch", False))
            or normalize_selection_split_name(cfg.oracle_checkpoint_split) == "oracle"
            or normalize_selection_split_name(cfg.snapshot_selection_split) == "oracle"
        )

        best_state, history, best_threshold, checkpoint_history = train_one_fold(
            model,
            train_loader,
            train_eval_loader,
            val_loader,
            cfg,
            P_tensor,
            device,
            oracle_loader=test_loader if need_oracle_epoch_eval else None,
            oracle_checkpoint_split=cfg.oracle_checkpoint_split,
            oracle_threshold_split=cfg.oracle_threshold_split,
        )

        model.load_state_dict(best_state)
        best_use_prior = history.get("best_use_prior", True)
        best_prior_scale = history.get("best_prior_scale", 1.0)
        seg_metrics, subj_metrics, seg_y_true, seg_y_prob, test_subj_ids = evaluate_full(
            model, test_loader, device,
            use_prior=best_use_prior,
            prior_scale=best_prior_scale,
            threshold=best_threshold,
        )

        snapshot_ensemble = None
        if int(getattr(cfg, "snapshot_ensemble_size", 1)) > 1:
            selected_epochs = select_topk_epoch_records(
                history.get("epochs", []),
                cfg.snapshot_selection_split,
                topk=cfg.snapshot_ensemble_size,
                min_epoch=cfg.snapshot_min_epoch,
            )
            checkpoint_map = {int(checkpoint["epoch"]): checkpoint for checkpoint in checkpoint_history}
            checkpoint_records = [checkpoint_map[epoch] for epoch in selected_epochs if epoch in checkpoint_map]
            if checkpoint_records:
                threshold_loader = val_loader
                if normalize_selection_split_name(cfg.snapshot_threshold_split) == "oracle":
                    threshold_loader = test_loader
                snapshot_ensemble = evaluate_checkpoint_ensemble(
                    model,
                    checkpoint_records,
                    test_loader,
                    device,
                    threshold_split_loader=threshold_loader,
                    threshold_strategy=getattr(cfg, "threshold_strategy", "max_bac"),
                    threshold_plateau_tolerance=getattr(cfg, "threshold_plateau_tolerance", 0.0),
                    threshold_fixed_value=getattr(cfg, "threshold_fixed_value", 0.5),
                )
                snapshot_ensemble["selection_split"] = str(cfg.snapshot_selection_split)
                snapshot_ensemble["threshold_split"] = str(cfg.snapshot_threshold_split)
                snapshot_ensemble["n_checkpoints"] = int(len(checkpoint_records))
                model.load_state_dict(best_state)

        print("    Segment results:")
        print_metrics(seg_metrics, f"Fold{fold_idx + 1} Segment ")
        print_metrics(subj_metrics, f"Fold{fold_idx + 1} Subject ")
        if snapshot_ensemble is not None:
            print("    Snapshot-ensemble subject results:")
            print_metrics(snapshot_ensemble["segment"], f"Fold{fold_idx + 1} Snapshot Segment ")
            print_metrics(snapshot_ensemble["subject"], f"Fold{fold_idx + 1} Snapshot Subject ")

        all_fold_seg_metrics.append(seg_metrics)
        all_fold_subj_metrics.append(subj_metrics)
        fold_results.append(
            {
                "fold": fold_idx + 1,
                "train_subjects": int(len(train_subjects)),
                "val_subjects": int(len(val_subjects)),
                "test_subjects": int(len(test_subjects)),
                "train_segments": int(len(train_indices)),
                "val_segments": int(len(val_indices)),
                "test_segments": int(len(test_indices)),
                "train_subject_class_counts": train_counts,
                "val_subject_class_counts": val_counts,
                "test_subject_class_counts": test_counts,
                "segment_metrics": seg_metrics,
                "subject_metrics": subj_metrics,
                "best_threshold": float(best_threshold),
                "best_val_subject_bac": history.get("best_val_subject_bac"),
                "best_selection_subject_bac": history.get("best_selection_subject_bac"),
                "best_epoch": history.get("best_epoch"),
                "best_use_prior": bool(best_use_prior),
                "best_prior_scale": float(best_prior_scale),
                "history": history,
                "band_weights": model.band_fusion.get_weights().tolist(),
                "gamma_by_layer": [layer.get_gamma().tolist() for layer in model.transformer_layers],
                "snapshot_ensemble": snapshot_ensemble,
                "oracle_checkpoint_split": cfg.oracle_checkpoint_split,
                "oracle_threshold_split": cfg.oracle_threshold_split,
            }
        )

    seg_summary = summarize_fold_results(all_fold_seg_metrics, "Segment")
    subj_summary = summarize_fold_results(all_fold_subj_metrics, "Subject")

    return {
        "segment_summary": seg_summary,
        "subject_summary": subj_summary,
        "fold_results": fold_results,
        "evaluation_protocol": f"subject-level {cfg.n_folds}-fold CV",
        "oracle_checkpoint_split": cfg.oracle_checkpoint_split,
        "oracle_threshold_split": cfg.oracle_threshold_split,
    }


def run_holdout(data_dict, cfg):
    """Single subject-level stratified holdout split for exploratory upper-bound searches."""
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 60}")
    print(f"  Subject-level holdout - {cfg.dataset_name}")
    print(f"  Device: {device}")
    print(f"  Test size: {cfg.holdout_test_size:.2f}, val ratio (within train): {cfg.holdout_val_ratio:.2f}")
    print(f"{'=' * 60}")

    y = data_dict["y"]
    subj_ids = data_dict["subject_ids"]
    channel_names = data_dict["channel_names"]

    unique_subjects = torch.unique(subj_ids).cpu().numpy()
    subject_label_map = build_subject_label_map(subj_ids, y)
    subj_labels = np.array([subject_label_map[int(s)] for s in unique_subjects])
    subj_ids_np = subj_ids.cpu().numpy()

    _, P, M_anat = get_region_config(
        cfg.dataset_name, channel_names, cfg.K, lambda_m=cfg.lambda_m
    )
    P_tensor = torch.from_numpy(P).float()
    coords = data_dict.get("coords", None)
    if coords is not None and isinstance(coords, np.ndarray):
        coords = torch.from_numpy(coords).float()

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=cfg.holdout_test_size,
        random_state=cfg.holdout_random_state,
    )
    train_val_idx, test_idx = next(splitter.split(unique_subjects, subj_labels))
    train_val_subjects = unique_subjects[train_val_idx]
    test_subjects = unique_subjects[test_idx]

    n_val = max(1, int(round(len(train_val_subjects) * cfg.holdout_val_ratio)))
    train_subjects, val_subjects = split_train_val_subjects(
        train_val_subjects, subject_label_map, n_val, random_state=cfg.holdout_random_state
    )

    train_indices = np.where(np.isin(subj_ids_np, train_subjects))[0]
    val_indices = np.where(np.isin(subj_ids_np, val_subjects))[0]
    test_indices = np.where(np.isin(subj_ids_np, test_subjects))[0]

    train_counts = summarize_subject_group(train_subjects, subject_label_map)
    val_counts = summarize_subject_group(val_subjects, subject_label_map)
    test_counts = summarize_subject_group(test_subjects, subject_label_map)
    print(
        "  Split summary: "
        f"train={len(train_subjects)} subj ({train_counts['HC']} HC / {train_counts['MDD']} MDD), "
        f"val={len(val_subjects)} subj ({val_counts['HC']} HC / {val_counts['MDD']} MDD), "
        f"test={len(test_subjects)} subj ({test_counts['HC']} HC / {test_counts['MDD']} MDD)"
    )
    print(
        "  Segment summary: "
        f"train={len(train_indices)}, val={len(val_indices)}, test={len(test_indices)}"
    )

    train_ds, val_ds, test_ds = make_datasets(
        data_dict, train_indices, val_indices, test_indices, cfg
    )
    train_eval_ds = EEGDataset(
        data_dict["X"][train_indices],
        data_dict["W_bands"][train_indices],
        data_dict["y"][train_indices],
        data_dict["subject_ids"][train_indices],
        augment=False,
    )

    train_loader = make_loader(train_ds, cfg, shuffle=True, seed=cfg.holdout_random_state)
    train_eval_loader = make_loader(train_eval_ds, cfg, shuffle=False, seed=cfg.holdout_random_state)
    val_loader = make_loader(val_ds, cfg, shuffle=False, seed=cfg.holdout_random_state)
    test_loader = make_loader(test_ds, cfg, shuffle=False, seed=cfg.holdout_random_state)

    model = build_model(cfg, M_anat, coords=coords)
    need_oracle_epoch_eval = (
        bool(getattr(cfg, "track_test_per_epoch", False))
        or
        normalize_selection_split_name(cfg.oracle_checkpoint_split) == "oracle"
        or normalize_selection_split_name(cfg.snapshot_selection_split) == "oracle"
    )

    best_state, history, best_threshold, checkpoint_history = train_one_fold(
        model,
        train_loader,
        train_eval_loader,
        val_loader,
        cfg,
        P_tensor,
        device,
        oracle_loader=test_loader if need_oracle_epoch_eval else None,
        oracle_checkpoint_split=cfg.oracle_checkpoint_split,
        oracle_threshold_split=cfg.oracle_threshold_split,
    )

    model.load_state_dict(best_state)
    best_use_prior = history.get("best_use_prior", True)
    best_prior_scale = history.get("best_prior_scale", 1.0)
    seg_metrics, subj_metrics, _, _, _ = evaluate_full(
        model, test_loader, device,
        use_prior=best_use_prior,
        prior_scale=best_prior_scale,
        threshold=best_threshold,
    )

    snapshot_ensemble = None
    if int(getattr(cfg, "snapshot_ensemble_size", 1)) > 1:
        selected_epochs = select_topk_epoch_records(
            history.get("epochs", []),
            cfg.snapshot_selection_split,
            topk=cfg.snapshot_ensemble_size,
            min_epoch=cfg.snapshot_min_epoch,
        )
        checkpoint_map = {int(checkpoint["epoch"]): checkpoint for checkpoint in checkpoint_history}
        checkpoint_records = [checkpoint_map[epoch] for epoch in selected_epochs if epoch in checkpoint_map]
        if checkpoint_records:
            threshold_loader = val_loader
            if normalize_selection_split_name(cfg.snapshot_threshold_split) == "oracle":
                threshold_loader = test_loader
            snapshot_ensemble = evaluate_checkpoint_ensemble(
                model,
                checkpoint_records,
                test_loader,
                device,
                threshold_split_loader=threshold_loader,
                threshold_strategy=getattr(cfg, "threshold_strategy", "max_bac"),
                threshold_plateau_tolerance=getattr(cfg, "threshold_plateau_tolerance", 0.0),
                threshold_fixed_value=getattr(cfg, "threshold_fixed_value", 0.5),
            )
            snapshot_ensemble["selection_split"] = str(cfg.snapshot_selection_split)
            snapshot_ensemble["threshold_split"] = str(cfg.snapshot_threshold_split)
            snapshot_ensemble["n_checkpoints"] = int(len(checkpoint_records))
            model.load_state_dict(best_state)

    print("  Holdout segment results:")
    print_metrics(seg_metrics, "Holdout Segment ")
    print_metrics(subj_metrics, "Holdout Subject ")
    if snapshot_ensemble is not None:
        print("  Holdout snapshot-ensemble subject results:")
        print_metrics(snapshot_ensemble["segment"], "Holdout Snapshot Segment ")
        print_metrics(snapshot_ensemble["subject"], "Holdout Snapshot Subject ")

    fold_result = {
        "fold": 1,
        "split_name": "holdout",
        "train_subjects": int(len(train_subjects)),
        "val_subjects": int(len(val_subjects)),
        "test_subjects": int(len(test_subjects)),
        "train_segments": int(len(train_indices)),
        "val_segments": int(len(val_indices)),
        "test_segments": int(len(test_indices)),
        "train_subject_class_counts": train_counts,
        "val_subject_class_counts": val_counts,
        "test_subject_class_counts": test_counts,
        "segment_metrics": seg_metrics,
        "subject_metrics": subj_metrics,
        "best_threshold": float(best_threshold),
        "best_val_subject_bac": history.get("best_val_subject_bac"),
        "best_selection_subject_bac": history.get("best_selection_subject_bac"),
        "best_epoch": history.get("best_epoch"),
        "best_use_prior": bool(best_use_prior),
        "best_prior_scale": float(best_prior_scale),
        "history": history,
        "band_weights": model.band_fusion.get_weights().tolist(),
        "gamma_by_layer": [layer.get_gamma().tolist() for layer in model.transformer_layers],
        "snapshot_ensemble": snapshot_ensemble,
        "oracle_checkpoint_split": cfg.oracle_checkpoint_split,
        "oracle_threshold_split": cfg.oracle_threshold_split,
    }

    seg_summary = summarize_fold_results([seg_metrics], "Segment")
    subj_summary = summarize_fold_results([subj_metrics], "Subject")

    return {
        "segment_summary": seg_summary,
        "subject_summary": subj_summary,
        "fold_results": [fold_result],
        "evaluation_protocol": "subject-level holdout",
        "oracle_checkpoint_split": cfg.oracle_checkpoint_split,
        "oracle_threshold_split": cfg.oracle_threshold_split,
    }


def run_experiment(data_dict, cfg):
    """Dispatch to LOSO or K-fold based on config."""
    if cfg.cv_method == "LOSO":
        return run_loso(data_dict, cfg)
    if cfg.cv_method == "KFold":
        return run_kfold(data_dict, cfg)
    if cfg.cv_method == "Holdout":
        return run_holdout(data_dict, cfg)
    raise ValueError(f"Unknown CV method: {cfg.cv_method}")
