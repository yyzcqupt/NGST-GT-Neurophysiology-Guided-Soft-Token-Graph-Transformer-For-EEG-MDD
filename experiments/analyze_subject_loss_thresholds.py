import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[1]

import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain_regions import get_region_config
from configs import get_config
from dataset import EEGDataset, make_datasets
from metrics import aggregate_subject_predictions, compute_metrics
from model import build_model
from train import (
    build_subject_label_map,
    evaluate_loader,
    make_loader,
    split_train_val_subjects,
    train_one_fold,
)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_base_cfg():
    cfg = get_config("TDBRAIN")
    overrides = {
        "cv_method": "Holdout",
        "device": "cuda",
        "holdout_test_size": 0.3,
        "holdout_val_ratio": 0.2,
        "holdout_random_state": 42,
        "max_epochs": 160,
        "patience": 30,
        "batch_size": 32,
        "K": 6,
        "d_h": 40,
        "dropout": 0.3,
        "weight_decay": 0.02,
        "lr": 5e-6,
        "label_smoothing": 0.0,
        "lambda_m": 2.0,
        "lambda_cut": 0.3,
        "lambda_balance": 0.03,
        "lambda_orth": 0.03,
        "noise_std": 0.0,
        "channel_dropout": 0.0,
        "stage1_epochs": 1,
        "gamma_warmup": 3,
        "threshold_strategy": "stable_bac",
        "threshold_plateau_tolerance": 0.02,
    }
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def make_subject_threshold_curve(subj_y_true, subj_y_prob):
    unique_probs = np.unique(subj_y_prob)
    if len(unique_probs) == 1:
        candidates = np.array([0.5, float(unique_probs[0])], dtype=np.float64)
    else:
        midpoints = (unique_probs[:-1] + unique_probs[1:]) / 2.0
        candidates = np.concatenate(([0.0], unique_probs, midpoints, [0.5], [1.0]))
    candidates = np.unique(np.clip(candidates, 0.0, 1.0))

    rows = []
    for threshold in candidates:
        subj_y_pred = (subj_y_prob >= float(threshold)).astype(int)
        metrics = compute_metrics(subj_y_true, subj_y_pred, subj_y_prob)
        rows.append(
            {
                "threshold": float(threshold),
                "BAC": float(metrics["BAC"]),
                "SEN": float(metrics["SEN"]),
                "SPE": float(metrics["SPE"]),
                "F1": float(metrics["F1"]),
                "ACC": float(metrics["ACC"]),
            }
        )
    return rows


def split_data(data_dict, cfg):
    y = data_dict["y"]
    subj_ids = data_dict["subject_ids"]
    unique_subjects = torch.unique(subj_ids).cpu().numpy()
    subject_label_map = build_subject_label_map(subj_ids, y)
    subj_labels = np.array([subject_label_map[int(s)] for s in unique_subjects])
    subj_ids_np = subj_ids.cpu().numpy()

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
        train_val_subjects,
        subject_label_map,
        n_val,
        random_state=cfg.holdout_random_state,
    )

    train_indices = np.where(np.isin(subj_ids_np, train_subjects))[0]
    val_indices = np.where(np.isin(subj_ids_np, val_subjects))[0]
    test_indices = np.where(np.isin(subj_ids_np, test_subjects))[0]
    return train_indices, val_indices, test_indices


def run_one_analysis(data_dict, cfg, label, seed=42):
    set_seed(seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    channel_names = data_dict["channel_names"]
    coords = data_dict.get("coords", None)
    if coords is not None and isinstance(coords, np.ndarray):
        coords = torch.from_numpy(coords).float()

    train_indices, val_indices, test_indices = split_data(data_dict, cfg)
    train_ds, val_ds, test_ds = make_datasets(data_dict, train_indices, val_indices, test_indices, cfg)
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

    _, P, M_anat = get_region_config(cfg.dataset_name, channel_names, cfg.K, lambda_m=cfg.lambda_m)
    P_tensor = torch.from_numpy(P).float()
    P_tensor = P_tensor.to(device)

    model = build_model(cfg, M_anat, coords=coords)
    best_state, history, best_threshold, _ = train_one_fold(
        model,
        train_loader,
        train_eval_loader,
        val_loader,
        cfg,
        P_tensor,
        device,
    )
    model.load_state_dict(best_state)
    best_use_prior = history.get("best_use_prior", True)
    best_prior_scale = history.get("best_prior_scale", 1.0)

    val_results = evaluate_loader(
        model,
        val_loader,
        device,
        P_tensor,
        cfg,
        sample_weight_map=None,
        subject_class_weights=None,
        use_prior=best_use_prior,
        prior_scale=best_prior_scale,
        threshold=best_threshold,
    )
    test_results = evaluate_loader(
        model,
        test_loader,
        device,
        P_tensor,
        cfg,
        sample_weight_map=None,
        subject_class_weights=None,
        use_prior=best_use_prior,
        prior_scale=best_prior_scale,
        threshold=best_threshold,
    )

    outputs = {}
    for split_name, eval_results in (("val", val_results), ("test", test_results)):
        subj_y_true, subj_y_pred, subj_y_prob = aggregate_subject_predictions(
            eval_results["y_true"],
            eval_results["y_prob"],
            eval_results["subject_ids"],
            threshold=best_threshold,
        )
        outputs[split_name] = {
            "subject_y_true": subj_y_true,
            "subject_y_pred": subj_y_pred,
            "subject_y_prob": subj_y_prob,
            "subject_curve": make_subject_threshold_curve(subj_y_true, subj_y_prob),
            "metrics": eval_results["subject"],
        }

    return {
        "label": label,
        "best_epoch": int(history.get("best_epoch", 0)),
        "best_threshold": float(best_threshold),
        "best_use_prior": bool(best_use_prior),
        "best_prior_scale": float(best_prior_scale),
        "history": history,
        "val": outputs["val"],
        "test": outputs["test"],
    }


def save_subject_probability_csv(result, output_dir):
    for split_name in ("val", "test"):
        split_data = result[split_name]
        subject_y_true = split_data["subject_y_true"]
        subject_y_pred = split_data["subject_y_pred"]
        subject_y_prob = split_data["subject_y_prob"]
        out_path = output_dir / f"{result['label']}_{split_name}_subject_probs.csv"
        with out_path.open("w", encoding="utf-8") as f:
            f.write("subject_index,true_label,pred_label,subject_prob\n")
            for idx, (y_true, y_pred, y_prob) in enumerate(zip(subject_y_true, subject_y_pred, subject_y_prob)):
                f.write(f"{idx},{int(y_true)},{int(y_pred)},{float(y_prob):.10f}\n")


def save_threshold_curve_csv(result, output_dir):
    for split_name in ("val", "test"):
        curve = result[split_name]["subject_curve"]
        out_path = output_dir / f"{result['label']}_{split_name}_threshold_curve.csv"
        with out_path.open("w", encoding="utf-8") as f:
            f.write("threshold,BAC,SEN,SPE,F1,ACC\n")
            for row in curve:
                f.write(
                    f"{row['threshold']:.10f},{row['BAC']:.10f},{row['SEN']:.10f},"
                    f"{row['SPE']:.10f},{row['F1']:.10f},{row['ACC']:.10f}\n"
                )


def plot_probability_distributions(results, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=False, sharey=False)
    splits = ["val", "test"]
    for row, split_name in enumerate(splits):
        for col, result in enumerate(results):
            ax = axes[row, col]
            probs = result[split_name]["subject_y_prob"]
            labels = result[split_name]["subject_y_true"]
            threshold = result["best_threshold"]

            hc_probs = probs[labels == 0]
            mdd_probs = probs[labels == 1]
            bins = np.linspace(0.0, 1.0, 21)

            ax.hist(hc_probs, bins=bins, alpha=0.6, label="HC", color="tab:blue", density=False)
            ax.hist(mdd_probs, bins=bins, alpha=0.6, label="MDD", color="tab:red", density=False)
            ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label=f"thr={threshold:.4f}")
            ax.set_title(f"{split_name.upper()} | {result['label']}")
            ax.set_xlabel("Subject probability")
            ax.set_ylabel("Count")
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)

    fig.suptitle("Subject Probability Distributions with Selected Thresholds", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_threshold_curves(results, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=False, sharey=False)
    splits = ["val", "test"]
    for row, split_name in enumerate(splits):
        for col, result in enumerate(results):
            ax = axes[row, col]
            curve = result[split_name]["subject_curve"]
            thresholds = [row_data["threshold"] for row_data in curve]
            bac = [row_data["BAC"] for row_data in curve]
            sen = [row_data["SEN"] for row_data in curve]
            spe = [row_data["SPE"] for row_data in curve]
            selected = result["best_threshold"]

            ax.plot(thresholds, bac, label="BAC", color="tab:green", linewidth=2.0)
            ax.plot(thresholds, sen, label="SEN", color="tab:red", linewidth=1.5)
            ax.plot(thresholds, spe, label="SPE", color="tab:blue", linewidth=1.5)
            ax.axvline(selected, color="black", linestyle="--", linewidth=1.5, label=f"thr={selected:.4f}")
            ax.set_title(f"{split_name.upper()} | {result['label']}")
            ax.set_xlabel("Threshold")
            ax.set_ylabel("Score")
            ax.set_ylim(0.0, 1.02)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)

    fig.suptitle("Subject-Level BAC / SEN / SPE vs Threshold", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def summarize_distribution(arr, labels):
    summary = {}
    for class_id, class_name in ((0, "HC"), (1, "MDD")):
        values = arr[labels == class_id]
        summary[class_name] = {
            "n": int(values.shape[0]),
            "mean": float(values.mean()) if values.size else None,
            "std": float(values.std()) if values.size else None,
            "min": float(values.min()) if values.size else None,
            "p25": float(np.quantile(values, 0.25)) if values.size else None,
            "median": float(np.median(values)) if values.size else None,
            "p75": float(np.quantile(values, 0.75)) if values.size else None,
            "max": float(values.max()) if values.size else None,
        }
    return summary


def write_summary(results, output_path):
    lines = ["# Subject Loss Threshold Diagnostics", ""]
    for result in results:
        lines.append(f"## {result['label']}")
        lines.append("")
        lines.append(f"- Best epoch: `{result['best_epoch']}`")
        lines.append(f"- Best threshold: `{result['best_threshold']:.6f}`")
        lines.append(f"- Best use prior: `{result['best_use_prior']}`")
        lines.append(f"- Best prior scale: `{result['best_prior_scale']:.4f}`")
        for split_name in ("val", "test"):
            split_metrics = result[split_name]["metrics"]
            probs = result[split_name]["subject_y_prob"]
            labels = result[split_name]["subject_y_true"]
            dist = summarize_distribution(probs, labels)
            lines.append(f"- {split_name.upper()} subject metrics: "
                         f"`BAC={split_metrics['BAC']:.4f}, AUROC={split_metrics['AUROC']:.4f}, "
                         f"SEN={split_metrics['SEN']:.4f}, SPE={split_metrics['SPE']:.4f}`")
            lines.append(f"  HC prob summary: `{json.dumps(dist['HC'], ensure_ascii=False)}`")
            lines.append(f"  MDD prob summary: `{json.dumps(dist['MDD'], ensure_ascii=False)}`")
        lines.append("")

    if len(results) == 2:
        segloss = results[0]
        subjagg = results[1]
        lines.extend(
            [
                "## Reading",
                "",
                f"- `subject_balanced_segment` selected threshold: `{segloss['best_threshold']:.6f}`",
                f"- `subject_aggregated` selected threshold: `{subjagg['best_threshold']:.6f}`",
                "- If the aggregated-loss threshold is pushed near 1.0, the direct interpretation is: "
                "subject probabilities for both classes are compressed into a high-probability region, "
                "so the selector must move the cutoff far right to recover specificity.",
                "",
            ]
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Compare threshold behavior of two subject-level loss settings.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else ROOT / "experiments" / "diagnostics" / "20260425_subject_loss_threshold_compare"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    data = EEGDataset.load_from_pt(str(ROOT / "data" / "TDBRAIN" / "processed" / "tdbrain_5band.pt"))

    seg_cfg = build_base_cfg()
    seg_cfg.device = args.device
    seg_cfg.classification_loss_mode = "subject_balanced_segment"
    seg_cfg.threshold_strategy = "stable_bac"
    seg_cfg.threshold_plateau_tolerance = 0.02

    subj_cfg = build_base_cfg()
    subj_cfg.device = args.device
    subj_cfg.classification_loss_mode = "subject_aggregated"
    subj_cfg.subject_agg_subjects_per_batch = 1
    subj_cfg.threshold_strategy = "stable_bac"
    subj_cfg.threshold_plateau_tolerance = 0.02

    seg_result = run_one_analysis(data, seg_cfg, "subject_balanced_segment", seed=args.seed)
    subj_result = run_one_analysis(data, subj_cfg, "subject_aggregated", seed=args.seed)
    results = [seg_result, subj_result]

    for result in results:
        save_subject_probability_csv(result, output_dir)
        save_threshold_curve_csv(result, output_dir)

    plot_probability_distributions(results, output_dir / "subject_probability_distributions.png")
    plot_threshold_curves(results, output_dir / "threshold_curves.png")
    write_summary(results, output_dir / "summary.md")

    summary_json = {
        result["label"]: {
            "best_epoch": result["best_epoch"],
            "best_threshold": result["best_threshold"],
            "val_metrics": result["val"]["metrics"],
            "test_metrics": result["test"]["metrics"],
        }
        for result in results
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Saved diagnostics to: {output_dir}")


if __name__ == "__main__":
    main()
