import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LOSS_KEYS = ["total", "cls", "cut", "entropy", "balance", "orth", "anat"]
METRIC_KEYS = ["ACC", "SEN", "SPE", "PRE", "NPV", "F1", "BAC", "MCC", "AUROC", "AUPRC"]
SUMMARY_METRICS = ["ACC", "BAC", "F1", "AUROC", "AUPRC"]


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path, data):
    path = Path(path)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def flatten_epoch_record(epoch_record):
    row = {
        "epoch": epoch_record["epoch"],
        "stage": epoch_record["stage"],
        "prior_scale": epoch_record["prior_scale"],
        "lr": epoch_record["lr"],
        "val_threshold": epoch_record["val_threshold"],
        "oracle_threshold": epoch_record.get("oracle_threshold"),
    }

    nested_sections = [
        ("train_batch_loss", epoch_record.get("train_batch_loss")),
        ("train_eval_loss", epoch_record.get("train_eval_loss")),
        ("val_loss", epoch_record.get("val_loss")),
        ("oracle_loss", epoch_record.get("oracle_loss")),
        ("train_eval_subject", epoch_record.get("train_eval_subject")),
        ("val_subject", epoch_record.get("val_subject")),
        ("oracle_subject", epoch_record.get("oracle_subject")),
        ("train_eval_segment", epoch_record.get("train_eval_segment")),
        ("val_segment", epoch_record.get("val_segment")),
        ("oracle_segment", epoch_record.get("oracle_segment")),
    ]
    for prefix, section in nested_sections:
        if not section:
            continue
        for key, value in section.items():
            row[f"{prefix}_{key}"] = value
    return row


def save_epoch_history_csv(fold_result, output_path):
    epochs = fold_result.get("history", {}).get("epochs", [])
    if not epochs:
        return
    rows = [flatten_epoch_record(epoch_record) for epoch_record in epochs]
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with Path(output_path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_fold_test_metrics_csv(fold_results, output_path):
    rows = []
    for fold_result in fold_results:
        row = {
            "fold": fold_result["fold"],
            "best_epoch": fold_result.get("best_epoch"),
            "best_threshold": fold_result.get("best_threshold"),
            "best_val_subject_bac": fold_result.get("best_val_subject_bac"),
            "best_use_prior": fold_result.get("best_use_prior"),
            "best_prior_scale": fold_result.get("best_prior_scale"),
        }
        for prefix in ("segment_metrics", "subject_metrics"):
            metrics = fold_result.get(prefix, {})
            for key, value in metrics.items():
                row[f"{prefix}_{key}"] = value
        snapshot = fold_result.get("snapshot_ensemble")
        if snapshot:
            row["snapshot_ensemble_n_checkpoints"] = snapshot.get("n_checkpoints")
            row["snapshot_ensemble_threshold"] = snapshot.get("threshold")
            row["snapshot_ensemble_selection_split"] = snapshot.get("selection_split")
            row["snapshot_ensemble_threshold_split"] = snapshot.get("threshold_split")
            row["snapshot_ensemble_selected_epochs"] = ",".join(
                str(epoch) for epoch in snapshot.get("selected_epochs", [])
            )
            for prefix in ("segment", "subject"):
                metrics = snapshot.get(prefix, {})
                for key, value in metrics.items():
                    row[f"snapshot_ensemble_{prefix}_{key}"] = value
        rows.append(row)
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with Path(output_path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_grid(x_values, series_map, title, output_path, ncols=2):
    n_items = len(series_map)
    nrows = math.ceil(n_items / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(8 * ncols, 3.5 * nrows), squeeze=False)
    axes = axes.flatten()

    for ax, (name, series) in zip(axes, series_map.items()):
        for label, y_values in series.items():
            if y_values is None:
                continue
            ax.plot(x_values, y_values, marker="o", linewidth=1.5, label=label)
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        if any(values is not None for values in series.values()):
            ax.legend(fontsize=8)

    for ax in axes[n_items:]:
        ax.axis("off")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_loss_curves(fold_result, output_path):
    epochs = fold_result.get("history", {}).get("epochs", [])
    if not epochs:
        return
    x_values = [epoch["epoch"] for epoch in epochs]
    has_oracle = any(epoch.get("oracle_loss") for epoch in epochs)
    series_map = {}
    for key in LOSS_KEYS:
        series = {
            "train_batch": [epoch["train_batch_loss"][key] for epoch in epochs],
            "train_eval": [epoch["train_eval_loss"][key] if epoch.get("train_eval_loss") else None for epoch in epochs],
            "val": [epoch["val_loss"][key] if epoch.get("val_loss") else None for epoch in epochs],
        }
        if has_oracle:
            series["oracle"] = [epoch["oracle_loss"][key] if epoch.get("oracle_loss") else None for epoch in epochs]
        series_map[key] = series
    _plot_grid(x_values, series_map, f"Fold {fold_result['fold']} Loss Curves", output_path)


def plot_metric_curves(fold_result, output_path, level="subject"):
    epochs = fold_result.get("history", {}).get("epochs", [])
    if not epochs:
        return
    x_values = [epoch["epoch"] for epoch in epochs]
    train_key = f"train_eval_{level}"
    val_key = f"val_{level}"
    oracle_key = f"oracle_{level}"
    has_oracle = any(epoch.get(oracle_key) for epoch in epochs)
    series_map = {}
    for metric in METRIC_KEYS:
        series = {
            "train_eval": [epoch[train_key][metric] if epoch.get(train_key) else None for epoch in epochs],
            "val": [epoch[val_key][metric] if epoch.get(val_key) else None for epoch in epochs],
        }
        if has_oracle:
            series["oracle"] = [epoch[oracle_key][metric] if epoch.get(oracle_key) else None for epoch in epochs]
        series_map[metric] = series
    title = f"Fold {fold_result['fold']} {level.capitalize()} Metrics"
    _plot_grid(x_values, series_map, title, output_path, ncols=2)


def plot_schedule_curves(fold_result, output_path):
    epochs = fold_result.get("history", {}).get("epochs", [])
    if not epochs:
        return
    x_values = [epoch["epoch"] for epoch in epochs]

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    axes[0].plot(x_values, [epoch["val_threshold"] for epoch in epochs], marker="o")
    axes[0].set_ylabel("Threshold")
    axes[0].set_title(f"Fold {fold_result['fold']} Threshold / Prior / LR")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_values, [epoch["prior_scale"] for epoch in epochs], marker="o", color="tab:orange")
    axes[1].set_ylabel("Prior Scale")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(x_values, [epoch["lr"] for epoch in epochs], marker="o", color="tab:green")
    axes[2].set_ylabel("LR")
    axes[2].set_xlabel("Epoch")
    axes[2].grid(True, alpha=0.3)

    best_epoch = fold_result.get("best_epoch")
    if best_epoch:
        for ax in axes:
            ax.axvline(best_epoch, color="tab:red", linestyle="--", linewidth=1.2, label="best_epoch")
            ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_band_weights(fold_result, output_path):
    weights = fold_result.get("band_weights")
    if not weights:
        return
    bands = ["delta", "theta", "alpha", "beta", "gamma"][: len(weights)]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(bands, weights, color="tab:blue")
    ax.set_ylim(0.0, max(1.0, max(weights) * 1.2))
    ax.set_ylabel("Weight")
    ax.set_title(f"Fold {fold_result['fold']} Band Fusion Weights")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_gamma_heatmap(fold_result, output_path):
    gamma_by_layer = fold_result.get("gamma_by_layer")
    if not gamma_by_layer:
        return
    gamma_arr = np.asarray(gamma_by_layer, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8, 3 + 0.5 * gamma_arr.shape[0]))
    im = ax.imshow(gamma_arr, aspect="auto", cmap="viridis")
    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    ax.set_title(f"Fold {fold_result['fold']} Gamma by Layer/Head")
    ax.set_xticks(range(gamma_arr.shape[1]))
    ax.set_yticks(range(gamma_arr.shape[0]))
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_fold_test_summary(fold_results, output_path, level="subject_metrics"):
    if not fold_results:
        return
    folds = [fold["fold"] for fold in fold_results]
    metrics_to_plot = SUMMARY_METRICS
    x = np.arange(len(folds))
    width = 0.15

    fig, ax = plt.subplots(figsize=(12, 5))
    for idx, metric in enumerate(metrics_to_plot):
        values = [fold[level][metric] for fold in fold_results]
        ax.bar(x + (idx - (len(metrics_to_plot) - 1) / 2) * width, values, width=width, label=metric)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {fold}" for fold in folds])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title(f"Final Test {level.replace('_', ' ').title()} by Fold")
    ax.legend(ncols=len(metrics_to_plot), fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def write_run_summary_md(record, output_path):
    results = record["results"]
    config = record["config"]
    fold_results = results.get("fold_results", [])
    subj_summary = results.get("subject_summary")
    seg_summary = results.get("segment_summary")
    protocol = results.get("evaluation_protocol") or config.get("cv_method", "evaluation")

    lines = [
        f"# Run Summary",
        "",
        f"- Timestamp: `{record['timestamp']}`",
        f"- Note: {record['note'] or '(none)'}",
        f"- Seed: `{record['seed']}`",
        f"- Device: `{record['device']}`",
        f"- Run directory: `{record['artifacts_dir']}`",
        "",
        "## Config overrides",
        "",
    ]
    if record["applied_overrides"]:
        for key, value in record["applied_overrides"].items():
            lines.append(f"- `{key} = {value}`")
    else:
        lines.append("- none")

    lines.extend(["", f"## Final {protocol} summary", ""])
    if subj_summary:
        lines.append("| Level | " + " | ".join(SUMMARY_METRICS) + " |")
        lines.append("|---|" + "|".join(["---"] * len(SUMMARY_METRICS)) + "|")
        subj_vals = [
            f"{subj_summary[m][0]:.4f} +/- {subj_summary[m][1]:.4f}" for m in SUMMARY_METRICS
        ]
        lines.append("| Subject | " + " | ".join(subj_vals) + " |")
        seg_vals = [
            f"{seg_summary[m][0]:.4f} +/- {seg_summary[m][1]:.4f}" for m in SUMMARY_METRICS
        ]
        lines.append("| Segment | " + " | ".join(seg_vals) + " |")
    else:
        lines.append("- No fold summary available.")

    if fold_results:
        lines.extend(["", "## Fold summary", ""])
        lines.append("| Fold | Best Epoch | Best Use Prior | Best Prior Scale | Best Threshold | Best Val Subject BAC | Test Subject BAC | Test Subject AUROC |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
        for fold in fold_results:
            lines.append(
                f"| {fold['fold']} | {fold.get('best_epoch', '')} | "
                f"{fold.get('best_use_prior', '')} | "
                f"{fold.get('best_prior_scale', 0.0):.4f} | "
                f"{fold.get('best_threshold', 0.0):.4f} | "
                f"{fold.get('best_val_subject_bac', 0.0):.4f} | "
                f"{fold['subject_metrics']['BAC']:.4f} | "
                f"{fold['subject_metrics']['AUROC']:.4f} |"
            )

        snapshot_folds = [fold for fold in fold_results if fold.get("snapshot_ensemble")]
        if snapshot_folds:
            lines.extend(["", "## Snapshot Ensemble Summary", ""])
            lines.append("| Fold | Selected Epochs | Threshold | Test Subject BAC | Test Subject AUROC |")
            lines.append("|---:|---|---:|---:|---:|")
            for fold in snapshot_folds:
                snapshot = fold["snapshot_ensemble"]
                selected_epochs = ", ".join(str(epoch) for epoch in snapshot.get("selected_epochs", []))
                lines.append(
                    f"| {fold['fold']} | {selected_epochs} | "
                    f"{snapshot.get('threshold', 0.0):.4f} | "
                    f"{snapshot['subject']['BAC']:.4f} | "
                    f"{snapshot['subject']['AUROC']:.4f} |"
                )

    lines.extend(["", "## Selected config snapshot", ""])
    for key in sorted(config.keys()):
        lines.append(f"- `{key} = {config[key]}`")

    Path(output_path).write_text("\n".join(lines), encoding="utf-8")


def save_run_artifacts(record, run_dir):
    run_dir = ensure_dir(run_dir)
    plots_dir = ensure_dir(run_dir / "plots")
    tables_dir = ensure_dir(run_dir / "tables")

    save_json(run_dir / "record.json", record)

    fold_results = record["results"].get("fold_results", [])
    if fold_results:
        save_fold_test_metrics_csv(fold_results, tables_dir / "fold_test_metrics.csv")
        plot_fold_test_summary(fold_results, plots_dir / "test_subject_metrics.png", level="subject_metrics")
        plot_fold_test_summary(fold_results, plots_dir / "test_segment_metrics.png", level="segment_metrics")

        for fold in fold_results:
            fold_dir = ensure_dir(run_dir / f"fold_{fold['fold']:02d}")
            save_json(fold_dir / "fold_result.json", fold)
            save_epoch_history_csv(fold, tables_dir / f"fold_{fold['fold']:02d}_epoch_history.csv")
            plot_loss_curves(fold, plots_dir / f"fold_{fold['fold']:02d}_losses.png")
            plot_metric_curves(fold, plots_dir / f"fold_{fold['fold']:02d}_subject_metrics.png", level="subject")
            plot_metric_curves(fold, plots_dir / f"fold_{fold['fold']:02d}_segment_metrics.png", level="segment")
            plot_schedule_curves(fold, plots_dir / f"fold_{fold['fold']:02d}_schedule.png")
            plot_band_weights(fold, plots_dir / f"fold_{fold['fold']:02d}_band_weights.png")
            plot_gamma_heatmap(fold, plots_dir / f"fold_{fold['fold']:02d}_gamma.png")

    write_run_summary_md(record, run_dir / "summary.md")
