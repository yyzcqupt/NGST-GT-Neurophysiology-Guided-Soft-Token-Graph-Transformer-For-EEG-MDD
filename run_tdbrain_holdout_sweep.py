"""
Repeated 7:3 holdout sweep for TDBRAIN.

Purpose:
    Diagnose whether the current NGST-GT framework is robust under repeated
    subject-level 7:3 holdout splits, before treating cross-validation results
    as the main research result.

Default protocol:
    - Outer split: subject-level stratified holdout, test_size = 0.3
    - Inner split: validation is 20% of the remaining train_val subjects
    - Selection: validation-selected checkpoint only
    - Test curves are tracked for diagnosis, but not used for checkpoint selection

How to run:
    D:\Programe\Miniconda\envs\XAIguiFormer\python.exe run_tdbrain_holdout_sweep.py
"""

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from statistics import mean, median, stdev

import torch

from configs import get_config
from dataset import EEGDataset
from experiments.reporting import save_run_artifacts
from experiments.run_tdbrain_experiment import set_seed, slugify, to_jsonable
from train import run_experiment


ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "experiments" / "tdbrain_runs"
SWEEPS_DIR = ROOT / "experiments" / "tdbrain_sweeps"
LOG_PATH = ROOT / "experiments" / "tdbrain_runs.jsonl"

DEVICE = "cuda"

# Five seeds are enough to expose split sensitivity without turning this into a
# full formal repeated-CV evaluation.
SEEDS = [42, 2024, 3407, 7, 123]

BASE_OVERRIDES = {
    "cv_method": "Holdout",
    "holdout_test_size": 0.3,
    "holdout_val_ratio": 0.2,
    "max_epochs": 160,
    "patience": 30,
    "batch_size": 32,
    "K": 6,
    "d_h": 40,
    "dropout": 0.3,
    "weight_decay": 0.02,
    "lr": 0.000005,
    "label_smoothing": 0.0,
    "lambda_m": 2.0,
    "lambda_cut": 0.3,
    "lambda_balance": 0.03,
    "lambda_orth": 0.03,
    "noise_std": 0.0,
    "channel_dropout": 0.0,
    "stage1_epochs": 1,
    "gamma_warmup": 3,
    "classification_loss_mode": "subject_balanced_segment",
    "threshold_strategy": "fixed",
    "threshold_fixed_value": 0.5,
    "track_test_per_epoch": True,
    "oracle_checkpoint_split": "none",
    "oracle_threshold_split": "validation",
}


CONFIGS = [
    {
        "name": "baseline_fixed05",
        "description": "Current stable holdout setting from 20260425_015244.",
        "overrides": {},
    },
    {
        "name": "lessreg_fixed05",
        "description": "Reduce regularization and graph-loss pressure.",
        "overrides": {
            "dropout": 0.2,
            "weight_decay": 0.01,
            "lambda_cut": 0.1,
            "lambda_balance": 0.01,
            "lambda_orth": 0.01,
        },
    },
    {
        "name": "lessreg_lr1e5_fixed05",
        "description": "Less regularization plus faster learning.",
        "overrides": {
            "lr": 0.00001,
            "dropout": 0.2,
            "weight_decay": 0.005,
            "lambda_cut": 0.1,
            "lambda_balance": 0.01,
            "lambda_orth": 0.01,
        },
    },
    {
        "name": "baseline_stablethr",
        "description": "Baseline model with validation-calibrated stable BAC threshold.",
        "overrides": {
            "threshold_strategy": "stable_bac",
            "threshold_plateau_tolerance": 0.02,
        },
    },
]

METRIC_KEYS = ["ACC", "BAC", "SEN", "SPE", "F1", "MCC", "AUROC", "AUPRC"]


def apply_overrides(cfg, overrides):
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise AttributeError(f"TDBRAIN config has no attribute: {key}")
        setattr(cfg, key, value)


def append_log(record):
    summary_record = {
        "run_id": record["run_id"],
        "timestamp": record["timestamp"],
        "dataset": record["dataset"],
        "seed": record["seed"],
        "device": record["device"],
        "note": record["note"],
        "artifacts_dir": record["artifacts_dir"],
        "applied_overrides": record["applied_overrides"],
        "results_summary": {
            "evaluation_protocol": record["results"].get("evaluation_protocol"),
            "subject_summary": record["results"].get("subject_summary"),
            "segment_summary": record["results"].get("segment_summary"),
        },
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary_record, ensure_ascii=False) + "\n")


def to_record(run_id, timestamp, note, seed, cfg, applied_overrides, data, results):
    return {
        "run_id": run_id,
        "timestamp": timestamp,
        "dataset": "TDBRAIN",
        "seed": seed,
        "device": cfg.device,
        "note": note,
        "artifacts_dir": str(RUNS_DIR / run_id),
        "config": {
            key: to_jsonable(getattr(cfg, key))
            for key in dir(cfg)
            if not key.startswith("_") and not callable(getattr(cfg, key))
        },
        "applied_overrides": to_jsonable(applied_overrides),
        "data": {
            "path": str(cfg.data_path),
            "n_segments": int(data["X"].shape[0]),
            "n_channels": int(data["X"].shape[1]),
            "n_features": int(data["X"].shape[2]),
            "n_bands": int(data["W_bands"].shape[1]),
            "n_subjects": int(torch.unique(data["subject_ids"]).numel()),
        },
        "results": to_jsonable(results),
    }


def flatten_run(record, config_name, config_description):
    fold = record["results"]["fold_results"][0]
    row = {
        "run_id": record["run_id"],
        "config_name": config_name,
        "config_description": config_description,
        "seed": record["seed"],
        "artifacts_dir": record["artifacts_dir"],
        "best_epoch": fold.get("best_epoch"),
        "best_threshold": fold.get("best_threshold"),
        "best_val_subject_bac": fold.get("best_val_subject_bac"),
        "best_selection_subject_bac": fold.get("best_selection_subject_bac"),
        "train_subjects": fold.get("train_subjects"),
        "val_subjects": fold.get("val_subjects"),
        "test_subjects": fold.get("test_subjects"),
        "train_HC": fold.get("train_subject_class_counts", {}).get("HC"),
        "train_MDD": fold.get("train_subject_class_counts", {}).get("MDD"),
        "val_HC": fold.get("val_subject_class_counts", {}).get("HC"),
        "val_MDD": fold.get("val_subject_class_counts", {}).get("MDD"),
        "test_HC": fold.get("test_subject_class_counts", {}).get("HC"),
        "test_MDD": fold.get("test_subject_class_counts", {}).get("MDD"),
    }
    for key, value in record["applied_overrides"].items():
        row[f"param_{key}"] = value
    for metric in METRIC_KEYS:
        row[f"subject_{metric}"] = fold["subject_metrics"].get(metric)
        row[f"segment_{metric}"] = fold["segment_metrics"].get(metric)

    history = fold.get("history", {}).get("epochs", [])
    if history:
        row["n_epochs_run"] = history[-1]["epoch"]
        val_bacs = [
            epoch.get("val_subject", {}).get("BAC")
            for epoch in history
            if epoch.get("val_subject")
        ]
        oracle_bacs = [
            epoch.get("oracle_subject", {}).get("BAC")
            for epoch in history
            if epoch.get("oracle_subject")
        ]
        row["max_val_subject_bac_over_epochs"] = max(val_bacs) if val_bacs else None
        row["max_test_subject_bac_over_epochs"] = max(oracle_bacs) if oracle_bacs else None
    return row


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"mean": None, "std": None, "median": None, "min": None, "max": None}
    return {
        "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else 0.0,
        "median": median(values),
        "min": min(values),
        "max": max(values),
    }


def build_summary(rows):
    summary_rows = []
    config_names = sorted({row["config_name"] for row in rows})
    for config_name in config_names:
        subset = [row for row in rows if row["config_name"] == config_name]
        summary = {
            "config_name": config_name,
            "n_runs": len(subset),
            "seeds": ",".join(str(row["seed"]) for row in subset),
        }
        for metric in METRIC_KEYS:
            stats = describe(row.get(f"subject_{metric}") for row in subset)
            for stat_name, value in stats.items():
                summary[f"subject_{metric}_{stat_name}"] = value
        summary["subject_BAC_n_below_0p5"] = sum(
            1 for row in subset if float(row.get("subject_BAC", 0.0)) < 0.5
        )
        summary["best_epoch_mean"] = describe(row.get("best_epoch") for row in subset)["mean"]
        summary["best_epoch_median"] = describe(row.get("best_epoch") for row in subset)["median"]
        summary_rows.append(summary)
    summary_rows.sort(
        key=lambda row: (
            row.get("subject_BAC_mean") if row.get("subject_BAC_mean") is not None else -1.0,
            row.get("subject_AUROC_mean") if row.get("subject_AUROC_mean") is not None else -1.0,
        ),
        reverse=True,
    )
    return summary_rows


def fmt(value):
    if value is None:
        return ""
    return f"{float(value):.4f}"


def write_summary_md(path, rows, summary_rows):
    lines = [
        "# TDBRAIN Repeated 7:3 Holdout Sweep",
        "",
        f"- Created: `{datetime.now().isoformat(timespec='seconds')}`",
        f"- Seeds: `{SEEDS}`",
        f"- Number of runs: `{len(rows)}`",
        "- Selection: validation-selected checkpoint; test curves are diagnostic only.",
        "- Main metric: subject-level BAC.",
        "",
        "## Configuration Ranking",
        "",
        "| Config | n | BAC mean | BAC std | ACC mean | SEN mean | SPE mean | AUROC mean | BAC < 0.5 | Median best epoch |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {config} | {n} | {bac_m} | {bac_s} | {acc_m} | {sen_m} | {spe_m} | {auc_m} | {below} | {ep} |".format(
                config=row["config_name"],
                n=row["n_runs"],
                bac_m=fmt(row.get("subject_BAC_mean")),
                bac_s=fmt(row.get("subject_BAC_std")),
                acc_m=fmt(row.get("subject_ACC_mean")),
                sen_m=fmt(row.get("subject_SEN_mean")),
                spe_m=fmt(row.get("subject_SPE_mean")),
                auc_m=fmt(row.get("subject_AUROC_mean")),
                below=row.get("subject_BAC_n_below_0p5"),
                ep=fmt(row.get("best_epoch_median")),
            )
        )

    lines.extend([
        "",
        "## Per-Run Results",
        "",
        "| Config | Seed | Best Epoch | Threshold | Val BAC | Test BAC | ACC | SEN | SPE | AUROC | Run |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for row in sorted(rows, key=lambda item: (item["config_name"], int(item["seed"]))):
        lines.append(
            "| {config} | {seed} | {epoch} | {thr} | {val_bac} | {test_bac} | {acc} | {sen} | {spe} | {auc} | `{run}` |".format(
                config=row["config_name"],
                seed=row["seed"],
                epoch=row.get("best_epoch"),
                thr=fmt(row.get("best_threshold")),
                val_bac=fmt(row.get("best_val_subject_bac")),
                test_bac=fmt(row.get("subject_BAC")),
                acc=fmt(row.get("subject_ACC")),
                sen=fmt(row.get("subject_SEN")),
                spe=fmt(row.get("subject_SPE")),
                auc=fmt(row.get("subject_AUROC")),
                run=row["run_id"],
            )
        )

    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    os.chdir(ROOT)
    sweep_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_tdbrain_holdout73_seed_reg_sweep"
    sweep_dir = SWEEPS_DIR / sweep_id
    sweep_dir.mkdir(parents=True, exist_ok=True)
    print(f"Sweep directory: {sweep_dir}")

    data_cfg = get_config("TDBRAIN")
    data = EEGDataset.load_from_pt(data_cfg.data_path)

    rows = []
    total_runs = len(SEEDS) * len(CONFIGS)
    run_index = 0
    for config in CONFIGS:
        for seed in SEEDS:
            run_index += 1
            applied_overrides = dict(BASE_OVERRIDES)
            applied_overrides.update(config["overrides"])
            applied_overrides["holdout_random_state"] = int(seed)
            note = f"holdout73-{config['name']}-seed{seed}"

            print("\n" + "=" * 90)
            print(f"[{run_index}/{total_runs}] {note}")
            print("=" * 90)

            set_seed(seed)
            cfg = get_config("TDBRAIN")
            cfg.device = DEVICE
            apply_overrides(cfg, applied_overrides)

            results = run_experiment(data, cfg)
            timestamp = datetime.now().isoformat(timespec="seconds")
            run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + slugify(note)
            run_dir = RUNS_DIR / run_id
            record = to_record(run_id, timestamp, note, seed, cfg, applied_overrides, data, results)
            save_run_artifacts(record, run_dir)
            append_log(record)

            row = flatten_run(record, config["name"], config["description"])
            rows.append(row)
            write_csv(sweep_dir / "sweep_results.csv", rows)
            summary_rows = build_summary(rows)
            write_csv(sweep_dir / "sweep_summary_by_config.csv", summary_rows)
            write_summary_md(sweep_dir / "summary.md", rows, summary_rows)

            print(f"Saved run artifacts to: {run_dir}")
            print(f"Updated sweep summary: {sweep_dir / 'summary.md'}")

    summary_rows = build_summary(rows)
    write_csv(sweep_dir / "sweep_results.csv", rows)
    write_csv(sweep_dir / "sweep_summary_by_config.csv", summary_rows)
    write_summary_md(sweep_dir / "summary.md", rows, summary_rows)
    print("\nSweep complete.")
    print(f"Summary: {sweep_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
