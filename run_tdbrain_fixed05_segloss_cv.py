"""
One-click runner for formal TDBRAIN subject-level cross-validation.

Default behavior:
    Run four experiment families:
    1. 10-fold validation-selected CV
    2. 10-fold test-oracle CV
    3. 5-fold validation-selected CV
    4. 5-fold test-oracle CV

How to run from VSCode terminal:
    D:\Programe\Miniconda\envs\XAIguiFormer\python.exe run_tdbrain_fixed05_segloss_cv.py

If you only want the formal 10-fold validation result, edit:
    RUN_FOLDS = [10]
    RUN_MODES = ["validation"]

Notes:
    - "validation" is the non-oracle protocol to report as the formal result.
    - "oracle" selects checkpoints by test performance and is only an upper-bound diagnostic.
    - In each outer fold, the held-out test fold is fixed first. The remaining
      subjects are then split into train/validation with a 7:3 ratio.
    - track_test_per_epoch=True saves test curves for inspection, but validation mode
      still selects the model only by validation performance.
"""

import json
import os
from datetime import datetime
from pathlib import Path

import torch

from configs import get_config
from dataset import EEGDataset
from experiments.reporting import save_run_artifacts
from experiments.run_tdbrain_experiment import set_seed, slugify, to_jsonable
from train import run_experiment


ROOT = Path(__file__).resolve().parent
LOG_PATH = ROOT / "experiments" / "tdbrain_runs.jsonl"
RUNS_DIR = ROOT / "experiments" / "tdbrain_runs"

# Formal + stability-reference fold counts. Edit to [10] if you only want 10-fold.
RUN_FOLDS = [10, 5]

# Run both official validation selection and diagnostic test-oracle selection.
RUN_MODES = ["validation", "oracle"]

# Device can be "cuda", "cuda:0", or "cpu".
DEVICE = "cuda"
SEED = 42


# Defaults copied from the stable holdout run:
# 20260425_015244_k6-prior-fixed05-segloss-lr5e6-160-testtracked
BASE_OVERRIDES = {
    # Split protocol
    "cv_method": "KFold",
    "kfold_val_ratio": 0.3,

    # Training length
    "max_epochs": 160,
    "patience": 30,

    # Stable K=6 route
    "batch_size": 32,
    "K": 6,
    "d_h": 40,
    "dropout": 0.3,
    "weight_decay": 0.02,
    "lr": 0.000005,
    "label_smoothing": 0.0,

    # Prior and graph-loss settings
    "lambda_m": 2.0,
    "lambda_cut": 0.3,
    "lambda_balance": 0.03,
    "lambda_orth": 0.03,
    "stage1_epochs": 1,
    "gamma_warmup": 3,

    # No augmentation
    "noise_std": 0.0,
    "channel_dropout": 0.0,

    # Stable classification objective
    "classification_loss_mode": "subject_balanced_segment",

    # Fixed decision threshold
    "threshold_strategy": "fixed",
    "threshold_fixed_value": 0.5,

    # Save train/val/test epoch curves in validation-selected runs.
    "track_test_per_epoch": True,
}


RUN_MODE_OVERRIDES = {
    "validation": {
        "oracle_checkpoint_split": "none",
        "oracle_threshold_split": "validation",
    },
    "oracle": {
        "oracle_checkpoint_split": "test",
        "oracle_threshold_split": "test",
    },
}


def apply_overrides(cfg, overrides):
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise AttributeError(f"TDBRAIN config has no attribute: {key}")
        setattr(cfg, key, value)


def build_record(run_id, timestamp, note, cfg, applied_overrides, data, results):
    return {
        "run_id": run_id,
        "timestamp": timestamp,
        "dataset": "TDBRAIN",
        "seed": SEED,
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


def run_one(data, n_folds, mode):
    if mode not in RUN_MODE_OVERRIDES:
        raise ValueError(f"Unknown mode: {mode}")

    note = f"tdbrain-{n_folds}fold-val30-k6-prior-fixed05-segloss-{mode}-lr5e6-160"
    applied_overrides = dict(BASE_OVERRIDES)
    applied_overrides["n_folds"] = int(n_folds)
    applied_overrides.update(RUN_MODE_OVERRIDES[mode])

    print("\n" + "=" * 80)
    print(f"Running {n_folds}-fold CV mode: {mode}")
    print(f"Note: {note}")
    print("=" * 80)

    set_seed(SEED)

    cfg = get_config("TDBRAIN")
    cfg.device = DEVICE
    apply_overrides(cfg, applied_overrides)

    results = run_experiment(data, cfg)

    timestamp = datetime.now().isoformat(timespec="seconds")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + slugify(note)
    run_dir = RUNS_DIR / run_id

    record = build_record(
        run_id=run_id,
        timestamp=timestamp,
        note=note,
        cfg=cfg,
        applied_overrides=applied_overrides,
        data=data,
        results=results,
    )
    save_run_artifacts(record, run_dir)
    append_log(record)

    print(f"\nSaved run artifacts to: {run_dir}")
    print(f"Updated run index: {LOG_PATH}")


def main():
    os.chdir(ROOT)

    cfg = get_config("TDBRAIN")
    data = EEGDataset.load_from_pt(cfg.data_path)
    n_subjects = int(torch.unique(data["subject_ids"]).numel())
    print(f"Loaded TDBRAIN data: {n_subjects} subjects")

    for n_folds in RUN_FOLDS:
        if int(n_folds) < 2:
            raise ValueError("n_folds must be at least 2.")
        if int(n_folds) > n_subjects:
            raise ValueError(f"n_folds={n_folds} exceeds n_subjects={n_subjects}.")
        for mode in RUN_MODES:
            run_one(data, int(n_folds), mode)


if __name__ == "__main__":
    main()
