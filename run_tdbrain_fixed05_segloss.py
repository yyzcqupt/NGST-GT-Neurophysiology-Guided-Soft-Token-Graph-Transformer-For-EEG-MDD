"""
One-click runner for the current stable TDBRAIN experiment.

Default behavior:
    Run both:
    1. validation-selected fixed-threshold experiment
    2. test-oracle fixed-threshold experiment

How to run from VSCode terminal:
    D:\Programe\Miniconda\envs\XAIguiFormer\python.exe run_tdbrain_fixed05_segloss.py

To run only one mode, edit RUN_MODE below:
    RUN_MODE = "validation"
    RUN_MODE = "oracle"
    RUN_MODE = "both"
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

# Change this to "validation", "oracle", or "both".
RUN_MODE = "both"

# Device can be "cuda", "cuda:0", or "cpu".
DEVICE = "cuda"
SEED = 42


# Core fixed experiment settings.
# These override configs.py only for this run; configs.py is not modified.
BASE_OVERRIDES = {
    # Split protocol
    "cv_method": "Holdout",
    "holdout_test_size": 0.3,
    "holdout_val_ratio": 0.2,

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
}


RUN_SPECS = {
    "validation": {
        "note": "k6-prior-fixed05-segloss-lr5e6-160-testtracked",
        "overrides": {
            "track_test_per_epoch": True,
            "oracle_threshold_split": "validation",
        },
    },
    "oracle": {
        "note": "k6-prior-fixed05-segloss-fulloracle-lr5e6-160",
        "overrides": {
            "oracle_checkpoint_split": "test",
            "oracle_threshold_split": "test",
        },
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


def run_one(mode):
    spec = RUN_SPECS[mode]
    note = spec["note"]
    applied_overrides = dict(BASE_OVERRIDES)
    applied_overrides.update(spec["overrides"])

    print("\n" + "=" * 80)
    print(f"Running mode: {mode}")
    print(f"Note: {note}")
    print("=" * 80)

    set_seed(SEED)

    cfg = get_config("TDBRAIN")
    cfg.device = DEVICE
    apply_overrides(cfg, applied_overrides)

    data = EEGDataset.load_from_pt(cfg.data_path)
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

    if RUN_MODE not in {"validation", "oracle", "both"}:
        raise ValueError('RUN_MODE must be "validation", "oracle", or "both".')

    modes = ["validation", "oracle"] if RUN_MODE == "both" else [RUN_MODE]
    for mode in modes:
        run_one(mode)


if __name__ == "__main__":
    main()
