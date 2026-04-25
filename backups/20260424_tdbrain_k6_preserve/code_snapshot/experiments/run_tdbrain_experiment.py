import argparse
import ast
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import get_config
from dataset import EEGDataset
from experiments.reporting import save_run_artifacts
from train import run_experiment


LOG_PATH = ROOT / "experiments" / "tdbrain_runs.jsonl"
RUNS_DIR = ROOT / "experiments" / "tdbrain_runs"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_override(text):
    if "=" not in text:
        raise ValueError(f"Override must be key=value, got: {text}")
    key, raw_value = text.split("=", 1)
    try:
        value = ast.literal_eval(raw_value)
    except Exception:
        value = raw_value
    return key, value


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


def slugify(text, max_length=48):
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    if not text:
        text = "run"
    return text[:max_length]


def main():
    parser = argparse.ArgumentParser(description="Run a logged TDBRAIN experiment.")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--note", type=str, default="")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="Config override in key=value form. Can be repeated.")
    args = parser.parse_args()

    set_seed(args.seed)

    cfg = get_config("TDBRAIN")
    if args.device is not None:
        cfg.device = args.device

    applied_overrides = {}
    for item in args.overrides:
        key, value = parse_override(item)
        if not hasattr(cfg, key):
            raise AttributeError(f"TDBRAIN config has no attribute: {key}")
        setattr(cfg, key, value)
        applied_overrides[key] = value

    data = EEGDataset.load_from_pt(cfg.data_path)
    results = run_experiment(data, cfg)
    timestamp = datetime.now().isoformat(timespec="seconds")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + slugify(args.note or "tdbrain")
    run_dir = RUNS_DIR / run_id

    record = {
        "run_id": run_id,
        "timestamp": timestamp,
        "dataset": "TDBRAIN",
        "seed": args.seed,
        "device": cfg.device,
        "note": args.note,
        "artifacts_dir": str(run_dir),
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

    save_run_artifacts(record, run_dir)

    summary_record = {
        "run_id": run_id,
        "timestamp": timestamp,
        "dataset": "TDBRAIN",
        "seed": args.seed,
        "device": cfg.device,
        "note": args.note,
        "artifacts_dir": str(run_dir),
        "applied_overrides": to_jsonable(applied_overrides),
        "results_summary": {
            "evaluation_protocol": record["results"].get("evaluation_protocol", cfg.cv_method),
            "subject_summary": record["results"].get("subject_summary"),
            "segment_summary": record["results"].get("segment_summary"),
        },
    }

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary_record, ensure_ascii=False) + "\n")

    print(f"\nSaved run artifacts to: {run_dir}")
    print(f"Updated run index: {LOG_PATH}")


if __name__ == "__main__":
    main()
