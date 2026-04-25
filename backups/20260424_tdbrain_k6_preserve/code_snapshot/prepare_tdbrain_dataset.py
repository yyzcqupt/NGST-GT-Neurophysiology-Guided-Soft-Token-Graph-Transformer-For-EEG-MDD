"""
prepare_tdbrain_dataset.py

Convert TDBRAIN resting-state FIF epochs plus label/demographics metadata
into the `.pt` format expected by this repository.

Expected sources:
  - Labels/demographics:
      D:\Data\TDbrain_Label_Demographics\
        MDD\sub-xxxx\sub-xxxx_EC_label.npy
        MDD\sub-xxxx\sub-xxxx_EC_demographics.npy
        HEALTHY\sub-xxxx\sub-xxxx_EC_label.npy
        HEALTHY\sub-xxxx\sub-xxxx_EC_demographics.npy
  - EEG FIF epochs:
      D:\Data\TDbrain_for_XaiguiFormer\sub-xxxx\sub-xxxx_EC_epo.fif

Output:
  data/TDBRAIN/processed/tdbrain_5band.pt
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, hilbert, sosfiltfilt, welch


WORKSPACE_ROOT = Path(__file__).resolve().parent
MNE_LOCAL_HOME = WORKSPACE_ROOT / ".mne_local"
MNE_LOCAL_HOME.mkdir(exist_ok=True)
os.environ.setdefault("MNE_HOME", str(MNE_LOCAL_HOME))
os.environ.setdefault("HOME", str(MNE_LOCAL_HOME))
os.environ.setdefault("USERPROFILE", str(MNE_LOCAL_HOME))

import mne

from brain_regions import TDBRAIN_CHANNELS_26


BANDS_5 = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "beta": (12, 30),
    "gamma": (30, 45),
}

SE_HIST_BINS = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare TDBRAIN .pt dataset")
    parser.add_argument(
        "--label-root",
        type=str,
        default=r"D:\Data\TDbrain_Label_Demographics",
        help="Root directory containing MDD/HEALTHY folders",
    )
    parser.add_argument(
        "--fif-root",
        type=str,
        default=r"D:\Data\TDbrain_for_XaiguiFormer",
        help="Root directory containing sub-xxxx FIF folders",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(WORKSPACE_ROOT / "data" / "TDBRAIN" / "processed" / "tdbrain_5band.pt"),
        help="Output .pt path",
    )
    parser.add_argument(
        "--segment-sec",
        type=float,
        default=4.0,
        help="Window length in seconds",
    )
    parser.add_argument(
        "--artifact-threshold-uv",
        type=float,
        default=200.0,
        help="Segment rejection threshold in microvolts; <=0 disables rejection",
    )
    parser.add_argument(
        "--max-subjects",
        type=int,
        default=None,
        help="Optional limit for debugging",
    )
    return parser.parse_args()


def compute_psd_de_se(
    segment: np.ndarray,
    sfreq: float,
    bands: dict[str, tuple[float, float]],
    filtered_segments: list[np.ndarray] | None = None,
    se_hist_bins: int = SE_HIST_BINS,
) -> np.ndarray:
    """
    segment: (N, T)
    return: (N, 3 * B)
    """
    n_channels, n_times = segment.shape
    n_bands = len(bands)
    features = np.zeros((n_channels, 3 * n_bands), dtype=np.float32)

    freqs, pxx = welch(
        segment,
        fs=sfreq,
        nperseg=min(n_times, int(sfreq * 2)),
        noverlap=min(n_times // 2, int(sfreq)),
        axis=1,
    )

    for band_idx, (_, (fmin, fmax)) in enumerate(bands.items()):
        freq_mask = (freqs >= fmin) & (freqs < fmax)
        if not np.any(freq_mask):
            continue

        pxx_band = pxx[:, freq_mask]
        freqs_band = freqs[freq_mask]

        # PSD: integrate the band-limited power spectrum instead of averaging it.
        psd_val = np.trapz(pxx_band, freqs_band, axis=1)
        features[:, band_idx] = psd_val.astype(np.float32)

        if filtered_segments is None:
            sos = butter(4, [fmin, fmax], btype="bandpass", fs=sfreq, output="sos")
            segment_band = sosfiltfilt(sos, segment, axis=1)
        else:
            segment_band = filtered_segments[band_idx]
        sigma2 = np.var(segment_band, axis=1) + 1e-12
        de_val = 0.5 * np.log(2 * np.pi * np.e * sigma2)
        features[:, n_bands + band_idx] = de_val.astype(np.float32)

        se_val = np.zeros(n_channels, dtype=np.float32)
        for ch_idx in range(n_channels):
            hist, _ = np.histogram(segment_band[ch_idx], bins=se_hist_bins)
            prob = hist.astype(np.float64)
            prob_sum = prob.sum()
            if prob_sum > 0:
                prob /= prob_sum
                prob = prob[prob > 0]
                se_val[ch_idx] = float(-np.sum(prob * np.log2(prob)))
        features[:, 2 * n_bands + band_idx] = se_val

    return features


def compute_wpli_vectorized(
    segment: np.ndarray,
    sfreq: float,
    bands: dict[str, tuple[float, float]],
    analytic_segments: list[np.ndarray] | None = None,
) -> np.ndarray:
    """
    segment: (N, T)
    return: (B, N, N)
    """
    n_channels = segment.shape[0]
    w_bands = np.zeros((len(bands), n_channels, n_channels), dtype=np.float32)

    for band_idx, (_, (fmin, fmax)) in enumerate(bands.items()):
        if analytic_segments is None:
            sos = butter(4, [fmin, fmax], btype="bandpass", fs=sfreq, output="sos")
            filtered = sosfiltfilt(sos, segment, axis=1)
            analytic = hilbert(filtered, axis=1)
        else:
            analytic = analytic_segments[band_idx]

        cross_spec = analytic[:, None, :] * np.conj(analytic[None, :, :])
        imag_cross = np.imag(cross_spec)

        numerator = np.abs(np.mean(imag_cross, axis=-1))
        denominator = np.mean(np.abs(imag_cross), axis=-1)
        wpli = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=np.float64),
            where=denominator > np.finfo(np.float64).eps,
        )

        np.fill_diagonal(wpli, 0.0)
        w_bands[band_idx] = wpli.astype(np.float32)

    return w_bands


def build_coords(channel_names: list[str]) -> np.ndarray:
    montage = mne.channels.make_standard_montage("standard_1020")
    ch_pos = montage.get_positions()["ch_pos"]
    coords = np.stack([ch_pos[ch] for ch in channel_names], axis=0).astype(np.float32)
    return coords


def collect_subject_records(label_root: Path, fif_root: Path) -> list[dict]:
    class_dirs = [("MDD", 1), ("HEALTHY", 0)]
    records = []

    for class_name, expected_label in class_dirs:
        class_dir = label_root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")

        subject_dirs = sorted([p for p in class_dir.iterdir() if p.is_dir()])
        for subject_dir in subject_dirs:
            subject_name = subject_dir.name
            label_path = subject_dir / f"{subject_name}_EC_label.npy"
            demo_path = subject_dir / f"{subject_name}_EC_demographics.npy"
            fif_path = fif_root / subject_name / f"{subject_name}_EC_epo.fif"

            if not label_path.exists():
                raise FileNotFoundError(f"Missing label file: {label_path}")
            if not demo_path.exists():
                raise FileNotFoundError(f"Missing demographics file: {demo_path}")
            if not fif_path.exists():
                raise FileNotFoundError(f"Missing FIF file: {fif_path}")

            label_value = int(np.load(label_path).reshape(-1)[0])
            if label_value != expected_label:
                raise ValueError(
                    f"Label mismatch for {subject_name}: dir={class_name}, label_file={label_value}"
                )

            demo = np.load(demo_path).reshape(-1)
            age = float(demo[0]) if demo.size >= 1 else np.nan
            sex = float(demo[1]) if demo.size >= 2 else np.nan

            records.append(
                {
                    "subject_name": subject_name,
                    "label": label_value,
                    "age": age,
                    "sex": sex,
                    "fif_path": fif_path,
                }
            )

    return records


def process_subject(
    record: dict,
    channel_names: list[str],
    segment_sec: float,
    artifact_threshold_v: float | None,
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    epochs = mne.read_epochs(record["fif_path"], preload=True, verbose=False)
    sfreq = float(epochs.info["sfreq"])
    ch_names = list(epochs.ch_names)
    missing = [ch for ch in channel_names if ch not in ch_names]
    if missing:
        raise ValueError(f"{record['subject_name']} missing channels: {missing}")

    channel_indices = [ch_names.index(ch) for ch in channel_names]
    data = epochs.get_data(copy=False)[:, channel_indices, :]  # (E, N, T)

    samples_per_segment = int(round(sfreq * segment_sec))
    if samples_per_segment <= 0:
        raise ValueError(f"Invalid samples_per_segment={samples_per_segment}")

    x_segments: list[np.ndarray] = []
    w_segments: list[np.ndarray] = []
    rejected = 0

    for epoch_data in data:
        n_times = epoch_data.shape[1]
        n_segments = n_times // samples_per_segment

        # Filtering the full epoch before segmentation reduces edge artifacts,
        # especially for the 1-4 Hz delta band in 4-second windows.
        filtered_epochs = []
        analytic_epochs = []
        for _, (fmin, fmax) in BANDS_5.items():
            sos = butter(4, [fmin, fmax], btype="bandpass", fs=sfreq, output="sos")
            filtered = sosfiltfilt(sos, epoch_data, axis=1)
            filtered_epochs.append(filtered)
            analytic_epochs.append(hilbert(filtered, axis=1))

        for seg_idx in range(n_segments):
            start = seg_idx * samples_per_segment
            end = start + samples_per_segment
            segment = epoch_data[:, start:end]

            if artifact_threshold_v is not None and np.max(np.abs(segment)) > artifact_threshold_v:
                rejected += 1
                continue

            filtered_segments = [filtered[:, start:end] for filtered in filtered_epochs]
            analytic_segments = [analytic[:, start:end] for analytic in analytic_epochs]

            x_seg = compute_psd_de_se(segment, sfreq, BANDS_5, filtered_segments=filtered_segments)
            w_seg = compute_wpli_vectorized(
                segment, sfreq, BANDS_5, analytic_segments=analytic_segments
            )

            x_segments.append(x_seg)
            w_segments.append(w_seg)

    return x_segments, w_segments, rejected


def main() -> None:
    args = parse_args()

    label_root = Path(args.label_root)
    fif_root = Path(args.fif_root)
    output_path = Path(args.output)
    artifact_threshold_v = None
    if args.artifact_threshold_uv > 0:
        artifact_threshold_v = args.artifact_threshold_uv * 1e-6

    records = collect_subject_records(label_root, fif_root)
    if args.max_subjects is not None:
        records = records[: args.max_subjects]

    print("=" * 72)
    print("Preparing TDBRAIN dataset")
    print(f"Label root: {label_root}")
    print(f"FIF root:   {fif_root}")
    print(f"Subjects:   {len(records)}")
    print(f"Output:     {output_path}")
    print(f"Channels:   {len(TDBRAIN_CHANNELS_26)}")
    print(f"Bands:      {list(BANDS_5.keys())}")
    print(f"Segment:    {args.segment_sec:.1f}s")
    print(
        "Artifact reject: "
        + ("disabled" if artifact_threshold_v is None else f"{args.artifact_threshold_uv:.1f} uV")
    )
    print("=" * 72)

    all_x: list[np.ndarray] = []
    all_w: list[np.ndarray] = []
    all_y: list[int] = []
    all_subject_ids: list[int] = []

    subject_names: list[str] = []
    subject_labels: list[int] = []
    subject_ages: list[float] = []
    subject_sexes: list[float] = []
    segments_per_subject: list[int] = []
    rejected_per_subject: list[int] = []

    t0 = time.time()
    total_rejected = 0

    saved_subject_id = 0
    for record_idx, record in enumerate(records):
        subj_t0 = time.time()
        x_segments, w_segments, rejected = process_subject(
            record,
            TDBRAIN_CHANNELS_26,
            segment_sec=args.segment_sec,
            artifact_threshold_v=artifact_threshold_v,
        )

        kept = len(x_segments)
        total_rejected += rejected

        if kept == 0:
            print(f"[WARN] {record['subject_name']} kept=0 rejected={rejected}, skipped")
            continue

        all_x.extend(x_segments)
        all_w.extend(w_segments)
        all_y.extend([record["label"]] * kept)
        all_subject_ids.extend([saved_subject_id] * kept)

        subject_names.append(record["subject_name"])
        subject_labels.append(record["label"])
        subject_ages.append(record["age"])
        subject_sexes.append(record["sex"])
        segments_per_subject.append(kept)
        rejected_per_subject.append(rejected)

        dt = time.time() - subj_t0
        print(
            f"[{record_idx + 1:03d}/{len(records):03d}] {record['subject_name']} "
            f"label={record['label']} kept={kept} rejected={rejected} time={dt:.1f}s"
        )
        saved_subject_id += 1

    if not all_x:
        raise RuntimeError("No segments were extracted; nothing to save.")

    coords = build_coords(TDBRAIN_CHANNELS_26)

    data_dict = {
        "X": torch.FloatTensor(np.stack(all_x)),
        "W_bands": torch.FloatTensor(np.stack(all_w)),
        "y": torch.LongTensor(all_y),
        "subject_ids": torch.LongTensor(all_subject_ids),
        "n_channels": len(TDBRAIN_CHANNELS_26),
        "channel_names": list(TDBRAIN_CHANNELS_26),
        "coords": torch.FloatTensor(coords),
        "subject_names": subject_names,
        "subject_labels": subject_labels,
        "subject_ages": subject_ages,
        "subject_sexes": subject_sexes,
        "segments_per_subject": segments_per_subject,
        "rejected_segments_per_subject": rejected_per_subject,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    torch.save(data_dict, output_path)

    elapsed = time.time() - t0
    n_mdd = int((data_dict["y"] == 1).sum().item())
    n_hc = int((data_dict["y"] == 0).sum().item())

    print("=" * 72)
    print("Saved dataset")
    print(f"Path:             {output_path}")
    print(f"X shape:          {tuple(data_dict['X'].shape)}")
    print(f"W_bands shape:    {tuple(data_dict['W_bands'].shape)}")
    print(f"Segments:         {len(all_y)}")
    print(f"MDD segments:     {n_mdd}")
    print(f"HEALTHY segments: {n_hc}")
    print(f"Subjects kept:    {len(subject_names)}")
    print(f"Segments rejected:{total_rejected}")
    print(f"Elapsed:          {elapsed / 60.0:.1f} min")
    print("=" * 72)


if __name__ == "__main__":
    main()
