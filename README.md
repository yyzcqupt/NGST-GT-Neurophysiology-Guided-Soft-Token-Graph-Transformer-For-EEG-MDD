# NGST-GT: Neurophysiology-Guided Soft Token Graph Transformer for EEG MDD Recognition

This repository contains the experimental code for an EEG-based Major Depressive Disorder (MDD) recognition project. The main model is a band-specific, prior-guided soft token graph Transformer designed to combine electrode-level EEG features, multi-band functional connectivity, anatomical priors, and learnable soft functional modules.

The current codebase has been validated primarily on the labeled TDBRAIN subset. The project is structured so that MODMA, PREDCT, and additional comparison baselines can be added under the same subject-level evaluation protocol.

## Core Idea

Each EEG segment is represented as:

- node features `X` from per-channel spectral and entropy features
- multi-band functional connectivity `W_bands`
- optional electrode coordinates `coords`
- an anatomical prior matrix `M_anat`

The model first generates soft token assignments from electrodes to learnable functional modules, then projects multi-band functional connectivity into token space and uses it as a prior bias in a band-specific Transformer.

The final task is subject-level MDD recognition, not segment-level classification.

## Model Pipeline

For one EEG segment:

```text
X:       [N, d]
W_bands: [B, N, N]
coords:  [N, 3]
M_anat:  [N, K]
```

The implemented pipeline is:

1. Learnable band fusion:
   `W_fused = sum_b softmax(u)_b * W_bands[b]`
2. Node feature encoding:
   `H = NodeEncoder(X)`
3. Optional electrode position encoding:
   `H = H + PE(coords)`
4. GNN-based soft assignment with anatomical bias:
   `S = softmax(L_assign + M_anat)`
5. Soft token generation:
   `Z = D_S^{-1} S^T H`
6. Multi-band connectivity projection:
   `A_prior[b] = S^T W_bands[b] S`
7. Band-specific prior-guided Transformer:
   attention heads are biased by band-specific token-level connectivity priors
8. Mean readout and binary classifier:
   output logits for `HC` vs `MDD`

## Repository Layout

```text
.
├── configs.py                         # Dataset and experiment configurations
├── brain_regions.py                   # Channel/token priors and M_anat construction
├── prepare_tdbrain_dataset.py          # TDBRAIN raw/preprocessed EEG to .pt pipeline
├── preprocess.py                       # Shared preprocessing utilities
├── dataset.py                          # PyTorch Dataset and augmentation hooks
├── model.py                            # NGST-GT model
├── losses.py                           # Classification and graph regularization losses
├── metrics.py                          # Segment and subject-level metrics
├── train.py                            # Training, split, threshold, and oracle logic
├── main.py                             # Main entry point
├── experiments/
│   ├── run_tdbrain_experiment.py        # Override-based TDBRAIN experiment runner
│   ├── reporting.py                     # CSV/plot/report generation
│   └── analyze_subject_loss_thresholds.py
├── exports/tdbrain_priors/              # Exported TDBRAIN coords, P, and M_anat tables
└── backups/20260424_tdbrain_k6_preserve # Preserved K=6 experiment archive
```

Large datasets and full run artifacts are intentionally excluded from git.

## Data Format

Each dataset should be converted to one `.pt` file with this schema:

```python
{
    "X": torch.FloatTensor,          # [n_segments, N, d]
    "W_bands": torch.FloatTensor,    # [n_segments, B, N, N]
    "y": torch.LongTensor,           # [n_segments], 0=HC/NC, 1=MDD
    "subject_ids": torch.LongTensor, # [n_segments]
    "n_channels": int,
    "channel_names": list[str],
    "coords": torch.FloatTensor,     # optional, [N, 3]
}
```

Important:

- `subject_ids` are mandatory for subject-level splitting and evaluation.
- All segments from the same subject must remain in the same split.
- `channel_names` must match the order of `X` and `W_bands`.
- `W_bands` should be symmetric with zero diagonal.

## TDBRAIN Preparation

The current TDBRAIN `.pt` file was generated from the labeled 171-subject subset:

- `171` subjects
- `5756` four-second EEG segments
- `X`: `[5756, 26, 15]`
- `W_bands`: `[5756, 5, 26, 26]`
- `coords`: `[26, 3]`

The five frequency bands are:

| Band | Range |
|---|---:|
| delta | 1-4 Hz |
| theta | 4-8 Hz |
| alpha | 8-12 Hz |
| beta | 12-30 Hz |
| gamma | 30-45 Hz |

The feature order in `X` is:

```text
PSD_delta ... PSD_gamma,
DE_delta ... DE_gamma,
SE_delta ... SE_gamma
```

Feature definitions:

- `PSD`: band-integrated Welch power spectral density
- `DE`: differential entropy from the variance of band-passed time-domain signals
- `SE`: histogram Shannon entropy of band-passed amplitudes using `log2`

Functional connectivity:

- `wPLI` is computed per segment and per band.
- The implementation uses band-pass filtering and Hilbert analytic signals.

## Priors

TDBRAIN currently uses `K=6` tokens:

1. Left-Frontal
2. Right-Frontal
3. Central
4. Temporal
5. Parietal
6. Occipital

The static anatomical matrix is:

```text
M_anat = -lambda_m * (1 - P)
```

where `P` is a channel-token plausibility matrix. For TDBRAIN, `coords`, `P`, and `M_anat` have been exported to:

```text
exports/tdbrain_priors/
```

## Training Protocol

The code supports both cross-validation and holdout experiments. The current preserved TDBRAIN experiments use a subject-level holdout:

- train: 95 subjects
- validation: 24 subjects
- test: 52 subjects
- split seed: 42
- test size: 0.3
- validation ratio within train+val: 0.2

Subject-level prediction is computed by averaging segment probabilities:

```text
p_subject = mean_j p_segment_j
```

Then the subject-level probability is converted to `HC` or `MDD` by a threshold strategy.

## Two-Stage Training

The model supports a two-stage prior schedule:

- Stage 1: prior-guided attention is disabled.
- Stage 2: prior-guided attention is enabled and linearly warmed up.

Relevant config fields:

```python
stage1_epochs
gamma_warmup
force_no_prior
```

In Stage 2:

```text
prior_scale = min(1, (epoch - stage1_epochs) / gamma_warmup)
```

## Losses

The total loss is:

```text
L = L_cls
  + lambda_cut * L_cut
  + lambda_entropy * L_entropy
  + lambda_balance * L_balance
  + lambda_orth * L_orth
  + lambda_anat * L_anat
```

Two classification loss modes are implemented:

- `subject_balanced_segment`: stable mainline; segment-level CE weighted so each subject contributes equally
- `subject_aggregated`: experimental; aggregates segment probabilities by subject before applying subject-level BCE

Current experiments show that `subject_balanced_segment` is more stable on TDBRAIN.

## Threshold Strategies

The training code supports:

- `max_bac`: choose the validation threshold that maximizes subject-level BAC
- `stable_bac`: choose from a near-optimal BAC plateau and prefer balanced sensitivity/specificity
- `fixed`: use `threshold_fixed_value`, commonly `0.5`

Oracle modes are also supported for upper-bound analysis, but oracle results should not be reported as unbiased final results because the test set participates in checkpoint and/or threshold selection.

## Current TDBRAIN Findings

The most stable route so far is:

```text
K = 6
d_h = 40
classification_loss_mode = subject_balanced_segment
normal prior enabled
no augmentation
lr = 5e-6
batch_size = 32
dropout = 0.3
weight_decay = 0.02
lambda_cut = 0.3
lambda_balance = 0.03
lambda_orth = 0.03
stage1_epochs = 1
gamma_warmup = 3
```

Representative stable validation-selected run:

```text
20260425_015244_k6-prior-fixed05-segloss-lr5e6-160-testtracked
Subject BAC   = 0.7199
Subject AUROC = 0.6880
Subject F1    = 0.8571
```

Representative oracle upper-bound run:

```text
20260424_202247_k6-prior-single-fulloracle-lr5e6-160
Subject BAC   = 0.7331
Subject AUROC = 0.6974
```

## Seed-42 Baseline Comparison

The repository now includes a seed-42, subject-level 7:3 holdout baseline comparison for the current TDBRAIN split. This run is intended to answer a practical question: under the same favorable split used by the preserved NGST-GT result, does NGST-GT outperform common EEG decoding baselines?

Comparison script:

```text
run_tdbrain_seed42_baseline_compare.py
```

Output directory:

```text
experiments/tdbrain_baselines/20260508_120754_seed42_holdout73_compare/
```

Compared methods:

- `NGST-GT`: preserved project reference from `20260425_015244_k6-prior-fixed05-segloss-lr5e6-160-testtracked`
- `RBF-SVM`: sklearn RBF-SVM using PSD/DE/SE features
- `MLP`: custom PyTorch MLP using PSD/DE/SE features
- `EEGNet`: Braindecode implementation using preprocessed raw EEG segments
- `EEGConformer`: Braindecode implementation using preprocessed raw EEG segments
- `LGGNet`: custom lightweight LGGNet-like DE baseline
- `DGCNN`: custom dense GCN using DE features and train-mean wPLI adjacency

Main test subject-level BAC leaderboard:

| Rank | Algorithm | Implementation | Subject BAC |
|---:|---|---|---:|
| 1 | NGST-GT | project | 0.7199 |
| 2 | EEGConformer | braindecode | 0.7068 |
| 3 | LGGNet | custom_lggnet_like | 0.6617 |
| 4 | RBF-SVM | sklearn | 0.6128 |
| 5 | DGCNN | custom_dense_gcn | 0.5827 |
| 6 | EEGNet | braindecode | 0.5602 |
| 7 | MLP | custom_pytorch | 0.5282 |

The full comparison table is stored in:

```text
experiments/tdbrain_baselines/20260508_120754_seed42_holdout73_compare/comparison_summary.md
```

Interpretation: on this favorable seed-42 split, NGST-GT ranks first by subject BAC. EEGConformer is the closest competitor and has higher AUROC/AUPRC, so the result should be described as "NGST-GT is best by BAC on this split", not as a universal win on every metric.

The preserved experiment matrix is available at:

```text
backups/20260424_tdbrain_k6_preserve/experiment_matrix.md
```

## Running

Default environment used during development:

```powershell
D:\Programe\Miniconda\envs\XAIguiFormer\python.exe
```

Run the standard entry point:

```powershell
python main.py --dataset TDBRAIN
```

Run the preserved TDBRAIN experiment commands:

```powershell
powershell -ExecutionPolicy Bypass -File .\backups\20260424_tdbrain_k6_preserve\reproduce_commands.ps1
```

Run a single override-based TDBRAIN experiment:

```powershell
python experiments\run_tdbrain_experiment.py --device cuda --note example `
  --set cv_method='Holdout' `
  --set K=6 `
  --set d_h=40 `
  --set lr=0.000005 `
  --set classification_loss_mode='subject_balanced_segment'
```

Run the seed-42 baseline comparison:

```powershell
D:\Programe\Miniconda\envs\XAIguiFormer\python.exe run_tdbrain_seed42_baseline_compare.py
```

## Dependencies

Core dependencies:

```text
torch
numpy
scipy
scikit-learn
mne
matplotlib
pandas
```

Additional optional dependencies for baseline comparisons:

```text
braindecode
PyMuPDF
```

`TorchEEG` was attempted for LGGNet/DGCNN, but it failed in the Windows development environment because its `spectrum` dependency requires MSVC build tools. The repository therefore includes lightweight custom fallback implementations for LGGNet and DGCNN.

The exact local environment used during development is the `XAIguiFormer` Conda environment.

## Notes for Future Work

Planned next steps:

- prepare MODMA into the same `.pt` format
- prepare PREDCT into the same `.pt` format
- extend comparison baselines to multi-seed or cross-validation protocols
- improve the experimental `subject_aggregated` loss
- freeze hyperparameters and use a fresh holdout or nested CV for formal paper reporting

## Data and Artifact Policy

The repository intentionally excludes:

- raw EEG data
- processed `.pt` datasets
- full experiment plot directories
- large diagnostic artifacts

This keeps the GitHub repository code-focused and avoids accidentally publishing datasets or large generated files.
