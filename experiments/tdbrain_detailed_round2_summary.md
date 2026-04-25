# TDBRAIN Detailed Tuning Round 2

## Artifact locations

Each run now writes a full artifact directory containing:

- `record.json`
- `summary.md`
- `tables/fold_test_metrics.csv`
- `tables/fold_XX_epoch_history.csv`
- `plots/fold_XX_losses.png`
- `plots/fold_XX_subject_metrics.png`
- `plots/fold_XX_segment_metrics.png`
- `plots/fold_XX_schedule.png`
- `plots/fold_XX_band_weights.png`
- `plots/fold_XX_gamma.png`
- `plots/test_subject_metrics.png`
- `plots/test_segment_metrics.png`

## Key runs in this round

### 1. Detailed 3-fold baseline

- Run dir:
  `D:\Code\My_Code\Band-Specific Prior-Guided Soft Token Graph Network-Claude\experiments\tdbrain_runs\20260424_112003_detailed-screen-baseline-k8-dh80`
- Purpose:
  establish a fully logged baseline for the stronger `K=8, d_h=80` architecture
- Main config:
  `K=8, d_h=80, batch=64, dropout=0.2, wd=0.01, lr=5e-4, lambda_m=2.0`
- Subject-level result:
  `BAC=0.5792, AUROC=0.5914, AUPRC=0.7825`

### 2. Loss tuning: weaker graph regularization

- Run dir:
  `D:\Code\My_Code\Band-Specific Prior-Guided Soft Token Graph Network-Claude\experiments\tdbrain_runs\20260424_112128_loss-tune-1-lower-cut-balance-orth-earlier-prior`
- Purpose:
  reduce the dominance of `L_cut` after seeing it saturate near `-0.99`
- Main config changes:
  `lambda_cut=0.5, lambda_balance=0.05, lambda_orth=0.05, lambda_m=3.0, stage1_epochs=2, gamma_warmup=2`
- Subject-level result:
  `BAC=0.5945, AUROC=0.6667, AUPRC=0.8470`
- Interpretation:
  this was the best 3-fold screening result in the detailed round

### 3. Loss tuning controls

- Run dir:
  `D:\Code\My_Code\Band-Specific Prior-Guided Soft Token Graph Network-Claude\experiments\tdbrain_runs\20260424_112258_loss-tune-2-lower-cut-plus-prior-almost-from-sta`
- Purpose:
  test whether the gain came from prior entering earlier rather than from loss reweighting
- Result:
  essentially identical to run 2

- Run dir:
  `D:\Code\My_Code\Band-Specific Prior-Guided Soft Token Graph Network-Claude\experiments\tdbrain_runs\20260424_112256_loss-tune-3-lower-cut-plus-stronger-anatomy-loss`
- Purpose:
  test stronger `lambda_anat`
- Result:
  essentially identical to run 2

Conclusion from runs 2-3:

- the main gain came from weakening graph-structure regularization
- increasing `lambda_anat` did not add visible benefit
- moving the prior slightly earlier was not the decisive factor

### 4. Earlier prior schedule without changing loss weights

- Run dir:
  `D:\Code\My_Code\Band-Specific Prior-Guided Soft Token Graph Network-Claude\experiments\tdbrain_runs\20260424_112602_screen-8-original-loss-weights-but-earlier-prior`
- Purpose:
  isolate schedule changes while keeping the original loss weights
- Main config changes:
  `stage1_epochs=2, gamma_warmup=2, lambda_m=3.0`
- Subject-level result:
  `BAC=0.5949, AUROC=0.6703, AUPRC=0.8508`
- Interpretation:
  3-fold screening improved, but this did not yet justify another expensive 5-fold run over the already-tested alternatives

## Full 5-fold runs with detailed artifacts

### A. Softer graph regularization

- Run dir:
  `D:\Code\My_Code\Band-Specific Prior-Guided Soft Token Graph Network-Claude\experiments\tdbrain_runs\20260424_112452_final-4-full-5-fold-lower-cut-and-softer-graph-r`
- Main config:
  `lambda_cut=0.5, lambda_balance=0.05, lambda_orth=0.05, lambda_m=3.0`
- Subject-level result:
  `BAC=0.5348, AUROC=0.6268, AUPRC=0.8013`

### B. Historical best config rerun with detailed artifacts

- Run dir:
  `D:\Code\My_Code\Band-Specific Prior-Guided Soft Token Graph Network-Claude\experiments\tdbrain_runs\20260424_112733_final-5-best-known-full-5-fold-config-with-detai`
- Main config:
  `K=8, d_h=80, batch=64, dropout=0.2, wd=0.01, lr=5e-4, lambda_m=3.0`
- Subject-level result:
  `BAC=0.5157, AUROC=0.6162, AUPRC=0.8123`

## Current interpretation

- In 3-fold screening, the best detailed runs reached about:
  `subject BAC ~= 0.595`
- In full 5-fold reruns with detailed artifacts, the best result in this round was:
  `subject BAC = 0.5348`
- There is a gap between screening and full 5-fold, which indicates substantial fold sensitivity.
- Earlier historical runs before the full artifact pipeline reported higher 5-fold BAC, but those numbers have not yet been reproduced after the new logging round.

## What to inspect first

If you want to understand the model behavior quickly, start here:

1. `20260424_112128_loss-tune-1-lower-cut-balance-orth-earlier-prior\plots\fold_01_losses.png`
2. `20260424_112128_loss-tune-1-lower-cut-balance-orth-earlier-prior\plots\fold_01_subject_metrics.png`
3. `20260424_112452_final-4-full-5-fold-lower-cut-and-softer-graph-r\plots\test_subject_metrics.png`
4. `20260424_112733_final-5-best-known-full-5-fold-config-with-detai\plots\fold_05_subject_metrics.png`

The most informative table files are:

1. `20260424_112128_loss-tune-1-lower-cut-balance-orth-earlier-prior\tables\fold_01_epoch_history.csv`
2. `20260424_112452_final-4-full-5-fold-lower-cut-and-softer-graph-r\tables\fold_test_metrics.csv`
3. `20260424_112733_final-5-best-known-full-5-fold-config-with-detai\tables\fold_test_metrics.csv`
