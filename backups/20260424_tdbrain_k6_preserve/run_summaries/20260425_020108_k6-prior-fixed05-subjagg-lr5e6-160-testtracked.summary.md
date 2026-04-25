# Run Summary

- Timestamp: `2026-04-25T02:01:08`
- Note: k6-prior-fixed05-subjagg-lr5e6-160-testtracked
- Seed: `42`
- Device: `cuda`
- Run directory: `D:\Code\My_Code\Band-Specific Prior-Guided Soft Token Graph Network-Claude\experiments\tdbrain_runs\20260425_020108_k6-prior-fixed05-subjagg-lr5e6-160-testtracked`

## Config overrides

- `cv_method = Holdout`
- `holdout_test_size = 0.3`
- `holdout_val_ratio = 0.2`
- `max_epochs = 160`
- `patience = 30`
- `batch_size = 32`
- `K = 6`
- `d_h = 40`
- `dropout = 0.3`
- `weight_decay = 0.02`
- `lr = 5e-06`
- `label_smoothing = 0.0`
- `lambda_m = 2.0`
- `lambda_cut = 0.3`
- `lambda_balance = 0.03`
- `lambda_orth = 0.03`
- `noise_std = 0.0`
- `channel_dropout = 0.0`
- `stage1_epochs = 1`
- `gamma_warmup = 3`
- `classification_loss_mode = subject_aggregated`
- `subject_agg_subjects_per_batch = 1`
- `threshold_strategy = fixed`
- `threshold_fixed_value = 0.5`
- `track_test_per_epoch = True`
- `oracle_threshold_split = validation`

## Final subject-level holdout summary

| Level | ACC | BAC | F1 | AUROC | AUPRC |
|---|---|---|---|---|---|
| Subject | 0.7308 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.8444 +/- 0.0000 | 0.6053 +/- 0.0000 | 0.8188 +/- 0.0000 |
| Segment | 0.7295 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.8436 +/- 0.0000 | 0.5817 +/- 0.0000 | 0.7845 +/- 0.0000 |

## Fold summary

| Fold | Best Epoch | Best Use Prior | Best Prior Scale | Best Threshold | Best Val Subject BAC | Test Subject BAC | Test Subject AUROC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 47 | True | 1.0000 | 0.5000 | 0.5000 | 0.5000 | 0.6053 |

## Selected config snapshot

- `K = 6`
- `batch_size = 32`
- `channel_dropout = 0.0`
- `classification_loss_mode = subject_aggregated`
- `cv_method = Holdout`
- `d = 15`
- `d_h = 40`
- `data_path = data/TDBRAIN/processed/tdbrain_5band.pt`
- `dataset_name = TDBRAIN`
- `device = cuda`
- `dropout = 0.3`
- `ffn_ratio = 2`
- `force_no_prior = False`
- `gamma_init = 0.1`
- `gamma_warmup = 3`
- `holdout_random_state = 42`
- `holdout_test_size = 0.3`
- `holdout_val_ratio = 0.2`
- `label_smoothing = 0.0`
- `lambda_anat = 0.05`
- `lambda_balance = 0.03`
- `lambda_cut = 0.3`
- `lambda_entropy = 0.01`
- `lambda_m = 2.0`
- `lambda_orth = 0.03`
- `lr = 5e-06`
- `max_epochs = 160`
- `n_bands = 5`
- `n_channels = 26`
- `n_features_per_band = 3`
- `n_folds = 5`
- `n_heads = 5`
- `n_layers = 2`
- `noise_std = 0.0`
- `optimizer = AdamW`
- `oracle_checkpoint_split = none`
- `oracle_threshold_split = validation`
- `patience = 30`
- `sampling_rate = 250`
- `segment_length = 4`
- `snapshot_ensemble_size = 1`
- `snapshot_min_epoch = 1`
- `snapshot_selection_split = validation`
- `snapshot_threshold_split = validation`
- `stage1_epochs = 1`
- `subject_agg_subjects_per_batch = 1`
- `threshold_fixed_value = 0.5`
- `threshold_plateau_tolerance = 0.0`
- `threshold_strategy = fixed`
- `track_test_per_epoch = True`
- `weight_decay = 0.02`