# Run Summary

- Timestamp: `2026-04-24T16:05:15`
- Note: k6-noprior-single-fulloracle-lr1e4-b16-lessreg
- Seed: `42`
- Device: `cuda`
- Run directory: `D:\Code\My_Code\Band-Specific Prior-Guided Soft Token Graph Network-Claude\experiments\tdbrain_runs\20260424_160515_k6-noprior-single-fulloracle-lr1e4-b16-lessreg`

## Config overrides

- `cv_method = Holdout`
- `holdout_test_size = 0.3`
- `holdout_val_ratio = 0.2`
- `max_epochs = 80`
- `patience = 10`
- `batch_size = 16`
- `K = 6`
- `d_h = 40`
- `dropout = 0.2`
- `weight_decay = 0.01`
- `lr = 0.0001`
- `label_smoothing = 0.0`
- `lambda_m = 2.0`
- `lambda_cut = 0.3`
- `lambda_balance = 0.03`
- `lambda_orth = 0.03`
- `noise_std = 0.0`
- `channel_dropout = 0.0`
- `stage1_epochs = 1`
- `gamma_warmup = 3`
- `force_no_prior = True`
- `oracle_checkpoint_split = test`
- `oracle_threshold_split = test`

## Final subject-level holdout summary

| Level | ACC | BAC | F1 | AUROC | AUPRC |
|---|---|---|---|---|---|
| Subject | 0.8077 +/- 0.0000 | 0.7331 +/- 0.0000 | 0.8718 +/- 0.0000 | 0.6992 +/- 0.0000 | 0.8464 +/- 0.0000 |
| Segment | 0.7330 +/- 0.0000 | 0.6420 +/- 0.0000 | 0.8212 +/- 0.0000 | 0.6731 +/- 0.0000 | 0.8282 +/- 0.0000 |

## Fold summary

| Fold | Best Epoch | Best Use Prior | Best Prior Scale | Best Threshold | Best Val Subject BAC | Test Subject BAC | Test Subject AUROC |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | False | 0.0000 | 0.5141 | 0.7101 | 0.7331 | 0.6992 |

## Selected config snapshot

- `K = 6`
- `batch_size = 16`
- `channel_dropout = 0.0`
- `cv_method = Holdout`
- `d = 15`
- `d_h = 40`
- `data_path = data/TDBRAIN/processed/tdbrain_5band.pt`
- `dataset_name = TDBRAIN`
- `device = cuda`
- `dropout = 0.2`
- `ffn_ratio = 2`
- `force_no_prior = True`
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
- `lr = 0.0001`
- `max_epochs = 80`
- `n_bands = 5`
- `n_channels = 26`
- `n_features_per_band = 3`
- `n_folds = 5`
- `n_heads = 5`
- `n_layers = 2`
- `noise_std = 0.0`
- `optimizer = AdamW`
- `oracle_checkpoint_split = test`
- `oracle_threshold_split = test`
- `patience = 10`
- `sampling_rate = 250`
- `segment_length = 4`
- `snapshot_ensemble_size = 1`
- `snapshot_min_epoch = 1`
- `snapshot_selection_split = validation`
- `snapshot_threshold_split = validation`
- `stage1_epochs = 1`
- `weight_decay = 0.01`