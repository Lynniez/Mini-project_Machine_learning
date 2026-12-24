# Progress log: Student B

## Data
- `data_clean.csv` (from teammate A): 15,000 rows, 26 columns, one row per timestamp.
- Timestamps: 15,000 unique values, all intervals exactly 30 minutes.
- Target: `environmental_condition`. Classes: Optimal 42.8%, Dry_Stress 23.5%, Adverse 22.4%, High_Humidity 7.3%, Heat_Stress 4.0%.
- Spatial metadata: every sensor reports in all five zones, and coordinates vary within each sensor. Spatial CV removed (see `Results/spatial_group_decision.md`).

## Step 5: Development, gap and test split (done, verified)
- Script: `Source_Code/splits.py`
- Gap: 48 rows = 24 h (valid because every interval is 30 min).
- Counts: development 12,702 | gap 48 | test 2,250.
- Boundaries: development ends 2024-09-21 14:30; gap 2024-09-21 15:00 to 2024-09-22 14:30; test starts 2024-09-22 15:00.
- Outputs: `Data/splits/dev_index.csv`, `gap_index.csv`, `test_index.csv`, `split_summary.json`.

## Step 6: Stratified K-Fold (done, verified)
- Script: `Source_Code/stratified_folds.py` (run in Google Colab, because scikit-learn is blocked on the local machine by Windows Application Control).
- Setup: 10 folds x 3 repetitions (seeds 42, 43, 44), development rows only.
- Largest difference between fold and development class proportions: 0.0009.
- Outputs: `splits_stratified.csv`, `splits_stratified.json`, `stratified_class_counts.csv`, `stratified_cv_config.json`.

## Step 7: Temporal folds (done, verified)
- Setup: TimeSeriesSplit, 5 folds, 48-step gap, built on unique timestamps.
- Each fold: gap = 48 rows; validation = 2,117 rows; training grows from 2,069 to 10,537 rows.
- Outputs: `splits_temporal.csv`, `splits_temporal.json`, `temporal_fold_summary.csv`, `temporal_class_counts.csv`, `temporal_cv_config.json`.

## Step 10: Temporal features (done)
- Script: run in Colab. Hour sine/cosine, lag-1 and lag-2 for each numeric predictor.
- Excluded: `row_id` and `soil_moisture_pct` (the target is almost a threshold rule on this column, per the leakage audit). Lags are computed over the full series, not per sensor.
- Output: 15,000 rows, 41 columns. Target not included as a feature.
- Outputs: `temporal_features.csv`, `temporal_feature_manifest.json`.

## Step 11: Model comparison, Decision Tree and Random Forest (done)
- Experiments: E1 (basic), E4 (outlier clipping), E5 (time features). E2 and E3 skipped: trees don't need scaling and the imputation comparison was not required for this model.
- Validation: stratified 5-fold and temporal 5-fold, identical folds for both models, `random_state=42`.
- Results (mean macro-F1): Random Forest about 0.67, Decision Tree about 0.61. Temporal and stratified results are close. E4 and E5 change little.
- Outputs: `fold_metrics.csv`, `fold_predictions.csv`, `compare_cv_results.csv`.

## Leakage checks (done, all PASS)
- Output: `Results/Tables/leakage_check_table.csv`. Script: `Source_Code/leakage_checks.py`.
- Covers row identity, partition and fold overlap, temporal ordering and gap, stratification, and the by-construction checks.

## Not done (Part 1 scope is complete; Part 2 due 14 January 2027)
- Step 8: spatial folds, removed (see the spatial decision file).
- Part 2: hyperparameter tuning, final test evaluation, ablation, statistical tests, explainability.

## Issues and decisions
- Local scikit-learn blocked by Application Control; work run in Colab instead.
- Colab uploads created duplicate files (`data_clean (1).csv`, `dev_index (1).csv`). Scripts read the original names, and the development count (12,702) confirms the correct file was used.
- Soil moisture removed from predictors, per the leakage audit.
- Dataset version name: use `data_clean_v1` everywhere (the teammate's spatial config says `v1.0.0`).