# Precision Agriculture Monitoring — Part 1

Supervised multi-class classification of agricultural environmental stress states (`environmental_condition`) using IoT sensor data. This repository contains Part 1 of the mini-project: data audit and cleaning, exploratory analysis, time-axis and spatial diagnostics, temporal and lead-lag analysis, validation splits, temporal features, automated leakage checks, and initial Decision Tree and Random Forest cross-validation experiments.

## Dataset

- **Source:** [Precision Agriculture Monitoring Dataset (Kaggle, `colabsss`)](https://www.kaggle.com/datasets/colabsss/precision-agriculture-monitoring-dataset)
- **Raw input:** `Data/raw/precision_agriculture_dataset.csv` (`15,000 x 32`, untouched, gitignored)
- **Cleaned reference dataset:** `Data/processed/data_clean.csv` (`15,000 x 26`: `row_id`, `timestamp`, `environmental_condition`, 20 numeric and 3 categorical raw predictors)
- **Metadata file:** `Data/processed/data_metadata.csv` (`15,000 x 8`: `row_id`, 4 spatial columns, 3 removed irrigation columns)
- **Time span:** `2024-01-01 00:00:00` to `2024-11-08 11:30:00` (15,000 unique timestamps, 1 row per 30-minute interval, 0 missing intervals)
- **Target (`environmental_condition`):** 5 classes — `Optimal` (42.55%), `Dry_Stress` (23.71%), `Adverse` (22.41%), `High_Humidity` (7.29%), `Heat_Stress` (4.03%); imbalance ratio `10.55 : 1`
- **Row identifier:** `row_id` (`0` to `14,999`, original CSV order)
- **Random seed:** `random_state = 42` (`42, 43, 44` for the 3 repeated stratified runs)

> Note: the workflow brief mentioned PM2.5 air-quality data in two places; the assigned file is agricultural sensor data and was used as delivered.

## Key Decisions and Results

- **Data quality:** 0 missing values, 0 duplicates, and 0 out-of-bounds readings. No imputation, row removal, scaling, or global feature selection was applied in `data_clean.csv`.
- **Target leakage:** `irrigation_status`, `irrigation_amount_l`, and `water_flow_rate_l_min` match `Dry_Stress` with 100% agreement (`3,557/3,557` On/positive, `11,443/11,443` Off/zero) and were moved to `data_metadata.csv`. Sharp thresholds on `soil_moisture_pct`, `air_temperature_c`, and `relative_humidity_pct` reproduce `environmental_condition` on `14,997 / 15,000` rows (99.98%); those three columns stay in `data_clean.csv`, and `soil_moisture_pct` plus its lags were excluded from all modeling runs.
- **Spatial CV excluded:** all 30 `sensor_node_id` values appear in all 5 `field_zone` values (chi2 = 140.48, df = 116, `p = 0.0607`), with GPS coordinates scattered uniformly across a ~267 x 196 km area (mean bbox IoU `0.992` sensors / `0.999` zones). Spatial `GroupKFold` was not run (`run_spatial_cv: false` in `Data/processed/spatial_cv_config.json`).
- **Temporal structure:** strong 24-hour cycle (lag 48) in weather variables, no monthly drift, and no statistically significant linear autocorrelation in `soil_moisture_pct`, `rainfall_mm`, or `Dry_Stress` over lags 1-48. Per-sensor gaps average `14.97` hours, so lags were computed on the global 30-minute grid. All 8 tested lead-lag pairs peaked at lag 0 within the +/- 6 h window.
- **Splits & CV:** chronological holdout split into development (`12,702` rows), 24-hour gap (`48` rows), and locked final test (`2,250` rows). Two separate CV schemes were created inside development: Repeated Stratified K-Fold (`3 x 10 = 30` folds) and `TimeSeriesSplit` (`5` folds, `gap = 48`). All **19 automated leakage checks passed**.
- **Initial model comparison (5-fold CV, `soil_moisture_pct` excluded):** Random Forest outperformed Decision Tree under both schemes (Macro-F1 `0.669` vs `0.616` Stratified E1; `0.670` vs `0.620` Temporal E1). In-fold winsorizing (`E4`) had negligible impact (`+0.001` / `+0.003`), and temporal features (`E5`) did not improve Random Forest (`0.667` / `0.657`).

## Repository Structure

```text
Mini-project_Machine_learning/
├── README.md
├── requirements.txt
├── Data/
│   ├── raw/
│   │   └── precision_agriculture_dataset.csv   # untouched raw dataset (gitignored)
│   ├── processed/
│   │   ├── data_clean.csv                      # shared cleaned dataset
│   │   ├── data_metadata.csv                   # row_id, spatial & irrigation columns
│   │   ├── dataset_manifest.json               # schema, SHA-256 hashes, seed, versions
│   │   ├── spatial_cv_config.json              # run_spatial_cv: false + stats
│   │   └── temporal_features.csv               # hour_sin/cos + global lag-1/lag-2 (15,000 x 41)
│   └── splits/
│       ├── dev_index.csv
│       ├── gap_index.csv
│       ├── test_index.csv
│       ├── split_summary.json
│       ├── splits_stratified.csv
│       ├── splits_stratified.json
│       ├── stratified_class_counts.csv
│       ├── stratified_cv_config.json
│       ├── splits_temporal.csv
│       ├── splits_temporal.json
│       ├── temporal_class_counts.csv
│       ├── temporal_fold_summary.csv
│       └── temporal_cv_config.json
├── Source_Code/
│   ├── 01_clean_and_eda.py                     # audit, cleaning, EDA, VIF, PCA, outliers
│   ├── 02_spatial_checks.py                    # spatial diagnostics & GroupKFold decision
│   ├── 03_temporal_analysis.py                 # time axis, ACF/PACF, ADF/KPSS/LB, drift, lead-lag
│   ├── splits.py                               # chronological dev / gap / test split
│   ├── stratified_folds.py                     # Repeated Stratified K-Fold (3 x 10)
│   ├── leakage_checks.py                       # 19 automated leakage assertions
│   ├── make_figures.py                         # confusion matrices & CV comparison plots
│   └── build_slides.py                         # slide deck generator
├── Results/
│   ├── spatial_group_decision.md
│   ├── Tables/                                 # EDA, temporal, spatial, leakage & CV CSVs
│   └── Figures/                                # all plots (.png / .pdf)
├── Report/
│   └── ML-Report.pdf                           # Part 1 technical report
└── Presentation/
    └── Precision Agriculture Monitoring Mini Project part1-1.pdf  # Part 1 slides (.pdf / .pptx)
```

## Main Outputs

| Category | Key Files |
|---|---|
| Data & manifests | `data_clean.csv`, `data_metadata.csv`, `dataset_manifest.json`, `spatial_cv_config.json`, `temporal_features.csv` |
| Splits | `dev_index.csv`, `gap_index.csv`, `test_index.csv`, `split_summary.json`, `splits_stratified.csv`/`.json`, `stratified_class_counts.csv`, `stratified_cv_config.json`, `splits_temporal.csv`/`.json`, `temporal_class_counts.csv`, `temporal_fold_summary.csv`, `temporal_cv_config.json` |
| Exploratory & diagnostic tables | `cleaning_decisions.csv`, `data_quality_report.csv`, `target_leakage_audit.csv`, `Exploratory_Data.csv`, `categorical_summary.csv`, `class_distribution.csv`, `outlier_summary.csv`, `high_correlations.csv`, `vif_summary.csv`, `class_separability.csv`, `spatial_diagnostics.csv`, `sensor_zone_cross_tab.csv`, `sensor_location_detail.csv`, `Exploratory_temporal.csv`, `lead_lag_analysis.csv` |
| Leakage & CV tables | `leakage_check_table.csv`, `fold_metrics.csv`, `fold_predictions.csv`, `compare_cv_results.csv` |
| Figures | `eda_leakage_proof`, `eda_categoricals`, `eda_histograms`, `eda_boxplots`, `eda_correlation_heatmap`, `eda_pca_scatter`, `timestamp_checks`, `spatial_diagnostics`, `acf_pacf`, `seasonality_mesure`, `date_per_hour`, `target_drift_mesure`, `lead_lag_plot`, `confusion_matrix.png`, `cv_results_comparison.png` |

## Setup and Reproduction

Tested with **Python 3.13.2** (exact package versions in `requirements.txt`):

```bash
pip install -r requirements.txt
```

Place `precision_agriculture_dataset.csv` inside `Data/raw/`, then run scripts in order from the repository root:

```bash
python Source_Code/01_clean_and_eda.py
python Source_Code/02_spatial_checks.py
python Source_Code/03_temporal_analysis.py
python Source_Code/splits.py
python Source_Code/stratified_folds.py
python Source_Code/leakage_checks.py
python Source_Code/make_figures.py
```

If `scikit-learn` encounters DLL errors on Windows, run `stratified_folds.py` and the CV experiment scripts in Google Colab and run `make_figures.py` locally.
