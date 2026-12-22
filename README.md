# Precision Agriculture Monitoring — Part 1 (Student A: Phases 1–2)

Part 1 submission files for **Student A** (data audit, cleaning, exploratory analysis, time-axis checks, spatial diagnostics, temporal/lead-lag analysis, and Phases 1–2 report and slides).

**Dataset:** `precision_agriculture_dataset.csv` — [Precision Agriculture Monitoring Dataset (Kaggle, `colabsss`)](https://www.kaggle.com/datasets/colabsss/precision-agriculture-monitoring-dataset)
- Raw shape: **15,000 rows × 32 columns** (kept unchanged in `Data/raw/precision_agriculture_dataset.csv`, gitignored)
- Time span: `2024-01-01 00:00:00` to `2024-11-08 11:30:00` (strictly regular 30-min global grid)
- Target column: `environmental_condition` (5 classes: `Optimal`, `Dry_Stress`, `Adverse`, `High_Humidity`, `Heat_Stress`; imbalance ratio **10.55 : 1**)
- Permanent row key: `row_id` (`0` to `14999`, original row order)
- Global random seed: `42`

> **Note for Student B:** Start from **`Data/processed/data_clean.csv`** (`15,000 × 26`: `row_id`, `timestamp`, `environmental_condition`, and 23 retained raw predictors). Do not join `irrigation_status`, `irrigation_amount_l`, or `water_flow_rate_l_min` from `data_metadata.csv` into features—they match `Dry_Stress` on 100% of rows. Do **not** run spatial `GroupKFold`; see `Results/spatial_group_decision.md` and `Data/processed/spatial_cv_config.json`.

---

## Key findings from Phases 1–2

1. **Direct target leakage removed.** `irrigation_status == "On"`, `irrigation_amount_l > 0`, and `water_flow_rate_l_min > 0` agree with `environmental_condition == "Dry_Stress"` on all 15,000 rows (100.0%). All three were moved to `Data/data_metadata.csv`.
2. **Threshold-based target caveat.** `soil_moisture_pct`, `air_temperature_c`, and `relative_humidity_pct` reproduce `environmental_condition` on 14,997 / 15,000 rows (99.98%) using sharp cutoff rules (the remaining 3 rows sit on exact 2-decimal ties). They remain in `data_clean.csv` because they are primary physical inputs monitored at observation time, but models will score near 1.0 unless also stress-tested without them.
3. **Multicollinearity.** Six pairs exceed `|r| = 0.9` (Pearson or Spearman), led by `solar_radiation_w_m2` vs `light_intensity_lux` (`r = 0.9895`) and `evapotranspiration_mm` (VIF = 214,030). Nothing was dropped before CV so selection/ablation stays leak-free inside folds.
4. **Spatial metadata is unreliable — no spatial CV.** Every one of the 30 `sensor_node_id` values appears in all 5 `field_zone` values (chi-squared = 140.48, df = 116, `p = 0.0607`). Coordinates are uniformly scattered over a ~267 × 196 km box (mean pairwise bbox IoU = 0.992 across sensors, 0.999 across zones). Spatial `GroupKFold` is disabled (`run_spatial_cv: false`).
5. **Time axis is clean globally, irregular per sensor.** Globally there are 0 missing timestamps, 0 duplicates, and every consecutive gap is exactly 30 minutes. Within a single `sensor_node_id`, however, the mean gap is **14.97 hours** (median 10.5 h, max 134.0 h). Keep that in mind before building per-sensor lags in Step 10.
6. **Diurnal cycle, no monthly drift.** Temperature, humidity, solar radiation, light, evapotranspiration, and leaf wetness show strong 24-hour (lag-48) autocorrelation, while `soil_moisture_pct` and `rainfall_mm` behave like i.i.d. series. Monthly target shares stay flat (Jan–Nov 2024), whereas hourly shares shift strongly (`Heat_Stress` peaks midday, `High_Humidity` at night).
7. **Lead-lag (±6 h window).** Every tested pair peaks at lag `0` (contemporaneous), including `rainfall_mm -> soil_moisture_pct` (`r = +0.168`).

---

## Folder layout

```
Mini-project_Machine_learning/
├── README.md
├── requirements.txt
├── Data/
│   ├── raw/
│   │   └── precision_agriculture_dataset.csv   # unchanged raw copy (gitignored)
│   ├── processed/
│   │   ├── data_clean.csv                      # shared cleaned dataset for Student B & all groups
│   │   ├── data_metadata.csv                   # row_id + spatial cols + removed leakage cols
│   │   ├── dataset_manifest.json               # schema, SHA-256 hashes, seed, versions
│   │   └── spatial_cv_config.json              # run_spatial_cv: false + justification
│   └── splits/                                 # reserved for Student B (Steps 5–7)
├── Source_Code/
│   ├── 01_clean_and_eda.py                 # Phase 1 (Steps 1–9) + EDA/VIF/separability/outliers
│   ├── 02_spatial_checks.py                # Phase 2 Step 2 & Phase 3 Step 8 decision
│   ├── 03_temporal_analysis.py             # Phase 2 Steps 1, 3, and 4
│   ├── build_slides.py                     # generates Presentation/GroupXX_Presentation_Phases1_2.pptx (+ PDF)
│   └── config.py, splits.py, pipeline.py, temporal_features.py, metrics.py, run_experiments.py  # Student B placeholders
├── Results/
│   ├── spatial_group_decision.md           # written justification against spatial GroupKFold
│   ├── Tables/                             # all Phase 1–2 CSV tables
│   └── Figures/                            # all generated plots (.png and .pdf)
├── Report/
│   ├── GroupXX_Report_Phases1_2.tex        # LaTeX source (Phases 1–2)
│   └── GroupXX_Report_Phases1_2.pdf        # compiled report PDF
└── Presentation/
    ├── GroupXX_Presentation_Phases1_2.pptx # editable slides (Phases 1–2)
    └── GroupXX_Presentation_Phases1_2.pdf  # exported PDF slides
```

### Main CSV/JSON outputs

| File | Location | Contents |
|---|---|---|
| `data_clean.csv` | `Data/processed/` | `row_id`, `timestamp`, target, 23 raw predictors (no imputation/scaling/selection) |
| `data_metadata.csv` | `Data/processed/` | `row_id`, 4 spatial cols, 3 removed leakage cols |
| `dataset_manifest.json` | `Data/processed/` | SHA-256 hashes, row/column counts, target, frequency, Python version |
| `spatial_cv_config.json` | `Data/processed/` | Spatial CV gate (`run_spatial_cv: false`) and diagnostics summary |
| `cleaning_decisions.csv` | `Results/Tables/` | Every fixed rule, action, reason, and evidence |
| `data_quality_report.csv` | `Results/Tables/` | Missing counts, unique counts, duplicate checks, bound checks |
| `target_leakage_audit.csv` | `Results/Tables/` | Leakage agreement checks and threshold rule audit |
| `Exploratory_Data.csv` | `Results/Tables/` | Numeric summary stats (min, quartiles, max, mean, std, IQR, skew, kurtosis) |
| `categorical_summary.csv` | `Results/Tables/` | Modalities and value counts for categorical columns |
| `class_distribution.csv` | `Results/Tables/` | Target counts, percentages, and ratio to minority class |
| `outlier_summary.csv` | `Results/Tables/` | IQR, z-score (`|z| > 3`), Isolation Forest, and LOF counts |
| `high_correlations.csv` | `Results/Tables/` | Pairs with `|r| >= 0.7` (Pearson & Spearman, `> 0.9` flag) |
| `vif_summary.csv` | `Results/Tables/` | Variance inflation factors for retained numeric predictors |
| `class_separability.csv` | `Results/Tables/` | One-vs-rest Fisher ratios and silhouette scores (4,000-row sample) |
| `spatial_diagnostics.csv` | `Results/Tables/` | Per-candidate spatial metrics (`sensor_node_id`, `field_zone`) |
| `sensor_zone_cross_tab.csv` | `Results/Tables/` | Observation counts for every sensor × zone pair |
| `sensor_location_detail.csv` | `Results/Tables/` | Lat/lon min, max, std, and km span for each of the 30 sensors |
| `Exploratory_temporal.csv` | `Results/Tables/` | Time-axis checks, ADF, KPSS, Ljung–Box (lag 48), and target autocorrelation |
| `lead_lag_analysis.csv` | `Results/Tables/` | ±6 h cross-correlations with explicit future-lag leakage flags |

---

## Reproduction

Tested with **Python 3.13.2** on Windows (dependencies pinned in `requirements.txt`).

```bash
pip install -r requirements.txt

python Source_Code/01_clean_and_eda.py
python Source_Code/02_spatial_checks.py
python Source_Code/03_temporal_analysis.py
python Source_Code/build_slides.py
```

Compile the LaTeX report (requires MiKTeX / TeX Live):

```bash
cd Report
pdflatex GroupXX_Report_Phases1_2.tex
pdflatex GroupXX_Report_Phases1_2.tex
```

To regenerate `Presentation/GroupXX_Presentation_Phases1_2.pdf`, either export the `.pptx` from PowerPoint/LibreOffice or print the generated HTML slides via headless Chrome/Edge.

---

## Remaining items for Student B (Phases 3–4)

- Shared `config.py` and leak-free preprocessing pipeline (`sklearn` / `imblearn`)
- Phase 3 Steps 5–7: chronological development / 24-hour gap (48 rows) / final test split, Repeated Stratified K-Fold (3 × 10), and `TimeSeriesSplit` (5 folds, gap = 48)
- Phase 4 Steps 10–11: causal temporal features (note the irregular per-sensor gap above), CV experiments, confusion matrices, and leakage-check table
- Merge Phases 3–4 into the final report PDF and presentation deck, and rename `GroupXX_` to the assigned group number before submission
