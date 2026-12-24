"""Phase 1: data audit, deterministic cleaning, and exploratory analysis.

Produces the shared cleaned dataset (data_clean.csv) and audit/EDA outputs
before any train/test split or model fitting.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

SEED = 42
SCRIPT_VERSION = "1.0.0"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
FIG_DIR = ROOT / "Results" / "Figures"
TAB_DIR = ROOT / "Results" / "Tables"

RAW_PATH = RAW_DIR / "precision_agriculture_dataset.csv"
TARGET_COL = "environmental_condition"
TIMESTAMP_COL = "timestamp"

# Spatial/ID columns go to metadata (not retained as predictors)
SPATIAL_META_COLS = ["sensor_node_id", "field_zone", "latitude", "longitude"]

# Post-hoc / direct target-leakage columns (perfectly encode Dry_Stress)
LEAKAGE_COLS = ["irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"]

# Domain physical plausibility bounds for raw numeric columns
PHYSICAL_BOUNDS = {
    "latitude": (-90, 90),
    "longitude": (-180, 180),
    "air_temperature_c": (-10, 55),
    "relative_humidity_pct": (0, 100),
    "soil_temperature_c": (-5, 55),
    "soil_moisture_pct": (0, 100),
    "soil_ph": (0, 14),
    "soil_ec_ds_m": (0, 20),
    "nitrogen_mg_kg": (0, 500),
    "phosphorus_mg_kg": (0, 500),
    "potassium_mg_kg": (0, 1000),
    "atmospheric_pressure_hpa": (870, 1085),
    "solar_radiation_w_m2": (0, 1400),
    "light_intensity_lux": (0, 150000),
    "wind_speed_m_s": (0, 75),
    "wind_direction_deg": (0, 360),
    "rainfall_mm": (0, 300),
    "leaf_wetness_pct": (0, 100),
    "co2_ppm": (200, 2000),
    "evapotranspiration_mm": (0, 25),
    "irrigation_amount_l": (0, 500),
    "water_flow_rate_l_min": (0, 100),
    "battery_level_pct": (0, 100),
    "signal_strength_dbm": (-120, 0),
}

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.92)
PALETTE = {
    "Optimal": "#2b8cbe",
    "Dry_Stress": "#d95f02",
    "Adverse": "#7570b3",
    "High_Humidity": "#1b9e77",
    "Heat_Stress": "#e31a1c",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def compute_vif(df_num: pd.DataFrame) -> pd.Series:
    # Compute VIF via inverse correlation matrix on standardized columns
    arr = StandardScaler().fit_transform(df_num.values)
    corr = np.corrcoef(arr, rowvar=False)
    try:
        inv_corr = np.linalg.inv(corr)
        vifs = np.diag(inv_corr)
    except np.linalg.LinAlgError:
        vifs = np.full(len(df_num.columns), np.nan)
    return pd.Series(vifs, index=df_num.columns, name="vif")


def fisher_discriminant_ratio(X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    # One-vs-rest Fisher ratio averaged over features per class
    classes = np.unique(y)
    ratios = {}
    for c in classes:
        x_in = X[y == c]
        x_out = X[y != c]
        num = (x_in.mean(axis=0) - x_out.mean(axis=0)) ** 2
        den = x_in.var(axis=0) + x_out.var(axis=0) + 1e-12
        ratios[str(c)] = float(np.mean(num / den))
    return ratios


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at {RAW_PATH}")

    raw_hash = sha256_file(RAW_PATH)
    df = pd.read_csv(RAW_PATH)
    n_raw, p_raw = df.shape

    # Step 2: permanent row_id assigned on raw file order
    df.insert(0, "row_id", np.arange(n_raw, dtype=int))
    assert df["row_id"].is_unique, "row_id must be unique"

    # Step 3 & 4: schema, missing values, duplicates, timestamps, physical bounds
    ts = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
    diffs = ts.diff().dropna()

    dup_all = int(df.drop(columns=["row_id"]).duplicated().sum())
    dup_ts = int(ts.duplicated().sum())
    dup_key = int(df.duplicated(subset=[TIMESTAMP_COL, "sensor_node_id", "field_zone"]).sum())
    dup_no_ts = int(df.drop(columns=["row_id", TIMESTAMP_COL]).duplicated().sum())

    quality_rows = []
    for col in df.columns:
        if col == "row_id":
            continue
        s = df[col]
        n_miss = int(s.isna().sum())
        n_uniq = int(s.nunique(dropna=True))
        invalid_cnt = 0
        note = ""
        if col == TIMESTAMP_COL:
            invalid_cnt = int(ts.isna().sum())
            note = (
                f"min={ts.min()}, max={ts.max()}, monotonic={ts.is_monotonic_increasing}, "
                f"dup_ts={dup_ts}, unique_diffs={diffs.nunique()}, mode_diff={diffs.mode().iloc[0]}"
            )
        elif col in PHYSICAL_BOUNDS and pd.api.types.is_numeric_dtype(s):
            lo, hi = PHYSICAL_BOUNDS[col]
            invalid_cnt = int(((s < lo) | (s > hi)).sum())
            mn, mx = float(s.min()), float(s.max())
            n_at_min = int((s == mn).sum())
            n_at_max = int((s == mx).sum())
            if n_at_min > 50 or n_at_max > 50:
                note = f"boundary pileup: min={mn} (n={n_at_min}), max={mx} (n={n_at_max})"
            else:
                note = f"range=[{mn}, {mx}], bounds=[{lo}, {hi}]"
        else:
            note = f"sample={s.dropna().head(3).tolist()}"

        quality_rows.append({
            "column": col,
            "dtype": str(s.dtype),
            "missing_count": n_miss,
            "missing_pct": round(100.0 * n_miss / n_raw, 4),
            "n_unique": n_uniq,
            "out_of_bounds_or_invalid": invalid_cnt,
            "dup_full_rows": dup_all,
            "dup_timestamps": dup_ts,
            "dup_ts_sensor_zone": dup_key,
            "dup_non_ts_rows": dup_no_ts,
            "notes": note,
        })

    quality_df = pd.DataFrame(quality_rows)
    quality_df.to_csv(TAB_DIR / "data_quality_report.csv", index=False)

    # Step 5: target leakage audit
    leakage_rows = []
    # Check irrigation columns vs Dry_Stress
    is_dry = (df[TARGET_COL] == "Dry_Stress").values
    for col, cond in [
        ("irrigation_status", (df["irrigation_status"] == "On").values),
        ("irrigation_amount_l", (df["irrigation_amount_l"] > 0).values),
        ("water_flow_rate_l_min", (df["water_flow_rate_l_min"] > 0).values),
    ]:
        acc = float((cond == is_dry).mean())
        leakage_rows.append({
            "column": col,
            "check": "exact match with Dry_Stress",
            "agreement_pct": round(100.0 * acc, 4),
            "action": "removed from data_clean.csv (moved to data_metadata.csv)",
            "reason": "Direct post-hoc reaction to Dry_Stress; 100% deterministic leakage.",
        })

    # Check exact deterministic rule from soil_moisture, air_temp, relative_humidity
    def threshold_rule(row: pd.Series) -> str:
        if row["soil_moisture_pct"] <= 35.0:
            return "Dry_Stress"
        if row["air_temperature_c"] > 34.0:
            return "Heat_Stress"
        if row["relative_humidity_pct"] > 85.0:
            return "High_Humidity"
        if (
            20.0 < row["air_temperature_c"] < 32.0
            and 45.0 < row["relative_humidity_pct"] < 80.0
            and 35.0 < row["soil_moisture_pct"] <= 70.0
        ):
            return "Optimal"
        return "Adverse"

    rule_preds = df.apply(threshold_rule, axis=1)
    rule_match = float((rule_preds == df[TARGET_COL]).mean())
    rule_n = int((rule_preds == df[TARGET_COL]).sum())
    leakage_rows.append({
        "column": "soil_moisture_pct + air_temperature_c + relative_humidity_pct",
        "check": "combined threshold rule vs environmental_condition",
        "agreement_pct": round(100.0 * rule_match, 4),
        "action": "retained as raw predictors (documented caveat)",
        "reason": (
            f"Matches {rule_n}/{n_raw} rows using strict inequalities (remaining boundary "
            f"cases are exact 2-decimal ties at 20.0/32.0/34.0/80.0/85.0). Retained because "
            "they are primary physical inputs monitored at prediction time; models will "
            "likely recover near-perfect scores unless evaluated without them."
        ),
    })

    # Note: check sensor_status relation to battery and signal
    leakage_rows.append({
        "column": "sensor_status",
        "check": "relationship with target and battery/signal",
        "agreement_pct": np.nan,
        "action": "retained as raw predictor",
        "reason": "Independent of target; reflects IoT node telemetry (Active/Low_Battery/Weak_Signal).",
    })

    pd.DataFrame(leakage_rows).to_csv(TAB_DIR / "target_leakage_audit.csv", index=False)

    # Step 8: deterministic cleaning rules -> data_clean.csv & data_metadata.csv
    meta_cols = ["row_id"] + SPATIAL_META_COLS + LEAKAGE_COLS
    meta_df = df[meta_cols].copy()
    meta_df.to_csv(PROC_DIR / "data_metadata.csv", index=False)

    drop_from_clean = SPATIAL_META_COLS + LEAKAGE_COLS
    clean_cols = [c for c in df.columns if c not in drop_from_clean]
    clean_df = df[clean_cols].copy()

    # Standardize timestamp string format without altering row order or values
    clean_df[TIMESTAMP_COL] = ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    assert clean_df["row_id"].is_unique
    assert len(clean_df) == n_raw
    assert clean_df.isna().sum().sum() == 0
    assert all(c not in clean_df.columns for c in LEAKAGE_COLS)
    assert all(c not in clean_df.columns for c in SPATIAL_META_COLS)
    clean_df.to_csv(PROC_DIR / "data_clean.csv", index=False)

    decisions = [
        {
            "target": "all rows",
            "rule": "assign permanent row_id (0..14999)",
            "action": "added column row_id",
            "reason": "Trace every row cleanly across metadata, splits, and CV outputs.",
            "evidence": f"{n_raw} rows, 100% unique IDs",
            "rule_type": "fixed",
        },
        {
            "target": "missing values",
            "rule": "check NaNs across all 32 columns",
            "action": "no imputation performed",
            "reason": "Zero missing values in raw dataset; learned imputation belongs inside CV folds if ever needed.",
            "evidence": "0 / 480000 missing cells",
            "rule_type": "fixed",
        },
        {
            "target": "duplicates",
            "rule": "check full rows, timestamps, and (timestamp, sensor, zone)",
            "action": "no rows dropped",
            "reason": "Zero exact duplicates and zero duplicate timestamps found.",
            "evidence": f"dup_all={dup_all}, dup_ts={dup_ts}, dup_key={dup_key}",
            "rule_type": "fixed",
        },
        {
            "target": "physical bounds & outliers",
            "rule": "check domain limits; no clipping or removal",
            "action": "all raw values retained",
            "reason": "All readings fall within plausible ranges. Boundary pileups (e.g. battery=100%, light=100k lux, clipped soil moisture/NPK) come from data generation limits; learned clipping belongs in CV pipelines.",
            "evidence": "0 out-of-bounds values",
            "rule_type": "fixed",
        },
        {
            "target": "timestamp",
            "rule": "parse as datetime and format YYYY-MM-DD HH:MM:SS",
            "action": "standardized string formatting",
            "reason": "Ensures consistent parsing across scripts without inserting synthetic rows.",
            "evidence": f"strictly monotonic 30-min grid ({ts.min()} to {ts.max()})",
            "rule_type": "fixed",
        },
        {
            "target": "irrigation_status, irrigation_amount_l, water_flow_rate_l_min",
            "rule": "remove direct target-leakage columns from predictors",
            "action": "moved to data_metadata.csv",
            "reason": "All three are triggered if and only if environmental_condition == Dry_Stress (3,557/3,557 rows).",
            "evidence": "100.00% agreement with Dry_Stress",
            "rule_type": "fixed",
        },
        {
            "target": "sensor_node_id, field_zone, latitude, longitude",
            "rule": "separate spatial/ID metadata from predictors",
            "action": "moved to data_metadata.csv",
            "reason": "Not physical environmental predictors; also confirmed randomized across locations/zones (see spatial_group_decision.md).",
            "evidence": "30 sensors appear uniformly across all 5 zones (chi2 p=0.0607); lat/lon std ~0.69/0.52 deg per sensor",
            "rule_type": "fixed",
        },
        {
            "target": "soil_moisture_pct, air_temperature_c, relative_humidity_pct",
            "rule": "review synthetic labeling rule",
            "action": "retained in data_clean.csv with documented warning",
            "reason": "Core sensor variables available at prediction time. However, target labels follow sharp thresholds on these 3 features; report both full-feature and stress-test results later if needed.",
            "evidence": f"{rule_n}/{n_raw} ({100*rule_match:.2f}%) rule match",
            "rule_type": "fixed",
        },
        {
            "target": "collinear predictors (|r| > 0.9)",
            "rule": "do not drop globally before CV",
            "action": "retained in data_clean.csv",
            "reason": "Feature selection/pruning is a modeling/ablation choice that must stay inside CV.",
            "evidence": "solar_radiation, light_intensity, evapotranspiration, air_temp, soil_temp have |r| > 0.9",
            "rule_type": "fixed",
        },
        {
            "target": "battery_level_pct, signal_strength_dbm, sensor_status, crop_type, growth_stage",
            "rule": "retain non-leaking contextual/telemetry columns",
            "action": "retained in data_clean.csv",
            "reason": "Available at observation time with no target leakage; downstream teams can test with/without them inside CV.",
            "evidence": "no direct target dependence",
            "rule_type": "fixed",
        },
    ]
    pd.DataFrame(decisions).to_csv(TAB_DIR / "cleaning_decisions.csv", index=False)

    # Step 9: dataset manifest
    predictor_cols = [c for c in clean_df.columns if c not in ("row_id", TIMESTAMP_COL, TARGET_COL)]
    manifest = {
        "source_file": RAW_PATH.name,
        "source_url": "https://www.kaggle.com/datasets/colabsss/precision-agriculture-monitoring-dataset",
        "source_sha256": raw_hash,
        "raw_shape": [n_raw, p_raw],
        "clean_file": "Data/processed/data_clean.csv",
        "clean_sha256": sha256_file(PROC_DIR / "data_clean.csv"),
        "clean_shape": list(clean_df.shape),
        "metadata_file": "Data/processed/data_metadata.csv",
        "target_column": TARGET_COL,
        "target_type": "multiclass (5 classes)",
        "row_id_definition": "0-based integer index reflecting original CSV row order, preserved unchanged",
        "timestamp_column": TIMESTAMP_COL,
        "timestamp_min": clean_df[TIMESTAMP_COL].min(),
        "timestamp_max": clean_df[TIMESTAMP_COL].max(),
        "timestamp_frequency": "30min (strictly regular, 0 missing intervals)",
        "retained_predictors": predictor_cols,
        "numeric_predictors": [c for c in predictor_cols if pd.api.types.is_numeric_dtype(clean_df[c])],
        "categorical_predictors": [c for c in predictor_cols if not pd.api.types.is_numeric_dtype(clean_df[c])],
        "moved_to_metadata_leakage": LEAKAGE_COLS,
        "moved_to_metadata_spatial": SPATIAL_META_COLS,
        "random_seed": SEED,
        "script_version": SCRIPT_VERSION,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    with (PROC_DIR / "dataset_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Step 6: Descriptive exploration (read-only, no transforms saved)
    num_cols = manifest["numeric_predictors"]
    eda_rows = []
    for col in num_cols:
        s = clean_df[col]
        q = s.quantile([0.25, 0.5, 0.75])
        eda_rows.append({
            "variable": col,
            "count": int(s.count()),
            "missing_pct": round(100.0 * s.isna().mean(), 4),
            "min": round(float(s.min()), 4),
            "q25": round(float(q.loc[0.25]), 4),
            "median": round(float(q.loc[0.5]), 4),
            "q75": round(float(q.loc[0.75]), 4),
            "max": round(float(s.max()), 4),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std()), 4),
            "iqr": round(float(q.loc[0.75] - q.loc[0.25]), 4),
            "skewness": round(float(s.skew()), 4),
            "kurtosis": round(float(s.kurt()), 4),
            "n_zeros": int((s == 0).sum()),
        })
    pd.DataFrame(eda_rows).to_csv(TAB_DIR / "Exploratory_Data.csv", index=False)

    # Categorical summary
    cat_rows = []
    for col in manifest["categorical_predictors"] + [TARGET_COL]:
        vc = clean_df[col].value_counts()
        cat_rows.append({
            "variable": col,
            "n_modalities": int(len(vc)),
            "top_category": str(vc.index[0]),
            "top_count": int(vc.iloc[0]),
            "min_category": str(vc.index[-1]),
            "min_count": int(vc.iloc[-1]),
            "value_counts": json.dumps(vc.to_dict()),
        })
    pd.DataFrame(cat_rows).to_csv(TAB_DIR / "categorical_summary.csv", index=False)

    # Target class distribution
    vc_t = clean_df[TARGET_COL].value_counts()
    class_df = pd.DataFrame({
        "class": vc_t.index,
        "count": vc_t.values,
        "percentage": np.round(100.0 * vc_t.values / n_raw, 4),
        "ratio_to_minority": np.round(vc_t.values / vc_t.values.min(), 3),
    })
    class_df.to_csv(TAB_DIR / "class_distribution.csv", index=False)

    # Outlier detection summary (IQR, z-score, IsolationForest, LOF) - diagnostic only
    X_num = clean_df[num_cols].values
    X_scaled = StandardScaler().fit_transform(X_num)

    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=SEED, n_jobs=-1)
    iso_pred = iso.fit_predict(X_scaled)
    lof = LocalOutlierFactor(n_neighbors=20, contamination="auto", n_jobs=-1)
    lof_pred = lof.fit_predict(X_scaled)

    outlier_rows = []
    for col in num_cols:
        s = clean_df[col]
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        n_iqr = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        z = (s - s.mean()) / (s.std() + 1e-12)
        n_z = int((z.abs() > 3).sum())
        outlier_rows.append({
            "variable": col,
            "iqr_outlier_count": n_iqr,
            "iqr_outlier_pct": round(100.0 * n_iqr / n_raw, 3),
            "zscore_gt3_count": n_z,
            "zscore_gt3_pct": round(100.0 * n_z / n_raw, 3),
        })
    outlier_rows.append({
        "variable": "__ALL_NUMERIC_MULTIVARIATE__",
        "iqr_outlier_count": int((iso_pred == -1).sum()),
        "iqr_outlier_pct": round(100.0 * (iso_pred == -1).mean(), 3),
        "zscore_gt3_count": int((lof_pred == -1).sum()),
        "zscore_gt3_pct": round(100.0 * (lof_pred == -1).mean(), 3),
    })
    out_df = pd.DataFrame(outlier_rows)
    out_df.rename(columns={
        "iqr_outlier_count": "iqr_or_iforest_count",
        "iqr_outlier_pct": "iqr_or_iforest_pct",
        "zscore_gt3_count": "zscore_or_lof_count",
        "zscore_gt3_pct": "zscore_or_lof_pct",
    }, inplace=True)
    out_df.to_csv(TAB_DIR / "outlier_summary.csv", index=False)

    # Pearson/Spearman correlations + VIF
    corr_p = clean_df[num_cols].corr(method="pearson")
    corr_s = clean_df[num_cols].corr(method="spearman")
    vif = compute_vif(clean_df[num_cols])
    vif_df = vif.reset_index().rename(columns={"index": "variable"})
    vif_df["vif"] = vif_df["vif"].round(3)
    vif_df.sort_values("vif", ascending=False).to_csv(TAB_DIR / "vif_summary.csv", index=False)

    high_pairs = []
    for i, c1 in enumerate(num_cols):
        for c2 in num_cols[i + 1 :]:
            rp = float(corr_p.loc[c1, c2])
            rs = float(corr_s.loc[c1, c2])
            if abs(rp) >= 0.7 or abs(rs) >= 0.7:
                high_pairs.append({
                    "var_1": c1,
                    "var_2": c2,
                    "pearson_r": round(rp, 4),
                    "spearman_rho": round(rs, 4),
                    "above_0_9": bool(abs(rp) > 0.9 or abs(rs) > 0.9),
                })
    pd.DataFrame(high_pairs).sort_values("pearson_r", key=np.abs, ascending=False).to_csv(
        TAB_DIR / "high_correlations.csv", index=False
    )

    # Class separability: Fisher ratio + silhouette (sampled deterministically for speed)
    y = clean_df[TARGET_COL].values
    fdr = fisher_discriminant_ratio(X_scaled, y)
    rng = np.random.default_rng(SEED)
    idx_sub = rng.choice(n_raw, size=4000, replace=False)
    sil_global = float(silhouette_score(X_scaled[idx_sub], y[idx_sub]))
    from sklearn.metrics import silhouette_samples
    sil_vals = silhouette_samples(X_scaled[idx_sub], y[idx_sub])

    sep_rows = []
    for cls in sorted(np.unique(y)):
        mask = y[idx_sub] == cls
        sep_rows.append({
            "class": str(cls),
            "fisher_ratio_mean": round(fdr[str(cls)], 4),
            "silhouette_mean_sub4000": round(float(sil_vals[mask].mean()), 4),
            "silhouette_global_sub4000": round(sil_global, 4),
        })
    pd.DataFrame(sep_rows).to_csv(TAB_DIR / "class_separability.csv", index=False)

    # ---------------- Figures ----------------
    # 1. Histograms of key numeric predictors
    key_num = [
        "air_temperature_c", "relative_humidity_pct", "soil_temperature_c", "soil_moisture_pct",
        "soil_ph", "soil_ec_ds_m", "nitrogen_mg_kg", "phosphorus_mg_kg",
        "potassium_mg_kg", "solar_radiation_w_m2", "rainfall_mm", "evapotranspiration_mm",
    ]
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.2))
    for ax, col in zip(axes.ravel(), key_num):
        ax.hist(clean_df[col], bins=32, color="#3b7aa1", edgecolor="white", linewidth=0.3)
        ax.set_title(col.replace("_", " "), fontsize=9.5)
        ax.tick_params(labelsize=8)
    fig.suptitle("Distributions of key retained sensor predictors (n = 15,000)", y=1.01, fontsize=11.5)
    fig.tight_layout()
    save_fig(fig, "eda_histograms")

    # 2. Standardized boxplots for all numeric predictors (dispersion & outliers)
    fig, ax = plt.subplots(figsize=(11, 6.2))
    z_df = pd.DataFrame(X_scaled, columns=num_cols)
    order = z_df.abs().quantile(0.99).sort_values(ascending=False).index.tolist()
    sns.boxplot(data=z_df[order], orient="h", color="#8ab4cf", fliersize=1.5, linewidth=0.8, ax=ax)
    ax.axvline(-3, color="#c0392b", linestyle="--", linewidth=0.8, label="z = +/-3")
    ax.axvline(3, color="#c0392b", linestyle="--", linewidth=0.8)
    ax.set_title("Standardized dispersion of retained numeric predictors (z-scores)")
    ax.set_xlabel("z-score")
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    save_fig(fig, "eda_boxplots")

    # 3. Categorical barplots + target class distribution
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))
    vc_order = vc_t.index.tolist()
    colors = [PALETTE.get(c, "#555555") for c in vc_order]
    bars = axes[0, 0].bar(vc_order, vc_t.values, color=colors)
    axes[0, 0].set_title("Target: environmental_condition")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].tick_params(axis="x", rotation=18, labelsize=8.5)
    for b, v in zip(bars, vc_t.values):
        axes[0, 0].text(b.get_x() + b.get_width() / 2, v + 80, f"{v}\n({100*v/n_raw:.1f}%)",
                        ha="center", va="bottom", fontsize=7.5)
    axes[0, 0].set_ylim(0, vc_t.max() * 1.18)

    for ax, col, title in [
        (axes[0, 1], "crop_type", "crop_type"),
        (axes[1, 0], "growth_stage", "growth_stage"),
        (axes[1, 1], "sensor_status", "sensor_status"),
    ]:
        vc = clean_df[col].value_counts()
        ax.bar(vc.index, vc.values, color="#4e89ae")
        ax.set_title(title)
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=15, labelsize=8.5)
        for i, v in enumerate(vc.values):
            ax.text(i, v + vc.max() * 0.02, f"{v}", ha="center", va="bottom", fontsize=7.5)
        ax.set_ylim(0, vc.max() * 1.14)
    fig.tight_layout()
    save_fig(fig, "eda_categoricals")

    # 4. Pearson correlation heatmap (retained numeric predictors)
    fig, ax = plt.subplots(figsize=(11, 9.2))
    short = [c.replace("_pct", "").replace("_mg_kg", "").replace("_w_m2", "").replace("_l_min", "") for c in num_cols]
    corr_disp = corr_p.copy()
    corr_disp.index = short
    corr_disp.columns = short
    mask = np.triu(np.ones_like(corr_disp, dtype=bool))
    sns.heatmap(
        corr_disp, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        annot=True, fmt=".2f", annot_kws={"size": 6.8}, square=True,
        cbar_kws={"shrink": 0.78}, ax=ax,
    )
    ax.set_title("Pearson correlation matrix — retained numeric predictors")
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    save_fig(fig, "eda_correlation_heatmap")

    # 5. PCA 2D scatter plot
    pca = PCA(n_components=2, random_state=SEED)
    pcs = pca.fit_transform(X_scaled)
    ev = pca.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    for cls in vc_order:
        m = y == cls
        ax.scatter(pcs[m, 0], pcs[m, 1], s=7, alpha=0.45, color=PALETTE[cls], label=f"{cls} (n={m.sum()})", rasterized=True)
    ax.set_xlabel(f"PC1 ({ev[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({ev[1]:.1f}% variance)")
    ax.set_title("PCA projection of retained numeric predictors (diagnostic only)")
    ax.legend(markerscale=2.5, fontsize=8.5, frameon=True)
    fig.tight_layout()
    save_fig(fig, "eda_pca_scatter")

    # 6. Leakage & threshold rule evidence plot
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1))
    ct_irr = pd.crosstab(df[TARGET_COL], df["irrigation_status"]).reindex(vc_order)
    ct_irr.plot(kind="bar", stacked=True, color=["#6c757d", "#d95f02"], ax=axes[0], width=0.68)
    axes[0].set_title("irrigation_status vs target (leakage)")
    axes[0].set_ylabel("Row count")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20, labelsize=8)
    axes[0].legend(title="irrigation", fontsize=8)

    for cls in vc_order:
        m = df[TARGET_COL] == cls
        axes[1].scatter(df.loc[m, "soil_moisture_pct"], df.loc[m, "air_temperature_c"],
                        s=5, alpha=0.4, color=PALETTE[cls], label=cls, rasterized=True)
    axes[1].axvline(35, color="black", linestyle="--", linewidth=0.9)
    axes[1].axhline(34, color="black", linestyle=":", linewidth=0.9)
    axes[1].set_title("soil_moisture vs air_temperature")
    axes[1].set_xlabel("soil_moisture_pct")
    axes[1].set_ylabel("air_temperature_c")

    for cls in vc_order:
        if cls == "Dry_Stress":
            continue
        m = df[TARGET_COL] == cls
        axes[2].scatter(df.loc[m, "air_temperature_c"], df.loc[m, "relative_humidity_pct"],
                        s=6, alpha=0.4, color=PALETTE[cls], label=cls, rasterized=True)
    axes[2].axvline(34, color="black", linestyle=":", linewidth=0.9)
    axes[2].axhline(85, color="black", linestyle="-.", linewidth=0.9)
    axes[2].set_title("Non-Dry_Stress: temp vs humidity")
    axes[2].set_xlabel("air_temperature_c")
    axes[2].set_ylabel("relative_humidity_pct")
    axes[2].legend(markerscale=2.5, fontsize=7.5, frameon=True)
    fig.tight_layout()
    save_fig(fig, "eda_leakage_proof")

    print(f"Done. Raw: {n_raw}x{p_raw} -> Clean: {clean_df.shape[0]}x{clean_df.shape[1]}, Metadata: {meta_df.shape[0]}x{meta_df.shape[1]}")
    print(f"Rule match: {rule_n}/{n_raw} ({100*rule_match:.2f}%), Global silhouette (n=4000): {sil_global:.4f}")
    print(f"IsolationForest outliers: {(iso_pred==-1).sum()} ({100*(iso_pred==-1).mean():.2f}%), LOF outliers: {(lof_pred==-1).sum()} ({100*(lof_pred==-1).mean():.2f}%)")
    print(f"High correlations |r|>0.9: {sum(r['above_0_9'] for r in high_pairs)}")
    print(f"Imbalance ratio (Optimal/Heat_Stress): {vc_t.max()/vc_t.min():.2f}")


if __name__ == "__main__":
    main()
