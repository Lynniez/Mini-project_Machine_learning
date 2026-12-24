"""Phase 2 Step 2 & Phase 3 Step 8: sensor/zone spatial group diagnostics.

Checks whether sensor_node_id or field_zone define stable, separated physical
locations suitable for Spatial GroupKFold.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data" / "processed"
FIG_DIR = ROOT / "Results" / "Figures"
TAB_DIR = ROOT / "Results" / "Tables"
RES_DIR = ROOT / "Results"

CLEAN_PATH = DATA_DIR / "data_clean.csv"
META_PATH = DATA_DIR / "data_metadata.csv"

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.92)


def approx_km_span(lat_min: float, lat_max: float, lon_min: float, lon_max: float) -> tuple[float, float]:
    mean_lat_rad = np.radians(0.5 * (lat_min + lat_max))
    km_ns = (lat_max - lat_min) * 111.32
    km_ew = (lon_max - lon_min) * 111.32 * np.cos(mean_lat_rad)
    return float(km_ns), float(km_ew)


def bbox_overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    # IoU of two (lat_min, lat_max, lon_min, lon_max) rectangles
    lat_lo = max(a[0], b[0])
    lat_hi = min(a[1], b[1])
    lon_lo = max(a[2], b[2])
    lon_hi = min(a[3], b[3])
    if lat_hi <= lat_lo or lon_hi <= lon_lo:
        return 0.0
    inter = (lat_hi - lat_lo) * (lon_hi - lon_lo)
    area_a = (a[1] - a[0]) * (a[3] - a[2])
    area_b = (b[1] - b[0]) * (b[3] - b[2])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    clean_df = pd.read_csv(CLEAN_PATH, usecols=["row_id", "timestamp"])
    meta_df = pd.read_csv(META_PATH, usecols=["row_id", "sensor_node_id", "field_zone", "latitude", "longitude"])
    df = clean_df.merge(meta_df, on="row_id", how="inner")
    df["ts"] = pd.to_datetime(df["timestamp"])

    n_sensors = int(df["sensor_node_id"].nunique())
    n_zones = int(df["field_zone"].nunique())

    # Cross-tab: sensor x zone
    ct = pd.crosstab(df["sensor_node_id"], df["field_zone"])
    ct.to_csv(TAB_DIR / "sensor_zone_cross_tab.csv")
    chi2, p_val, dof, _ = chi2_contingency(ct)
    zones_per_sensor = (ct > 0).sum(axis=1)
    sensors_per_zone = (ct > 0).sum(axis=0)

    # Global coordinate bounds
    g_lat_min, g_lat_max = float(df["latitude"].min()), float(df["latitude"].max())
    g_lon_min, g_lon_max = float(df["longitude"].min()), float(df["longitude"].max())
    g_km_ns, g_km_ew = approx_km_span(g_lat_min, g_lat_max, g_lon_min, g_lon_max)

    # Per-sensor and per-zone diagnostics
    diag_rows = []
    for col, label in [("sensor_node_id", "sensor_node_id"), ("field_zone", "field_zone")]:
        grp = df.groupby(col)
        counts = grp.size()
        lat_std = grp["latitude"].std()
        lon_std = grp["longitude"].std()
        lat_span = grp["latitude"].max() - grp["latitude"].min()
        lon_span = grp["longitude"].max() - grp["longitude"].min()

        # Pairwise bounding-box IoU
        boxes = {
            k: (float(g["latitude"].min()), float(g["latitude"].max()),
                float(g["longitude"].min()), float(g["longitude"].max()))
            for k, g in grp
        }
        keys = sorted(boxes.keys())
        ious = [bbox_overlap_ratio(boxes[keys[i]], boxes[keys[j]])
                for i in range(len(keys)) for j in range(i + 1, len(keys))]

        if col == "sensor_node_id":
            n_other_min, n_other_max = int(zones_per_sensor.min()), int(zones_per_sensor.max())
            other_note = f"{n_other_min}-{n_other_max} zones per sensor (all 30 in all 5 zones)"
        else:
            n_other_min, n_other_max = int(sensors_per_zone.min()), int(sensors_per_zone.max())
            other_note = f"{n_other_min}-{n_other_max} sensors per zone (all 30 in every zone)"

        ns_med, ew_med = approx_km_span(0, float(lat_span.median()), 0, float(lon_span.median()))
        # Correct ew using global mean latitude
        ew_med = float(lon_span.median()) * 111.32 * np.cos(np.radians(float(df["latitude"].mean())))

        diag_rows.append({
            "candidate_group": label,
            "n_groups": int(len(counts)),
            "obs_per_group_min": int(counts.min()),
            "obs_per_group_median": float(counts.median()),
            "obs_per_group_max": int(counts.max()),
            "lat_std_mean_deg": round(float(lat_std.mean()), 4),
            "lon_std_mean_deg": round(float(lon_std.mean()), 4),
            "median_span_ns_km": round(ns_med, 1),
            "median_span_ew_km": round(ew_med, 1),
            "pairwise_bbox_iou_mean": round(float(np.mean(ious)), 4),
            "pairwise_bbox_iou_min": round(float(np.min(ious)), 4),
            "cross_mapping": other_note,
            "stable_physical_location": False,
            "valid_for_spatial_groupkfold": False,
        })

    # Per-sensor detailed rows (useful for inspection in appendix/tables)
    sensor_detail = []
    for sid, g in df.groupby("sensor_node_id"):
        ns, ew = approx_km_span(
            float(g["latitude"].min()), float(g["latitude"].max()),
            float(g["longitude"].min()), float(g["longitude"].max()),
        )
        sensor_detail.append({
            "sensor_node_id": sid,
            "n_obs": int(len(g)),
            "n_zones": int(g["field_zone"].nunique()),
            "lat_min": round(float(g["latitude"].min()), 4),
            "lat_max": round(float(g["latitude"].max()), 4),
            "lat_std": round(float(g["latitude"].std()), 4),
            "lon_min": round(float(g["longitude"].min()), 4),
            "lon_max": round(float(g["longitude"].max()), 4),
            "lon_std": round(float(g["longitude"].std()), 4),
            "approx_ns_km": round(ns, 1),
            "approx_ew_km": round(ew, 1),
        })
    pd.DataFrame(sensor_detail).to_csv(TAB_DIR / "sensor_location_detail.csv", index=False)

    diag_df = pd.DataFrame(diag_rows)
    diag_df.to_csv(TAB_DIR / "spatial_diagnostics.csv", index=False)

    # Per-sensor time gap check
    s_gaps = (
        df.sort_values(["sensor_node_id", "ts"])
        .groupby("sensor_node_id")["ts"]
        .diff()
        .dropna()
        .dt.total_seconds() / 3600.0
    )

    # Spatial CV config (explicitly disabled — no fake groups)
    spatial_cfg = {
        "run_spatial_cv": False,
        "candidates_tested": ["sensor_node_id", "field_zone"],
        "sensor_node_id_valid": False,
        "field_zone_valid": False,
        "chi2_sensor_vs_zone": round(float(chi2), 3),
        "chi2_dof": int(dof),
        "chi2_pvalue": round(float(p_val), 4),
        "global_lat_range": [round(g_lat_min, 4), round(g_lat_max, 4)],
        "global_lon_range": [round(g_lon_min, 4), round(g_lon_max, 4)],
        "global_span_km": [round(g_km_ns, 1), round(g_km_ew, 1)],
        "uniform_theoretical_lat_std": round((g_lat_max - g_lat_min) / np.sqrt(12), 4),
        "uniform_theoretical_lon_std": round((g_lon_max - g_lon_min) / np.sqrt(12), 4),
        "per_sensor_gap_hours_mean": round(float(s_gaps.mean()), 2),
        "per_sensor_gap_hours_median": round(float(s_gaps.median()), 2),
        "per_sensor_gap_hours_max": round(float(s_gaps.max()), 2),
        "reason": (
            "Neither sensor_node_id nor field_zone maps to stable, non-overlapping physical "
            "locations. All 30 sensors appear in all 5 zones (chi2 p=0.0607) and span virtually "
            "the entire ~267 km x 196 km bounding box with uniform lat/lon variance."
        ),
        "dataset_version": "data_clean.csv v1.0.0",
    }
    with (DATA_DIR / "spatial_cv_config.json").open("w", encoding="utf-8") as f:
        json.dump(spatial_cfg, f, indent=2)

    # Decision markdown (Phase 2 Step 2 & Phase 3 Step 8)
    s_row = diag_rows[0]
    z_row = diag_rows[1]
    decision_md = f"""# Spatial GroupKFold Decision

**Decision: DO NOT run Spatial GroupKFold** (neither by `sensor_node_id` nor by `field_zone`).

Per the project protocol, spatial cross-validation is only run when group identifiers correspond to stable, distinct physical locations. Diagnostics on `precision_agriculture_dataset.csv` (n = {len(df):,}) show that both candidate columns are randomly assigned rather than tied to real geography.

## Summary of checks

| Candidate | Groups | Obs / group (min-med-max) | Mean lat / lon std (deg) | Median span (km) | Mean pairwise bbox IoU | Cross-mapping | Valid? |
|---|---:|---|---:|---:|---:|---|---|
| `sensor_node_id` | {s_row['n_groups']} | {s_row['obs_per_group_min']} / {s_row['obs_per_group_median']:.0f} / {s_row['obs_per_group_max']} | {s_row['lat_std_mean_deg']:.4f} / {s_row['lon_std_mean_deg']:.4f} | {s_row['median_span_ns_km']:.1f} x {s_row['median_span_ew_km']:.1f} | {s_row['pairwise_bbox_iou_mean']:.3f} | {s_row['cross_mapping']} | **No** |
| `field_zone` | {z_row['n_groups']} | {z_row['obs_per_group_min']} / {z_row['obs_per_group_median']:.0f} / {z_row['obs_per_group_max']} | {z_row['lat_std_mean_deg']:.4f} / {z_row['lon_std_mean_deg']:.4f} | {z_row['median_span_ns_km']:.1f} x {z_row['median_span_ew_km']:.1f} | {z_row['pairwise_bbox_iou_mean']:.3f} | {z_row['cross_mapping']} | **No** |

## Evidence

1. **Sensor-to-zone mapping is indistinguishable from uniform random assignment.**
   Every sensor (`SN_001`–`SN_030`) appears in every zone (`Zone_A`–`Zone_E`), with counts close to the expected 100 rows per cell (`15,000 / 30 / 5`). A chi-squared independence test gives $\\chi^2 = {chi2:.2f}$, df = {dof}, $p = {p_val:.4f}$.
2. **Coordinates are not fixed per sensor or per zone.**
   Global latitude runs from {g_lat_min:.4f} to {g_lat_max:.4f} (~{g_km_ns:.0f} km N-S) and longitude from {g_lon_min:.4f} to {g_lon_max:.4f} (~{g_km_ew:.0f} km E-W). A uniform distribution on those exact intervals has standard deviations {spatial_cfg['uniform_theoretical_lat_std']:.4f}° (lat) and {spatial_cfg['uniform_theoretical_lon_std']:.4f}° (lon). Each individual sensor has a mean std of {s_row['lat_std_mean_deg']:.4f}° (lat) and {s_row['lon_std_mean_deg']:.4f}° (lon) — essentially identical to pure uniform sampling. There are {df['latitude'].nunique():,} unique latitudes and {df['longitude'].nunique():,} unique longitudes out of {len(df):,} rows.
3. **Complete geographic overlap.**
   Pairwise bounding-box IoU averages {s_row['pairwise_bbox_iou_mean']:.3f} across sensors and {z_row['pairwise_bbox_iou_mean']:.3f} across zones. Zone A through Zone E occupy the exact same ~52,000 km² rectangle.
4. **Effect on per-sensor timestamps (note for Step 10).**
   Because a different `sensor_node_id` is assigned randomly at each 30-minute step, the gap between consecutive rows of the same sensor averages **{s_gaps.mean():.2f} hours** (median {s_gaps.median():.2f} h, max {s_gaps.max():.1f} h). Computing lag-1/lag-2 within a sensor therefore mixes very different elapsed times.

## Consequence for Part 1

- **Student A & B:** Do **not** fabricate spatial groups or report `GroupKFold` scores as "unseen-location generalization." Files `splits_spatial.csv` and `splits_spatial.json` are intentionally omitted; `Data/processed/spatial_cv_config.json` records `run_spatial_cv: false`.
- **Report limitation:** Document that spatial/out-of-group validation was excluded because `sensor_node_id`, `field_zone`, and GPS coordinates carry no stable spatial structure in this dataset.
- **Validation used instead:** Stratified K-Fold (exchangeable baseline) and chronological `TimeSeriesSplit` (valid given the regular 30-minute global timestamp grid).

See `Results/Tables/spatial_diagnostics.csv`, `Results/Tables/sensor_zone_cross_tab.csv`, `Results/Tables/sensor_location_detail.csv`, and `Results/Figures/spatial_diagnostics.png`.
"""
    (RES_DIR / "spatial_group_decision.md").write_text(decision_md, encoding="utf-8")

    # ---------------- Figure ----------------
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))

    # Panel 1: lat/lon by zone (subsampled slightly for clarity)
    sub = df.sample(n=3500, random_state=42)
    zone_colors = dict(zip(sorted(df["field_zone"].unique()), sns.color_palette("tab10", n_zones)))
    for z in sorted(zone_colors):
        m = sub["field_zone"] == z
        axes[0].scatter(sub.loc[m, "longitude"], sub.loc[m, "latitude"], s=7, alpha=0.55,
                        color=zone_colors[z], label=z, rasterized=True)
    axes[0].set_title("GPS coordinates by field_zone (n=3,500 sample)")
    axes[0].set_xlabel("Longitude (deg)")
    axes[0].set_ylabel("Latitude (deg)")
    axes[0].legend(markerscale=2, fontsize=7.5, loc="upper right", frameon=True)

    # Panel 2: single sensor (SN_001) jumping across the entire grid
    s1 = df[df["sensor_node_id"] == "SN_001"].sort_values("ts").head(60)
    axes[1].plot(s1["longitude"], s1["latitude"], color="#999999", linewidth=0.6, alpha=0.7)
    sc = axes[1].scatter(s1["longitude"], s1["latitude"], c=np.arange(len(s1)), cmap="viridis", s=18, zorder=3)
    axes[1].set_title("First 60 readings of SN_001 (jumps across map)")
    axes[1].set_xlabel("Longitude (deg)")
    axes[1].set_ylabel("Latitude (deg)")
    cbar = fig.colorbar(sc, ax=axes[1], shrink=0.8)
    cbar.set_label("Reading order", fontsize=8)

    # Panel 3: sensor x zone heatmap
    sns.heatmap(ct, cmap="Blues", cbar_kws={"label": "Row count", "shrink": 0.8}, ax=axes[2])
    axes[2].set_title(f"sensor_node_id x field_zone ($\\chi^2$={chi2:.1f}, p={p_val:.3f})")
    axes[2].set_xlabel("field_zone")
    axes[2].set_ylabel("sensor_node_id")
    axes[2].tick_params(axis="y", labelsize=6.5)
    axes[2].tick_params(axis="x", rotation=20, labelsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "spatial_diagnostics.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / "spatial_diagnostics.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"Done. Spatial valid: False | chi2={chi2:.2f}, dof={dof}, p={p_val:.4f}")
    print(f"Per-sensor gap (h): mean={s_gaps.mean():.2f}, median={s_gaps.median():.2f}, max={s_gaps.max():.1f}")


if __name__ == "__main__":
    main()
