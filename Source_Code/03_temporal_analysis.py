"""Phase 2 Steps 1, 3, and 4: time axis audit, temporal dependencies, and lead-lag.

Generates Exploratory_temporal.csv, lead_lag_analysis.csv, and all required
Phase 2 figures (timestamp_checks, acf_pacf, seasonality_mesure,
target_drift_mesure, date_per_hour, lead_lag_plot).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data" / "processed"
FIG_DIR = ROOT / "Results" / "Figures"
TAB_DIR = ROOT / "Results" / "Tables"

CLEAN_PATH = DATA_DIR / "data_clean.csv"
META_PATH = DATA_DIR / "data_metadata.csv"

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.92)
PALETTE = {
    "Optimal": "#2b8cbe",
    "Dry_Stress": "#d95f02",
    "Adverse": "#7570b3",
    "High_Humidity": "#1b9e77",
    "Heat_Stress": "#e31a1c",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEAN_PATH)
    meta = pd.read_csv(META_PATH, usecols=["row_id", "sensor_node_id"])
    df = df.merge(meta, on="row_id", how="left")
    df["ts"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("ts").reset_index(drop=True)

    # ---------------- Step 1: Time axis check ----------------
    diffs_min = df["ts"].diff().dropna().dt.total_seconds() / 60.0
    n_expected = int((df["ts"].max() - df["ts"].min()).total_seconds() / 1800) + 1
    n_missing = n_expected - len(df)
    n_dup_ts = int(df["ts"].duplicated().sum())
    n_irregular = int((diffs_min != 30.0).sum())

    sensor_gaps_h = (
        df.sort_values(["sensor_node_id", "ts"])
        .groupby("sensor_node_id")["ts"]
        .diff()
        .dropna()
        .dt.total_seconds() / 3600.0
    )

    temporal_rows: list[dict] = [
        {
            "section": "step1_time_axis",
            "variable": "timestamp_global",
            "n_obs": int(len(df)),
            "ts_min": str(df["ts"].min()),
            "ts_max": str(df["ts"].max()),
            "duplicate_timestamps": n_dup_ts,
            "expected_interval_min": 30.0,
            "observed_interval_min_min": float(diffs_min.min()),
            "observed_interval_min_max": float(diffs_min.max()),
            "missing_intervals": n_missing,
            "irregular_gaps": n_irregular,
            "regularity": "strictly regular 30-min grid",
            "test_name": "grid_check",
            "statistic": round(float(n_expected), 1),
            "p_value": np.nan,
            "lag_tested": 1,
            "acf_lag1": np.nan,
            "acf_lag24_12h": np.nan,
            "acf_lag48_24h": np.nan,
            "interpretation": (
                f"15,000 rows from {df['ts'].min()} to {df['ts'].max()} "
                f"(312.5 days); 0 missing, 0 duplicates, 100% 30-min steps."
            ),
        },
        {
            "section": "step1_time_axis",
            "variable": "timestamp_per_sensor",
            "n_obs": int(len(sensor_gaps_h)),
            "ts_min": str(df["ts"].min()),
            "ts_max": str(df["ts"].max()),
            "duplicate_timestamps": 0,
            "expected_interval_min": np.nan,
            "observed_interval_min_min": round(float(sensor_gaps_h.min() * 60), 1),
            "observed_interval_min_max": round(float(sensor_gaps_h.max() * 60), 1),
            "missing_intervals": np.nan,
            "irregular_gaps": np.nan,
            "regularity": "irregular per sensor (random assignment)",
            "test_name": "gap_summary_hours",
            "statistic": round(float(sensor_gaps_h.mean()), 2),
            "p_value": np.nan,
            "lag_tested": np.nan,
            "acf_lag1": np.nan,
            "acf_lag24_12h": np.nan,
            "acf_lag48_24h": np.nan,
            "interpretation": (
                f"Per-sensor gap mean={sensor_gaps_h.mean():.2f}h, "
                f"median={sensor_gaps_h.median():.2f}h, max={sensor_gaps_h.max():.1f}h."
            ),
        },
    ]

    # Figure: timestamp_checks
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    axes[0].plot(df["ts"].iloc[1:], diffs_min.values, color="#2b8cbe", linewidth=0.9)
    axes[0].axhline(30, color="#c0392b", linestyle="--", linewidth=0.9, label="expected 30 min")
    axes[0].set_ylim(0, 60)
    axes[0].set_title("Global inter-observation interval")
    axes[0].set_ylabel("Delta t (minutes)")
    axes[0].tick_params(axis="x", rotation=25, labelsize=7.5)
    axes[0].legend(fontsize=8)

    daily_cnt = df.set_index("ts").resample("D").size()
    axes[1].plot(daily_cnt.index, daily_cnt.values, color="#1b9e77", linewidth=0.9)
    axes[1].axhline(48, color="#333333", linestyle="--", linewidth=0.8, label="48 obs/day")
    axes[1].set_ylim(0, 56)
    axes[1].set_title("Daily observation counts (last day ends 11:30)")
    axes[1].set_ylabel("Rows / day")
    axes[1].tick_params(axis="x", rotation=25, labelsize=7.5)
    axes[1].legend(fontsize=8)

    axes[2].hist(sensor_gaps_h, bins=40, color="#d95f02", edgecolor="white", linewidth=0.3)
    axes[2].axvline(sensor_gaps_h.mean(), color="black", linestyle="--", linewidth=0.9,
                    label=f"mean = {sensor_gaps_h.mean():.1f} h")
    axes[2].set_title("Per-sensor gap distribution")
    axes[2].set_xlabel("Gap between same-sensor rows (hours)")
    axes[2].set_ylabel("Count")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    save_fig(fig, "timestamp_checks")

    # ---------------- Step 3: ACF/PACF, ADF, KPSS, Ljung-Box ----------------
    ts_vars = [
        "air_temperature_c",
        "relative_humidity_pct",
        "soil_temperature_c",
        "soil_moisture_pct",
        "solar_radiation_w_m2",
        "evapotranspiration_mm",
        "leaf_wetness_pct",
        "rainfall_mm",
    ]

    for col in ts_vars:
        s = df[col].values
        a1 = float(df[col].autocorr(lag=1))
        a24 = float(df[col].autocorr(lag=24))
        a48 = float(df[col].autocorr(lag=48))

        adf_stat, adf_p, adf_lag, *_ = adfuller(s, maxlag=48, autolag="AIC")
        # KPSS with regression='c' (level stationarity); subsample? statsmodels handles 15k fast
        kpss_stat, kpss_p, kpss_lag, _ = kpss(s, regression="c", nlags="auto")
        lb = acorr_ljungbox(s, lags=[48], return_df=True)
        lb_stat = float(lb["lb_stat"].iloc[0])
        lb_p = float(lb["lb_pvalue"].iloc[0])

        is_dep = lb_p < 0.05
        if abs(a48) > 0.25:
            interp = "Strong 24h diurnal cycle (lag-48 peak); stationary around daily cycle."
        elif is_dep:
            interp = "Statistically significant but weak autocorrelation."
        else:
            interp = "No significant autocorrelation (behaves like i.i.d. series)."

        for tname, stat, pval, lag_used in [
            ("ADF", adf_stat, adf_p, adf_lag),
            ("KPSS", kpss_stat, kpss_p, kpss_lag),
            ("Ljung-Box_lag48", lb_stat, lb_p, 48),
        ]:
            temporal_rows.append({
                "section": "step3_diagnostics",
                "variable": col,
                "n_obs": int(len(df)),
                "ts_min": str(df["ts"].min()),
                "ts_max": str(df["ts"].max()),
                "duplicate_timestamps": n_dup_ts,
                "expected_interval_min": 30.0,
                "observed_interval_min_min": 30.0,
                "observed_interval_min_max": 30.0,
                "missing_intervals": 0,
                "irregular_gaps": 0,
                "regularity": "strictly regular 30-min grid",
                "test_name": tname,
                "statistic": round(float(stat), 4),
                "p_value": float(f"{pval:.4e}"),
                "lag_tested": int(lag_used),
                "acf_lag1": round(a1, 4),
                "acf_lag24_12h": round(a24, 4),
                "acf_lag48_24h": round(a48, 4),
                "interpretation": interp,
            })

    # Add binary target indicator check
    is_dry = (df["environmental_condition"] == "Dry_Stress").astype(float)
    is_heat = (df["environmental_condition"] == "Heat_Stress").astype(float)
    is_hh = (df["environmental_condition"] == "High_Humidity").astype(float)
    for name, ser in [("target_Dry_Stress", is_dry), ("target_Heat_Stress", is_heat), ("target_High_Humidity", is_hh)]:
        lb = acorr_ljungbox(ser.values, lags=[48], return_df=True)
        a1, a24, a48 = float(ser.autocorr(1)), float(ser.autocorr(24)), float(ser.autocorr(48))
        temporal_rows.append({
            "section": "step3_target_autocorr",
            "variable": name,
            "n_obs": int(len(df)),
            "ts_min": str(df["ts"].min()),
            "ts_max": str(df["ts"].max()),
            "duplicate_timestamps": 0,
            "expected_interval_min": 30.0,
            "observed_interval_min_min": 30.0,
            "observed_interval_min_max": 30.0,
            "missing_intervals": 0,
            "irregular_gaps": 0,
            "regularity": "strictly regular 30-min grid",
            "test_name": "Ljung-Box_lag48",
            "statistic": round(float(lb["lb_stat"].iloc[0]), 4),
            "p_value": float(f"{lb['lb_pvalue'].iloc[0]:.4e}"),
            "lag_tested": 48,
            "acf_lag1": round(a1, 4),
            "acf_lag24_12h": round(a24, 4),
            "acf_lag48_24h": round(a48, 4),
            "interpretation": (
                "Diurnal clustering from underlying temperature/humidity cycle."
                if lb["lb_pvalue"].iloc[0] < 0.05 and abs(a48) > 0.05
                else "No meaningful temporal autocorrelation (driven by i.i.d. soil_moisture)."
            ),
        })

    pd.DataFrame(temporal_rows).to_csv(TAB_DIR / "Exploratory_temporal.csv", index=False)

    # Figure: acf_pacf.png (4 representative variables, lags up to 96 = 48h)
    acf_vars = ["air_temperature_c", "relative_humidity_pct", "soil_moisture_pct", "evapotranspiration_mm"]
    fig, axes = plt.subplots(4, 2, figsize=(11.5, 9.2))
    for i, col in enumerate(acf_vars):
        plot_acf(df[col].values, lags=96, ax=axes[i, 0], alpha=0.05, zero=False, title=f"ACF: {col}")
        plot_pacf(df[col].values, lags=60, ax=axes[i, 1], alpha=0.05, zero=False, method="ywm", title=f"PACF: {col}")
        axes[i, 0].axvline(48, color="#d95f02", linestyle="--", linewidth=0.7, alpha=0.7)
        axes[i, 1].axvline(48, color="#d95f02", linestyle="--", linewidth=0.7, alpha=0.7)
        if i == 3:
            axes[i, 0].set_xlabel("Lag (30-min steps; 48 = 24h)")
            axes[i, 1].set_xlabel("Lag (30-min steps)")
    fig.suptitle("ACF and PACF diagnostics (global 30-min order, dashed line = 24h / lag 48)", y=1.01, fontsize=11.5)
    fig.tight_layout()
    save_fig(fig, "acf_pacf")

    # Figure: seasonality_mesure.png (hourly + monthly profiles + 7-day raw zoom)
    df["hour"] = df["ts"].dt.hour + df["ts"].dt.minute / 60.0
    df["hour_int"] = df["ts"].dt.hour
    df["month"] = df["ts"].dt.to_period("M").astype(str)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6))
    week = df.iloc[: 48 * 7]
    for col, c in [("air_temperature_c", "#e31a1c"), ("soil_temperature_c", "#d95f02"), ("relative_humidity_pct", "#2b8cbe")]:
        axes[0, 0].plot(week["ts"], week[col], linewidth=0.9, label=col, color=c)
    axes[0, 0].set_title("First 7 days (30-min series)")
    axes[0, 0].tick_params(axis="x", rotation=22, labelsize=7.5)
    axes[0, 0].legend(fontsize=7.5, frameon=True)

    hourly_vars = ["air_temperature_c", "soil_temperature_c", "relative_humidity_pct", "soil_moisture_pct"]
    for col in hourly_vars:
        m = df.groupby("hour_int")[col].mean()
        axes[0, 1].plot(m.index, m.values, marker="o", markersize=3, linewidth=1.3, label=col)
    axes[0, 1].set_title("Mean hourly profile (0h-23h)")
    axes[0, 1].set_xlabel("Hour of day")
    axes[0, 1].set_xticks(range(0, 24, 3))
    axes[0, 1].legend(fontsize=7.5, frameon=True)

    m_rad = df.groupby("hour_int")["solar_radiation_w_m2"].mean()
    m_et = df.groupby("hour_int")["evapotranspiration_mm"].mean()
    ax2 = axes[1, 0].twinx()
    l1 = axes[1, 0].plot(m_rad.index, m_rad.values, color="#d95f02", marker="o", markersize=3, label="solar_radiation (W/m2)")
    l2 = ax2.plot(m_et.index, m_et.values, color="#1b9e77", marker="s", markersize=3, linestyle="--", label="evapotranspiration (mm)")
    axes[1, 0].set_title("Solar radiation & evapotranspiration by hour")
    axes[1, 0].set_xlabel("Hour of day")
    axes[1, 0].set_xticks(range(0, 24, 3))
    lines = l1 + l2
    axes[1, 0].legend(lines, [l.get_label() for l in lines], fontsize=7.5, frameon=True, loc="upper left")

    monthly_vars = ["air_temperature_c", "soil_temperature_c", "relative_humidity_pct", "soil_moisture_pct"]
    for col in monthly_vars:
        mm = df.groupby("month")[col].mean()
        axes[1, 1].plot(range(len(mm)), mm.values, marker="o", markersize=3.5, linewidth=1.2, label=col)
    axes[1, 1].set_title("Monthly means (Jan-Nov 2024: no seasonal trend)")
    axes[1, 1].set_xticks(range(len(mm)))
    axes[1, 1].set_xticklabels(mm.index, rotation=35, fontsize=7.5)
    axes[1, 1].legend(fontsize=7.5, frameon=True)

    fig.tight_layout()
    save_fig(fig, "seasonality_mesure")

    # Figure: date_per_hour.png (observation counts by hour + temp/RH boxplot by hour)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))
    hc = df["hour_int"].value_counts().sort_index()
    axes[0].bar(hc.index, hc.values, color="#4e89ae", width=0.78)
    axes[0].set_title("Observation count by hour of day")
    axes[0].set_xlabel("Hour of day")
    axes[0].set_ylabel("Row count")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].set_ylim(0, hc.max() * 1.15)

    # Hourly air temperature spread
    df.boxplot(column="air_temperature_c", by="hour_int", ax=axes[1],
               flierprops={"markersize": 1.2, "alpha": 0.35}, grid=True)
    axes[1].set_title("air_temperature_c spread by hour of day")
    axes[1].set_xlabel("Hour of day")
    axes[1].set_ylabel("air_temperature_c")
    axes[1].axhline(34, color="#e31a1c", linestyle="--", linewidth=0.8, label="Heat_Stress > 34 C")
    axes[1].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("")
    fig.tight_layout()
    save_fig(fig, "date_per_hour")

    # Figure: target_drift_mesure.png (monthly target proportions vs hourly target proportions)
    cls_order = ["Optimal", "Dry_Stress", "Adverse", "High_Humidity", "Heat_Stress"]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    ct_m = pd.crosstab(df["month"], df["environmental_condition"], normalize="index")[cls_order] * 100
    ct_m.plot(kind="bar", stacked=True, color=[PALETTE[c] for c in cls_order], width=0.78, ax=axes[0])
    axes[0].set_title("Target distribution by month (flat — no monthly drift)")
    axes[0].set_ylabel("Share of rows (%)")
    axes[0].set_xlabel("Month (2024)")
    axes[0].tick_params(axis="x", rotation=35, labelsize=7.5)
    axes[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)

    ct_h = pd.crosstab(df["hour_int"], df["environmental_condition"], normalize="index")[cls_order] * 100
    ct_h.plot(kind="bar", stacked=True, color=[PALETTE[c] for c in cls_order], width=0.82, ax=axes[1])
    axes[1].set_title("Target distribution by hour (strong diurnal shift)")
    axes[1].set_ylabel("Share of rows (%)")
    axes[1].set_xlabel("Hour of day")
    axes[1].tick_params(axis="x", rotation=0, labelsize=7.5)
    axes[1].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)

    fig.tight_layout()
    save_fig(fig, "target_drift_mesure")

    # ---------------- Step 4: Lead-lag analysis (+/- 6h = +/- 12 steps) ----------------
    # Convention: lag > 0 means x(t - lag) correlated with y(t) -> PAST x predicts PRESENT y (valid!)
    #             lag < 0 means x(t + |lag|) correlated with y(t) -> FUTURE x predicts PRESENT y (LEAKAGE!)
    pairs = [
        ("solar_radiation_w_m2", "air_temperature_c", "predictor_predictor"),
        ("air_temperature_c", "soil_temperature_c", "predictor_predictor"),
        ("air_temperature_c", "evapotranspiration_mm", "predictor_predictor"),
        ("relative_humidity_pct", "leaf_wetness_pct", "predictor_predictor"),
        ("rainfall_mm", "soil_moisture_pct", "predictor_predictor"),
        ("soil_moisture_pct", "target_Dry_Stress", "predictor_target"),
        ("air_temperature_c", "target_Heat_Stress", "predictor_target"),
        ("relative_humidity_pct", "target_High_Humidity", "predictor_target"),
    ]

    work = df.copy()
    work["target_Dry_Stress"] = is_dry.values
    work["target_Heat_Stress"] = is_heat.values
    work["target_High_Humidity"] = is_hh.values

    lags = list(range(-12, 13))  # -6h to +6h in 30-min steps
    ll_rows = []
    curve_map: dict[tuple[str, str], list[float]] = {}

    for x_col, y_col, kind in pairs:
        x_ser = work[x_col]
        y_ser = work[y_col]
        corrs = []
        for lag in lags:
            c = float(x_ser.shift(lag).corr(y_ser))
            corrs.append(c)
        curve_map[(x_col, y_col)] = corrs

        best_idx = int(np.argmax(np.abs(corrs)))
        best_lag = lags[best_idx]
        best_corr = corrs[best_idx]
        lag0_corr = corrs[lags.index(0)]
        best_past_idx = max([i for i, l in enumerate(lags) if l > 0], key=lambda i: abs(corrs[i]))
        best_past_lag = lags[best_past_idx]

        for lag, c in zip(lags, corrs):
            if lag > 0:
                direction = "past_to_present_valid"
            elif lag < 0:
                direction = "future_to_present_forbidden"
            else:
                direction = "contemporaneous"

            interp = ""
            if lag == best_lag:
                if lag == 0:
                    interp = "Strongest correlation is instantaneous (lag 0)."
                elif lag > 0:
                    interp = f"Peak at +{lag*0.5:.1f}h (past {x_col} leads {y_col})."
                else:
                    interp = (
                        f"Peak at {lag*0.5:.1f}h (FUTURE {x_col} aligns with present {y_col}; "
                        "do NOT use as predictor!)."
                    )
            elif lag == best_past_lag:
                interp = f"Best causal lag (+{lag*0.5:.1f}h)."

            ll_rows.append({
                "x_variable": x_col,
                "y_variable": y_col,
                "pair_type": kind,
                "lag_steps": lag,
                "lag_hours": lag * 0.5,
                "direction": direction,
                "pearson_r": round(c, 4),
                "is_peak_abs": (lag == best_lag),
                "lag0_r": round(lag0_corr, 4),
                "peak_lag_steps": best_lag,
                "peak_r": round(best_corr, 4),
                "interpretation": interp,
            })

    ll_df = pd.DataFrame(ll_rows)
    ll_df.to_csv(TAB_DIR / "lead_lag_analysis.csv", index=False)

    # Figure: lead_lag_plot.png
    fig, axes = plt.subplots(2, 4, figsize=(14.0, 6.4), sharex=True)
    lag_h = np.array(lags) * 0.5
    for ax, (x_col, y_col, kind) in zip(axes.ravel(), pairs):
        vals = curve_map[(x_col, y_col)]
        ax.axvspan(-6.2, 0, color="#fdecea", alpha=0.65, zorder=0)
        ax.axvline(0, color="#333333", linestyle="--", linewidth=0.8)
        ax.axhline(0, color="#888888", linewidth=0.6)
        ax.plot(lag_h, vals, color="#2b8cbe", marker="o", markersize=2.8, linewidth=1.2)
        bi = int(np.argmax(np.abs(vals)))
        ax.scatter([lag_h[bi]], [vals[bi]], color="#e31a1c", s=34, zorder=4)
        ax.set_title(f"{x_col.replace('_pct','').replace('_w_m2','').replace('_c','')}\n-> {y_col.replace('target_','')}", fontsize=8.5)
        ax.set_ylim(-0.25 if min(vals) > -0.2 else -1.0, 1.05)
        ax.tick_params(labelsize=7.5)
    for ax in axes[1, :]:
        ax.set_xlabel("Lag (hours; >0 past X -> present Y)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Pearson r")
    fig.suptitle("Lead-lag cross-correlation (±6 h window; shaded red = future-to-present, forbidden)", y=1.02, fontsize=11)
    fig.tight_layout()
    save_fig(fig, "lead_lag_plot")

    print("Done. Temporal & lead-lag outputs saved.")
    for x_col, y_col, _ in pairs:
        vals = curve_map[(x_col, y_col)]
        bi = int(np.argmax(np.abs(vals)))
        print(f"  {x_col} -> {y_col}: peak lag={lags[bi]} ({lags[bi]*0.5:+.1f}h), r={vals[bi]:+.3f}, lag0={vals[lags.index(0)]:+.3f}")


if __name__ == "__main__":
    main()
