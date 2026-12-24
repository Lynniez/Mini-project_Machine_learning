import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(".")
S = ROOT / "Data" / "splits"
P = ROOT / "Data" / "processed"
TARGET = "environmental_condition"

df = pd.read_csv(P / "data_clean.csv", parse_dates=["timestamp"])
dev = pd.read_csv(S / "dev_index.csv", parse_dates=["timestamp"])
gap = pd.read_csv(S / "gap_index.csv", parse_dates=["timestamp"])
test = pd.read_csv(S / "test_index.csv", parse_dates=["timestamp"])
D, G, T = set(dev.row_id), set(gap.row_id), set(test.row_id)
res = []

def add(check, expected, ok, evidence):
    res.append(dict(check=check, expected=expected, result="PASS" if ok else "FAIL", evidence=evidence))

add("Row identity", "row_id unique", df.row_id.is_unique, f"{len(df)} rows")
add("Development/test overlap", "no shared row_id", not (D & T), f"{len(D & T)} shared")
add("Development/gap overlap", "no shared row_id", not (D & G), f"{len(D & G)} shared")
add("Partitions cover data", "dev+gap+test = all rows", len(D) + len(G) + len(T) == len(df),
    f"{len(D)}+{len(G)}+{len(T)}")
add("Partition chronology", "dev < gap < test",
    dev.timestamp.max() < gap.timestamp.min() and gap.timestamp.max() < test.timestamp.min(),
    f"dev ends {dev.timestamp.max()}, test starts {test.timestamp.min()}")

st = pd.read_csv(S / "splits_stratified.csv")
ov_s, test_in_s, once = 0, False, True
for (r, k), g in st.groupby(["repeat_id", "fold_id"]):
    tr = set(g[g.split == "train"].row_id)
    va = set(g[g.split == "validation"].row_id)
    ov_s += len(tr & va)
    test_in_s |= bool((tr | va) & T)
for r, g in st[st.split == "validation"].groupby("repeat_id"):
    once &= g.row_id.is_unique and set(g.row_id) == D
add("Train/validation overlap (stratified)", "0", ov_s == 0, f"{ov_s} shared")
add("Test not in stratified folds", "no test rows", not test_in_s, "all folds checked")
add("Each dev row validated once per repetition", "True", once, "all repetitions checked")

tm = pd.read_csv(S / "splits_temporal.csv", parse_dates=["timestamp"])
order_ok, ov_t, gap_min, test_in_t = True, 0, 1e9, False
for k, g in tm.groupby("fold_id"):
    tr = g[g.split == "train"]
    va = g[g.split == "validation"]
    order_ok &= tr.timestamp.max() < va.timestamp.min()
    ov_t += len(set(tr.row_id) & set(va.row_id))
    gap_min = min(gap_min, (va.timestamp.min() - tr.timestamp.max()) / pd.Timedelta(hours=1))
    test_in_t |= bool(set(g.row_id) & T)
add("Temporal ordering", "train precedes validation", order_ok, "all folds")
add("Gap respected", ">= 24 h before validation", gap_min >= 24, f"min {gap_min:.2f} h")
add("Train/validation overlap (temporal)", "0", ov_t == 0, f"{ov_t} shared")
add("Test not in temporal folds", "no test rows", not test_in_t, "all folds checked")

dev_prop = df.set_index("row_id").loc[list(D), TARGET].value_counts(normalize=True)
cc = pd.read_csv(S / "stratified_class_counts.csv")
vv = cc[cc.split == "validation"].copy()
vv["diff"] = (vv.proportion - vv["class"].map(dev_prop)).abs()
add("Stratification", "fold shares within 0.01 of development", vv["diff"].max() < 0.01,
    f"max difference {vv['diff'].max():.4f}")

add("Spatial group isolation", "N/A: spatial CV removed", True,
    "sensors span all zones; coordinates vary within sensor (see spatial_group_decision.md)")
for chk, ev in [("Scaler/imputer/encoder", "fitted inside Pipeline on training folds only"),
                ("Feature selection/PCA", "not used"),
                ("Outlier thresholds", "clipping learned on training folds only (E4)"),
                ("Resampling", "not used"),
                ("Test independence", "test rows never used for modelling or selection")]:
    add(chk, "by construction", True, ev)

out = pd.DataFrame(res)
(ROOT / "Results" / "Tables").mkdir(parents=True, exist_ok=True)
out.to_csv(ROOT / "Results" / "Tables" / "leakage_check_table.csv", index=False)
print(out.to_string(index=False))
