# Source_Code/splits.py  (Step 5: development / gap / test)
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "processed" / "data_clean.csv"
OUT = ROOT / "Data" / "splits"
OUT.mkdir(parents=True, exist_ok=True)

GAP_STEPS = 48          # 24 h at 30-minute sampling (verified)
TEST_FRAC = 0.15
DATASET_VERSION = "data_clean_v1"

df = pd.read_csv(DATA, parse_dates=["timestamp"])
assert df["row_id"].is_unique, "row_id must be unique"

# Work in time order on unique timestamps
ts = np.sort(df["timestamp"].unique())
n = len(ts)
test_start = n - round(TEST_FRAC * n)     # first position of the final test
gap_start = test_start - GAP_STEPS        # first position of the gap

# Position of each row's timestamp, then label it
pos = np.searchsorted(ts, df["timestamp"].values)
df["partition"] = np.where(pos < gap_start, "development",
                  np.where(pos < test_start, "gap", "test"))

files = {"development": "dev_index.csv", "gap": "gap_index.csv", "test": "test_index.csv"}
for name, fname in files.items():
    part = df.loc[df["partition"] == name, ["row_id", "timestamp", "partition"]]
    part.to_csv(OUT / fname, index=False)

summary = {
    "rule": "chronological: development | gap | final test; CV folds only inside development",
    "gap_steps": GAP_STEPS,
    "gap_hours": GAP_STEPS * 30 / 60,
    "test_fraction": TEST_FRAC,
    "row_counts": df["partition"].value_counts().to_dict(),
    "date_boundaries": {
        name: [str(df.loc[df.partition == name, "timestamp"].min()),
               str(df.loc[df.partition == name, "timestamp"].max())]
        for name in files
    },
    "dataset_version": DATASET_VERSION,
}
with open(OUT / "split_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

print(summary["row_counts"])
print("saved to", OUT)