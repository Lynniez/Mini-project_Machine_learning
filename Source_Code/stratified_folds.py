import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data" / "processed" / "data_clean.csv"
SPLITS = ROOT / "Data" / "splits"
TARGET = "environmental_condition"
N_SPLITS = 10
SEEDS = [42, 43, 44]          # 3 repetitions, one seed each
DATASET_VERSION = "data_clean_v1"

# Keep only development rows
df = pd.read_csv(DATA)
dev_ids = pd.read_csv(SPLITS / "dev_index.csv")["row_id"]
dev = df[df["row_id"].isin(dev_ids)].reset_index(drop=True)
rid = dev["row_id"].values
y = dev[TARGET].values

split_rows, class_rows, json_folds = [], [], []

for rep, seed in enumerate(SEEDS):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        for name, idx in (("train", tr), ("validation", va)):
            split_rows.append(pd.DataFrame({"repeat_id": rep, "fold_id": fold,
                                            "row_id": rid[idx], "split": name}))
            vc = pd.Series(y[idx]).value_counts()
            for cls, n in vc.items():
                class_rows.append({"repeat_id": rep, "fold_id": fold, "split": name,
                                   "class": cls, "count": int(n), "proportion": n / len(idx)})
        json_folds.append({"repeat_id": rep, "fold_id": fold,
                           "train_row_ids": rid[tr].tolist(),
                           "validation_row_ids": rid[va].tolist()})

# Save the required files
pd.concat(split_rows).to_csv(SPLITS / "splits_stratified.csv", index=False)
with open(SPLITS / "splits_stratified.json", "w") as f:
    json.dump(json_folds, f)
cc = pd.DataFrame(class_rows)
cc.to_csv(SPLITS / "stratified_class_counts.csv", index=False)
with open(SPLITS / "stratified_cv_config.json", "w") as f:
    json.dump({"n_splits": N_SPLITS, "n_repeats": len(SEEDS), "random_seeds": SEEDS,
               "shuffle": True, "target_column": TARGET,
               "dataset_version": DATASET_VERSION}, f, indent=2)

# Check: each fold's validation proportions should match development
dev_prop = pd.Series(y).value_counts(normalize=True)
val = cc[cc["split"] == "validation"].copy()
val["diff"] = (val["proportion"] - val["class"].map(dev_prop)).abs()
print("folds written:", len(json_folds))
print("max proportion difference from development:", round(val["diff"].max(), 4))