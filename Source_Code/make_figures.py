from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "Results" / "Tables"
FIGS = ROOT / "Results" / "Figures"
FIGS.mkdir(parents=True, exist_ok=True)

preds = pd.read_csv(TABLES / "fold_predictions.csv")
summary = pd.read_csv(TABLES / "compare_cv_results.csv")

strategies = sorted(preds["validation_strategy"].unique())
models = ["DecisionTree", "RandomForest"]
labels = sorted(preds["y_true"].unique())
print("strategies:", strategies)
print("experiments:", sorted(preds["experiment"].unique()))

# Figure 1: confusion matrices for E1, row-normalised (recall per true class)
e1 = preds[preds["experiment"] == "E1"]
fig, axes = plt.subplots(len(strategies), len(models),
                         figsize=(10, 4.5 * len(strategies)), squeeze=False)
for i, s in enumerate(strategies):
    for j, m in enumerate(models):
        ax = axes[i][j]
        sub = e1[(e1["validation_strategy"] == s) & (e1["model_name"] == m)]
        cm = (pd.crosstab(sub["y_true"], sub["y_pred"])
                .reindex(index=labels, columns=labels, fill_value=0))
        norm = cm.div(cm.sum(axis=1), axis=0).fillna(0).values
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        for a in range(len(labels)):
            for b in range(len(labels)):
                ax.text(b, a, f"{norm[a, b] * 100:.0f}%", ha="center", va="center",
                        color="white" if norm[a, b] > 0.5 else "black", fontsize=8)
        ax.set_title(f"{m} E1 - {s}", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
fig.tight_layout()
fig.savefig(FIGS / "confusion_matrix.png", dpi=150)

# Figure 2: macro-F1 comparison, mean with std across folds
s2 = summary.assign(setting=summary["model_name"] + " " + summary["experiment"])
mean = s2.pivot(index="setting", columns="validation_strategy", values="macro_f1_mean")
std = s2.pivot(index="setting", columns="validation_strategy", values="macro_f1_std")
ax = mean.plot.bar(yerr=std, capsize=3, rot=30, figsize=(10, 5))
ax.set_ylabel("Macro-F1 (mean over 5 folds)")
ax.set_ylim(0.5, 0.8)
ax.set_title("DT vs RF: macro-F1 by experiment and validation scheme")
ax.set_xlabel("")
ax.legend(title="Validation")
plt.tight_layout()
plt.savefig(FIGS / "cv_results_comparison.png", dpi=150)

print("saved:", FIGS / "confusion_matrix.png", "and", FIGS / "cv_results_comparison.png")