"""Aggregate 10-fold cross-subject CV results ->
  results/cv_summary.md
  results/cv_summary.csv
  results/cv_comparison.png
"""
import os, glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon, friedmanchisquare
from common import METRICS

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")

files = sorted(glob.glob(os.path.join(R, "cv_ml_*.json"))) + sorted(glob.glob(os.path.join(R, "cv_dl_*.json")))
records = []
for f in files:
    d = json.load(open(f))
    if not d.get("folds"):
        continue
    records.append(d)

if not records:
    raise SystemExit("No cv_ml_*.json or cv_dl_*.json files found.")


def fold_arr(rec, m):
    ks = sorted(rec["folds"].keys(), key=int)
    return np.array([rec["folds"][k]["fold_metrics"][m] for k in ks], dtype=float)


def sub_arr(rec, m):
    vals = []
    for k in sorted(rec["folds"].keys(), key=int):
        for s in sorted(rec["folds"][k]["per_subject"].keys(), key=int):
            vals.append(rec["folds"][k]["per_subject"][s][m])
    return np.array(vals, dtype=float)


# Sort by mean fold ROC-AUC descending
records.sort(key=lambda r: fold_arr(r, "ROC-AUC").mean(), reverse=True)

lines = [
    "# 10-Fold Cross-Subject CV Summary (Standard vs Target)",
    "",
    "- **Protocol:** 40 subjects (`sub-01`..`sub-40`, skipping `sub-41`, `sub-42`), 10 folds x 4 test subjects (36 train / 4 test per fold).",
    "- **Metrics:** Mean ± SD across 10 folds (threshold = 0.5, target = positive).",
    "",
    "## Fold-Level Results (n = 10 folds, mean ± SD)",
    "",
    "| Model | Type | Folds | " + " | ".join(METRICS) + " |",
    "|---|---|---|" + "---|" * len(METRICS),
]

csv_lines = ["model,type,n_folds," + ",".join(f"{m} mean,{m} sd" for m in METRICS)]

for rec in records:
    n_f = len(rec["folds"])
    row_md = f"| {rec['model']} | {rec['type']} | {n_f} | " + " | ".join(
        f"{fold_arr(rec, m).mean():.3f} ± {fold_arr(rec, m).std():.3f}" for m in METRICS
    ) + " |"
    lines.append(row_md)
    row_csv = f"{rec['model']},{rec['type']},{n_f}," + ",".join(
        f"{fold_arr(rec, m).mean():.4f},{fold_arr(rec, m).std():.4f}" for m in METRICS
    )
    csv_lines.append(row_csv)

lines += [
    "",
    "## Subject-Level Results (n = 40 test subjects, mean ± SD)",
    "",
    "| Model | Type | Subjects | " + " | ".join(METRICS) + " |",
    "|---|---|---|" + "---|" * len(METRICS),
]
for rec in records:
    n_s = len(sub_arr(rec, "ROC-AUC"))
    row_md = f"| {rec['model']} | {rec['type']} | {n_s} | " + " | ".join(
        f"{sub_arr(rec, m).mean():.3f} ± {sub_arr(rec, m).std():.3f}" for m in METRICS
    ) + " |"
    lines.append(row_md)

# Statistical tests on 10 folds & 40 subjects
ml_recs = [r for r in records if r["type"] == "ML" and len(r["folds"]) == 10]
dl_recs = [r for r in records if r["type"] == "DL" and len(r["folds"]) == 10]
complete = [r for r in records if len(r["folds"]) == 10]

if len(complete) >= 3:
    stat_f, p_f = friedmanchisquare(*[fold_arr(r, "ROC-AUC") for r in complete])
    stat_s, p_s = friedmanchisquare(*[sub_arr(r, "ROC-AUC") for r in complete])
    lines += [
        "",
        "## Statistical Tests",
        "",
        f"- **Friedman test (ROC-AUC across {len(complete)} models):** fold-level p = {p_f:.3g}; subject-level (n=40) p = {p_s:.3g}.",
    ]

if ml_recs and dl_recs:
    best_ml = max(ml_recs, key=lambda r: fold_arr(r, "ROC-AUC").mean())
    best_dl = max(dl_recs, key=lambda r: fold_arr(r, "ROC-AUC").mean())
    lines += [
        f"- **Best ML (ROC-AUC):** {best_ml['model']}; **Best DL (ROC-AUC):** {best_dl['model']}",
        "",
        f"Wilcoxon signed-rank, {best_dl['model']} vs {best_ml['model']} (n = 10 folds):",
        "",
        "| Metric | Mean diff (DL - ML) | p (10 folds) | p (40 subjects) |",
        "|---|---|---|---|",
    ]
    for m in METRICS:
        a_f, b_f = fold_arr(best_dl, m), fold_arr(best_ml, m)
        a_s, b_s = sub_arr(best_dl, m), sub_arr(best_ml, m)
        try:
            pf = f"{wilcoxon(a_f, b_f).pvalue:.3g}"
        except ValueError:
            pf = "n/a"
        try:
            ps = f"{wilcoxon(a_s, b_s).pvalue:.3g}"
        except ValueError:
            ps = "n/a"
        lines.append(f"| {m} | {a_f.mean() - b_f.mean():+.3f} | {pf} | {ps} |")

open(os.path.join(R, "cv_summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
open(os.path.join(R, "cv_summary.csv"), "w", encoding="utf-8").write("\n".join(csv_lines) + "\n")
print("\n".join(lines))

# Plot: bar chart with mean ± SD error bars across 10 folds
fig, axs = plt.subplots(2, 3, figsize=(16, 8.5))
names = [r["model"] for r in records]
colors = ["#2b6cb0" if r["type"] == "ML" else "#dd6b20" for r in records]
x = np.arange(len(records))
for ax, m in zip(axs.ravel(), METRICS):
    means = [fold_arr(r, m).mean() for r in records]
    sds = [fold_arr(r, m).std() for r in records]
    ax.bar(x, means, yerr=sds, capsize=3, color=colors, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8, rotation=40, ha="right")
    ax.set_title(m)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    if m in ("ROC-AUC", "Balanced Accuracy"):
        ax.axhline(0.5, color="gray", linestyle=":")
fig.suptitle("Standard vs Target — 10-Fold Cross-Subject CV (Mean ± SD across 10 folds; Blue=ML, Orange=DL)", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(R, "cv_comparison.png"), dpi=140)
print("Saved results/cv_summary.md, results/cv_summary.csv, results/cv_comparison.png")
