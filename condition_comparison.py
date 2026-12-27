# -*- coding: utf-8 -*-
"""
Testing Gate Time Analysis — Between-Group Comparison per Condition
For each condition (low/high/variable latency):
  - per-participant mean gate time (collapsed across both occurrences)
  - Checking normality (Shapiro-Wilk) and equal variances (Levene's)
  - Runs one-way ANOVA or Kruskal-Wallis depending on assumptions
  - Post-hoc: Tukey (if ANOVA) or Mann-Whitney + Bonferroni (if Kruskal-Wallis)
  - Plots boxplots and Q-Q plots
"""

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
from itertools import combinations
from statsmodels.stats.multicomp import pairwise_tukeyhsd

# CONFIG 
BASE_DIR = r"..."

GROUPS = {
    "Group1": ["p01", "p04", "p07", "p10", "p13", "p16", "p19", "p22", "p25"],
    "Group2": ["p02", "p05", "p08", "p14", "p17", "p20"],
    "Group3": ["p03", "p06", "p09", "p12", "p15", "p18", "p21", "p24"],
}

CONDITION_LABELS = {
    1: "Condition 1-Low Latency",
    2: "Condition 2-High Latency",
    3: "Condition 3-Variable Latency",
}

GROUP_COL = "Active_Group"
VALUE_COL = "gate_time"



def load_participant(group_name, p):
    pattern = os.path.join(BASE_DIR, group_name.lower(), p, "results", "clean",
                           "testing", "*testing_gates_clean.csv")
    files = glob.glob(pattern)
    if not files:
        print(f"  WARNING: No file found for {p} in {group_name}")
        return None
    df = pd.read_csv(files[0])
    df.columns = df.columns.str.strip()
    return df


def compute_condition_means(df, participant_id, group_name):
    """Collapse both occurrences of each condition into one mean per participant."""
    df = df.dropna(subset=[VALUE_COL, GROUP_COL])
    records = []
    for condition in df[GROUP_COL].unique():
        mean_gt = df[df[GROUP_COL] == condition][VALUE_COL].mean()
        records.append({
            "participant": participant_id,
            "group":       group_name,
            "condition":   int(condition),
            "mean_gate_time": round(mean_gt, 4)
        })
    return records


def significance_label(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


# LOAD ALL DATA 
all_records = []
for group_name, participants in GROUPS.items():
    for p in participants:
        df = load_participant(group_name, p)
        if df is not None:
            records = compute_condition_means(df, p, group_name)
            all_records.extend(records)

data = pd.DataFrame(all_records)
print(f"\nLoaded {len(data['participant'].unique())} participants\n")
print(data.groupby(["group", "condition"]).size().to_string())

# ANALYSIS PER CONDITION 
script_dir   = os.path.dirname(os.path.abspath(__file__))
all_results  = []
posthoc_rows = []

conditions = sorted(data["condition"].unique())
n_conds    = len(conditions)

fig_qq, axes_qq = plt.subplots(n_conds, 3, figsize=(12, 4 * n_conds))
fig_qq.suptitle("Q-Q Plots per Condition × Group", fontsize=13, fontweight="bold")

for ci, cond in enumerate(conditions):
    cond_label = CONDITION_LABELS.get(cond, f"Condition {cond}")
    cond_data  = data[data["condition"] == cond]

    print(f"\n{'='*65}")
    print(f"  {cond_label} (Condition {cond})")
    print(f"{'='*65}")

    group_samples = {}
    normality_ok  = True

    for gi, group_name in enumerate(GROUPS.keys()):
        vals = cond_data[cond_data["group"] == group_name]["mean_gate_time"].dropna().values
        group_samples[group_name] = vals

        # Shapiro-Wilk
        if len(vals) >= 3:
            sw_stat, sw_p = stats.shapiro(vals)
            normal = sw_p >= 0.05
            if not normal:
                normality_ok = False
            print(f"  Shapiro-Wilk {group_name}: W={sw_stat:.4f}  p={sw_p:.4f}  "
                  f"{'NORMAL' if normal else 'NON-NORMAL '}")
        else:
            print(f"  {group_name}: too few data points for Shapiro-Wilk (n={len(vals)})")
            normality_ok = False

        # Q-Q plot
        ax_qq = axes_qq[ci, gi]
        stats.probplot(vals, dist="norm", plot=ax_qq)
        ax_qq.set_title(f"{cond_label}\n{group_name}", fontsize=9)

    # Levene's test
    samples = [s for s in group_samples.values() if len(s) >= 2]
    if len(samples) >= 2:
        lev_stat, lev_p = stats.levene(*samples)
        equal_var = lev_p >= 0.05
        print(f"\n  Levene's test: F={lev_stat:.4f}  p={lev_p:.4f}  "
              f"{'EQUAL VARIANCES' if equal_var else 'UNEQUAL VARIANCES '}")
    else:
        equal_var = True

    # Choose test 
    print()
    if normality_ok:
        # One-way ANOVA
        f_stat, p_val = stats.f_oneway(*group_samples.values())
        test_used = "One-way ANOVA"
        print(f"  {test_used}: F={f_stat:.4f}  p={p_val:.4f}  {significance_label(p_val)}")

        # Tukey post-hoc if significant
        if p_val < 0.05:
            tukey_data   = cond_data[["group", "mean_gate_time"]].dropna()
            tukey_result = pairwise_tukeyhsd(tukey_data["mean_gate_time"],
                                             tukey_data["group"], alpha=0.05)
            print(f"\n  Tukey post-hoc:\n{tukey_result.summary()}")
            for row in tukey_result.summary().data[1:]:
                posthoc_rows.append({
                    "condition": cond_label,
                    "test":      "Tukey",
                    "group_a":   row[0], "group_b": row[1],
                    "mean_diff": round(row[2], 4),
                    "p_adj":     round(row[3], 4),
                    "sig":       "*" if row[5] else "ns"
                })
    else:
        # Kruskal-Wallis
        h_stat, p_val = stats.kruskal(*group_samples.values())
        test_used = "Kruskal-Wallis"
        print(f"  {test_used}: H={h_stat:.4f}  p={p_val:.4f}  {significance_label(p_val)}")

        # Mann-Whitney pairwise + Bonferroni if significant
        if p_val < 0.05:
            pairs      = list(combinations(GROUPS.keys(), 2))
            bonf_alpha = 0.05 / len(pairs)
            print(f"\n  Mann-Whitney pairwise (Bonferroni alpha={bonf_alpha:.4f}):")
            for a, b in pairs:
                sa, sb   = group_samples[a], group_samples[b]
                u, p_mw  = stats.mannwhitneyu(sa, sb, alternative="two-sided")
                sig      = "*" if p_mw < bonf_alpha else "ns"
                print(f"    {a} vs {b}: U={u:.1f}  p={p_mw:.4f}  {sig}")
                posthoc_rows.append({
                    "condition": cond_label,
                    "test":      "Mann-Whitney",
                    "group_a":   a, "group_b": b,
                    "mean_diff": round(np.mean(sa) - np.mean(sb), 4),
                    "p_adj":     round(p_mw, 4),
                    "sig":       sig
                })

    all_results.append({
        "condition":  cond_label,
        "test_used":  test_used,
        "statistic":  round(f_stat if normality_ok else h_stat, 4),
        "p_value":    round(p_val, 4),
        "sig":        significance_label(p_val),
        "normality":  "pass" if normality_ok else "fail",
        "equal_var":  "pass" if equal_var else "fail",
    })

# BOXPLOT 
fig_box, axes_box = plt.subplots(1, n_conds, figsize=(5 * n_conds, 6), sharey=True)
if n_conds == 1:
    axes_box = [axes_box]

palette = {"Group1": "#378ADD", "Group2": "#E07B39", "Group3": "#4CAF82"}

for ci, cond in enumerate(conditions):
    ax    = axes_box[ci]
    cond_label = CONDITION_LABELS.get(cond, f"Condition {cond}")
    cond_data  = data[data["condition"] == cond]

    box_data   = [cond_data[cond_data["group"] == g]["mean_gate_time"].dropna().values
                  for g in GROUPS.keys()]
    bp = ax.boxplot(box_data, patch_artist=True, widths=0.5,
                    medianprops=dict(color="white", linewidth=2))

    for patch, group_name in zip(bp["boxes"], GROUPS.keys()):
        patch.set_facecolor(palette[group_name])
        patch.set_alpha(0.8)

    # overlay individual points
    for i, (vals, group_name) in enumerate(zip(box_data, GROUPS.keys()), start=1):
        ax.scatter([i] * len(vals), vals, color=palette[group_name],
                   edgecolors="white", zorder=5, s=40)

    ax.set_title(cond_label, fontsize=11, fontweight="bold")
    ax.set_xticks(range(1, len(GROUPS) + 1))
    ax.set_xticklabels(GROUPS.keys(), rotation=15)
    ax.set_xlabel("Group")
    if ci == 0:
        ax.set_ylabel("Mean Gate Time (s)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

fig_box.suptitle("Mean Gate Time by Group and Condition", fontsize=13, fontweight="bold")
plt.tight_layout()

# SAVE 
fig_qq.tight_layout()
fig_qq.savefig(os.path.join(script_dir, "qq_plots.png"), dpi=150, bbox_inches="tight")
fig_box.savefig(os.path.join(script_dir, "boxplot_conditions.png"), dpi=150, bbox_inches="tight")

pd.DataFrame(all_results).to_csv(
    os.path.join(script_dir, "anova_results.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(posthoc_rows).to_csv(
    os.path.join(script_dir, "posthoc_results.csv"), index=False, encoding="utf-8-sig")

print(f"\nSaved: qq_plots.png, boxplot_conditions.png, anova_results.csv, posthoc_results.csv")
plt.show()
