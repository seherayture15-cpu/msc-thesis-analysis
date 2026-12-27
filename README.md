# FPV Drone Teleoperation: Gate Time Analysis

Analysis code from my MSc thesis in Applied Cognitive Psychology (Utrecht University), on latency in FPV drone teleoperation with novice pilots.

## What the script does

`condition_comparison.py` compares three participant groups on testing gate times. All groups were tested in the same three conditions:

1. Low latency
2. High latency
3. Variable latency

For each participant, gate time is averaged per condition across both occurrences of that condition. Groups are then compared separately within each condition:

- **Normality** is checked with Shapiro-Wilk tests and shown in Q-Q plots.
- **Equality of variances** is checked with Levene's test (reported, but it does not change which test is run).
- **Group comparison:** one-way ANOVA if all groups pass the normality check, otherwise Kruskal-Wallis.
- **Post-hoc tests** (only if the group comparison is significant): Tukey HSD after ANOVA, or Mann-Whitney U with a Bonferroni-adjusted alpha after Kruskal-Wallis.

## Data

Participant data is not included in this repository. The script expects one cleaned CSV file per participant:

```
BASE_DIR/
  group1/
    p01/
      results/clean/testing/*testing_gates_clean.csv
```

Each file needs these columns:

| Column | Meaning |
|---|---|
| `gate_time` | Gate time in seconds |
| `Active_Group` | Latency condition (1 = low, 2 = high, 3 = variable) |

## How to run

1. Install Python 3 and the required packages:

   ```
   pip install numpy pandas matplotlib scipy statsmodels
   ```

2. In the script, set `BASE_DIR` to the folder containing your data.
3. Run:

   ```
   python condition_comparison.py
   ```

## Output

Saved in the same folder as the script:

| File | Content |
|---|---|
| `anova_results.csv` | Test used, statistic and p-value per condition |
| `posthoc_results.csv` | Pairwise comparisons (empty if none were run) |
| `boxplot_conditions.png` | Gate times by group and condition |
| `qq_plots.png` | Q-Q plots per condition and group |
