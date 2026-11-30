"""Results chart: dev Recall@20 of each milestone method, left to right in the order we tried them,
one line per metric definition (course score.py: hits / n; paper-style: hits / min(20, n)).

Data lives in results_summary.csv (one row per method, chronological). To add a new method, append a row:
    date,method,label,family,dev_recall,paper_recall,gain_vs_ease,ci_lo,ci_hi,show,note
  - dev_recall = official score.py number; paper_recall = hits / min(20, n) (both printed by recvae.py / exp_blend_val.py)
  - label = short x-axis name (use \\n for a line break); show = 1 to put it on the chart, 0 to keep it in the table only
    (small tweaks, re-runs with another seed, etc.)
  - gain_vs_ease / ci_lo / ci_hi: paired bootstrap vs EASE-300 (common.paired_bootstrap); kept for the report tables
Rows are plotted in file order, so append new methods at the end.
Then run:  python plot_results.py      -> figures/results.png and figures/results.svg
"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(HERE, "results_summary.csv"))
df = df[df["show"] == 1].reset_index(drop=True)
df["label"] = df["label"].fillna(df["method"]).str.replace("\\n", "\n", regex=False)

# palette: categorical slots 1-2 (validated CVD-safe pair on the light surface); text stays in ink colors
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e6e5e1"
SERIES = [("paper_recall", "Paper-style (hits / min(20, n))", "#eb6834", "s", 10),
          ("dev_recall", "Course metric (score.py: hits / n)", "#2a78d6", "o", -17)]
TARGET = 0.01

x = np.arange(len(df))
fig, ax = plt.subplots(figsize=(max(8, 1.25 * len(df) + 2.5), 5.6), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
base_idx = df.index[df["method"].str.contains("baseline", case=False)]
for col, name, c, m, dy in SERIES:
    yv = df[col].to_numpy(float)
    ax.plot(x, yv, color=c, lw=2, marker=m, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2, label=name, zorder=3)
    keep = {int(np.nanargmax(yv))} | ({int(base_idx[0])} if len(base_idx) else set())
    keep -= {0, len(df) - 1}                                # first and last points are labelled at the sides
    for i in sorted(keep):                                  # selective value labels: baseline and best
        if not np.isnan(yv[i]):
            ax.annotate(f"{yv[i]:.4f}", (x[i], yv[i]), xytext=(0, dy), textcoords="offset points",
                        ha="center", fontsize=9, color=INK2)
    ax.annotate(f"{yv[0]:.4f}", (x[0], yv[0]), xytext=(-10, 0), textcoords="offset points",
                ha="right", va="center", fontsize=9, color=INK2)
    ax.annotate(f"{name.split(' (')[0]}  {yv[-1]:.4f}", (x[-1], yv[-1]), xytext=(14, 0), textcoords="offset points",
                va="center", fontsize=9.5, color=INK)       # direct label + latest value at the line end

if len(base_idx):
    t = float(df.loc[base_idx[0], "dev_recall"]) + TARGET
    ax.axhline(t, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(x[0] + 0.35, t + 0.004, f"proposal target {t:.4f}", fontsize=8.5, color=INK2)

ax.set_xticks(x, df["label"], fontsize=9.5, color=INK)
ax.set_xlim(-0.6, len(df) - 1 + 1.9)                      # room for the end labels
vals = df[[s[0] for s in SERIES]].to_numpy(float)
ax.set_ylim(np.floor(np.nanmin(vals) * 20) / 20 - 0.02, np.nanmax(vals) + 0.02)
ax.set_ylabel("dev Recall@20 (10,000 users)", fontsize=9.5, color=INK2)
ax.tick_params(axis="y", colors=MUTED, labelsize=9); ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
fig.suptitle("IEOR 4577 — dev Recall@20 of each method, in the order tried", x=0.01, y=0.985, ha="left",
             fontsize=12, color=INK, fontweight="bold")
fig.legend(loc="upper left", bbox_to_anchor=(0.01, 0.94), ncol=2, frameon=False, fontsize=9, labelcolor=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.9))
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
for ext in ["png", "svg"]:
    fig.savefig(os.path.join(HERE, "figures", f"results.{ext}"), dpi=200, facecolor=SURFACE)
print("wrote figures/results.png and figures/results.svg")
