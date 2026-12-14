"""Figures for the final demo deck (DEMO_PLAN.md). Static PNGs in figures/demo/, styled to match the slides:
white surface, Times New Roman, navy text, palette blue/orange/green (validated with the dataviz validator).
Inputs: results_summary.csv, runs/demo_*.csv (demo_data.py), runs/popularity_report.md numbers, training-curve JSONs.
Usage: python make_demo_figs.py
"""
import json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "figures/demo"; os.makedirs(OUT, exist_ok=True)
NAVY, GRAY, GRID = "#172B42", "#617184", "#E6EBF0"
BLUE, ORANGE, GREEN, LIGHT = "#2468C9", "#B76823", "#008A6E", "#C9D3DE"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 13, "text.color": NAVY, "axes.labelcolor": GRAY,
                     "xtick.color": GRAY, "ytick.color": GRAY, "axes.edgecolor": GRID, "axes.linewidth": 1,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": "white"})
W, H = 7.4, 4.1                                      # left-hand image area on a 13.33 x 7.5 in slide

def hgrid(ax): ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
def vgrid(ax): ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
def save(fig, name): fig.savefig(f"{OUT}/{name}.png"); plt.close(fig); print("saved", name)

S = pd.read_csv("results_summary.csv"); S = S[S.show == 1].reset_index(drop=True)
S["lab"] = S.label.str.replace("\\n", "\n", regex=False)

# ---- ladder (course metric), optionally only the first n steps, with highlighted steps
def ladder(name, n=None, hi=(), note=None):
    d = S if n is None else S.iloc[:n]
    fig, ax = plt.subplots(figsize=(W, H)); x = np.arange(len(d))
    cols = [BLUE if i in hi else LIGHT for i in range(len(d))]
    ax.bar(x, d.dev_recall, width=0.55, color=cols, zorder=2)
    for i, v in enumerate(d.dev_recall):
        ax.text(i, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=12, zorder=4, bbox=dict(fc="white", ec="none", pad=0.6),
                color=NAVY if i in hi else GRAY, fontweight="bold" if i in hi else "normal")
    ax.set_xticks(x, d.lab, fontsize=10.5 if len(d) > 6 else 12.5); ax.set_ylim(0, 0.44)
    ax.set_ylabel("dev Recall@20 (course metric)"); hgrid(ax); ax.tick_params(length=0)
    if note: ax.axhline(note[0], color=ORANGE, lw=1.5, ls=(0, (4, 3)), zorder=1); ax.text(-0.3, note[0] - 0.008, note[1], color=ORANGE, ha="left", va="top", fontsize=12)
    save(fig, name)

ladder("f12_ladder_early", n=3, hi=(0, 1, 2))
ladder("f22_ladder_recvae", n=7, hi=(6,), note=(0.3651, "goal: EASE + 0.01"))
d = S.iloc[::-1].reset_index(drop=True); fig, ax = plt.subplots(figsize=(6.2, 4.6)); y = np.arange(len(d)); n = len(d)
hi = {n - 1 - 2, n - 1 - 9}
ax.barh(y, d.dev_recall, height=0.55, color=[BLUE if i in hi else LIGHT for i in y], zorder=2)
for i, v in enumerate(d.dev_recall): ax.text(v - 0.005, i, f"{v:.3f}", va="center", ha="right", fontsize=11.5, color="white" if i in hi else NAVY, fontweight="bold" if i in hi else "normal", zorder=4)
ax.set_yticks(y, d.lab.str.replace("\n", " ", regex=False), fontsize=11.5); ax.set_xlim(0, 0.40); ax.tick_params(length=0)
ax.axvline(0.3651, color=ORANGE, lw=1.5, ls=(0, (4, 3)), zorder=1); ax.text(0.3651, n - 0.4, "proposal goal", color=ORANGE, fontsize=11, ha="center", va="bottom")
ax.set_xlabel("dev Recall@20 (course metric)"); vgrid(ax); save(fig, "f61_ladder_full")

# ---- popularity: where the slots go vs where the answers are; and how often each band's slots hit
bands = ["1–100", "101–500", "501–2k", "2k+"]
truth, ease_slots = [30.6, 33.1, 26.9, 9.5], [51.4, 37.1, 10.9, 0.6]
prec = [19.4, 16.9, 15.8, 15.5]
fig, (a, b) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.35})
x = np.arange(4); w = 0.34
a.bar(x - w / 2 - 0.01, truth, w, color=LIGHT, label="held-out movies", zorder=2)
a.bar(x + w / 2 + 0.01, ease_slots, w, color=BLUE, label="EASE top-20 slots", zorder=2)
a.set_xticks(x, bands, fontsize=11); a.set_ylabel("share (%)"); hgrid(a); a.tick_params(length=0)
a.legend(frameon=False, fontsize=11, loc="upper right"); a.set_title("Where slots go vs. answers", fontsize=13, color=NAVY, loc="left")
a.set_xlabel("popularity rank of the movie")
b.bar(x, prec, 0.5, color=BLUE, zorder=2)
for i, v in enumerate(prec): b.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=11, color=NAVY)
b.set_xticks(x, bands, fontsize=11); b.set_ylim(0, 23); hgrid(b); b.tick_params(length=0)
b.set_title("Hit rate per slot", fontsize=13, color=NAVY, loc="left"); b.set_xlabel("popularity rank of the movie")
save(fig, "f13_popularity")

# ---- metric: same predictions, two definitions, vs published numbers
fig, ax = plt.subplots(figsize=(W, H))
models = ["EASE", "Mult-VAE", "RecVAE"]; course = [0.3551, 0.3575, 0.3784]; paper = [0.3947, 0.3920, 0.4172]
pub = {"Mult-VAE": 0.395, "RecVAE": 0.414}
x = np.arange(3); w = 0.32
ax.bar(x - w / 2 - 0.01, course, w, color=LIGHT, label="course metric: hits / n", zorder=2)
ax.bar(x + w / 2 + 0.01, paper, w, color=BLUE, label="paper metric: hits / min(20, n)", zorder=2)
for i, m in enumerate(models):
    ax.text(i - w / 2 - 0.01, course[i] + 0.005, f"{course[i]:.3f}", ha="center", fontsize=11, color=GRAY)
    ax.text(i + w / 2 + 0.01, paper[i] + 0.005, f"{paper[i]:.3f}", ha="center", fontsize=11, color=NAVY)
    if m in pub:
        ax.plot([i + 0.01, i + w + 0.04], [pub[m]] * 2, color=ORANGE, lw=2.5, zorder=3)
        ax.text(i + w + 0.07, pub[m], f"published\n{pub[m]:.3f}", color=ORANGE, fontsize=10.5, va="center")
ax.set_xticks(x, models, fontsize=13); ax.set_ylim(0.30, 0.44); ax.set_ylabel("dev Recall@20"); hgrid(ax); ax.tick_params(length=0)
ax.legend(frameon=False, fontsize=11, loc="upper left"); save(fig, "f14_metric")

# ---- Mult-VAE annealing: fast vs paper schedule (validation curves)
fig, ax = plt.subplots(figsize=(W, H))
for f, c, lab in [("runs/vae_base.json", GRAY, "fast KL annealing (default)"), ("runs/paper.json", BLUE, "paper schedule (slow annealing)")]:
    d = json.load(open(f)); v = np.array(d["val_curve"]); ax.plot(v[:, 0], v[:, -1], color=c, lw=2, solid_capstyle="round")
    ax.text(v[-1, 0] + 4, v[-1, -1], lab, color=c, fontsize=12, va="center")
ax.axhline(0.3349, color=ORANGE, lw=1.5, ls=(0, (4, 3))); ax.text(280, 0.3343, "EASE on the same validation users", color=ORANGE, fontsize=11, va="top", ha="right")
ax.set_xlabel("epoch"); ax.set_ylabel("validation Recall@20"); ax.set_xlim(0, 285); hgrid(ax)
save(fig, "f21_annealing")

# ---- gain over EASE by history length (dev), with CIs
G = pd.read_csv("runs/demo_groups.csv"); grp = list(dict.fromkeys(G.group)); glab = [g.replace("200-", "200+") for g in grp]
def groups(name, methods):
    fig, ax = plt.subplots(figsize=(W, H)); x = np.arange(len(grp)); off = {1: [0], 2: [-0.13, 0.13]}[len(methods)]
    for (m, c, lab), o in zip(methods, off):
        g = G[G.method == m]
        ax.errorbar(x + o, g.gain, yerr=[g.gain - g.ci_lo, g.ci_hi - g.gain], fmt="o", color=c, ms=8, mec="white", mew=2,
                    elinewidth=2, capsize=0, label=lab, zorder=3)
    ax.axhline(0, color=GRAY, lw=1); ax.set_xticks(x, glab); ax.set_xlabel("user history length (movies)")
    ax.set_ylabel("gain over EASE, dev Recall@20"); hgrid(ax); ax.tick_params(length=0)
    if len(methods) > 1: ax.legend(frameon=False, fontsize=12)
    save(fig, name)
groups("f23_groups_recvae", [("RecVAE (seed 0)", BLUE, "RecVAE")])
groups("f32_groups_reranker", [("RecVAE (seed 0)", LIGHT, "RecVAE alone"), ("Reranker", BLUE, "final reranker")])

# ---- seeds: blend recall vs number of RecVAE seeds averaged
fig, ax = plt.subplots(figsize=(W, H))
ax.plot([1, 3, 5], [0.3615, 0.3631, 0.3631], color=BLUE, lw=2, marker="o", ms=9, mec="white", mew=2, label="validation")
ax.plot([1, 3], [0.3828, 0.3864], color=GREEN, lw=2, marker="o", ms=9, mec="white", mew=2, label="dev")
for x_, y_, c in [(1, 0.3615, BLUE), (3, 0.3631, BLUE), (5, 0.3631, BLUE), (1, 0.3828, GREEN), (3, 0.3864, GREEN)]:
    ax.text(x_, y_ + 0.0012, f"{y_:.4f}", ha="center", fontsize=11, color=NAVY)
ax.text(5, 0.3631 + 0.004, "5 vs 3 seeds: +0.0000\n[−0.0018, +0.0021]\n(dev not scored)", ha="center", fontsize=10.5, color=GRAY, va="bottom")
ax.set_xticks([1, 3, 5]); ax.set_xlim(0.4, 5.8); ax.set_ylim(0.355, 0.392); ax.set_xlabel("RecVAE seeds averaged (blended with EDLAE)")
ax.set_ylabel("Recall@20"); hgrid(ax); ax.legend(frameon=False, fontsize=12, loc="center left"); save(fig, "f24_seeds")

# ---- candidates: share of answers inside the top-K, and the perfect-reranking ceiling
Cd = pd.read_csv("runs/demo_candidates.csv")
fig, ax = plt.subplots(figsize=(W, H))
ax.plot(Cd.k, Cd.ceiling_recall20, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2)
ax.axhline(0.3891, color=GREEN, lw=1.5, ls=(0, (4, 3))); ax.text(500, 0.3891 - 0.012, "learned reranker 0.389", color=GREEN, ha="right", va="top", fontsize=12)
r = Cd[Cd.k == 100].iloc[0]
ax.annotate(f"top 100 hold {r.share_of_heldout:.0%} of the answers\nperfect reranking: {r.ceiling_recall20:.2f}", (100, r.ceiling_recall20),
            (150, 0.52), fontsize=12, color=NAVY, arrowprops=dict(arrowstyle="-", color=GRAY, lw=1))
ax.text(32, 0.3828 - 0.012, "K = 20: the blend itself", fontsize=11, color=GRAY, va="top")
ax.set_xlabel("candidates kept per user (K)"); ax.set_ylabel("best reachable Recall@20 (dev)"); ax.set_ylim(0.3, 0.9); hgrid(ax)
save(fig, "f31_candidates")

# ---- forest plot of the ideas that did not help
Fo = pd.read_csv("runs/demo_forest.csv")[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(4.6, 4.6)); y = np.arange(len(Fo))
cols = [ORANGE if r.ci_hi < 0 else BLUE for r in Fo.itertuples()]
for i, r in Fo.iterrows():
    ax.plot([r.ci_lo, r.ci_hi], [i, i], color=cols[i], lw=2, solid_capstyle="round")
    ax.plot(r.gain, i, "o", color=cols[i], ms=8, mec="white", mew=2)
ax.axvline(0, color=GRAY, lw=1); ax.set_yticks(y, Fo.idea, fontsize=12.5); ax.tick_params(length=0)
ax.set_xlabel("change in Recall@20 vs. current best (95% CI)"); vgrid(ax); ax.set_xlim(-0.0085, 0.0065); ax.set_xticks([-0.008, -0.004, 0, 0.004])
save(fig, "f41_forest")

# ---- correlation with the blend vs gain as a reranker feature
P = pd.DataFrame([("RecVAE re-scoring", 0.93, -0.0002, -0.0021, 0.0018), ("masked RecVAE", 0.85, 0.0002, -0.0018, 0.0024),
                  ("iALS", 0.73, -0.0004, -0.0024, 0.0017), ("RP3beta", 0.60, -0.0002, -0.0024, 0.0020),
                  ("co-occurrence consistency", 0.56, 0.0004, -0.0015, 0.0023)], columns=["m", "r", "g", "lo", "hi"])
fig, ax = plt.subplots(figsize=(W, H))
for p in P.itertuples():
    ax.plot([p.r, p.r], [p.lo, p.hi], color=BLUE, lw=2, solid_capstyle="round"); ax.plot(p.r, p.g, "o", color=BLUE, ms=8, mec="white", mew=2)
    up = p.m not in ("RP3beta", "masked RecVAE"); ax.text(p.r, (p.hi + 0.0003) if up else (p.lo - 0.0003), p.m, fontsize=11.5, color=NAVY, ha="center", va="bottom" if up else "top")
ax.axhline(0, color=GRAY, lw=1); ax.set_xlim(0.5, 1.0); ax.set_ylim(-0.004, 0.0045)
ax.set_xlabel("correlation with the current blend (on candidates)"); ax.set_ylabel("reranker gain (95% CI)"); hgrid(ax)
save(fig, "f42_diversity")

# ---- snapshot: best epoch on validation vs average of the last 10 epochs (seed 4)
d = json.load(open("runs/recvae_s4.json")); h = np.array(d["hist"]); ep, v = h[:, 0], h[:, -1]
fig, (a, b) = plt.subplots(1, 2, figsize=(W, H), gridspec_kw={"width_ratios": [1.9, 1], "wspace": 0.35})
a.axvspan(40.5, 50.5, color=GREEN, alpha=0.10, lw=0)
a.plot(ep[9:], v[9:], color=GRAY, lw=2); be = int(d["best_epoch"])
a.plot(be, v[be - 1], "o", color=ORANGE, ms=9, mec="white", mew=2); a.text(be - 1.2, v[be - 1], "best epoch", color=ORANGE, ha="right", va="center", fontsize=11.5)
a.plot([40.5, 50.5], [d["snap_val"]] * 2, color=GREEN, lw=2.5); a.text(45.5, 0.3495, "average of\nlast 10", color=GREEN, ha="center", va="center", fontsize=11.5)
a.set_xlabel("epoch (seed 4)"); a.set_ylabel("validation Recall@20"); hgrid(a); a.set_title("Validation picks the best epoch", fontsize=13, loc="left")
vals = [d["dev_recall"], d["snap_dev"]]
b.bar([0, 1], vals, 0.5, color=[ORANGE, GREEN], zorder=2)
for i, val in enumerate(vals): b.text(i, val + 0.0004, f"{val:.4f}", ha="center", fontsize=11.5, color=NAVY)
b.set_xticks([0, 1], ["best\nepoch", "last-10\naverage"]); b.set_ylim(0.375, 0.384); hgrid(b); b.tick_params(length=0)
b.set_title("Dev disagrees", fontsize=13, loc="left")
save(fig, "f51_snapshot")

# ---- seen vs unseen users: gain over EASE
Cc = pd.read_csv("runs/demo_cold.csv"); Cc = Cc[Cc.method != "EASE (λ=300)"]
meth = list(dict.fromkeys(Cc.method)); fig, ax = plt.subplots(figsize=(W, H)); x = np.arange(len(meth))
for (sp, c, lab), o in zip([("dev (histories in training)", LIGHT, "dev users (histories in training)"),
                            ("validation (unseen by RecVAE)", BLUE, "validation users (never seen)")], [-0.13, 0.13]):
    g = Cc[Cc.split == sp].set_index("method").loc[meth]
    ax.errorbar(x + o, g.gain_vs_ease, yerr=[g.gain_vs_ease - g.ci_lo, g.ci_hi - g.gain_vs_ease], fmt="o", color=c if c != LIGHT else GRAY,
                ms=8, mec="white", mew=2, elinewidth=2, capsize=0, label=lab, zorder=3)
    if c == BLUE:
        for i, val in enumerate(g.gain_vs_ease): ax.text(i + o + 0.08, val, f"+{val:.3f}", fontsize=11, color=NAVY, va="center")
ax.set_xticks(x, [m.replace(" + ", "\n+ ") for m in meth]); ax.set_ylim(0.012, 0.042); ax.set_ylabel("gain over EASE, Recall@20")
hgrid(ax); ax.tick_params(length=0); ax.legend(frameon=False, fontsize=11.5, loc="upper left"); save(fig, "f52_cold")
