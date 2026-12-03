"""Branch A (PLAN item 3): iALS (Hu et al. 2008; re-tuned baseline per Rendle et al. 2022) via `implicit` (CPU).
Validation side: fit on Xfit, whose last 5,000 rows are the validation users' 80% inputs (val_split order), so their
user factors come from the fit (same exposure as EASE). Dev side: refit on X, dev users = dev_rows.
Staged tuning on validation course Recall@20: (reg x alpha) at 256 factors, then the factor count.
Saves runs/{val,dev}scores_A_ials.npy.
Usage: OPENBLAS_NUM_THREADS=1 python A_ials.py
"""
import os, time, numpy as np
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from implicit.cpu.als import AlternatingLeastSquares
from common import *

X, uids, iids, dev, dev_rows, lab, n_lab = load()
Xd = X[dev_rows].tocsr()
val_rows, Xv_in, val_lab, Xfit = val_split(X, dev_rows)
val_n = np.array([max(len(s), 1) for s in val_lab])
dev_lab = [lab[u] for u in dev]; dev_n = np.array([n_lab[u] for u in dev])
nv = len(val_rows); Xfit = Xfit.tocsr().astype(np.float32)

def fit(Xs, f, reg, alpha, it=15):
    m = AlternatingLeastSquares(factors=f, regularization=reg, alpha=alpha, iterations=it, num_threads=6,
                                random_state=0, calculate_training_loss=False)
    m.fit(Xs, show_progress=False); return m

def val_score(f, reg, alpha):
    m = fit(Xfit, f, reg, alpha)
    S = (m.user_factors[-nv:] @ m.item_factors.T).astype(np.float32)
    return per_user_recall(topk(S, Xv_in), val_lab, val_n).mean(), S

best = (-1, None)
def trial(f, reg, alpha):
    global best
    t = time.time(); v, _ = val_score(f, reg, alpha)
    print(f"factors {f:4d} reg {reg:6g} alpha {alpha:4g}  val Recall@20 {v:.4f}  ({time.time()-t:.0f}s)", flush=True)
    if v > best[0]: best = (v, (f, reg, alpha))
# grid 0 (reg 1; alpha 1/3/10 -> 0.149/0.210/0.265) showed recall still rising with alpha
for reg in [10, 50, 200]:
    for alpha in [10, 30, 100]:
        trial(256, reg, alpha)
f0, reg0, a0 = best[1]
for f in [128, 512, 1024]:
    trial(f, reg0, a0)
f1 = best[1][0]
if f1 != f0:                       # re-check reg around the best at the new size
    for reg in [reg0 / 3, reg0 * 3]: trial(f1, reg, a0)
f, reg, alpha = best[1]
print(f"\nchosen on val: factors {f} reg {reg} alpha {alpha} (val {best[0]:.4f})", flush=True)
_, S = val_score(f, reg, alpha); np.save("runs/valscores_A_ials.npy", S.astype(np.float16)); del S
m = fit(X.tocsr().astype(np.float32), f, reg, alpha)
S = (m.user_factors[dev_rows] @ m.item_factors.T).astype(np.float32)
print(f"dev Recall@20 (standalone iALS) {per_user_recall(topk(S, Xd), dev_lab, dev_n).mean():.4f}", flush=True)
np.save("runs/devscores_A_ials.npy", S.astype(np.float16))
