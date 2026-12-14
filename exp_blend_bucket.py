"""Per-user blend weights: one RecVAE weight per user-history bucket instead of a single global weight.
Motivation (exp_breakdown.py): RecVAE wins on short histories, EASE-type models hold up on long ones.
Normalization is fixed to top-z (chosen on validation in exp_blend_val.py). Each bucket's weight is chosen on the
5,000 validation users of that bucket; dev is evaluated once. Buckets use the length of the model INPUT
(validation users: the 80% kept as input; dev users: their given history).
Usage: python exp_blend_bucket.py recvae edlae_l300_p0.2
"""
import sys, numpy as np, pandas as pd
from common import *
from log import log, bins

na, nb_ = sys.argv[1], sys.argv[2]
EDGES = [20, 50, 100, 200]                                    # buckets: <20, 20-50, 50-100, 100-200, 200+
NAMES = ["0-20", "20-50", "50-100", "100-200", "200+"]
WS = np.round(np.arange(0.3, 1.0001, 0.05), 2)
GLOBAL_W = 0.8                                                # exp_blend_val.py's choice, for comparison

X, uids, iids, dev, dev_rows, lab, n_lab = load()
Xd = X[dev_rows].tocsr()
val_rows, Xv_in, val_lab, _ = val_split(X, dev_rows)
val_n = np.array([max(len(s), 1) for s in val_lab])
dev_lab = [lab[u] for u in dev]; dev_n = np.array([n_lab[u] for u in dev])

def topz(S, Xin):
    """per-user standardization using that user's top-200 unseen scores; seen items -> -inf"""
    S = S.astype(np.float32); r, c = Xin.nonzero(); S[r, c] = -np.inf
    T = -np.partition(-S, 199, axis=1)[:, :200]
    S = (S - T.mean(1, keepdims=True)) / T.std(1, keepdims=True); S[r, c] = -np.inf
    return S

def recall_grid(A, B, Xin, labs, n):
    """per-user Recall@20 for every weight in WS -> array (len(WS), users)"""
    A0, B0 = np.where(np.isinf(A), 0, A), np.where(np.isinf(B), 0, B); seen = np.isinf(A)
    out = []
    for w in WS:
        S = w * A0 + (1 - w) * B0; S[seen] = -np.inf
        out.append(per_user_recall(topk(S, Xin), labs, n))
    return np.array(out)

def bucket(Xin): return np.searchsorted(EDGES, np.diff(Xin.indptr), side="right")

# --- choose weights on validation
A, B = topz(np.load(f"runs/valscores_{na}.npy"), Xv_in), topz(np.load(f"runs/valscores_{nb_}.npy"), Xv_in)
Rv = recall_grid(A, B, Xv_in, val_lab, val_n); del A, B
bv = bucket(Xv_in); gi = int(np.where(WS == GLOBAL_W)[0][0])
print(f"validation: global w={GLOBAL_W} -> {Rv[gi].mean():.4f}")
wb = []
for k, name in enumerate(NAMES):
    s = bv == k; m = Rv[:, s].mean(1); j = int(m.argmax()); wb.append(WS[j])
    print(f"  bucket {name:8s} n={s.sum():5d}  best w={WS[j]:.2f} val {m[j]:.4f} (global w: {m[gi]:.4f})  "
          f"curve: " + " ".join(f"{x:.3f}" for x in m[::2]), flush=True)
val_bucket = np.mean([Rv[WS.tolist().index(wb[k]), u] for u, k in enumerate(bv)])
print(f"validation with bucket weights: {val_bucket:.4f}  (optimistic: chosen on these users)")

# --- dev, evaluated once
A, B = topz(np.load(f"runs/devscores_{na}.npy"), Xd), topz(np.load(f"runs/devscores_{nb_}.npy"), Xd)
bd = bucket(Xd); wu = np.array(wb)[bd][:, None]
A0, B0 = np.where(np.isinf(A), 0, A), np.where(np.isinf(B), 0, B); seen = np.isinf(A)
S = wu * A0 + (1 - wu) * B0; S[seen] = -np.inf; top = topk(S, Xd)
Sg = GLOBAL_W * A0 + (1 - GLOBAL_W) * B0; Sg[seen] = -np.inf; topg = topk(Sg, Xd)
ra = per_user_recall(topk(A, Xd), dev_lab, dev_n); del A, B, A0, B0, S, Sg
rb, rg = per_user_recall(top, dev_lab, dev_n), per_user_recall(topg, dev_lab, dev_n)
hits = np.array([len(set(top[i]) & dev_lab[i]) for i in range(len(dev))]); paper = (hits / np.minimum(20, dev_n)).mean()
print(f"\ndev: {na} {ra.mean():.4f} | global blend {rg.mean():.4f} | bucket blend {rb.mean():.4f} (paper-style {paper:.4f})")
d = paired_bootstrap(rb, rg); print(f"  bucket vs global blend {d[0]:+.4f} [95% CI {d[1]:+.4f}, {d[2]:+.4f}]")
for k, name in enumerate(NAMES):
    s = bd == k; d = paired_bootstrap(rb[s], rg[s])
    print(f"    {name:8s} n={s.sum():5d} w={wb[k]:.2f}  {rg[s].mean():.4f} -> {rb[s].mean():.4f}  {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]")

import scipy.linalg as la
G = (X.T @ X).toarray().astype(np.float32); G[np.diag_indices_from(G)] += 300
P = la.inv(G, overwrite_a=True, check_finite=False); Bm = P / (-np.diag(P))[None, :]; np.fill_diagonal(Bm, 0); del G, P
r0 = per_user_recall(topk(np.asarray(Xd @ Bm, dtype=np.float32), Xd), dev_lab, dev_n); del Bm
m, lo, hi = paired_bootstrap(rb, r0); print(f"  bucket blend vs EASE-300 {m:+.4f} [95% CI {lo:+.4f}, {hi:+.4f}]")
pop = np.asarray(X.sum(0)).ravel(); rank = np.empty(len(pop), int); rank[np.argsort(-pop)] = np.arange(len(pop))
log(f"{na}+{nb_} per-bucket blend", "top-z; w per history bucket " + "/".join(f"{w:.2f}" for w in wb) + f" (val {val_bucket:.4f})",
    rb.mean(), hits.mean() / K, bins(top, dev, lab, rank), len(np.unique(top)),
    f"paper metric {paper:.4f}; vs EASE-300 {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
write_preds(top, dev, iids, f"runs/pred_bucket_{na}_{nb_}.csv")
