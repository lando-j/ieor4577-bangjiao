"""Branch A (PLAN item 3): RP3beta (Paudel et al. 2017; Dacrema et al. 2019 baseline).
Random walk item -> user -> item with transition probabilities raised to alpha, then each target item divided by
popularity^beta; optionally keep the top-k neighbours per item and L1-normalise rows.
X is binary, so W = D_i^-a X^T D_u^-a X (then / pop_j^beta, zero diagonal).
Tuned on the 5,000 validation users (fit on Xfit); dev side refit on X. Saves runs/{val,dev}scores_A_rp3b.npy.
Usage: python A_rp3beta.py [alphas betas ks]   e.g. python A_rp3beta.py 0.8,1.0 0.5,0.6,0.7,0.8 0,200
"""
import sys, numpy as np, scipy.sparse as sp, time
from common import *

X, uids, iids, dev, dev_rows, lab, n_lab = load()
Xd = X[dev_rows].tocsr()
val_rows, Xv_in, val_lab, Xfit = val_split(X, dev_rows)
val_n = np.array([max(len(s), 1) for s in val_lab])
dev_lab = [lab[u] for u in dev]; dev_n = np.array([n_lab[u] for u in dev])

def gram(Xs, a):
    du = np.asarray(Xs.sum(1)).ravel(); di = np.asarray(Xs.sum(0)).ravel()
    Y = sp.diags(np.power(np.maximum(du, 1), -a).astype(np.float32)) @ Xs
    G = (Xs.T @ Y).toarray().astype(np.float32)
    G *= np.power(np.maximum(di, 1), -a).astype(np.float32)[:, None]
    return G, di

def weights(G, di, b, k):
    W = G / np.power(np.maximum(di, 1), b).astype(np.float32)[None, :]
    np.fill_diagonal(W, 0)
    if k:
        thr = -np.partition(-W, k - 1, axis=1)[:, k - 1:k]
        W[W < thr] = 0
        W /= np.maximum(W.sum(1, keepdims=True), 1e-12)
    return W

def recall(W, Xin, labs, n):
    S = np.asarray(Xin @ W, dtype=np.float32)
    return per_user_recall(topk(S, Xin), labs, n).mean(), S

best = (-1, None)
AL, BE, KS = ([float(x) for x in sys.argv[1].split(",")], [float(x) for x in sys.argv[2].split(",")], [int(x) for x in sys.argv[3].split(",")]) \
    if len(sys.argv) > 3 else ([0.5, 0.8, 1.0], [0.2, 0.3, 0.4, 0.5], [0, 200, 1000])
for a in AL:
    t = time.time(); G, di = gram(Xfit, a)
    for b in BE:
        for k in KS:
            W = weights(G, di, b, k); v, _ = recall(W, Xv_in, val_lab, val_n); del W
            print(f"alpha {a} beta {b} k {k or 'all':>4}  val Recall@20 {v:.4f}", flush=True)
            if v > best[0]: best = (v, (a, b, k))
    del G; print(f"  ({time.time()-t:.0f}s)", flush=True)

a, b, k = best[1]
print(f"\nchosen on val: alpha {a} beta {b} k {k} (val {best[0]:.4f})", flush=True)
G, di = gram(Xfit, a); W = weights(G, di, b, k); del G
v, S = recall(W, Xv_in, val_lab, val_n); del W
np.save("runs/valscores_A_rp3b.npy", S.astype(np.float16)); del S
G, di = gram(X, a); W = weights(G, di, b, k); del G
S = np.asarray(Xd @ W, dtype=np.float32); del W
r = per_user_recall(topk(S, Xd), dev_lab, dev_n)
print(f"dev Recall@20 (standalone RP3beta) {r.mean():.4f}", flush=True)
np.save("runs/devscores_A_rp3b.npy", S.astype(np.float16))
