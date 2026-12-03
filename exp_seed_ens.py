"""PLAN item 4: larger RecVAE seed ensemble (+ snapshot averages, + masked RecVAE), blended with EDLAE.

Members are combined as the mean of their top-z scores (same normalization as exp_rerank.py), then blended
w * ensemble + (1 - w) * EDLAE(l300 p0.2). w and the member set are compared on the 5,000 validation users.
Caveat: a best-epoch member's validation score is optimistically biased (its epoch was picked on these users);
a snapshot member's is not. So validation slightly favours best-epoch members (seed 3: snap val -0.0013 but dev +0.0028).
Dev is scored once for the chosen set, and only if its validation gain over the current 3-seed blend is significant.
Usage: python exp_seed_ens.py
"""
import numpy as np
from common import *

X, uids, iids, dev, dev_rows, lab, n_lab = load()
Xd = X[dev_rows].tocsr()
val_rows, Xv_in, val_lab, _ = val_split(X, dev_rows)
val_n = np.array([max(len(s), 1) for s in val_lab])
dev_lab = [lab[u] for u in dev]; dev_n = np.array([n_lab[u] for u in dev])

def topz(S, Xin):
    S = S.astype(np.float32); r, c = Xin.nonzero(); S[r, c] = -np.inf
    T = -np.partition(-S, 199, axis=1)[:, :200]
    S = (S - T.mean(1, keepdims=True)) / T.std(1, keepdims=True); S[r, c] = -1e9
    return S

def rec(S, Xin, labs, n): return per_user_recall(topk(S, Xin), labs, n)

# ---- 1. seed 4 on dev (scored by recvae.py already; here only the paired CIs) ----
r = {m: rec(np.load(f"runs/devscores_{m}.npy").astype(np.float32), Xd, dev_lab, dev_n)
     for m in ["recvae", "recvae_s4", "recvae_s4_snap"]}
for a, b in [("recvae_s4_snap", "recvae_s4"), ("recvae_s4", "recvae"), ("recvae_s4_snap", "recvae")]:
    d = paired_bootstrap(r[a], r[b]); print(f"dev {a} {r[a].mean():.4f} vs {b} {r[b].mean():.4f}: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]")

# ---- 2. ensembles on validation ----
SETS = {
    "E0 seeds 0-2 (current)":            ["recvae", "recvae_s1", "recvae_s2"],
    "E1 seeds 0-4 best epoch":           ["recvae", "recvae_s1", "recvae_s2", "recvae_s3", "recvae_s4"],
    "E2 seeds 0-2 + s3/s4 snap":         ["recvae", "recvae_s1", "recvae_s2", "recvae_s3_snap", "recvae_s4_snap"],
    "E3 E2 + masked":                    ["recvae", "recvae_s1", "recvae_s2", "recvae_s3_snap", "recvae_s4_snap", "B_mask"],
    "E4 E1 + s3/s4 snap + masked":       ["recvae", "recvae_s1", "recvae_s2", "recvae_s3", "recvae_s4", "recvae_s3_snap", "recvae_s4_snap", "B_mask"],
}
WS = [0.6, 0.7, 0.8, 0.9, 1.0]

def run(split, members, ws):
    Xin, labs, n = (Xv_in, val_lab, val_n) if split == "val" else (Xd, dev_lab, dev_n)
    acc = None
    for m in members:
        z = topz(np.load(f"runs/{split}scores_{m}.npy"), Xin)
        acc = z if acc is None else acc + z
    acc /= len(members)
    E = topz(np.load(f"runs/{split}scores_edlae_l300_p0.2.npy"), Xin)
    return {w: rec(w * acc + (1 - w) * E, Xin, labs, n) for w in ws}

print("\nvalidation (course Recall@20), w = weight on the RecVAE ensemble")
res = {}
for name, mem in SETS.items():
    out = run("val", mem, WS); res[name] = out
    print(f"{name:32s} " + "  ".join(f"w{w}:{out[w].mean():.4f}" for w in WS), flush=True)
ref = res["E0 seeds 0-2 (current)"][0.8]
print("\nbest w per set, vs E0 at w=0.8 (paired bootstrap over validation users)")
best = {}
for name, out in res.items():
    w = max(out, key=lambda k: out[k].mean()); best[name] = w
    d = paired_bootstrap(out[w], ref); print(f"{name:32s} w={w}  {out[w].mean():.4f}  {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]")
np.save("runs/seed_ens_val_best.npy", np.array([(k, best[k]) for k in best], dtype=object), allow_pickle=True)
