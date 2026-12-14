"""Numbers for the final demo (DEMO_PLAN.md section 3). Reads stored scores only; no model is retrained.
Writes runs/demo_*.csv:
  demo_candidates.csv  dev: share of held-out movies inside the blend's top-K, and the perfect-reranking ceiling
  demo_cold.csv        the same methods on validation users (never seen by RecVAE) vs dev users (seen), each vs EASE-300
  demo_groups.csv      dev gain over EASE-300 by history length, for RecVAE and for the reranker
Usage: python demo_data.py
"""
import numpy as np, pandas as pd, lightgbm as lgb, scipy.linalg as la
from common import *

X, uids, iids, dev, dev_rows, lab, n_lab = load()
Xd = X[dev_rows].tocsr()
val_rows, Xv_in, val_lab, Xfit = val_split(X, dev_rows)
val_n = np.array([max(len(s), 1) for s in val_lab])
dev_lab = [lab[u] for u in dev]; dev_n = np.array([n_lab[u] for u in dev])
RV = ["recvae", "recvae_s1", "recvae_s2"]

def topz(S, Xin):
    S = S.astype(np.float32); r, c = Xin.nonzero(); S[r, c] = -np.inf
    T = -np.partition(-S, 199, axis=1)[:, :200]
    S = (S - T.mean(1, keepdims=True)) / T.std(1, keepdims=True); S[r, c] = -1e9
    return S

def ease_scores(Xtr, Xin, lam=300):
    G = (Xtr.T @ Xtr).toarray().astype(np.float32); G[np.diag_indices_from(G)] += lam
    P = la.inv(G, overwrite_a=True, check_finite=False); B = P / (-np.diag(P))[None, :]; np.fill_diagonal(B, 0); del G, P
    return np.asarray(Xin @ B, dtype=np.float32)

def methods(split):
    Xin, labs, n = (Xv_in, val_lab, val_n) if split == "val" else (Xd, dev_lab, dev_n)
    rec = lambda S: per_user_recall(topk(S, Xin), labs, n)
    out = {"EASE (λ=300)": rec(ease_scores(Xfit if split == "val" else X, Xin))}; print(f"  {split}: EASE", flush=True)
    E = topz(np.load(f"runs/{split}scores_edlae_l300_p0.2.npy"), Xin)
    R = [topz(np.load(f"runs/{split}scores_{m}.npy"), Xin) for m in RV]
    out["RecVAE (seed 0)"] = rec(R[0])
    out["RecVAE + EDLAE"] = rec(0.8 * R[0] + 0.2 * E)
    out["3 seeds + EDLAE"] = rec(0.8 * np.mean(R, 0) + 0.2 * E)
    return out, 0.8 * R[0] + 0.2 * E

# ---- validation users: reranker out-of-fold, same folds and params as exp_rerank.py
V = np.load("runs/rerank_feats_val.npz"); F, y, C = V["F"], V["y"], V["C"]; nv, NC, nf = F.shape
P = dict(objective="lambdarank", metric="ndcg", eval_at=[20], lambdarank_truncation_level=40, learning_rate=0.05,
         num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
         verbose=-1, seed=0)
ds = lambda idx: lgb.Dataset(F[idx].reshape(-1, nf), y[idx].ravel(), group=[NC] * len(idx))
folds = np.random.default_rng(0).permutation(nv) % 5; oof = np.zeros((nv, NC))
for k in range(5):
    tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
    m = lgb.train(P, ds(tr), 2000, valid_sets=[ds(te)], callbacks=[lgb.early_stopping(100, verbose=False)])
    oof[te] = m.predict(F[te].reshape(-1, nf), num_iteration=m.best_iteration).reshape(-1, NC)
val, _ = methods("val")
val["Reranker"] = per_user_recall(np.take_along_axis(C, np.argsort(-oof, 1)[:, :K], 1), val_lab, val_n)

dv, Sd = methods("dev")
pr = pd.read_csv("runs/pred_rerank.csv"); imap = pd.Series(np.arange(len(iids)), index=iids)
top = imap[pr.item_id.values].to_numpy().reshape(len(dev), -1)[:, :K]
assert (pr.user_id.values.reshape(len(dev), -1)[:, 0] == dev).all()
dv["Reranker"] = per_user_recall(top, dev_lab, dev_n)

rows = []
for split, d in [("validation (unseen by RecVAE)", val), ("dev (histories in training)", dv)]:
    for name, r in d.items():
        g = paired_bootstrap(r, d["EASE (λ=300)"])
        rows.append(dict(split=split, method=name, recall=r.mean(), gain_vs_ease=g[0], ci_lo=g[1], ci_hi=g[2]))
        print(f"{split:30s} {name:18s} {r.mean():.4f}  vs EASE {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]")
pd.DataFrame(rows).to_csv("runs/demo_cold.csv", index=False)

# ---- dev: candidate recall of the single-seed blend and the perfect-reranking ceiling
order = np.argsort(-Sd, 1)[:, :500]; tot = sum(len(s) for s in dev_lab); rows = []
hit = np.array([[c in dev_lab[i] for c in order[i]] for i in range(len(dev))])
for k in [20, 50, 100, 200, 300, 500]:
    h = hit[:, :k].sum(1)
    rows.append(dict(k=k, share_of_heldout=h.sum() / tot, ceiling_recall20=(np.minimum(h, 20) / dev_n).mean()))
print(pd.DataFrame(rows).to_string(index=False)); pd.DataFrame(rows).to_csv("runs/demo_candidates.csv", index=False)

# ---- dev: gain over EASE by history length
hl = np.diff(Xd.indptr); rows = []
for lo, hi in [(0, 20), (20, 50), (50, 100), (100, 200), (200, 10**9)]:
    s = (hl >= lo) & (hl < hi)
    for name in ["RecVAE (seed 0)", "Reranker"]:
        g = paired_bootstrap(dv[name][s], dv["EASE (λ=300)"][s])
        rows.append(dict(group=f"{lo}-{hi if hi < 10**9 else ''}", users=int(s.sum()), method=name,
                         ease=dv["EASE (λ=300)"][s].mean(), model=dv[name][s].mean(), gain=g[0], ci_lo=g[1], ci_hi=g[2]))
print(pd.DataFrame(rows).to_string(index=False)); pd.DataFrame(rows).to_csv("runs/demo_groups.csv", index=False)
