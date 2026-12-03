"""[Branch B] Does a new base model add information to the reranker? Adds its top-z score and rank among the 100
candidates to the 25 base features (runs/rerank_feats_*.npz), same folds and LightGBM settings as exp_rerank.py,
5-fold OOF course Recall@20 on the 5,000 validation users vs the base set. Dev is scored once, only if the validation
CI excludes 0. No log() call (branch rule): results are printed.
Usage: python B_rerank.py B_mask
"""
import sys, numpy as np, lightgbm as lgb, scipy.linalg as la
from common import *

tag = sys.argv[1]
X, uids, iids, dev, dev_rows, lab, n_lab = load()
Xd = X[dev_rows].tocsr()
val_rows, Xv_in, val_lab, _ = val_split(X, dev_rows)
val_n = np.array([max(len(s), 1) for s in val_lab])
dev_lab = [lab[u] for u in dev]; dev_n = np.array([n_lab[u] for u in dev])
V, Dv = np.load("runs/rerank_feats_val.npz"), np.load("runs/rerank_feats_dev.npz")
names0 = list(V["names"]); Fv, yv, Cv, Fd, Cd = V["F"], V["y"], V["C"], Dv["F"], Dv["C"]
nv, NC, _ = Fv.shape

def topz(S, Xin):
    S = S.astype(np.float32); r, c = Xin.nonzero(); S[r, c] = -np.inf
    T = -np.partition(-S, 199, axis=1)[:, :200]
    return (S - T.mean(1, keepdims=True)) / T.std(1, keepdims=True)
def crank(A):
    o = np.argsort(-A, 1); R = np.empty_like(o); R[np.arange(len(A))[:, None], o] = np.arange(A.shape[1]); return R
def feats(pre, Xin, C):
    S = topz(np.load(f"runs/{pre}scores_{tag}.npy"), Xin)[np.arange(len(C))[:, None], C]
    return np.stack([S, crank(S)], -1).astype(np.float32)
Ev, Ed = feats("val", Xv_in, Cv), feats("dev", Xd, Cd)
nm = names0 + [tag, tag + "_rank"]
Av, Ad = np.concatenate([Fv, Ev], -1), np.concatenate([Fd, Ed], -1)
bl = names0.index("blend"); rv = names0.index("rv_mean")
print(f"corr on validation candidates: with blend {np.corrcoef(Ev[..., 0].ravel(), Fv[..., bl].ravel())[0, 1]:.3f}, "
      f"with RecVAE 3-seed mean {np.corrcoef(Ev[..., 0].ravel(), Fv[..., rv].ravel())[0, 1]:.3f}")
top_new = np.take_along_axis(Cv, np.argsort(-Ev[..., 0], 1)[:, :K], 1)
print(f"{tag} alone, reranking the candidates (validation): {per_user_recall(top_new, val_lab, val_n).mean():.4f}")

P = dict(objective="lambdarank", metric="ndcg", eval_at=[20], lambdarank_truncation_level=40, learning_rate=0.05,
         num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
         verbose=-1, seed=0)
folds = np.random.default_rng(0).permutation(nv) % 5
def ds(F, idx, n): return lgb.Dataset(F[idx].reshape(-1, F.shape[-1]), yv[idx].ravel(), group=[NC] * len(idx), feature_name=n)
def top_of(S, C): return np.take_along_axis(C, np.argsort(-S, 1)[:, :K], 1)
res, iters = {}, {}
for name, A, n in [("base", Fv, names0), ("+" + tag, Av, nm)]:
    oof, its = np.zeros((nv, NC)), []
    for k in range(5):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        m = lgb.train(P, ds(A, tr, n), 2000, valid_sets=[ds(A, te, n)], callbacks=[lgb.early_stopping(100, verbose=False)])
        its.append(m.best_iteration); oof[te] = m.predict(A[te].reshape(-1, len(n)), num_iteration=m.best_iteration).reshape(-1, NC)
    res[name], iters[name] = per_user_recall(top_of(oof, Cv), val_lab, val_n), its
d = paired_bootstrap(res["+" + tag], res["base"])
print(f"OOF validation: base {res['base'].mean():.4f} -> +{tag} {res['+' + tag].mean():.4f}  {d[0]:+.4f} [95% CI {d[1]:+.4f}, {d[2]:+.4f}]"
      f"  rounds {iters['+' + tag]}")
if d[1] <= 0: raise SystemExit("validation CI includes 0: dev not scored")

def fit(A, D_, n, name):
    m = lgb.train(P, ds(A, np.arange(nv), n), int(np.median(iters[name])))
    return top_of(m.predict(D_.reshape(-1, len(n))).reshape(-1, NC), Cd)
t0, t1 = fit(Fv, Fd, names0, "base"), fit(Av, Ad, nm, "+" + tag)
r0, r1 = per_user_recall(t0, dev_lab, dev_n), per_user_recall(t1, dev_lab, dev_n)
hits = np.array([len(set(t1[i]) & dev_lab[i]) for i in range(len(dev))])
d = paired_bootstrap(r1, r0)
print(f"dev: current reranker {r0.mean():.4f} -> +{tag} {r1.mean():.4f} (paper-style {(hits / np.minimum(20, dev_n)).mean():.4f})"
      f"  {d[0]:+.4f} [95% CI {d[1]:+.4f}, {d[2]:+.4f}]")
G = (X.T @ X).toarray().astype(np.float32); G[np.diag_indices_from(G)] += 300
Pm = la.inv(G, overwrite_a=True, check_finite=False); Bm = Pm / (-np.diag(Pm))[None, :]; np.fill_diagonal(Bm, 0); del G, Pm
re = per_user_recall(topk(np.asarray(Xd @ Bm, dtype=np.float32), Xd), dev_lab, dev_n); del Bm
e = paired_bootstrap(r1, re); print(f"  vs EASE-300 {e[0]:+.4f} [95% CI {e[1]:+.4f}, {e[2]:+.4f}]")
write_preds(t1, dev, iids, f"runs/pred_B_rerank_{tag}.csv")
