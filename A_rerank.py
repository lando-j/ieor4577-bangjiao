"""Branch A (PLAN item 3): screen new base models and test them as reranker features.
Screen: standalone val Recall@20; correlation of its top-z score with the blend score on the reranker candidates.
Reranker: base 25 features (runs/rerank_feats_*.npz) + per model [top-z score, rank among the 100 candidates];
same 5 folds and LightGBM settings as exp_rerank.py; OOF course Recall@20 on the 5,000 validation users.
Dev scored once, only for the best set and only if its validation CI vs base excludes 0.
Usage: python A_rerank.py A_rp3b A_ials
"""
import sys, numpy as np, pandas as pd, lightgbm as lgb, scipy.linalg as la
from common import *

models = sys.argv[1:]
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

feats = {}
blend_v = Fv[..., names0.index("blend")]
for m in models:
    out = []
    for split, Xin, C in [("val", Xv_in, Cv), ("dev", Xd, Cd)]:
        S = np.load(f"runs/{split}scores_{m}.npy").astype(np.float32)
        if split == "val":
            alone = per_user_recall(topk(S, Xin), val_lab, val_n).mean()
        Z = topz(S, Xin); del S
        g = Z[np.arange(len(C))[:, None], C]; del Z
        out.append(np.stack([g, crank(g).astype(np.float32)], -1))
    feats[m] = out
    rho = np.corrcoef(out[0][..., 0].ravel(), blend_v.ravel())[0, 1]
    print(f"screen {m}: standalone val Recall@20 {alone:.4f}; corr(top-z on candidates, blend) {rho:.3f}  (RecVAE-PRF was 0.925)", flush=True)

P = dict(objective="lambdarank", metric="ndcg", eval_at=[20], lambdarank_truncation_level=40, learning_rate=0.05,
         num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
         verbose=-1, seed=0)
folds = np.random.default_rng(0).permutation(nv) % 5
SETS = {"base (current)": []} | {f"+ {m}": [m] for m in models}
if len(models) > 1: SETS["+ all new"] = models
def matrices(ms):
    nm = names0 + [f"{m}_{s}" for m in ms for s in ["z", "rank"]]
    return (np.concatenate([Fv] + [feats[m][0] for m in ms], -1), np.concatenate([Fd] + [feats[m][1] for m in ms], -1), nm)
def ds(F, y, idx, nm): return lgb.Dataset(F[idx].reshape(-1, F.shape[-1]), y[idx].ravel(), group=[NC] * len(idx), feature_name=nm)
def top_of(S, C): return np.take_along_axis(C, np.argsort(-S, 1)[:, :K], 1)

res, iters = {}, {}
for name, ms in SETS.items():
    A, _, nm = matrices(ms); oof = np.zeros((nv, NC)); its = []
    for k in range(5):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        mdl = lgb.train(P, ds(A, yv, tr, nm), 2000, valid_sets=[ds(A, yv, te, nm)], callbacks=[lgb.early_stopping(100, verbose=False)])
        its.append(mdl.best_iteration); oof[te] = mdl.predict(A[te].reshape(-1, len(nm)), num_iteration=mdl.best_iteration).reshape(-1, NC)
    res[name], iters[name] = per_user_recall(top_of(oof, Cv), val_lab, val_n), its
    d = paired_bootstrap(res[name], res["base (current)"])
    print(f"{name:18s} feats {len(nm):2d}  OOF {res[name].mean():.4f}  vs base {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]  rounds {its}", flush=True)

best = max([s for s in SETS if s != "base (current)"], key=lambda s: res[s].mean())
d = paired_bootstrap(res[best], res["base (current)"])
if d[1] <= 0:
    raise SystemExit(f"\nbest set '{best}' is not significantly better on validation (CI {d[1]:+.4f}, {d[2]:+.4f}): dev not scored")
print(f"\nbest set on validation: {best} -> scoring dev once", flush=True)
def fit_dev(ms, name):
    A, D_, nm = matrices(ms)
    mdl = lgb.train(P, ds(A, yv, np.arange(nv), nm), int(np.median(iters[name])))
    return top_of(mdl.predict(D_.reshape(-1, len(nm))).reshape(-1, NC), Cd), mdl, nm
top0, _, _ = fit_dev([], "base (current)"); top, mdl, nm = fit_dev(SETS[best], best)
r0, r1 = per_user_recall(top0, dev_lab, dev_n), per_user_recall(top, dev_lab, dev_n)
hits = np.array([len(set(top[i]) & dev_lab[i]) for i in range(len(dev))]); paper = (hits / np.minimum(20, dev_n)).mean()
d = paired_bootstrap(r1, r0)
print(f"dev: current reranker {r0.mean():.4f} -> {best} {r1.mean():.4f} (paper-style {paper:.4f})  {d[0]:+.4f} [95% CI {d[1]:+.4f}, {d[2]:+.4f}]")
hl = np.diff(Xd.indptr)
for lo, hi in [(0, 20), (20, 50), (50, 100), (100, 200), (200, 10**9)]:
    s = (hl >= lo) & (hl < hi); e = paired_bootstrap(r1[s], r0[s])
    print(f"    history {lo}-{hi if hi < 10**9 else '∞'}: n={s.sum():5d}  {r0[s].mean():.4f} -> {r1[s].mean():.4f}  {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]")
imp = pd.Series(mdl.feature_importance("gain"), index=nm).sort_values(ascending=False)
print("top features by gain:", ", ".join(f"{k} {v/imp.sum():.0%}" for k, v in imp.head(10).items()))
G = (X.T @ X).toarray().astype(np.float32); G[np.diag_indices_from(G)] += 300
Pm = la.inv(G, overwrite_a=True, check_finite=False); Bm = Pm / (-np.diag(Pm))[None, :]; np.fill_diagonal(Bm, 0); del G, Pm
re = per_user_recall(topk(np.asarray(Xd @ Bm, dtype=np.float32), Xd), dev_lab, dev_n); del Bm
e = paired_bootstrap(r1, re); print(f"  vs EASE-300 {e[0]:+.4f} [95% CI {e[1]:+.4f}, {e[2]:+.4f}]")
write_preds(top, dev, iids, "runs/pred_A_rerank.csv")
