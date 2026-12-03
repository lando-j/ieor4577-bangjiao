"""Branch C: do the best test-time variants add information to the reranker? (validation 5-fold OOF only)"""
import numpy as np, lightgbm as lgb
from C_tta import load_rv, scores, topz, Xv_in, val_lab, val_n
from common import per_user_recall, paired_bootstrap, K
V = np.load("runs/rerank_feats_val.npz"); names = list(V["names"]); Fv, yv, Cv = V["F"], V["y"], V["C"]
nv, NC, _ = Fv.shape; rows = np.arange(nv)[:, None]
def crank(A):
    o = np.argsort(-A, 1); R = np.empty_like(o); R[rows, o] = np.arange(A.shape[1]); return R
m0 = load_rv("recvae"); ex = {}
for nm, how, kw in [("C_tta_v8p09", "tta", dict(V=8, p=0.9, full=False)), ("C_sa_s5", "sa", dict(S=5, lr=0.01, lam=1.0))]:
    S = topz(scores(m0, Xv_in, how, **kw), Xv_in); np.save(f"runs/valscores_{nm}.npy", S.astype(np.float16))
    ex[nm] = S[rows, Cv]; ex[nm + "_rank"] = crank(ex[nm])
    b = Fv[..., names.index("blend")]; r0 = Fv[..., names.index("recvae")]
    print(f"{nm}: corr on candidates with blend {np.corrcoef(ex[nm].ravel(), b.ravel())[0,1]:.3f}, "
          f"with RecVAE seed0 {np.corrcoef(ex[nm].ravel(), r0.ravel())[0,1]:.3f}", flush=True)
P = dict(objective="lambdarank", metric="ndcg", eval_at=[20], lambdarank_truncation_level=40, learning_rate=0.05,
         num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0)
folds = np.random.default_rng(0).permutation(nv) % 5
def oof(extra):
    A = np.concatenate([Fv] + [ex[e][..., None] for e in extra], -1); o = np.zeros((nv, NC))
    for k in range(5):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        mk = lambda i: lgb.Dataset(A[i].reshape(-1, A.shape[-1]), yv[i].ravel(), group=[NC] * len(i))
        m = lgb.train(P, mk(tr), 2000, valid_sets=[mk(te)], callbacks=[lgb.early_stopping(100, verbose=False)])
        o[te] = m.predict(A[te].reshape(-1, A.shape[-1]), num_iteration=m.best_iteration).reshape(-1, NC)
    return per_user_recall(np.take_along_axis(Cv, np.argsort(-o, 1)[:, :K], 1), val_lab, val_n)
base = oof([]); print(f"base OOF {base.mean():.4f}")
for nm in ["C_tta_v8p09", "C_sa_s5"]:
    r = oof([nm, nm + "_rank"]); d = paired_bootstrap(r, base)
    print(f"+ {nm}: OOF {r.mean():.4f}  vs base {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]", flush=True)
