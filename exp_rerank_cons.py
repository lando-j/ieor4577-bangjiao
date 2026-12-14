"""PLAN item 2: candidate-consistency features + pseudo-relevance feedback (PRF) for the reranker.

The held-out 20% is a random subset of one user's taste, so held-out movies are related to EACH OTHER. The current
reranker scores each candidate on its own. New features:
  cons_ease_k   sum of EASE weights B[j, i] from the blend's top-k candidates j to candidate i   (k = 5, 10, 20)
                (EASE-PRF "add the top-k to the history and rescore" = EASE score + alpha * cons_ease_k, so it is covered)
  cons_cos_k    the same with item-item cosine similarity                                         (k = 5, 10, 20)
  + rank of cons_ease_10 / cons_cos_10 among the 100 candidates
  prf_rv_k      RecVAE PRF: add the blend's top-k candidates to the input, re-encode, rescore (seeds 0 and 1 averaged,
                top-z normalized against the ORIGINAL history; k = 5, 10) + its rank among candidates
Leakage: for validation users EASE / cosine are fit on Xfit (validation targets removed); for dev on X.
RecVAE never saw the validation users (as in its stored validation scores).

Protocol as in item 1: 5-fold OOF course Recall@20 on the 5,000 validation users, same folds and LightGBM settings as
exp_rerank.py. Dev is scored once, only for the best set and only if its CI vs the current reranker excludes 0.
Usage: python exp_rerank_cons.py [--rebuild]
"""
import os, sys, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F_, lightgbm as lgb, scipy.linalg as la
from common import *
from log import log, bins

X, uids, iids, dev, dev_rows, lab, n_lab = load()
Xd = X[dev_rows].tocsr()
val_rows, Xv_in, val_lab, Xfit = val_split(X, dev_rows)
val_n = np.array([max(len(s), 1) for s in val_lab])
dev_lab = [lab[u] for u in dev]; dev_n = np.array([n_lab[u] for u in dev])
V, Dv = np.load("runs/rerank_feats_val.npz"), np.load("runs/rerank_feats_dev.npz")
names0 = list(V["names"]); Fv, yv, Cv, Fd, Cd = V["F"], V["y"], V["C"], Dv["F"], Dv["C"]
nv, NC, _ = Fv.shape; n_items = X.shape[1]

def crank(A):
    o = np.argsort(-A, 1); R = np.empty_like(o); R[np.arange(len(A))[:, None], o] = np.arange(A.shape[1]); return R

def topz(S, Xin):
    S = S.astype(np.float32); r, c = Xin.nonzero(); S[r, c] = -np.inf
    T = -np.partition(-S, 199, axis=1)[:, :200]
    return (S - T.mean(1, keepdims=True)) / T.std(1, keepdims=True)

def cons(M, C, ks=(5, 10, 20)):
    """sum over the top-k candidates j of M[j, i], for every candidate i (self excluded)"""
    out = {}
    for k in ks:
        sub = M[C[:, :k, None], C[:, None, :]]                       # users x k x 100
        own = np.zeros_like(sub); idx = np.arange(k); own[:, idx, idx] = sub[:, idx, idx]
        out[k] = (sub - own).sum(1)
    return out

# ---------- RecVAE (same architecture as recvae.py), used for PRF only
dev_ = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
class Encoder(nn.Module):
    def __init__(s, h=600, z=200):
        super().__init__()
        s.fc = nn.ModuleList([nn.Linear(n_items, h)] + [nn.Linear(h, h) for _ in range(4)])
        s.ln = nn.ModuleList([nn.LayerNorm(h, eps=0.1) for _ in range(5)])
        s.mu = nn.Linear(h, z); s.logvar = nn.Linear(h, z)
    def forward(s, x):
        x = F_.normalize(x, dim=1); hs = [s.ln[0](F_.silu(s.fc[0](x)))]
        for k in range(1, 5): hs.append(s.ln[k](F_.silu(s.fc[k](hs[-1]) + sum(hs))))
        return s.mu(hs[-1])
class RecVAE(nn.Module):
    def __init__(s):
        super().__init__(); s.encoder = Encoder(); s.encoder_old = Encoder(); s.decoder = nn.Linear(200, n_items)
    @torch.no_grad()
    def score(s, Xin, bs=1000):
        return np.concatenate([s.decoder(s.encoder(torch.from_numpy(Xin[i:i+bs].toarray()).to(dev_))).float().cpu().numpy()
                               for i in range(0, Xin.shape[0], bs)])
def load_rv(tag):
    m = RecVAE().to(dev_); m.load_state_dict(torch.load(f"runs/model_{tag}.pt", map_location=dev_)); return m.eval()

def build(split):
    Xin, Xstat, C = (Xv_in, Xfit, Cv) if split == "val" else (Xd, X, Cd)
    f = {}
    G = (Xstat.T @ Xstat).toarray().astype(np.float32); d = np.sqrt(np.diag(G)) + 1e-6
    cos = G / d[:, None] / d[None, :]
    for k, v in cons(cos, C).items(): f[f"cons_cos{k}"] = v
    del cos; G[np.diag_indices_from(G)] += 300
    P = la.inv(G, overwrite_a=True, check_finite=False); B = P / (-np.diag(P))[None, :]; np.fill_diagonal(B, 0); del G, P
    for k, v in cons(B, C).items(): f[f"cons_ease{k}"] = v
    del B
    f["cons_ease10_rank"], f["cons_cos10_rank"] = crank(f["cons_ease10"]), crank(f["cons_cos10"])
    print(f"  {split}: consistency features done", flush=True)
    rows = np.arange(len(C))[:, None]
    for k in [5, 10]:
        add = sp.csr_matrix((np.ones(C[:, :k].size, np.float32), (np.repeat(np.arange(len(C)), k), C[:, :k].ravel())), shape=Xin.shape)
        Xaug = ((Xin + add) > 0).astype(np.float32).tocsr()
        S = np.mean([topz(load_rv(t).score(Xaug), Xin)[rows, C] for t in ["recvae", "recvae_s1"]], 0)
        f[f"prf_rv{k}"], f[f"prf_rv{k}_rank"] = S, crank(S)
        print(f"  {split}: RecVAE PRF k={k} done", flush=True)
    np.savez(f"runs/rerank_cons_{split}.npz", names=np.array(list(f)), F=np.stack([f[k] for k in f], -1).astype(np.float32))

import scipy.sparse as sp
# sanity check: the re-implemented RecVAE reproduces the stored validation scores
chk = topz(load_rv("recvae").score(Xv_in[:200]), Xv_in[:200]); ref = topz(np.load("runs/valscores_recvae.npy", mmap_mode="r")[:200], Xv_in[:200])
fin = np.isfinite(ref); print(f"RecVAE reload check: corr with stored val scores {np.corrcoef(chk[fin], ref[fin])[0, 1]:.5f}", flush=True)
for s in ["val", "dev"]:
    if "--rebuild" in sys.argv or not os.path.exists(f"runs/rerank_cons_{s}.npz"): print("building", s, flush=True); build(s)
Ev, Ed = np.load("runs/rerank_cons_val.npz"), np.load("runs/rerank_cons_dev.npz"); enames = list(Ev["names"])

P = dict(objective="lambdarank", metric="ndcg", eval_at=[20], lambdarank_truncation_level=40, learning_rate=0.05,
         num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
         verbose=-1, seed=0)
folds = np.random.default_rng(0).permutation(nv) % 5
SETS = {"base (current)": [], "+ consistency": [n for n in enames if n.startswith("cons")],
        "+ RecVAE PRF": [n for n in enames if n.startswith("prf")], "+ both": enames}
def matrices(extra):
    sel = [enames.index(n) for n in extra]
    return (np.concatenate([Fv, Ev["F"][..., sel]], -1), np.concatenate([Fd, Ed["F"][..., sel]], -1), names0 + extra)
def ds(F, y, idx, nm): return lgb.Dataset(F[idx].reshape(-1, F.shape[-1]), y[idx].ravel(), group=[NC] * len(idx), feature_name=nm)
def top_of(S, C): return np.take_along_axis(C, np.argsort(-S, 1)[:, :K], 1)

res, iters = {}, {}
for name, extra in SETS.items():
    A, _, nm = matrices(extra); oof = np.zeros((nv, NC)); its = []
    for k in range(5):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        m = lgb.train(P, ds(A, yv, tr, nm), 2000, valid_sets=[ds(A, yv, te, nm)], callbacks=[lgb.early_stopping(100, verbose=False)])
        its.append(m.best_iteration); oof[te] = m.predict(A[te].reshape(-1, len(nm)), num_iteration=m.best_iteration).reshape(-1, NC)
    res[name], iters[name] = per_user_recall(top_of(oof, Cv), val_lab, val_n), its
    d = paired_bootstrap(res[name], res["base (current)"])
    print(f"{name:16s} feats {len(nm):2d}  OOF {res[name].mean():.4f}  vs base {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]  rounds {its}", flush=True)

best = max([s for s in SETS if s != "base (current)"], key=lambda s: res[s].mean())
d = paired_bootstrap(res[best], res["base (current)"])
if d[1] <= 0:
    raise SystemExit(f"\nbest set '{best}' is not significantly better on validation (CI {d[1]:+.4f}, {d[2]:+.4f}): dev not scored")
print(f"\nbest set on validation: {best} -> scoring dev once", flush=True)

def fit_dev(extra, name):
    A, D_, nm = matrices(extra)
    m = lgb.train(P, ds(A, yv, np.arange(nv), nm), int(np.median(iters[name])))
    return top_of(m.predict(D_.reshape(-1, len(nm))).reshape(-1, NC), Cd), m, nm
top0, _, _ = fit_dev([], "base (current)"); top, m, nm = fit_dev(SETS[best], best)
r0, r1 = per_user_recall(top0, dev_lab, dev_n), per_user_recall(top, dev_lab, dev_n)
hits = np.array([len(set(top[i]) & dev_lab[i]) for i in range(len(dev))]); paper = (hits / np.minimum(20, dev_n)).mean()
d = paired_bootstrap(r1, r0)
print(f"dev: current reranker {r0.mean():.4f} -> {best} {r1.mean():.4f} (paper-style {paper:.4f})  {d[0]:+.4f} [95% CI {d[1]:+.4f}, {d[2]:+.4f}]")
hl = np.diff(Xd.indptr)
for lo, hi in [(0, 20), (20, 50), (50, 100), (100, 200), (200, 10**9)]:
    s = (hl >= lo) & (hl < hi); e = paired_bootstrap(r1[s], r0[s])
    print(f"    history {lo}-{hi if hi < 10**9 else '∞'}: n={s.sum():5d}  {r0[s].mean():.4f} -> {r1[s].mean():.4f}  {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]")
imp = pd.Series(m.feature_importance("gain"), index=nm).sort_values(ascending=False)
print("top features by gain:", ", ".join(f"{k} {v/imp.sum():.0%}" for k, v in imp.head(10).items()))
G = (X.T @ X).toarray().astype(np.float32); G[np.diag_indices_from(G)] += 300
Pm = la.inv(G, overwrite_a=True, check_finite=False); Bm = Pm / (-np.diag(Pm))[None, :]; np.fill_diagonal(Bm, 0); del G, Pm
re = per_user_recall(topk(np.asarray(Xd @ Bm, dtype=np.float32), Xd), dev_lab, dev_n); del Bm
e = paired_bootstrap(r1, re); print(f"  vs EASE-300 {e[0]:+.4f} [95% CI {e[1]:+.4f}, {e[2]:+.4f}]")
pop = np.asarray(X.sum(0)).ravel(); rank = np.empty(len(pop), int); rank[np.argsort(-pop)] = np.arange(len(pop))
log(f"LightGBM reranker {best}", f"lambdarank, {len(nm)} feats, trained on 5k val users", r1.mean(), hits.mean() / K,
    bins(top, dev, lab, rank), len(np.unique(top)),
    f"paper metric {paper:.4f}; vs current reranker {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]; vs EASE-300 {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]")
write_preds(top, dev, iids, "runs/pred_rerank_cons.csv")
