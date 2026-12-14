"""Stretch goal: learned reranker over the top-100 candidates of the RecVAE+EDLAE blend (dev 0.3828).

Train on the 5,000 validation users (their held-out 20% are the labels), 5-fold CV over users to pick the number
of boosting rounds and to estimate the gain out-of-fold; then fit on all 5,000 and score dev ONCE.
Model: LightGBM lambdarank (one query = one user's 100 candidates, label = held-out or not).

Features per (user, candidate item):
  model scores  top-z score + rank among the 100 candidates for RecVAE seeds 0/1/2, their mean and std,
                EDLAE (l300 p0.2), EASE (l500), DLAE (l100 p0.2), and the blend itself
  item          log popularity, popularity rank, release year
  user          log history length, mean log popularity of history, mean year of history, blend top-z at rank 1 / 20
  user x item   genre match (share of the user's history in the item's genres), |year - user mean year|,
                log popularity - user mean log popularity
Leakage: for validation users popularity is counted on Xfit (validation targets removed); for dev, on X.
Known shift: RecVAE never trained on validation users (it did see dev users' histories), so validation scores are
"cold". top-z normalization and within-candidate ranks are meant to soften this.

Usage: python exp_rerank.py            (builds features once, cached to runs/rerank_feats_*.npz)
       python exp_rerank.py --rebuild
       python exp_rerank.py --time      (adds 14 time/era features; tried 11-30: no gain, see LOG 26)
"""
import os, re, sys, numpy as np, pandas as pd, lightgbm as lgb
from common import *
from log import log, bins

NC, W = 100, 0.8                                               # candidates per user; blend weight (exp_blend_val.py)
RV = ["recvae", "recvae_s1", "recvae_s2"]; LIN = ["edlae_l300_p0.2", "ease_l500_p0.0", "dlae_l100_p0.2"]
X, uids, iids, dev, dev_rows, lab, n_lab = load()
Xd = X[dev_rows].tocsr()
val_rows, Xv_in, val_lab, Xfit = val_split(X, dev_rows)
val_n = np.array([max(len(s), 1) for s in val_lab])
dev_lab = [lab[u] for u in dev]; dev_n = np.array([n_lab[u] for u in dev])

items = pd.read_csv(D + "items.csv").set_index("item_id").reindex(iids)
year = items.title.fillna("").map(lambda t: (m := re.search(r"\((\d{4})\)\s*$", t)) and int(m.group(1))).astype(float)
year = year.fillna(year.median()).to_numpy(np.float32)
gen = items.genres.fillna("").str.get_dummies("|").to_numpy(np.float32)   # items x genres

def topz(S, Xin):
    S = S.astype(np.float32); r, c = Xin.nonzero(); S[r, c] = -np.inf
    T = -np.partition(-S, 199, axis=1)[:, :200]
    S = (S - T.mean(1, keepdims=True)) / T.std(1, keepdims=True); S[r, c] = -np.inf
    return S

def crank(V):                                                  # rank among the candidates, 0 = best
    o = np.argsort(-V, 1); R = np.empty_like(o); R[np.arange(len(V))[:, None], o] = np.arange(V.shape[1]); return R

def build(split):
    Xin, pre, Xpop = (Xv_in, "val", Xfit) if split == "val" else (Xd, "dev", X)
    A = topz(np.load(f"runs/{pre}scores_recvae.npy"), Xin); B = topz(np.load(f"runs/{pre}scores_edlae_l300_p0.2.npy"), Xin)
    S = W * A + (1 - W) * B; del A, B
    C = np.argsort(-S, 1)[:, :NC]                              # candidates, sorted by blend
    rows = np.arange(len(C))[:, None]
    f = {"blend": S[rows, C]}; del S
    for m in RV + LIN:
        f[m] = topz(np.load(f"runs/{pre}scores_{m}.npy"), Xin)[rows, C]; print(f"  {split}: {m}", flush=True)
    f["rv_mean"] = np.mean([f[m] for m in RV], 0); f["rv_std"] = np.std([f[m] for m in RV], 0)
    for m in ["blend", "rv_mean"] + LIN: f[m + "_rank"] = crank(f[m]).astype(np.float32)
    pop = np.log1p(np.asarray(Xpop.sum(0)).ravel()).astype(np.float32)
    prank = np.empty(len(pop), np.float32); prank[np.argsort(-pop)] = np.arange(len(pop))
    hl = np.diff(Xin.indptr).astype(np.float32); hn = np.maximum(hl, 1)[:, None]
    u_pop = np.asarray(Xin @ pop[:, None]).ravel() / hn.ravel(); u_year = np.asarray(Xin @ year[:, None]).ravel() / hn.ravel()
    u_gen = np.asarray(Xin @ gen) / hn                         # users x genres, share of history
    f["pop"], f["pop_rank"], f["year"] = pop[C], prank[C], year[C]
    f["genre_match"] = np.einsum("ug,ucg->uc", u_gen, gen[C]) / np.maximum(gen[C].sum(-1), 1)
    f["year_gap"] = np.abs(year[C] - u_year[:, None]); f["pop_gap"] = pop[C] - u_pop[:, None]
    bcast = lambda v: np.repeat(v[:, None], NC, 1).astype(np.float32)
    f["u_hist"], f["u_pop"], f["u_year"] = bcast(np.log1p(hl)), bcast(u_pop), bcast(u_year)
    f["u_top1"], f["u_top20"] = bcast(f["blend"][:, 0]), bcast(f["blend"][:, 19])
    labs = val_lab if split == "val" else dev_lab
    y = np.array([[c in labs[i] for c in C[i]] for i in range(len(C))], np.float32)
    np.savez(f"runs/rerank_feats_{split}.npz", C=C, y=y, names=np.array(list(f)), F=np.stack([f[k] for k in f], -1).astype(np.float32))

for s in ["val", "dev"]:
    if "--rebuild" in sys.argv or not os.path.exists(f"runs/rerank_feats_{s}.npz"): print("building", s, flush=True); build(s)
V, Dv = np.load("runs/rerank_feats_val.npz"), np.load("runs/rerank_feats_dev.npz")
names = list(V["names"]); Fv, yv, Cv = V["F"], V["y"], V["C"]; Fd, yd, Cd = Dv["F"], Dv["y"], Dv["C"]

# ---------- time features (month resolution). Half of all users rate everything on a single day, so each user
# has a clear "era"; the holdout is random, so held-out movies come from the same era.
def time_feats():
    inter = pd.read_csv(D + "interactions.csv", parse_dates=["date"]).drop_duplicates(["user_id", "item_id"])
    r, c = np.searchsorted(uids, inter.user_id.values), np.searchsorted(iids, inter.item_id.values)
    mo = ((inter.date.dt.year - 1994) * 12 + inter.date.dt.month - 1).to_numpy(np.int64); NM = mo.max() + 1
    key = r * len(iids) + c
    vkey = np.concatenate([val_rows[i] * len(iids) + np.fromiter(s, np.int64) for i, s in enumerate(val_lab) if s])
    is_vt = np.isin(key, vkey)                                     # validation targets: never counted
    out = {}
    for split, rows, Xin, ok in [("val", val_rows, Xv_in, ~is_vt), ("dev", dev_rows, Xd, np.ones(len(key), bool))]:
        M = np.bincount(c[ok] * NM + mo[ok], minlength=len(iids) * NM).reshape(len(iids), NM).astype(np.float64)
        cum = np.concatenate([np.zeros((len(iids), 1)), M.cumsum(1)], 1); tot = np.concatenate([[0], M.sum(0).cumsum()])
        pop = M.sum(1); i_first = np.where(M > 0, np.arange(NM), NM).min(1)
        # each user's months, from the INPUT history only (validation users: their 80%)
        pos = pd.Series(np.arange(len(rows)), index=rows); sel = np.isin(r, rows) & ~is_vt
        um = pd.DataFrame({"u": pos[r[sel]].values, "m": mo[sel]}).groupby("u").m
        u_med, u_first, u_last = um.median().reindex(range(len(rows))).to_numpy(), um.min().reindex(range(len(rows))).to_numpy(), \
                                 um.max().reindex(range(len(rows))).to_numpy()
        C = Cv if split == "val" else Cd; m = np.round(u_med).astype(int)[:, None]
        f = {"u_month": np.repeat(u_med[:, None], NC, 1), "u_span": np.repeat((u_last - u_first)[:, None], NC, 1),
             "i_first": i_first[C], "i_age": u_med[:, None] - i_first[C], "after_last": (i_first[C] > u_last[:, None]).astype(float)}
        for k in [0, 3, 12]:
            lo, hi = np.clip(m - k, 0, NM), np.clip(m + k + 1, 0, NM)
            cnt = cum[C, hi] - cum[C, lo]; tw = tot[hi] - tot[lo]
            f[f"era_pop{k}"] = np.log1p(cnt)
            f[f"era_trend{k}"] = np.log((cnt + 1) / (tw + 1)) - np.log((pop[C] + 1) / (pop.sum() + 1))   # era share vs overall share
            f[f"era_rank{k}"] = crank(cnt + 1e-6 * pop[C])         # era popularity rank among the candidates
        out[split] = (list(f), np.stack([f[k] for k in f], -1).astype(np.float32))
    np.savez("runs/rerank_time.npz", names=np.array(out["val"][0]), val=out["val"][1], dev=out["dev"][1])

if "--time" in sys.argv:
    if "--rebuild" in sys.argv or not os.path.exists("runs/rerank_time.npz"): print("building time features", flush=True); time_feats()
    T = np.load("runs/rerank_time.npz"); names += list(T["names"])
    Fv, Fd = np.concatenate([Fv, T["val"]], -1), np.concatenate([Fd, T["dev"]], -1)
nv = len(Fv)
print(f"features: {len(names)}; held-out items inside the top-{NC} candidates: val {yv.sum()/sum(len(s) for s in val_lab):.1%}, "
      f"dev {yd.sum()/sum(len(s) for s in dev_lab):.1%}")
print(f"ceiling (perfect reranking of the candidates), course Recall@20: val {(np.minimum(yv.sum(1), 20)/val_n).mean():.4f}")

P = dict(objective="lambdarank", metric="ndcg", eval_at=[20], lambdarank_truncation_level=40, learning_rate=0.05,
         num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
         verbose=-1, seed=0)
def ds(F, y, idx): return lgb.Dataset(F[idx].reshape(-1, F.shape[-1]), y[idx].ravel(), group=[NC] * len(idx), feature_name=names)
def recall_from(scores, C, labs, n): return per_user_recall(np.take_along_axis(C, np.argsort(-scores, 1)[:, :K], 1), labs, n)

# --- 5-fold CV over validation users
folds = np.random.default_rng(0).permutation(nv) % 5; oof = np.zeros((nv, NC)); iters = []
for k in range(5):
    tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
    m = lgb.train(P, ds(Fv, yv, tr), 2000, valid_sets=[ds(Fv, yv, te)], callbacks=[lgb.early_stopping(100, verbose=False)])
    iters.append(m.best_iteration); oof[te] = m.predict(Fv[te].reshape(-1, len(names)), num_iteration=m.best_iteration).reshape(-1, NC)
    print(f"  fold {k}: best iteration {m.best_iteration}", flush=True)
r_base = recall_from(Fv[..., names.index("blend")], Cv, val_lab, val_n); r_oof = recall_from(oof, Cv, val_lab, val_n)
d = paired_bootstrap(r_oof, r_base)
print(f"validation (out-of-fold): blend {r_base.mean():.4f} -> reranker {r_oof.mean():.4f}   {d[0]:+.4f} [95% CI {d[1]:+.4f}, {d[2]:+.4f}]"
      "  (rounds chosen with early stopping on the same fold: slightly optimistic)")

# --- final model on all validation users, dev scored once
n_it = int(np.median(iters)); m = lgb.train(P, ds(Fv, yv, np.arange(nv)), n_it)
imp = pd.Series(m.feature_importance("gain"), index=names).sort_values(ascending=False)
print("top features by gain:", ", ".join(f"{k} {v/imp.sum():.0%}" for k, v in imp.head(10).items()))
sd = m.predict(Fd.reshape(-1, len(names))).reshape(-1, NC)
top = np.take_along_axis(Cd, np.argsort(-sd, 1)[:, :K], 1)
rb = recall_from(Fd[..., names.index("blend")], Cd, dev_lab, dev_n); rr = per_user_recall(top, dev_lab, dev_n)
hits = np.array([len(set(top[i]) & dev_lab[i]) for i in range(len(dev))]); paper = (hits / np.minimum(20, dev_n)).mean()
d = paired_bootstrap(rr, rb)
print(f"\ndev: blend {rb.mean():.4f} -> reranker {rr.mean():.4f} (paper-style {paper:.4f})   {d[0]:+.4f} [95% CI {d[1]:+.4f}, {d[2]:+.4f}]")
hl = np.diff(Xd.indptr)
for lo, hi in [(0, 20), (20, 50), (50, 100), (100, 200), (200, 10**9)]:
    s = (hl >= lo) & (hl < hi); e = paired_bootstrap(rr[s], rb[s])
    print(f"    history {lo}-{hi if hi < 10**9 else '∞'}: n={s.sum():5d}  {rb[s].mean():.4f} -> {rr[s].mean():.4f}  {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]")
import scipy.linalg as la
G = (X.T @ X).toarray().astype(np.float32); G[np.diag_indices_from(G)] += 300
Pm = la.inv(G, overwrite_a=True, check_finite=False); Bm = Pm / (-np.diag(Pm))[None, :]; np.fill_diagonal(Bm, 0); del G, Pm
r0 = per_user_recall(topk(np.asarray(Xd @ Bm, dtype=np.float32), Xd), dev_lab, dev_n); del Bm
e = paired_bootstrap(rr, r0); print(f"  reranker vs EASE-300 {e[0]:+.4f} [95% CI {e[1]:+.4f}, {e[2]:+.4f}]")
pop = np.asarray(X.sum(0)).ravel(); rank = np.empty(len(pop), int); rank[np.argsort(-pop)] = np.arange(len(pop))
log("LightGBM reranker (blend top-100)" + ("" if "--time" not in sys.argv else " + time features"), f"lambdarank, {len(names)} feats, {n_it} rounds, trained on 5k val users",
    rr.mean(), hits.mean() / K, bins(top, dev, lab, rank), len(np.unique(top)),
    f"paper metric {paper:.4f}; vs blend {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]; vs EASE-300 {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]")
TAG = "rerank" if "--time" not in sys.argv else "rerank_time"
write_preds(top, dev, iids, f"runs/pred_{TAG}.csv"); m.save_model(f"runs/{TAG}_lgb.txt")
