"""PLAN item 1: align the reranker's training with the course metric (hits / n per user, averaged over users).
Compares objectives / user weights / early-stopping metrics on the 5,000 validation users ONLY (5-fold out-of-fold
course Recall@20). Dev is not touched here; the chosen config is then run once through exp_rerank.py.
Needs the cached features from exp_rerank.py (runs/rerank_feats_val.npz).

Why a pointwise (binary) objective is in the list: expected hits = sum of each candidate's hit probability, so
ranking by the marginal probability maximizes expected recall for every user; logloss estimates that probability.
User weight 1/n makes each user's share of the training loss match their share of the metric.
Usage: python exp_rerank_obj.py
"""
import numpy as np, lightgbm as lgb
from common import *

X, uids, iids, dev, dev_rows, lab, n_lab = load()
val_rows, Xv_in, val_lab, _ = val_split(X, dev_rows)
val_n = np.array([max(len(s), 1) for s in val_lab])
V = np.load("runs/rerank_feats_val.npz"); names = list(V["names"]); F, y, C = V["F"], V["y"], V["C"]
nv, NC, nf = F.shape
folds = np.random.default_rng(0).permutation(nv) % 5          # same folds as exp_rerank.py

BASE = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
            bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0)
CONFIGS = {   # name: (objective params, weight 1/n?)
    "A lambdarank (current)":      (dict(objective="lambdarank", lambdarank_truncation_level=40), False),
    "B lambdarank + 1/n":          (dict(objective="lambdarank", lambdarank_truncation_level=40), True),
    "C lambdarank trunc20 + 1/n":  (dict(objective="lambdarank", lambdarank_truncation_level=20), True),
    "D xendcg + 1/n":              (dict(objective="rank_xendcg"), True),
    "E binary":                    (dict(objective="binary"), False),
    "F binary + 1/n":              (dict(objective="binary"), True),
}

def recall_feval(n_users):
    """course Recall@20 of a fold, computed from the candidates (top-20 always lies inside the 100 candidates)"""
    def f(preds, data):
        P = preds.reshape(-1, NC); Y = data.get_label().reshape(-1, NC)
        hits = np.take_along_axis(Y, np.argsort(-P, 1)[:, :K], 1).sum(1)
        return "recall20", float((hits / n_users).mean()), True
    return f

def ds(idx, w):
    return lgb.Dataset(F[idx].reshape(-1, nf), y[idx].ravel(), group=[NC] * len(idx),
                       weight=np.repeat(1.0 / val_n[idx], NC) if w else None, feature_name=names, free_raw_data=False)

def run(obj, w, es):
    """es: 'own' = early stopping on the objective's usual metric; 'recall' = on course Recall@20"""
    oof, its = np.zeros((nv, NC)), []
    for k in range(5):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        p = {**BASE, **obj}
        if es == "own": p.update(metric="binary_logloss" if obj["objective"] == "binary" else "ndcg", eval_at=[20])
        else: p.update(metric="None")
        m = lgb.train(p, ds(tr, w), 2000, valid_sets=[ds(te, w)], feval=None if es == "own" else recall_feval(val_n[te]),
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        its.append(m.best_iteration)
        oof[te] = m.predict(F[te].reshape(-1, nf), num_iteration=m.best_iteration).reshape(-1, NC)
    top = np.take_along_axis(C, np.argsort(-oof, 1)[:, :K], 1)
    return per_user_recall(top, val_lab, val_n), its

r_blend = per_user_recall(C[:, :K], val_lab, val_n)            # candidates are sorted by the blend
print(f"validation users {nv}; blend (no reranking) {r_blend.mean():.4f}\n")
res = {}
for es in ["own", "recall"]:
    for name, (obj, w) in CONFIGS.items():
        r, its = run(obj, w, es); res[(name, es)] = r
        ref = res[("A lambdarank (current)", "own")]
        d = paired_bootstrap(r, ref); b = paired_bootstrap(r, r_blend)
        print(f"{name:28s} ES={es:6s} OOF {r.mean():.4f}  vs blend {b[0]:+.4f}  vs A {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]  "
              f"rounds {its}", flush=True)
best = max(res, key=lambda k: res[k].mean())
print(f"\nbest on validation: {best[0]} with ES={best[1]}  ({res[best].mean():.4f})")
