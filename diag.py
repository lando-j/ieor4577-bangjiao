import re, numpy as np, pandas as pd, scipy.linalg as la
from common import *
X, uids, iids, dev, dev_rows, lab, n_lab = load()
Xd = X[dev_rows]
G = (X.T @ X).toarray().astype(np.float32)
pop = np.diag(G).copy()
G[np.diag_indices_from(G)] += 300
P = la.inv(G, overwrite_a=True, check_finite=False)
B = P / (-np.diag(P))[None, :]; np.fill_diagonal(B, 0)
top = topk(Xd @ B, Xd)
hits = np.array([len(set(top[i]) & lab[u]) for i, u in enumerate(dev)])
nl = np.array([n_lab[u] for u in dev])
hl = np.asarray(Xd.sum(1)).ravel()
rec = hits / nl
print(f"overall recall {rec.mean():.4f}")

print("\n[1] By user history length")
df = pd.DataFrame(dict(hl=hl, nl=nl, rec=rec, hits=hits))
df["bin"] = pd.qcut(df.hl, 8, duplicates="drop")
print(df.groupby("bin", observed=True).agg(users=("rec","size"), mean_labels=("nl","mean"), recall=("rec","mean")).round(4))

print("\n[2] Ceiling and label counts")
orc = np.minimum(nl, 20) / nl
print(f"oracle Recall@20 (theoretical ceiling) {orc.mean():.4f}; mean labels {nl.mean():.1f}, median {np.median(nl):.0f}; users with >20 labels {(nl>20).mean():.1%}")
df["nlbin"] = pd.cut(df.nl, [0,5,10,20,40,80,10000])
print(df.groupby("nlbin", observed=True).agg(users=("rec","size"), recall=("rec","mean"), oracle=("nl", lambda s: (np.minimum(s,20)/s).mean())).round(4))

print("\n[3] Label popularity (deciles of global like count)")
iid_pos = pd.Series(np.arange(len(iids)), index=iids)
labels = pd.read_csv(D + "dev_labels.csv")
labels["j"] = iid_pos.reindex(labels.item_id.values).values
print(f"Share of label movies not in training: {labels.j.isna().mean():.4%}")
labels = labels.dropna(subset=["j"]); labels["j"] = labels.j.astype(int)
topset = {u: set(top[i]) for i, u in enumerate(dev)}
labels["hit"] = [j in topset[u] for u, j in zip(labels.user_id, labels.j)]
labels["pop"] = pop[labels.j]
order = np.argsort(-pop); rank = np.empty(len(pop), int); rank[order] = np.arange(len(pop))
labels["rank"] = rank[labels.j]
labels["rbin"] = pd.cut(labels["rank"], [-1,19,99,499,1999,5999,25000], labels=["top20","21-100","101-500","501-2000","2001-6000","6000+"])
t = labels.groupby("rbin", observed=True).agg(labels=("hit","size"), hit_rate=("hit","mean"))
t["share_of_labels"] = t.labels / t.labels.sum(); print(t.round(4))

print("\n[4] Popularity of recommended lists")
rr = rank[top.ravel()]
print("Recommended popularity rank: median", int(np.median(rr)), " share in top 100", f"{(rr<100).mean():.1%}", " top 500", f"{(rr<500).mean():.1%}", " top 2000", f"{(rr<2000).mean():.1%}")
print("Distinct recommended movies (coverage):", len(np.unique(top)), "/", len(iids))

print("\n[5] Date structure")
inter = pd.read_csv(D + "interactions.csv")
inter["date"] = pd.to_datetime(inter.date)
print("Date range", inter.date.min().date(), "~", inter.date.max().date())
g = inter.groupby("user_id")
nuniq = g.date.nunique(); cnt = g.size()
print(f"Per user: median interactions {cnt.median():.0f}; median distinct dates {nuniq.median():.0f}")
print(f"Share of users with >50% of interactions on one day: {(g.date.agg(lambda s: s.value_counts().iloc[0]) / cnt > 0.5).mean():.1%}")
span = (g.date.max() - g.date.min()).dt.days
print(f"Median per-user time span (days) {span.median():.0f}, users with zero span {(span==0).mean():.1%}")

print("\n[6] Random or temporal split? Compare movie years")
items = pd.read_csv(D + "items.csv")
items["year"] = items.title.str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
yr = items.set_index("item_id").year
hist = inter[inter.user_id.isin(dev)]
lab_all = pd.read_csv(D + "dev_labels.csv")
print(f"dev history mean movie year {yr.reindex(hist.item_id.values).mean():.2f}, label mean movie year {yr.reindex(lab_all.item_id.values).mean():.2f}")
tr = inter[~inter.user_id.isin(dev)]
print(f"Training users mean movie year {yr.reindex(tr.item_id.values).mean():.2f}")
# Per user: mean label year - mean history year
hy = hist.assign(y=yr.reindex(hist.item_id.values).values).groupby("user_id").y.mean()
ly = lab_all.assign(y=yr.reindex(lab_all.item_id.values).values).groupby("user_id").y.mean()
d = (ly - hy).dropna(); print(f"Per user (label year - history year) mean {d.mean():+.2f} years, SD {d.std():.2f}")
print("Standard error (mean should be ≈0 under a random split):", f"{d.std()/np.sqrt(len(d)):.3f}")
