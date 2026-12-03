"""Branch C (PLAN item 7): test-time improvements for unseen users with the saved RecVAE models.

Variants (all on the 5,000 validation users, whom RecVAE never trained on):
  plain     decoder(mu(x_in))
  tta       average decoder logits over V random views keeping a fraction p of x_in (decoder is linear, so this equals
            decoding the average mu); optionally with the full view included
  sa        semi-amortized: start at z = mu(x_in), take S Adam steps on z maximizing
            sum_i x_i log softmax(dec(z))_i - lam * ||z - mu||^2     (lr eta)
            Note: a "denoising" objective that splits x_in 80/20 and reconstructs the 20% is, for a free z (encoder not
            involved), equal in expectation to reconstructing all of x_in, so it collapses to this objective.
Tuning protocol: choose settings on the EVEN-indexed validation users, report on the ODD-indexed ones (held out from
the tuning) with paired bootstrap CIs vs plain.
Usage: python C_tta.py
"""
import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F_
from common import *

X, uids, iids, dev, dev_rows, lab, n_lab = load()
val_rows, Xv_in, val_lab, _ = val_split(X, dev_rows)
val_n = np.array([max(len(s), 1) for s in val_lab]); n_items = X.shape[1]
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
def load_rv(tag):
    m = RecVAE().to(dev_); m.load_state_dict(torch.load(f"runs/model_{tag}.pt", map_location=dev_)); m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m

def scores(m, Xin, how="plain", bs=500, seed=0, **kw):
    g = torch.Generator(device="cpu").manual_seed(seed); out = []
    for i in range(0, Xin.shape[0], bs):
        x = torch.from_numpy(Xin[i:i+bs].toarray()).to(dev_)
        with torch.no_grad(): mu = m.encoder(x)
        if how == "plain":
            z = mu
        elif how == "tta":
            zs = [mu] if kw.get("full", True) else []
            for _ in range(kw["V"]):
                keep = (torch.rand(x.shape, generator=g) < kw["p"]).to(dev_).float()
                xv = x * keep; xv[xv.sum(1) == 0] = x[xv.sum(1) == 0]          # never feed an empty history
                with torch.no_grad(): zs.append(m.encoder(xv))
            z = torch.stack(zs).mean(0)
        elif how == "sa":
            z = mu.clone().requires_grad_(True); opt = torch.optim.Adam([z], lr=kw["lr"])
            for _ in range(kw["S"]):
                opt.zero_grad()
                ll = (F_.log_softmax(m.decoder(z), -1) * x).sum(1)
                loss = (-ll + kw["lam"] * (z - mu).pow(2).sum(1)).sum(); loss.backward(); opt.step()
            z = z.detach()
        with torch.no_grad(): out.append(m.decoder(z).float().cpu().numpy())
    return np.concatenate(out)

def topz(S, Xin):
    S = S.astype(np.float32); r, c = Xin.nonzero(); S[r, c] = -np.inf
    T = -np.partition(-S, 199, axis=1)[:, :200]
    return (S - T.mean(1, keepdims=True)) / T.std(1, keepdims=True)

def rec(S, Xin=Xv_in): return per_user_recall(topk(S, Xin), val_lab, val_n)
ev, od = np.arange(0, 5000, 2), np.arange(1, 5000, 2)

if __name__ == "__main__":
    m0 = load_rv("recvae"); R = {}
    R["plain"] = rec(scores(m0, Xv_in)); print(f"plain seed0: tune {R['plain'][ev].mean():.4f} report {R['plain'][od].mean():.4f}", flush=True)
    grid = [("tta", dict(V=V, p=p, full=f)) for V in [4, 8, 16] for p in [0.6, 0.8, 0.9] for f in [True, False]]
    grid += [("sa", dict(S=S, lr=lr, lam=lam)) for S in [5, 20] for lr in [0.01, 0.05] for lam in [0.0, 1.0, 10.0]]
    for how, kw in grid:
        key = how + " " + json.dumps(kw); R[key] = rec(scores(m0, Xv_in, how, **kw))
        print(f"{key:50s} tune {R[key][ev].mean():.4f} ({R[key][ev].mean()-R['plain'][ev].mean():+.4f})", flush=True)
    for how in ["tta", "sa"]:
        best = max([k for k in R if k.startswith(how)], key=lambda k: R[k][ev].mean())
        d = paired_bootstrap(R[best][od], R["plain"][od])
        print(f"BEST {how}: {best}  report-half {R[best][od].mean():.4f} vs plain {R['plain'][od].mean():.4f}  "
              f"{d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]", flush=True)
    json.dump({k: [float(v[ev].mean()), float(v[od].mean())] for k, v in R.items()}, open("runs/C_tta_grid.json", "w"), indent=1)
