"""exp156b: own members together on official passages: what does each add on top of the 0.771 team's out-of-fold mix and of the others?

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp156b_together.py <scratch dir> <name>=<pred_*.npz> [<name>=<pred_*.npz> ...]
Weights are cross-validated by prompt (one per member and a temperature), so a useless member cannot look good.
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import exp150f_ngram_search as J
import twins

S, specs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
off = pd.read_parquet(S + "/ngram/official.parquet")
labels = sorted(off.model.unique())
j = J.Judge(S, off, labels)
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
prompt = tr.prompt_id.to_numpy()[j.at] if tr.id.tolist() == off.id.tolist() else None
assert prompt is not None
cen = lambda z: z - z.mean(1, keepdims=True)
M = {}
for name, path in specs:
    z = np.load(path, allow_pickle=False)
    i = pd.Series(range(len(z["official__id"])), index=z["official__id"].astype(str)).loc[off.id].to_numpy()
    M[name] = cen(J.lsm(z["official"][i].astype(float)))[j.at]
v = np.load(S + "/twmodel/votes.npz", allow_pickle=False)
i = pd.Series(range(len(v["official__ids"])), index=v["official__ids"].astype(str)).loc[off.id].to_numpy()
M["votes"] = twins.combine(*(v[f"official__{k}"][i].astype(float) for k in ("linear", "trees", "trees_family")), labels)[j.at]
ups = np.unique(prompt)
fold = dict(zip(ups, np.random.default_rng(0).permutation(len(ups)) % 6))
k = np.array([fold[p] for p in prompt])


def cross(names):
    out, ws = np.zeros_like(j.base), []
    X = np.stack([j.base] + [M[n] for n in names])
    for f in range(6):
        a = k != f

        def loss(w):
            s = np.tensordot(w, X[:, a], 1)
            lp = J.lsm(s)
            P = np.exp(lp)
            n, t = np.arange(a.sum()), j.t[a]
            g = np.array([(P * x[a]).sum(1).mean() - x[a][n, t].mean() for x in X])
            return -lp[n, t].mean(), g

        w = minimize(loss, np.r_[1.0, np.full(len(names), 0.1)], jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(X)).x
        out[~a] = np.tensordot(w, X[:, ~a], 1)
        ws.append(w)
    return out, np.mean(ws, 0)


n, base, _ = np.arange(len(j.t)), *cross([])
ref = -J.lsm(base)[n, j.t]
print("the mix alone: BA", round(j.score(base), 4), "NLL", round(ref.mean(), 4))
names = list(M)
for sel in [[x] for x in names] + [[x for x in names if x != y] for y in names if len(names) > 2] + [names]:
    out, w = cross(sel)
    d = -J.lsm(out)[n, j.t] - ref
    per = pd.Series(d).groupby(prompt).mean()
    print(f"{' + '.join(sel):46s} BA {j.score(out) - j.score(base):+.4f} NLL {d.mean():+.4f} (se {per.std() / np.sqrt(len(per)):.4f}) | weights: mix {w[0]:.2f} " + " ".join(f"{a} {b:.2f}" for a, b in zip(sel, w[1:])))
