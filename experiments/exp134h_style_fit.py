"""exp134h: should the vote model be fitted on pool passages of official style, on more of them, with longer boosting?

Judged where it counts: official passages on top of the e11b out-of-fold predictions (exp134g; their close twins are purged), the clean
fresh rows on top of our mix (exp134e), and alone on the stack passages.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp134h_style_fit.py <scratch dir>
"""
import sys

import numpy as np
import pandas as pd

import exp134b_pairs as P
import exp134e_model as M
import twins

S = sys.argv[1]
sets, (F, y, g), names = M.tables(S)
names = np.array(names)
sd, cols = F.std((0, 1)) + 1e-9, np.flatnonzero(names != "closest")
u = np.unique(g)
valid = np.isin(g, np.random.default_rng(0).permutation(u)[: len(u) // 6])
# the pool passages behind the table, and how official their style is
pool, key, _ = P.load(S)
own = np.random.default_rng(1).choice(len(pool), len(y), replace=False)
import hashlib
z = np.load("kaggle/bicluster/ntl-tpu-code/style.npz")
h = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in pool.text.iloc[own]], np.uint64)
at = np.minimum(np.searchsorted(z["h"], h), len(z["h"]) - 1)
ok = z["h"][at] == h
s = np.where(ok, z["s"][at].astype(float), 0.0)
print("style known for", ok.mean().round(3))
s = s - pd.Series(s).groupby(y).transform("mean").to_numpy()
plain_balance = M.balance
# judges
j = M.Judge(S)
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
rows = pd.read_parquet(S + "/dl/e11b/e11b_oof_rows.parquet")
rows["id"] = rows.id.astype(str)
labels = sorted(tr.model.unique())
base = M.lsm(rows[[f"logp__{l}" for l in labels]].to_numpy(float))
t = rows.true_model.map({l: i for i, l in enumerate(labels)}).to_numpy()
r = rows.id.map(dict(zip(tr.id, range(len(tr))))).to_numpy()
prompt, n = tr.prompt_id.to_numpy()[r], np.arange(len(t))


def judge(name, f):
    H = f(sets["official"][0])[r]
    out = []
    for b in (0.1, 0.2, 0.3, 0.4):
        d = -M.lsm(base + b * H)[n, t] + base[n, t]
        out.append(f"{b}: {d.mean():+.4f} (se {pd.Series(d).groupby(prompt).mean().std() / np.sqrt(150):.4f})")
    G, ys = sets["stack"]
    v = f(G)
    print(f"{name:34s} official NLL {', '.join(out)} | stack alone {np.mean([(v[ys == c].argmax(1) == c).mean() for c in range(18)]):.4f}, NLL {-M.lsm(v)[np.arange(len(ys)), ys].mean():.4f} | fresh {j(f(sets['fresh'][0]))}", flush=True)


for name, power in (("as it is", 0.0), ("style^0.5", 0.5), ("style^1", 1.0)):
    w = np.exp(np.clip(power * s, -3, 3))
    w = np.clip(w / pd.Series(w).groupby(y).transform("mean").to_numpy(), 0.1, 6)
    parts = {int((~valid).sum()): w[~valid], int(valid.sum()): w[valid]}
    M.balance = lambda v: plain_balance(v) * parts[len(v)]
    lw, _ = M.logit(F[~valid][:, :, cols] / sd[cols], y[~valid])
    m, f, best = M.boosted(F, y, valid)
    both = lambda H: (twins.centred(H[:, :, cols] / sd[cols] @ lw) + twins.centred(f(H))) / 2
    print(f"-- {name}: {m.best_iteration} rounds, held-out pool NLL under its own weights {best:.4f}")
    judge("trees", f)
    judge("linear + trees", both)
