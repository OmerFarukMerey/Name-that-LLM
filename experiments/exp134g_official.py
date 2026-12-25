"""exp134g: the topic-twin votes on official passages, on top of the 0.771 team's end-to-end out-of-fold predictions.

A lower bound: every public pool has lost the prompts near official train topics, so these passages find no close twin (closest 0.26
in the median). Base: stupidxie/ntl-e11b-audit-oofs, e11b_oof_rows (four test-like regimes, 10-20 draws each).

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp134g_official.py <scratch dir>
Writes exp134_z.npz: the votes (linear + trees) of all judged sets.
"""
import sys

import numpy as np
import pandas as pd

import exp134e_model as M
import twins

S = sys.argv[1]
lsm = M.lsm
sets, (F, y, g), names = M.tables(S)
names = np.array(names)
sd = F.std((0, 1)) + 1e-9
cols = np.flatnonzero(names != "closest")
u = np.unique(g)
valid = np.isin(g, np.random.default_rng(0).permutation(u)[: len(u) // 6])
w, _ = M.logit(F[~valid][:, :, cols] / sd[cols], y[~valid])
m, f, v = M.boosted(F, y, valid)
read = lambda H: (twins.centred(H[:, :, cols] / sd[cols] @ w) + twins.centred(f(H))) / 2
Z = {s: read(H) for s, (H, _) in sets.items()}
np.savez(S + "/exp134_z.npz", **{f"{s}__z": z for s, z in Z.items()}, **{f"{s}__y": sets[s][1] for s in sets}, **{f"{s}__closest": sets[s][0][:, 0, -1] for s in sets})
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
rows = pd.read_parquet(S + "/dl/e11b/e11b_oof_rows.parquet")
rows["id"] = rows.id.astype(str)
labels = sorted(tr.model.unique())
base = lsm(rows[[f"logp__{l}" for l in labels]].to_numpy(float))
t = rows.true_model.map({l: i for i, l in enumerate(labels)}).to_numpy()
at = rows.id.map(dict(zip(tr.id, range(len(tr))))).to_numpy()
z, close = Z["official"][at], sets["official"][0][:, 0, -1][at]
n = np.arange(len(t))
prompt = tr.prompt_id.to_numpy()[at]


def score(P):
    p = P.argmax(1)
    r = rows.assign(ok=p == t).groupby(["regime", "draw", "true_model"]).ok.mean().groupby(["regime", "draw"]).mean()
    return r.groupby("regime").mean()


b0 = score(base)
print("base by regime", b0.round(4).to_dict(), "NLL", round(-base[n, t].mean(), 4))
for b in (0.1, 0.2, 0.3, 0.45, 0.6):
    P = base + b * z
    d = (-lsm(P)[n, t] + base[n, t])
    per = pd.Series(d).groupby(prompt).mean()
    print(f"b {b:.2f}: BA {(score(P) - b0).mean():+.4f} {(score(P) - b0).round(4).tolist()}, NLL {d.mean():+.4f} (se over prompts {per.std() / np.sqrt(len(per)):.4f})")
for lo, hi in ((0, .15), (.15, .2), (.2, .25), (.25, .3), (.3, .35), (.35, 1)):
    i = (close >= lo) & (close < hi)
    P = base + 0.3 * z
    print(f"   closest prompt {lo:.2f}-{hi:.2f}: {i.mean():.2f} of the passages, accuracy {(base[i].argmax(1) == t[i]).mean():.4f} -> {(P[i].argmax(1) == t[i]).mean():.4f}, NLL {(-lsm(P)[n, t] + base[n, t])[i].mean():+.4f}")
