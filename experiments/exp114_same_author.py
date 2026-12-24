"""exp114: what a cluster reader does with two answers of one author, and a correction for it.

ntl-bicl-pairs: the Phi-4 reader on unseen passages x, alone and with one mate. 'same' and 'other' take the mate from the same
other prompt, by x's author or by another model, so their difference is the readers' learned "all authors of a group differ".
The correction divides that rule out of the readers' probabilities:

    log P'_i(c) = log P_i(c) - gamma * sum_j log(1 - P_j(c))        (j: the other members of the cluster; renormalised)

    python experiments/exp114_same_author.py <folder with pairs_rows.csv and pairs_phi4.npz>
"""
import sys

import numpy as np
import pandas as pd

d = sys.argv[1]
f = pd.read_csv(f"{d}/pairs_rows.csv", dtype={"id": str})
z = np.load(f"{d}/pairs_phi4.npz", allow_pickle=False)
assert z["ids"].astype(str).tolist() == f.id.tolist()
labels = sorted(f.model.unique())
ALL = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash",
       "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3", "qwen3.8-max"]
lsm = lambda v: v - np.logaddexp.reduce(v, 1, keepdims=True)
LP = lsm(z["plain"].astype(float) + 0.15 * np.where(z["multi"][:, None], z["cent"].astype(float), 0.0))
y = f.model.map({l: i for i, l in enumerate(ALL)}).to_numpy()
g = f.group.to_numpy()
mate = np.full(len(f), -1)
for _, idx in f.groupby("group").indices.items():
    if len(idx) == 2:
        mate[idx[0]], mate[idx[1]] = idx[1], idx[0]


def corrected(L, gamma, cap=0.98):
    P = np.minimum(np.exp(L), cap)
    out = L.copy()
    m = mate >= 0
    out[m] -= gamma * np.log1p(-P[mate[m]])
    return lsm(out)


f["ok"] = LP.argmax(1) == y
f["lp"] = LP[np.arange(len(f)), y]
print("accuracy (and log-probability of the truth) of x by setting")
x = f[f.role == "x"]
t = x.pivot_table(index="source", columns="setting", values="ok")
print(t.round(3).to_string())
print(x.pivot_table(index="source", columns="setting", values="lp").round(3).to_string())
print("\nequal labels for the two members:")
for s in ("same", "other", "own"):
    i = np.flatnonzero((f.setting == s).to_numpy() & (f.role == "x").to_numpy())
    p = LP.argmax(1)
    alone = {(r.source, r.item): k for k, r in zip(np.flatnonzero((f.setting == "single").to_numpy()), f[f.setting == "single"].itertuples())}
    print(f"  {s:6s} {np.mean(p[i] == p[mate[i]]):.3f} of {len(i)} pairs")
rng = np.random.default_rng(0)
K = f.source + "|" + f["item"].astype(str)


def paired(a, b, L=LP, n=2000):
    """Accuracy of x in setting a minus setting b, the same passages, with a bootstrap interval."""
    ok = pd.Series(L.argmax(1) == y, index=[K, f.setting, f.role])
    u = ok.xs("x", level=2).unstack().astype(float)
    dlt = (u[a] - u[b]).dropna()
    bs = [dlt.sample(len(dlt), replace=True, random_state=int(s)).mean() for s in rng.integers(1 << 31, size=n // 4)]
    return dlt.mean(), np.quantile(bs, 0.05), np.quantile(bs, 0.95), len(dlt)


for a, b in (("same", "other"), ("same", "single"), ("other", "single"), ("own", "single")):
    print(f"x with '{a}' minus x with '{b}': {'%+.3f [%+.3f, %+.3f] n %d' % paired(a, b)}")
print("\ncorrection: accuracy of both members by setting, and of a test with 1 same-author pair in 18")
row = lambda L, s: (f.setting == s).to_numpy()
print("gamma    same   other     own  | 1/18 mix of same with own / with other    NLL of that mix")
for gam in (-0.5, 0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
    L = corrected(LP, gam)
    ok, nl = L.argmax(1) == y, -L[np.arange(len(y)), y]
    a = {s: ok[row(L, s)].mean() for s in ("same", "other", "own")}
    e = {s: nl[row(L, s)].mean() for s in ("same", "other", "own")}
    print(f"{gam:5.2f}  {a['same']:.4f}  {a['other']:.4f}  {a['own']:.4f} | {a['same'] / 18 + a['own'] * 17 / 18:.4f} / {a['same'] / 18 + a['other'] * 17 / 18:.4f}"
          f"     {e['same'] / 18 + e['own'] * 17 / 18:.4f} / {e['same'] / 18 + e['other'] * 17 / 18:.4f}")
