"""exp150e: the own n-gram model on official passages, on top of the 0.771 team's end-to-end out-of-fold predictions, with and without
the twin votes. The n-gram model is out of fold by prompt (exp150b: the pool plus the official passages of the other prompts).

Base: stupidxie/ntl-e11b-audit-oofs, e11b_oof_rows (four test-like regimes, 10-20 draws each); it holds an n-gram core of its own.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp150e_ngram_official.py <scratch dir> <pred_*.npz> [<pred_*.npz> ...]
"""
import sys

import numpy as np
import pandas as pd

import twins

S = sys.argv[1]
lsm = lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True)
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
rows = pd.read_parquet(S + "/dl/e11b/e11b_oof_rows.parquet")
labels = sorted(tr.model.unique())
base = lsm(rows[[f"logp__{l}" for l in labels]].to_numpy(float))
t = rows.true_model.map({l: i for i, l in enumerate(labels)}).to_numpy()
prompt = pd.Series(tr.prompt_id.to_numpy(), index=tr.id).loc[rows.id.astype(str)].to_numpy()
n = np.arange(len(t))
z = np.load(S + "/twmodel/votes.npz", allow_pickle=False)
at = pd.Series(range(len(z["official__ids"])), index=z["official__ids"].astype(str)).loc[rows.id.astype(str)].to_numpy()
V = twins.combine(*(z[f"official__{k}"][at].astype(float) for k in ("linear", "trees", "trees_family")), labels)


def score(P):
    r = rows.assign(ok=P.argmax(1) == t).groupby(["regime", "draw", "true_model"]).ok.mean().groupby(["regime", "draw"]).mean()
    return r.groupby("regime").mean()


def line(title, P, ref):
    d = -lsm(P)[n, t] + lsm(ref)[n, t]
    per = pd.Series(d).groupby(prompt).mean()
    return f"{title:40s} BA {(score(P) - score(ref)).mean():+.4f} {(score(P) - score(ref)).round(4).tolist()} NLL {d.mean():+.4f} (se over prompts {per.std() / np.sqrt(len(per)):.4f})"


print("base by regime", score(base).round(4).to_dict(), "NLL", round(-base[n, t].mean(), 4))
for path in sys.argv[2:]:
    q = np.load(path, allow_pickle=False)
    assert q["labels"].astype(str).tolist() == labels
    i = pd.Series(range(len(q["official__id"])), index=q["official__id"].astype(str)).loc[rows.id.astype(str)].to_numpy()
    X = lsm(q["official"].astype(float))[i]
    X = X - X.mean(1, keepdims=True)
    print("\n" + path.split("/")[-1], "alone", round(float(score(X).mean()), 4))
    for c in (0.03, 0.06, 0.1, 0.15, 0.2, 0.3):
        print(" ", line(f"own model at {c}", base + c * X, base))
    for b in (0.2, 0.3, 0.4):
        print(" ", line(f"votes at {b}", base + b * V, base))
    for b, c in ((0.2, 0.05), (0.2, 0.1), (0.3, 0.05), (0.3, 0.1), (0.3, 0.15), (0.4, 0.1)):
        print(" ", line(f"votes at {b}, own model at {c}", base + b * V + c * X, base))
