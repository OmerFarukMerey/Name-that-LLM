"""exp133b: how official are the judged sets? Log-odds of the official style (exp133) for the fresh, stack and exam passages.

They serve as importance weights when weights of the ensemble are fitted or judged on passages that are not official.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp133b_judges.py <scratch dir>      -> <scratch>/judge_style.npz
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import exp133_official_style as X
import exp134b_pairs as E

S = sys.argv[1]
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
pool = pd.read_parquet(S + "/dl/oporstone/clean_pool_v1.parquet", columns=["text", "model", "source_dataset"])
pool = pool[pool.text.str.split().str.len().between(36, 280)]
rng = np.random.default_rng(0)
pool = X.prepare(pd.concat([d.sample(min(len(d), 9000), random_state=0) for _, d in pool.groupby("model")]))
tr = X.prepare(tr)
g = pd.read_csv(S + "/dl/kgen/ntl_kgen_all.csv", low_memory=False)
truth = pd.read_csv(S + "/fe_s3/fresh_truth.csv", dtype={"id": str})
fresh = truth.merge(g[g.passed_filter == True].drop_duplicates(["prompt_id", "model", "words"])[["prompt_id", "model", "words", "text"]], on=["prompt_id", "model", "words"], how="left")  # noqa: E712
sets = {"fresh": fresh, "stack": pd.read_parquet(S + "/extraout/stack_rows.parquet"), "exam": pd.read_parquet(S + "/dl/vault/validation_vault_2700.parquet")}
sets = {k: X.prepare(d[["text", "model"]]) for k, d in sets.items()}
half = tr.prompt_id.map(dict(zip(sorted(tr.prompt_id.unique()), rng.permutation(150) % 2))).to_numpy()
out, own = {k: [] for k in sets}, np.zeros(len(tr))
for seed in range(3):
    m = X.Domain().fit(tr, pool, seed)
    for k, d in sets.items():
        out[k].append(m(d))
for h in (0, 1):                                              # official passages by the classifier that has not seen them
    own[half != h] = X.Domain().fit(tr[half == h].reset_index(drop=True), pool, h)(tr[half != h])
p = X.Domain().fit(tr, pool, 7)(pool.sample(20000, random_state=1))
print("official passages (held out)", np.quantile(own, [.1, .25, .5, .75, .9]).round(2).tolist())
print("pool", np.quantile(p, [.1, .25, .5, .75, .9]).round(2).tolist())
for k, v in out.items():
    v = np.mean(v, 0)
    out[k] = v
    print(k, np.quantile(v, [.1, .25, .5, .75, .9]).round(2).tolist(), f"| AUC of the official passages against it {roc_auc_score(np.r_[np.ones(len(own)), np.zeros(len(v))], np.r_[own, v]):.3f}",
          "| by model", pd.Series(v).groupby(sets[k].model).mean().round(1).to_dict())
np.savez(S + "/judge_style.npz", **out, official=own)
