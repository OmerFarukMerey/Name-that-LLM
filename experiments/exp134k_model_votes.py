"""exp134k: the votes of ntl-twins-model (full index, 192,000 training passages) on the judged sets, by kind of vote and by weight.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp134k_model_votes.py <scratch dir> <votes.npz>
Fresh rows: the clean ones, on the submissions' mix. Official passages: on the 0.771 team's out-of-fold predictions (exp134g). The votes of
both sets were made without their own source.
"""
import sys

import numpy as np
import pandas as pd

import exp134e_model as M
import twins
import twins_fit as T

S, path = sys.argv[1:3]
lsm = T.lsm
q = np.load(path, allow_pickle=False)
L = q["labels"].astype(str).tolist()
fam = twins.families(L)
old = np.load(S + "/exp134_z.npz")
kinds = lambda s: {"18-way": (twins.centred(q[f"{s}__linear"].astype(float)) + twins.centred(q[f"{s}__trees"].astype(float))) / 2,
                   "family": twins.combine(*(q[f"{s}__{k}"].astype(float) for k in ("linear", "trees", "trees_family")), L)}
truth = pd.read_csv(S + "/fe_s3/fresh_truth.csv", dtype={"id": str})
kg = pd.read_csv(S + "/dl/kgen/ntl_kgen_all.csv", low_memory=False)
row = pd.Series(range(len(q["kirderf__ids"])), index=q["kirderf__ids"].astype(str))
row = row[~row.index.duplicated()]
key = truth.prompt_id.astype(str) + "|" + truth.model + "|" + truth.words.astype(str)
known = key.isin(row.index).to_numpy()
j = M.Judge(S)
print(f"fresh rows found among the votes: {known.mean():.3f}; clean {j.new.sum()}, of them found {known[j.new].mean():.3f}")
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
rows = pd.read_parquet(S + "/dl/e11b/e11b_oof_rows.parquet")
base = lsm(rows[[f"logp__{l}" for l in L]].to_numpy(float))
t = rows.true_model.map({l: i for i, l in enumerate(L)}).to_numpy()
oi = pd.Series(range(len(q["official__ids"])), index=q["official__ids"].astype(str)).loc[rows.id.astype(str)].to_numpy()
prompt, n = tr.set_index("id").prompt_id.loc[rows.id.astype(str)].to_numpy(), np.arange(len(t))
F, O = {}, {}
for name in ("18-way", "family"):
    z = np.zeros((len(truth), 18))
    z[known] = kinds("kirderf")[name][row.loc[key[known]].to_numpy()]
    F[name], O[name] = z, kinds("official")[name][oi]
F["18-way, local index (submitted kind)"], O["18-way, local index (submitted kind)"] = old["fresh__z"], old["official__z"][tr.reset_index().set_index("id")["index"].loc[rows.id.astype(str)].to_numpy()]
grid = np.round(np.arange(0, 1.01, 0.1), 1)
for name in F:
    f = twins.centred(F[name][j.new])
    a = [float((j.nll(j.base + b * f) - j.nll(j.base)).mean()) for b in grid]
    ba = [j.ba(j.base + b * f) - j.ba(j.base) for b in grid]
    o = [float((-lsm(base + b * O[name])[n, t] + base[n, t]).mean()) for b in grid]
    print(f"\n{name}: spread {F[name][j.new].std():.2f}; cross-validated on the fresh rows: {j(F[name])}")
    print("   b        " + " ".join(f"{b:7.1f}" for b in grid))
    print("   fresh NLL" + " ".join(f"{v:+7.4f}" for v in a))
    print("   fresh BA " + " ".join(f"{v:+7.4f}" for v in ba))
    print("   official " + " ".join(f"{v:+7.4f}" for v in o))
    print("   sum      " + " ".join(f"{v + w:+7.4f}" for v, w in zip(a, o)), "| best", grid[int(np.argmin(np.add(a, o)))])
y, c = q["stack__y"], T.shut(fam)
for name, z in kinds("stack").items():
    print(f"stack, inside the family, votes alone, {name}: accuracy {np.mean([((z + c[y]).argmax(1)[y == k] == k).mean() for k in range(18)]):.4f}")
