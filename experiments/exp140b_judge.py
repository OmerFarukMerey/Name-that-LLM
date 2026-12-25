"""exp140b: the per-passage ridge classifiers (exp140) as votes: alone, on the submissions' mix (clean fresh rows) and on the 0.771 team's
out-of-fold predictions (official passages), by the width of the neighbourhood, next to the votes of exp134.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp140b_judge.py <scratch dir>        (needs ridge_fresh.npz, ridge_official.npz)
"""
import os
import sys

import numpy as np
import pandas as pd

import exp134e_model as M
import twins
import twins_fit as T

S = sys.argv[1]
lsm = T.lsm
have = [s for s in ("fresh", "official", "stack") if os.path.isfile(f"{S}/ridge_{s}.npz")]
R = {s: np.load(f"{S}/ridge_{s}.npz", allow_pickle=False) for s in have}
labels = R["fresh"]["labels"].astype(str).tolist()
fam = twins.families(labels)
old, new = np.load(S + "/exp134_z.npz"), np.load(S + "/exp134i_z.npz")
j = M.Judge(S)
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
rows = pd.read_parquet(S + "/dl/e11b/e11b_oof_rows.parquet")
base = lsm(rows[[f"logp__{l}" for l in labels]].to_numpy(float))
t = rows.true_model.map({l: i for i, l in enumerate(labels)}).to_numpy()
at = rows.id.astype(str).map(dict(zip(tr.id, range(len(tr))))).to_numpy()
prompt, n = tr.prompt_id.to_numpy()[at], np.arange(len(t))


def official(z):
    """NLL change at the best coefficient (one number fitted on 10,000s of rows) and its standard error over prompts."""
    best = None
    for b in np.arange(0, 1.51, 0.1):
        d = -lsm(base + b * z[at])[n, t] + base[n, t]
        if best is None or d.mean() < best[1].mean():
            best = (b, d)
    per = pd.Series(best[1]).groupby(prompt).mean()
    return f"NLL {best[1].mean():+.4f} (se {per.std() / np.sqrt(len(per)):.4f}) at b {best[0]:.1f}"


def alone(s, z):
    y = R[s]["y"]
    cls = sorted(set(y))
    a = (z + T.shut(fam)[y]).argmax(1)
    return np.mean([(a[y == c] == c).mean() for c in cls])


def fresh(z):
    full = np.zeros((1460, 18))
    full[R["fresh"]["rows"]] = z
    return j(full)


tops = [k for k in R["fresh"].files if k.startswith("top")]
views = R["fresh"]["views"].astype(str).tolist()
sd = {k: R["official"][k].std((0, 2)) for k in tops} if "official" in R and all(k in R["official"].files for k in tops) else {k: R["fresh"][k].std((0, 2)) for k in tops}
unit = lambda s, k: R[s][k] / sd[k][None, :, None]
report = lambda name, f: print(f"{name:52s} inside the family " + " ".join(f"{s} {alone(s, f(s)):.3f}" for s in have) + f" | fresh: {fresh(f('fresh'))}" + (f" | official: {official(f('official'))}" if "official" in have else ""), flush=True)
pick = lambda a, s, part="": a[f"{s}__z"][R["fresh"]["rows"]] if s == "fresh" else a[f"{s}__z"]
report("votes as submitted", lambda s: twins.centred(pick(old, s)))
report("votes, family-fitted", lambda s: pick(new, s))
for k in tops:
    if not all(k in R[s].files for s in have):
        continue
    for v, name in enumerate(views):
        report(f"ridge {k} {name}", lambda s: unit(s, k)[:, v])
    report(f"ridge {k}, views summed", lambda s: unit(s, k).mean(1))
    report(f"ridge {k}, views summed, inside the family only", lambda s: T.inside(unit(s, k).mean(1), fam))
    for c in (0.3, 0.6, 1.0):
        report(f"family-fitted votes + {c} x ridge {k}", lambda s: pick(new, s) + c * unit(s, k).mean(1))
