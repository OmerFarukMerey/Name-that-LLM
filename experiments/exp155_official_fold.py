"""exp155: what a retrained 27B reader adds on official passages it never saw. Session a (q38c) keeps one fold of the official prompts out
of every stage up to `final`; the 0.771 team's out-of-fold predictions for the same passages are the mix it is added to (exp150e).

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp155_official_fold.py <scratch dir> <eval_*.npz> [<eval_*.npz> ...]
Every file: accuracy of its readings on the held-out passages alone, then added to the mix at its best weight, with and without the own
n-gram model (exp150b, out of fold as well) and the twin votes. eval_init.npz is the public checkpoint: the difference is the training.
"""
import sys

import numpy as np
import pandas as pd

import exp131_fit_stack as E
import exp150f_ngram_search as J
import twins

S, files = sys.argv[1], sys.argv[2:]
lsm = J.lsm
off = pd.read_parquet(S + "/ngram/official.parquet")
labels = sorted(off.model.unique())
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
y_all = pd.Series(tr.model.map({l: i for i, l in enumerate(labels)}).to_numpy(), index=tr.id)
r = pd.read_parquet(S + "/dl/e11b/e11b_oof_rows.parquet")
r["id"] = r.id.astype(str)


def centred(z):
    z = lsm(np.asarray(z, float))
    return z - z.mean(1, keepdims=True)


q = np.load(S + "/ngram/pred_full_style35.npz", allow_pickle=False)
G = pd.DataFrame(centred(q["official"]), index=q["official__id"].astype(str))
v = np.load(S + "/twmodel/votes.npz", allow_pickle=False)
T = pd.DataFrame(twins.combine(*(v[f"official__{k}"].astype(float) for k in ("linear", "trees", "trees_family")), labels), index=v["official__ids"].astype(str))
held = None                                                 # only the fold that no stage has seen: eval_init.npz reads the others too
for path in files:
    with np.load(path, allow_pickle=False) as z:
        if "official__ids" in z.files and (held is None or len(z["official__ids"]) < len(held)):
            held = set(z["official__ids"].astype(str))
for path in files:
    with np.load(path, allow_pickle=False) as z:
        if "official__ids" not in z.files:
            print(path.split("/")[-1], "holds no official passages")
            continue
        ids = np.array([i for i in z["official__ids"].astype(str) if i in held])
        kinds = ["plain"] + (["alone"] if "official__fwd" in z.files else []) + (["shown", "both"] if "official__has" in z.files else [])
    y = y_all.loc[ids].to_numpy()
    k = r[r.id.isin(set(ids))].reset_index(drop=True)
    base, t, n = lsm(k[[f"logp__{l}" for l in labels]].to_numpy(float)), k.true_model.map({l: i for i, l in enumerate(labels)}).to_numpy(), np.arange(len(k))
    prompt = pd.Series(tr.prompt_id.to_numpy(), index=tr.id).loc[k.id].to_numpy()
    nll = lambda P: min(float(-lsm(P / h)[n, t].mean()) for h in (0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.7))
    acc = lambda P: float(k.assign(ok=P.argmax(1) == t).groupby(["regime", "draw", "true_model"]).ok.mean().groupby(["regime", "draw"]).mean().mean())
    N, V = G.loc[k.id].to_numpy(), T.loc[k.id].to_numpy()
    print(f"\n{path.split('/')[-1]}: {len(ids)} held-out passages of {tr[tr.id.isin(set(ids))].prompt_id.nunique()} prompts, {len(k)} rows of the regimes | the mix alone: BA {acc(base):.4f} NLL {nll(base):.4f}")
    for name, extra in (("mix", 0.0), ("mix + n-gram model 0.3 + votes 0.15", 0.3 * N + 0.15 * V)):
        ref = base + extra
        if name != "mix":
            print(f"  {name}: BA {acc(ref) - acc(base):+.4f} NLL {nll(ref) - nll(base):+.4f}")
        for kind in kinds:
            read, yy = E.reading(path, ids.tolist(), kind, "official")
            assert (yy == y).all()
            alone = lsm(read["plain"])
            X = pd.DataFrame(centred(alone), index=ids).loc[k.id].to_numpy()
            cs = np.arange(0.1, 1.61, 0.1)
            loss = [nll(ref + c * X) for c in cs]
            j = int(np.argmin(loss))
            d = -lsm(ref + cs[j] * X)[n, t] + lsm(ref)[n, t]
            per = pd.Series(d).groupby(prompt).mean()
            near = [acc(ref + c * X) for c in cs[max(0, j - 1):j + 2]]
            print(f"  + reader {kind:6s} (alone {np.mean([(alone.argmax(1)[y == c] == c).mean() for c in np.unique(y)]):.4f}) at {cs[j]:.1f}: BA {np.mean(near) - acc(ref):+.4f} NLL {loss[j] - nll(ref):+.4f} (se over prompts about {per.std() / np.sqrt(len(per)):.4f})")
