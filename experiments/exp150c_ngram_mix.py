"""exp150c: what the own n-gram model adds to the mix. On kirderf's fresh rows (its fit then leaves his sources out), and with the
outputs of ntl-stack-a / -b on the 18-class stack passages.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp150c_ngram_mix.py <scratch dir> <pred_*.npz> [<stack dir> <stack dir>] [--votes <votes.npz>]
"""
import sys

import numpy as np
import pandas as pd

import exp095_fresh_blend as F
import exp131_fit_stack as E
import twins

args = sys.argv[1:]
votes = args.pop(args.index("--votes") + 1) if "--votes" in args else None
args = [a for a in args if a != "--votes"]
S, pred, dirs = args[0], np.load(args[1], allow_pickle=False), args[2:]
name = "stack" if dirs else "fresh"
D = E.Data.stack(dirs) if dirs else E.Data.kirderf()
truth = pd.read_csv((dirs[0] if dirs else S + "/fe_s3") + "/fresh_truth.csv", dtype={"id": str})
at = pd.Series(range(len(pred[name + "__id"])), index=pred[name + "__id"].astype(str)).loc[truth.id].to_numpy()
assert pred["labels"].astype(str).tolist() == list(D.labels) and (pd.Series(truth.model).map({l: i for i, l in enumerate(D.labels)}).to_numpy() == D.y).all()
new = F.lsm(pred[name].astype(float))[at]
u = E.official_likeness(D, truth.id.tolist()) if dirs else None
V = None
if votes and dirs:
    q = np.load(votes, allow_pickle=False)
    i = pd.Series(range(len(q["stack__ids"])), index=q["stack__ids"].astype(str)).loc[truth.id].to_numpy()
    V = twins.combine(*(q[f"stack__{k}"][i].astype(float) for k in ("linear", "trees", "trees_family")), D.labels)
readers = [n for n in ("bicl_phi4", "bicl_q14", "bicl_mistral", "bicl_gemma", "bicl_qwen32") if n in D.BICL]
X, names, w = D.terms(readers)
core = np.isin(names, ["svc4", "tfidf", "distort"])
hand = np.tensordot(w, X, 1)
bare = np.tensordot(np.where(core, 0, w), X, 1)
boots = D.boots(300)
inside = not dirs
new = new - new.mean(1, keepdims=True)


def ba(s, i=slice(None), weight=None):
    c = D.cls if inside else np.arange(18)
    p, y = (c[s[i][:, c].argmax(1)] if inside else s[i].argmax(1)), D.y[i]
    v = np.ones(len(y)) if weight is None else weight[i]
    return float(np.mean([np.average(p[y == k] == k, weights=v[y == k]) for k in np.unique(y)]))


def nll(s):
    return min(D.nll(s / t, inside) for t in np.arange(0.5, 2.01, 0.1))


def show(title, s, ref):
    d = [ba(s, i) - ba(ref, i) for i in boots]
    print(f"  {title:44s} BA {ba(s):.4f} ({ba(s) - ba(ref):+.4f}, se {np.std(d):.4f})" + (f" | official style {ba(s, weight=u):.4f} ({ba(s, weight=u) - ba(ref, weight=u):+.4f})" if u is not None else "") + f" | NLL {nll(s):.4f} ({nll(s) - nll(ref):+.4f})", flush=True)


print(name, len(D.y), "passages,", len(D.cls), "classes; members", names)
for n, x in list(zip(names, X)) + [("own n-gram model", new)]:
    print(f"  alone: {n:20s} {ba(x):.4f}" + (f" | official style {ba(x, weight=u):.4f}" if u is not None else ""))
for title, base in (("without votes", 0.0),) + ((("with the twin votes at 0.4", 0.4 * V),) if V is not None else ()):
    print(title)
    show("the submissions' mix", hand + base, hand + base)
    show("without the public n-gram core", bare + base, hand + base)
    for c in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4):
        show(f"own model added at {c}", hand + c * new + base, hand + base)
    for c in (0.1, 0.2, 0.3, 0.4, 0.5):
        show(f"own model at {c} instead of the core", bare + c * new + base, hand + base)
