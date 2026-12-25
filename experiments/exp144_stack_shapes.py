"""exp144: do the best weights of the ensemble depend on the passage? On the 18-class stack passages (ntl-stack-a / -b).

  family            exp131's learned weights: one per member, one more per member and family
  + length          every member's weight may also rise or fall with the logarithm of the passage's length
  + company         ... with the number of answers in its prompt group
  + agreement       ... with how sure the hand-set mix is of the passage (its largest probability, from the other members' view a
                    stand-in for difficulty)
All by eight prompt-grouped folds with the penalty chosen inside the folds; differences are bootstrapped over prompts.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp144_stack_shapes.py <scratch dir> <stack dir> [<stack dir> ...]
"""
import sys

import numpy as np
import pandas as pd

import exp095_fresh_blend as F
import exp131_fit_stack as E
from exp130_new_readers import fit

S, dirs = sys.argv[1], sys.argv[2:]
D = E.Data.stack(dirs)
t = pd.read_csv(dirs[0] + "/fresh_truth.csv", dtype={"id": str})
st = pd.read_parquet(S + "/extraout/stack_rows.parquet").set_index("id").loc[t.id]
t["words"], t["group"] = st.text.str.split().str.len().to_numpy(), st["group"].to_numpy()
u = E.official_likeness(D, t.id.tolist())
readers = [r for r in ("bicl_phi4", "bicl_q14", "bicl_mistral", "bicl_gemma", "bicl_qwen32", "bicl_olmo") if r in D.BICL]
X, names, w0 = D.terms(readers)
XF, fams = E.blocks(X, D.labels)
hand = np.tensordot(w0, X, 1)
unit = lambda v: np.clip((v - v.mean()) / v.std(), -2.5, 2.5)
sure = np.exp(F.lsm(hand / 1.15)).max(1)
shapes = {"length": unit(np.log(t.words.to_numpy(float))), "company": unit(np.log(t.groupby("group").id.transform("size").to_numpy(float))), "agreement": unit(sure)}
k, n = len(w0), len(fams)
ups = np.unique(D.prompt)
fold = dict(zip(ups, np.random.default_rng(0).permutation(len(ups)) % 8))
f = np.array([fold[p] for p in D.prompt])
boots = D.boots(300)


def out_of_fold(extra):
    """extra: per-passage numbers that every member's weight may follow linearly."""
    Z = np.concatenate([XF] + [X * s[None, :, None] for s in extra]) if extra else XF
    out = np.zeros_like(hand)
    for j in range(8):
        a, b = f != j, f == j
        g = fit(X[:, a], D.y[a], w0, np.maximum(w0, 0.02), 1e-3, nonneg=k)
        size = np.maximum(g, 0.02)
        start = np.concatenate([g, np.zeros(k * n + k * len(extra))])
        scale = np.concatenate([size] * (1 + n + len(extra)))
        inner = np.array([fold[p] for p in D.prompt[a]])
        best = None
        for lam in (1e-3, 3e-3, 1e-2):                       # the penalty by two of the other folds
            v = 0.0
            for h in [x for x in range(8) if x != j][:2]:
                c = inner != h
                w = fit(Z[:, a][:, c], D.y[a][c], start, scale, lam)
                v += -F.lsm(np.tensordot(w, Z[:, a][:, ~c], 1))[np.arange((~c).sum()), D.y[a][~c]].sum()
            if best is None or v < best[0]:
                best = (v, lam)
        out[b] = np.tensordot(fit(Z[:, a], D.y[a], start, scale, best[1]), Z[:, b], 1)
    return out


def show(name, s, ref=None):
    ba = lambda z, w=None, i=slice(None): float(np.mean([np.average(z[i][D.y[i] == c].argmax(1) == c, weights=None if w is None else w[i][D.y[i] == c]) for c in D.cls if (D.y[i] == c).any()]))
    line = f"{name:34s} BA {ba(s):.4f} official style {ba(s, u):.4f} NLL {D.nll(s):.4f}"
    if ref is not None:
        d = [ba(s, None, i) - ba(ref, None, i) for i in boots]
        line += f" | against family: BA {ba(s) - ba(ref):+.4f} (se {np.std(d):.4f}), official style {ba(s, u) - ba(ref, u):+.4f}, NLL {D.nll(s) - D.nll(ref):+.4f}"
    print(line, flush=True)


print(len(D.y), "passages; members", names)
show("hand-set", hand)
base = out_of_fold([])
show("family", base)
for name, s in shapes.items():
    show(f"family + {name}", out_of_fold([s]), base)
show("family + all three", out_of_fold(list(shapes.values())), base)
q = pd.cut(t.words, [0, 60, 80, 100, 130, 1000])
for name, s in (("hand-set", hand), ("family", base)):
    print(f"accuracy by length, {name}:", {str(a): round(float(v), 3) for a, v in pd.Series(s.argmax(1) == D.y).groupby(q.to_numpy()).mean().items()})
