"""exp142: the readers a TPU session trained, on the 18-class stack passages: alone, in the submissions' mix, with learned weights, with votes.

The TPU's evaluation (eval_*.npz of tpu_run.py) and ntl-stack-a / -b read the same 4,721 passages in the same groups, so a retrained
reader's weight can be fitted without any GPU time.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp142_retrained.py <scratch dir> <stack dir> [<stack dir> ...] \\
        --reader bicl_q38=<eval_all.npz> [--reader bicl_mistral=<eval_final.npz> ...] [--votes <votes.npz>]
A name the mix already has is replaced by the new reading, any other is added. Readings of a file: plain (with the rest of the group),
alone (27B reader only), shown (with labelled answers beside it, where some were found, else plain), both (mean of plain and shown).
Two numbers per addition, a temperature for the mix and the reader's coefficient, are cross-validated by prompt.
"""
import sys

import numpy as np
import pandas as pd

import exp095_fresh_blend as F
import exp131_fit_stack as E
import twins

args, new, votes = sys.argv[1:], {}, None
while "--reader" in args:
    i = args.index("--reader")
    k, v = args[i + 1].split("=", 1)
    new[k] = v
    del args[i : i + 2]
if "--votes" in args:
    i = args.index("--votes")
    votes = args[i + 1]
    del args[i : i + 2]
S, dirs = args[0], args[1:]
D = E.Data.stack(dirs)
ids = pd.read_csv(dirs[0] + "/fresh_truth.csv", dtype={"id": str}).id.tolist()
st = pd.read_parquet(S + "/extraout/stack_rows.parquet")
at = pd.Series(range(len(st)), index=st.id).loc[ids].to_numpy()
u = np.load(S + "/judge_style.npz")["stack"][at]
mean_by = lambda v: pd.Series(v).groupby(D.y).transform("mean").to_numpy()
u = np.exp(np.clip(u - mean_by(u), -3, 3))
u = np.clip(u / mean_by(u), 0.1, 6)
n, prompts = np.arange(len(D.y)), np.unique(D.prompt)
fold = dict(zip(prompts, np.random.default_rng(0).permutation(len(prompts)) % 8))
k = np.array([fold[p] for p in D.prompt])
boots = D.boots(300)
loss = lambda s: -F.lsm(s)[n, D.y]


def ba(s, w=None, i=slice(None)):
    ok, y = (s[i].argmax(1) == D.y[i]).astype(float), D.y[i]
    w = np.ones(len(ok)) if w is None else w[i]
    return float(np.mean([np.average(ok[y == c], weights=w[y == c]) for c in D.cls if (y == c).any()]))


def cool(s):
    """At its best temperature (one number on thousands of rows)."""
    ts = np.arange(0.4, 2.01, 0.1)
    return s / ts[np.argmin([loss(s / t).mean() for t in ts])]


def show(name, s, ref=None):
    t = f"  {name:58s} BA {ba(s):.4f} | official style {ba(s, u):.4f} | NLL {loss(cool(s)).mean():.4f}"
    if ref is not None:
        d = [ba(s, None, i) - ba(ref, None, i) for i in boots]
        dw = [ba(s, u, i) - ba(ref, u, i) for i in boots]
        t += f" | against the mix BA {ba(s) - ba(ref):+.4f} (se {np.std(d):.4f}), official style {ba(s, u) - ba(ref, u):+.4f} (se {np.std(dw):.4f}), NLL {(loss(cool(s)) - loss(cool(ref))).mean():+.4f}"
    print(t, flush=True)


def added(s, x, grid=np.arange(0, 1.51, 0.1)):
    """softmax(s / T + c x), T and c from the other folds. -> scores, (T, c) on all rows"""
    q = [(t, c) for t in np.arange(0.6, 2.01, 0.2) for c in grid]
    L = np.stack([loss(s / t + c * x) for t, c in q])
    out = np.zeros_like(s)
    for j in range(8):
        t, c = q[L[:, k != j].mean(1).argmin()]
        out[k == j] = s[k == j] / t + c * x[k == j]
    return out, q[L.mean(1).argmin()]


readers = [r for r in ("bicl_phi4", "bicl_q14", "bicl_mistral", "bicl_gemma", "bicl_qwen32", "bicl_olmo") if r in D.BICL]
X, names, w0 = D.terms(readers)
hand = np.tensordot(w0, X, 1)
print(len(D.y), "passages,", len(prompts), "prompts; members", names)
show("the submissions' mix", hand)
R = {}
for name, path in new.items():
    with np.load(path, allow_pickle=False) as z:
        i = pd.Series(range(len(z["stack__ids"])), index=z["stack__ids"].astype(str)).loc[ids].to_numpy()
        assert (z["stack__y"][i] == D.y).all(), "other rows"
        plain, cent, multi = (z[f"stack__{q}"][i] for q in ("plain", "cent", "multi"))
        hybrid = "stack__fwd" in z.files
        r = {"plain": plain.astype(float)}
        if hybrid:
            r["alone"] = cent.astype(float)
        if "stack__shown" in z.files:
            has = z["stack__has"][i]
            r["shown"] = np.where(has[:, None], z["stack__shown"][i], plain).astype(float)
            r["both"] = (r["plain"] + r["shown"]) / 2
            print(f"\n{name}: {has.mean():.3f} of the passages were read with labelled answers beside them")
        else:
            print(f"\n{name}")
    for q, s in r.items():
        show(f"alone: {q}", s)
    if "shown" in r:
        h = np.flatnonzero(has)
        print(f"  where labelled answers were found: accuracy plain {np.mean(r['plain'][h].argmax(1) == D.y[h]):.4f}, shown {np.mean(r['shown'][h].argmax(1) == D.y[h]):.4f}, both {np.mean(r['both'][h].argmax(1) == D.y[h]):.4f}")
    R[name] = r, cent.astype(float), multi, hybrid
    if name in D.BICL:
        show("  the published one alone", D.BICL[name]["plain"])
        for q in [q for q in r if q != "alone"]:
            old = D.BICL[name]
            D.BICL[name] = dict(old, plain=F.lsm(r[q]), cent=F.lsm(cent.astype(float)), multi=multi)
            Y, _, w = D.terms(readers)
            show(f"in its place in the mix: {q}", np.tensordot(w, Y, 1), hand)
            D.BICL[name] = old
    for q, s in r.items():
        s = F.lsm(s)
        t, (T, c) = added(hand, s - s.mean(1, keepdims=True))
        show(f"added to the mix: {q} (T {T:.1f}, coefficient {c:.1f}, i.e. {c * T / (1 + c * T):.0%})", t, hand)
# everything new at once: replaced where the mix has the reader, then the added ones; learned weights over all of it
best = {name: ("both" if "both" in r[0] else "plain") for name, r in R.items()}
for name, (r, cent, multi, hybrid) in R.items():
    D.BICL[name] = dict(plain=F.lsm(r[best[name]]), cent=F.lsm(cent) if not hybrid else np.zeros_like(cent), multi=multi & (not hybrid), rows=np.ones(len(D.y), bool))
    E.WEIGHTS.setdefault(name, 0.6)
every = readers + [name for name in R if name not in readers]
out, lams = E.cross(D, every, reps=1)
print("\nall new readings in the mix", best, "penalties", lams)
show("hand-set weights (an added reader at 0.6)", out["hand"][0], hand)
for q in ("global", "family"):
    show(f"learned weights, {q}", out[q][0], hand)
if votes:
    z = np.load(votes, allow_pickle=False)
    i = pd.Series(range(len(z["stack__ids"])), index=z["stack__ids"].astype(str)).loc[ids].to_numpy()
    V = twins.combine(*(z[f"stack__{q}"][i].astype(float) for q in ("linear", "trees", "trees_family")), D.labels)
    for q in ("hand", "global", "family"):
        t, (T, c) = added(out[q][0], V, np.arange(0, 0.81, 0.05))
        show(f"{q} + twin votes (T {T:.1f}, coefficient {c:.2f})", t, hand)
rec = lambda s: np.array([(s.argmax(1)[D.y == c] == c).mean() for c in D.cls])
print("\nrecall: mix, learned family weights with the new readers")
for c, a, b in zip(D.cls, rec(hand), rec(out["family"][0])):
    print(f"  {D.labels[c]:24s} {a:.3f} {b:.3f}")
