"""exp137: topic twins and ensemble weights on the 18-class stack passages (ntl-stack-a / -b), weighted towards the official style.

4,721 passages of 265 prompts, none of which stands in the pool; votes from the local index (without this author's answers).
Mixes: hand (the submissions'), global and family (exp131, cross-validated by prompt); each with b * votes, b cross-validated too.
Judged plainly and with importance weights exp(official-style log-odds) (exp133b), clipped, mean 1 per author.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp137_stack_twins.py <scratch dir> <stack dir> [<stack dir> ...]
"""
import sys

import numpy as np
import pandas as pd

import exp095_fresh_blend as F
import exp131_fit_stack as E

S, dirs = sys.argv[1], sys.argv[2:]
D = E.Data.stack(dirs)
rows = pd.read_parquet(S + "/extraout/stack_rows.parquet")
ids = pd.read_csv(dirs[0] + "/fresh_truth.csv", dtype={"id": str}).id
at = ids.map(dict(zip(rows.id, range(len(rows))))).to_numpy()
z = np.load(S + "/exp134_z.npz")
V, close = z["stack__z"][at], z["stack__closest"][at]
assert (z["stack__y"][at] == D.y).all()
readers = [n for n in ("bicl_phi4", "bicl_q14", "bicl_mistral", "bicl_gemma", "bicl_qwen32", "bicl_olmo") if n in D.BICL]
u = np.load(S + "/judge_style.npz")["stack"][at]
u = np.exp(np.clip(u - pd.Series(u).groupby(D.y).transform("mean").to_numpy(), -3, 3))
u = np.clip(u / pd.Series(u).groupby(D.y).transform("mean").to_numpy(), 0.1, 6)
n, prompts = np.arange(len(D.y)), np.unique(D.prompt)
boots = D.boots(400)


def ba(s, w=None, i=slice(None)):
    ok, y = (s[i].argmax(1) == D.y[i]).astype(float), D.y[i]
    w = np.ones(len(ok)) if w is None else w[i]
    return float(np.mean([np.average(ok[y == c], weights=w[y == c]) for c in D.cls if (y == c).any()]))


def loss(s):
    return -F.lsm(s)[n, D.y]


def show(name, ref, new):
    d = loss(new) - loss(ref)
    g = pd.DataFrame(dict(p=D.prompt, d=d)).groupby("p").d.mean()
    b, bw = ([ba(new, w, i) - ba(ref, w, i) for i in boots] for w in (None, u))
    print(f"  {name:34s} BA {ba(new):.4f} {ba(new) - ba(ref):+.4f} (se {np.std(b):.4f}) | official style {ba(new, u):.4f} {ba(new, u) - ba(ref, u):+.4f} (se {np.std(bw):.4f}) | NLL {loss(new).mean():.4f} {d.mean():+.4f} (se {g.std() / np.sqrt(len(g)):.4f})")


def with_votes(s, seed=0, K=8):
    """s + b * votes. An over- or under-confident mix would bias b, so its temperature is fitted along: softmax(s / T + c * votes),
    b = c * T; both by cross-validation over prompts. Returns the mix, b on all passages, and the loss at T's best for each b."""
    f = dict(zip(prompts, np.random.default_rng(seed).permutation(len(prompts)) % K))
    k = np.array([f[p] for p in D.prompt])
    grid = [(t, c) for t in np.arange(0.5, 1.81, 0.1) for c in np.arange(0, 0.81, 0.05)]
    L = np.stack([loss(s / t + c * V) for t, c in grid])
    out = np.zeros_like(s)
    for j in range(K):
        t, c = grid[L[:, k != j].mean(1).argmin()]
        out[k == j] = s[k == j] / t + c * V[k == j]
    m = L.mean(1)
    t, c = grid[m.argmin()]
    curve = {}
    for (q, w), v in zip(grid, m):
        r = round(round(q * w / 0.1) * 0.1, 1)
        curve[r] = min(curve.get(r, 9.0), round(float(v), 4))
    return out, c * t, dict(sorted(curve.items())[:9]), t


def calibrated(s):
    ts = np.arange(0.5, 1.81, 0.05)
    return s / ts[np.argmin([loss(s / t).mean() for t in ts])]


print(len(D.y), "passages,", len(prompts), "prompts; readers", readers, "| closest prompt", np.quantile(close, [.1, .25, .5, .75, .9]).round(2).tolist())
res = {}
for name, rs in (("small", list(E.FAST)), ("full", readers)):
    out, lams = E.cross(D, rs, reps=1)
    hand = out["hand"][0]
    print(f"\n{name} ({len(rs)} readers), penalties {lams}")
    print(f"  hand                               BA {ba(hand):.4f} | official style {ba(hand, u):.4f} | NLL {loss(hand).mean():.4f}")
    for k in ("global", "family"):
        show(k, hand, out[k][0])
    for k in ("hand", "global", "family"):
        s = out[k][0]
        t, b, curve, T = with_votes(s)
        show(f"{k} + votes (b {b:.2f}, T {T:.1f})", calibrated(s), t)
        res[name, k], res[name, k + "+votes"] = s, t
        print("       NLL by b (each at its best temperature):", curve)
hand = res["full", "hand"]
t = hand + 0.3 * V
print("\nby closeness of the nearest prompt (full, hand, b 0.3)")
for lo, hi in ((0, .2), (.2, .3), (.3, .4), (.4, .5), (.5, 1.01)):
    i = np.flatnonzero((close >= lo) & (close < hi))
    print(f"  {lo:.1f}-{hi:.1f}: {len(i)} passages, accuracy {(hand[i].argmax(1) == D.y[i]).mean():.4f} -> {(t[i].argmax(1) == D.y[i]).mean():.4f}, NLL {loss(hand)[i].mean():.4f} -> {loss(t)[i].mean():.4f}")
rec = lambda s: pd.Series(s.argmax(1) == D.y).groupby(D.y).mean()
best = res["full", "family+votes"]
print("\nrecall: hand, hand + 0.3 votes, family + votes")
for c in D.cls:
    print(f"  {D.labels[c]:24s} {rec(hand)[c]:.3f} {rec(t)[c]:.3f} {rec(best)[c]:.3f}")
