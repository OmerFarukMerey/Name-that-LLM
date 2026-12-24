"""exp113: what the board's -0.011 for "one author per prompt" says about the hidden test's prompt groups.

#155 multiplied the readers' blend by the exact distinct-author marginals inside every prompt group (weight 1.0) and lost
0.011, although it gains 0.002 on fresh rows that hold one answer per model and prompt. Here groups are drawn from the
official passages with honest out-of-fold posteriors (exp110: stack of six readers + GLM stage, balanced accuracy ~0.74),
with a chosen share of same-author pairs, and the same constraint is applied. The passages of a pseudo-group need not
share a prompt: the constraint only sees the posteriors.

    PYTHONPATH=src:experiments python experiments/exp113_group_structure.py <scratchpad/dl>
"""
import itertools
import sys

import numpy as np

sys.argv = [sys.argv[0], sys.argv[1], "0"]
src = open("experiments/exp110_glm_refs.py").read().split("res = {k: [] for k in HEADS}")[0]
exec(compile(src, "exp110", "exec"))

z = np.load("outputs/exp110/heads_0.npz")
POST = stage(log_softmax(z["B"], 1), z["today"], alpha=0.60, marg_w=0.72)
print(f"posterior used: balanced accuracy {ba(POST):.4f}")
by = [np.flatnonzero(y == c) for c in range(18)]


def distinct(LPg):
    """Exact marginals of k passages over injective author assignments (k <= 4, enumerated through inclusion sums)."""
    P = np.exp(LPg - LPg.max(1, keepdims=True))
    k = len(P)
    out = np.zeros_like(P)
    others = [np.delete(np.arange(k), i) for i in range(k)]
    for i in range(k):
        O = P[others[i]]
        for c in range(18):
            Q = O.copy()
            Q[:, c] = 0
            if k == 2:
                w = Q[0].sum()
            elif k == 3:
                w = Q[0].sum() * Q[1].sum() - (Q[0] * Q[1]).sum()
            else:
                a, b, d = Q
                w = a.sum() * b.sum() * d.sum() - (a * b).sum() * d.sum() - (a * d).sum() * b.sum() - (b * d).sum() * a.sum() + 2 * (a * b * d).sum()
            out[i, c] = P[i, c] * w
    return out / out.sum(1, keepdims=True)


def draw(rng, sizes, r):
    """Groups with sizes drawn from `sizes`; each further member repeats an author already in the group with probability r
    per present author (r = 1/18: independent authors; r = 0: all distinct)."""
    rows, groups = [], []
    while len(rows) < 4000:
        k = int(rng.choice(np.arange(1, 1 + len(sizes)), p=sizes))
        a = [int(rng.integers(18))]
        while len(a) < k:
            present = sorted(set(a))
            if rng.random() < r * len(present):
                a.append(int(rng.choice(present)))
            else:
                a.append(int(rng.choice([c for c in range(18) if c not in present])))
        idx = [int(rng.choice(by[c])) for c in a]
        groups.append(np.arange(len(rows), len(rows) + k))
        rows += idx
    return np.array(rows), groups


def run(sizes, r, reps=6):
    d = []
    for s in range(reps):
        rng = np.random.default_rng(s)
        rows, groups = draw(rng, sizes, r)
        L = POST[rows]
        t = y[rows]
        P = np.exp(L)
        P2 = P.copy()
        for g in groups:
            if len(g) > 1:
                P2[g] = distinct(L[g])
        b = lambda q: np.mean([(q[t == c].argmax(1) == c).mean() for c in range(18)])
        d.append(b(P2) - b(P))
    return np.mean(d), np.std(d) / np.sqrt(reps)


SIZES = {"fresh rows' sizes (20/35/30/15% of 1-4)": [0.20, 0.35, 0.30, 0.15], "pairs only": [0, 1.0, 0, 0], "fours only": [0, 0, 0, 1.0]}
print("\nchange of balanced accuracy from the constraint (board: -0.011), by the chance that a further answer repeats an author of its group")
print("per present author:            " + "".join(f"{x:>18s}" for x in ("0 (all distinct)", "1/72", "1/36", "1/18 (independent)", "1/9", "1/5")))
for name, s in SIZES.items():
    print(f"{name:42s}" + "".join("{:+.4f} +- {:.4f}  ".format(*run(s, r)) for r in (0, 1 / 72, 1 / 36, 1 / 18, 1 / 9, 1 / 5)))
