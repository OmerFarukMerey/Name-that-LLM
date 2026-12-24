"""exp112: the weight of the readers' centred head (0.15 in the published recipe) and the mix's temperature, on fresh rows.

    PYTHONPATH=src:experiments python experiments/exp112_centred.py <fe_s3> <re_mistral> <qwen32 output>
"""
import sys

import numpy as np

import exp095_fresh_blend as F

d, dm, dq = sys.argv[1:4]
r = F.Run(d)
ld = lambda p: (lambda z: (z["plain"].astype(np.float64), z["cent"].astype(np.float64), z["multi"]))(np.load(p, allow_pickle=False))
r.bicl["bicl_mistral"], r.bicl["bicl_qwen32"] = ld(f"{dm}/bicl_mistral.npz"), ld(f"{dq}/bicl_qwen32.npz")
y, n = r.y, np.arange(len(r.y))
LEAN = ("ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean")
base = np.log(np.maximum(r.blend(drop=LEAN), 1e-15))
W = {"bicl_phi4": 0.14982, "bicl_q14": 0.12258, "bicl_mistral": 0.2987, "bicl_qwen32": 0.30}
nll = lambda lp, k=slice(None): float(-F.lsm(lp)[n, y][k].mean())
multi = r.bicl["bicl_phi4"][2]
print("rows in clusters", int(multi.sum()), "of", len(y))
print("on rows in clusters:   plain BA/NLL     centred BA/NLL    best twin weight by NLL")
rows = np.flatnonzero(multi)
ba_rows = lambda lp: float(np.mean([(lp.argmax(1)[rows][y[rows] == c] == c).mean() for c in np.unique(y[rows])]))
GRID = (0.0, 0.15, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)


def score(k, a, norm=True):
    p, c, m = r.bicl[k]
    s = F.lsm(p) + a * np.where(m[:, None], F.lsm(c), 0.0)
    return np.where(m[:, None], s / (1 + a), s) if norm else s


for k in W:
    p, c, m = r.bicl[k]
    best = min(GRID, key=lambda a: nll(score(k, a), rows))
    print(f"  {k:14s} {ba_rows(p):.4f} {nll(p, rows):.4f}   {ba_rows(c):.4f} {nll(c, rows):.4f}   {best}   BA at each weight", " ".join(f"{a}:{ba_rows(score(k, a)):.4f}" for a in GRID))

pr = np.unique(r.prompt)
wh = {p: np.flatnonzero(r.prompt == p) for p in pr}
rng = np.random.default_rng(0)
B = [np.concatenate([wh[p] for p in rng.choice(pr, len(pr))]) for _ in range(400)]
ba = lambda pred, i: np.mean([(pred[i][y[i] == c] == c).mean() for c in r.cls])
tot = sum(W.values())


def mix(a, s=0.7, norm=True):
    return F.lsm((1 - s) * base + s * sum(w * F.lsm(score(k, a, norm)) for k, w in W.items()) / tot)


for name, norm in (("published form: plain + a * centred", False), ("averaged: (plain + a * centred) / (1 + a)", True)):
    ref = mix(0.15, norm=False)
    print("\n" + name)
    for a in GRID:
        m = mix(a, norm=norm)
        dd = [ba(m.argmax(1), i) - ba(ref.argmax(1), i) for i in B]
        print(f"  a {a:4.2f}: BA {r.ba(m):.4f} NLL {nll(m):.4f}  vs today {r.ba(m) - r.ba(ref):+.4f} [{np.quantile(dd, .05):+.4f}, {np.quantile(dd, .95):+.4f}]")
