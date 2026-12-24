"""exp113b: do the cluster readers assume that the authors of a prompt group are all different?

On the fresh rows every group really has distinct authors. A model that reads passages one by one still gives two of them
the same label as often as its errors make it; a reader that has learned "all different" does so less often. Expected
number of equal labels per pair: from the model's own confusion matrix, as if the two readings were independent.

    PYTHONPATH=src:experiments python experiments/exp113b_reader_distinct.py <fe_s3> <re_mistral> <qwen32 output>
"""
import sys

import numpy as np

import exp095_fresh_blend as F

d, dm, dq = sys.argv[1:4]
r = F.Run(d)
ld = lambda p: (lambda z: (z["plain"].astype(np.float64), z["cent"].astype(np.float64), z["multi"]))(np.load(p, allow_pickle=False))
r.bicl["bicl_mistral"], r.bicl["bicl_qwen32"] = ld(f"{dm}/bicl_mistral.npz"), ld(f"{dq}/bicl_qwen32.npz")
y, g = r.y, np.asarray(r.groups)
pairs = [(i, j) for k in np.unique(g) for idx in [np.flatnonzero(g == k)] if 2 <= len(idx) <= 4 for a, i in enumerate(idx) for j in idx[a + 1:]]
I, J = np.array(pairs).T
print(f"{len(pairs)} pairs in groups of 2-4; the two authors are equal in {int((y[I] == y[J]).sum())} of them")


def report(name, lp):
    P = np.exp(F.lsm(lp))
    p = P.argmax(1)
    C = np.stack([P[y == c].mean(0) if (y == c).any() else np.zeros(18) for c in range(18)])            # soft confusion
    H = np.stack([np.bincount(p[y == c], minlength=18) / max((y == c).sum(), 1) for c in range(18)])    # hard confusion
    soft_o, soft_e = (P[I] * P[J]).sum(1).sum(), (C[y[I]] * C[y[J]]).sum(1).sum()
    hard_o, hard_e = (p[I] == p[J]).sum(), (H[y[I]] * H[y[J]]).sum(1).sum()
    print(f"  {name:26s} accuracy {np.mean(p == y):.3f}   equal labels {hard_o:4d} (independent readings would give {hard_e:5.1f}: ratio {hard_o / hard_e:.2f})"
          f"   soft {soft_o:5.1f} / {soft_e:5.1f} = {soft_o / soft_e:.2f}")


print("read one by one:")
for k, v in r.lp.items():
    if np.ndim(v) == 2 and v.shape[1] == 18 and np.abs(v).max() > 0:
        report(k, v)
print("read together with their group:")
for k in r.bicl:
    report(k + " plain", r.bicl[k][0])
LEAN = ("ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean")
W = {"bicl_phi4": 0.14982, "bicl_q14": 0.12258, "bicl_mistral": 0.2987, "bicl_qwen32": 0.30}
base = np.log(np.maximum(r.blend(drop=LEAN), 1e-15))
report("lean base", base)
report("mix at 0.7", 0.3 * base + 0.7 * r.bicl_lp(list(W), weights=W))
