"""exp115: keep passages of one author out of the same cluster.

exp114: a same-author mate costs a cluster reader 0.187 of accuracy, another author's mate from the same prompt gains 0.047 over
reading alone. Under independent authors the chance that two passages share an author is S = sum_c P_i(c) P_j(c) with
single-passage posteriors, which the base ensemble (27B reader, DeBERTa, n-gram core) provides before the readers run.
Here: how well S tells such pairs apart (fresh rows), and the expected gain per pair for a threshold.

    PYTHONPATH=src:experiments python experiments/exp115_split.py <fe_s3>
"""
import sys

import numpy as np

import exp095_fresh_blend as F

r = F.Run(sys.argv[1])
y, g, n = r.y, np.asarray(r.groups), np.arange(len(r.y))
LEAN = ("ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean")
base = F.lsm(np.log(np.maximum(r.blend(drop=LEAN), 1e-15)))
nll = lambda z: float(-F.lsm(z)[n, y].mean())
T = min(np.arange(0.5, 3.01, 0.05), key=lambda t: nll(base / t))
print(f"lean base: balanced accuracy {r.ba(base):.4f}, NLL {nll(base):.4f}; best temperature {T:.2f} (NLL {nll(base / T):.4f})")
diff = np.array([(i, j) for k in np.unique(g) for idx in [np.flatnonzero(g == k)] if len(idx) > 1 for a, i in enumerate(idx) for j in idx[a + 1:]])
rng = np.random.default_rng(0)
same = np.array([rng.choice(np.flatnonzero(y == y[i]), 2, replace=False) for i in rng.integers(len(y), size=6000)])
same = same[g[same[:, 0]] != g[same[:, 1]]]
for name, z in (("as it is", base), (f"at temperature {T:.2f}", F.lsm(base / T))):
    P = np.exp(z)
    S1, S0 = (P[same[:, 0]] * P[same[:, 1]]).sum(1), (P[diff[:, 0]] * P[diff[:, 1]]).sum(1)
    print(f"\nS from the base {name}: same author {S1.mean():.3f}, two authors of one prompt {S0.mean():.3f}; share above a threshold, and the gain per pair and member"
          " with authors repeating at 1/18 (split: +0.15 for a same-author pair against -0.047)")
    for t in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7):
        a, b = (S1 > t).mean(), (S0 > t).mean()
        print(f"  S > {t:.2f}: same {a:.3f}  different {b:.3f}   chance that a split pair is a same-author pair {a / 18 / (a / 18 + b * 17 / 18):.2f}   gain {a / 18 * 0.15 - b * 17 / 18 * 0.047:+.4f}")
