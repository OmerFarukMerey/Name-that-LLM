"""exp116: fixed per-class offsets on the final log-probabilities.

Balanced accuracy wants argmax p(x | c), whatever the class counts of the test. A pipeline that leans towards some classes can
be corrected with one offset per class, learned on labelled passages it has not seen. stupidxie/ntl-e11b-audit-oofs holds the
0.771 team's end-to-end out-of-fold log-probabilities on the official passages, from the readers we use: offsets are fitted on
four fifths of the prompts and scored on the rest.

    python experiments/exp116_class_bias.py <scratchpad/dl/e11b>
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

r = pd.read_parquet(f"{sys.argv[1]}/e11b_oof_rows.parquet")
L = [c for c in r.columns if c.startswith("logp__")]
lab = [c[6:] for c in L]
Z = np.maximum(r[L].to_numpy(float), -12.0)
Z -= np.logaddexp.reduce(Z, 1, keepdims=True)
y = r.true_model.map({l: i for i, l in enumerate(lab)}).to_numpy()
prompt = r.prompt_id.astype(str).to_numpy()
K = len(lab)


def fit(Z, y, l2, T=1.0):
    """Offsets that minimise the class-balanced log loss of softmax(Z / T + b), with a ridge towards 0."""
    w = 1.0 / np.bincount(y, minlength=K)[y] / K

    def f(b):
        z = Z / T + b
        lp = z - np.logaddexp.reduce(z, 1, keepdims=True)
        p = np.exp(lp)
        g = (w[:, None] * p).sum(0) - np.bincount(y, weights=w, minlength=K)
        return -(w * lp[np.arange(len(y)), y]).sum() + l2 * (b ** 2).sum(), g + 2 * l2 * b

    return minimize(f, np.zeros(K), jac=True, method="L-BFGS-B").x


ba = lambda p, y: float(np.mean([(p[y == c] == c).mean() for c in range(K)]))
u = np.unique(prompt)
print("recall and predicted / true count per class (all regimes)")
p0 = Z.argmax(1)
for c in range(K):
    print(f"  {lab[c]:24s} recall {np.mean(p0[y == c] == c):.3f}   predicted / true {np.sum(p0 == c) / np.sum(y == c):.3f}")
print("\nbalanced accuracy without and with offsets fitted on other prompts, by regime (5 random prompt splits)")
for T in (1.0, 1.5, 2.0):
    for l2 in (0.0, 0.003, 0.03):
        gain = {k: [] for k in r.regime.unique()}
        B = []
        for s in range(5):
            f5 = dict(zip(np.random.default_rng(s).permutation(u), np.arange(len(u)) % 5))
            fold = np.array([f5[p] for p in prompt])
            pred = np.zeros(len(y), int)
            for f in range(5):
                a, b = fold != f, fold == f
                off = fit(Z[a], y[a], l2, T)
                B.append(off - off.mean())
                pred[b] = (Z[b] / T + off).argmax(1)
            for k in gain:
                m = (r.regime == k).to_numpy()
                gain[k].append(ba(pred[m], y[m]) - ba(p0[m], y[m]))
        print(f"T {T} l2 {l2:5.3f}: " + "  ".join(f"{k} {ba(p0[(r.regime == k).to_numpy()], y[(r.regime == k).to_numpy()]):.4f} {np.mean(v):+.4f}" for k, v in gain.items()))
print("\noffsets (T 1, l2 0):", {lab[i]: round(float(v), 2) for i, v in enumerate(fit(Z, y, 0.0) - fit(Z, y, 0.0).mean())})
