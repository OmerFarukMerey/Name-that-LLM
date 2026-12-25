"""exp128: would weights learned on fresh passages beat the published reader weights and the hand-set share?

On the 1,460 fresh rows (12 of 18 classes) with the lean base members and four readers. Prompt-grouped cross-validation, repeated;
every candidate is fitted on the training folds only and decides over all 18 classes.

  fixed        the submissions' mix: base blend, readers at share 0.7 with the published weights, centred head 0.15
  global       one non-negative weight per member (and per centred head), by likelihood, pulled towards the fixed mix
  family       global + per family of labels its own weights for the split inside the family, pulled towards the global ones
  full         multinomial regression on all members' log-probabilities, starting from the fixed mix (strong L2)

    PYTHONPATH=src:experiments python experiments/exp128_learned_stack.py <fe_s3 dir> <re_mistral dir> <qwen32 output dir>
"""
import sys

import numpy as np
from scipy.optimize import minimize

import exp095_fresh_blend as F

LEAN = ("ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean")
W0 = {"bicl_phi4": 0.14982, "bicl_q14": 0.12258, "bicl_mistral": 0.2987, "bicl_qwen32": 0.30}
FAM = lambda l: l.split("-")[0]


def load(d, dm, dq):
    r = F.Run(d)
    for name, path in (("bicl_mistral", f"{dm}/bicl_mistral.npz"), ("bicl_qwen32", f"{dq}/bicl_qwen32.npz")):
        z = np.load(path, allow_pickle=False)
        r.bicl[name] = (z["plain"].astype(np.float64), z["cent"].astype(np.float64), z["multi"])
    return r


def features(r, readers=tuple(W0), twin=0.15):
    """[members, rows, 18] log-probabilities, the member names and the weights of the submissions' mix."""
    X, names, w = [], [], []
    base = {k: v for k, v in r.lp.items() if not any(k == d or k.startswith(d + "_") for d in LEAN)}
    act = sum(abs(v).max() > 0 for v in base.values())
    for k, v in base.items():
        X.append(v - v.mean(1, keepdims=True)), names.append(k), w.append(0.3 / act)
    tot = sum(W0[n] for n in readers)
    T = dict({k: v[1] for k, v in F.BICL_W.items()}, bicl_qwen32=0.98)
    for n in readers:
        plain, cent, multi = r.bicl[n]
        a, b = F.lsm(plain / T[n]), np.where(multi[:, None], F.lsm(cent / T[n]), 0.0)
        X.append(a - a.mean(1, keepdims=True)), names.append(n), w.append(0.7 * W0[n] / tot)
        X.append(b - b.mean(1, keepdims=True)), names.append(n + "_cent"), w.append(0.7 * twin * W0[n] / tot)
    return np.stack(X), names, np.array(w)


def fit_global(X, y, w0, lam):
    """min NLL + lam * sum ((w - w0) / s)^2, w >= 0, s = the size of the start weight (at least 0.02)."""
    n, s = np.arange(len(y)), np.maximum(np.abs(w0), 0.02)

    def f(w):
        P = np.exp(F.lsm(np.tensordot(w, X, 1)))
        nll = -np.log(P[n, y]).mean()
        g = np.array([((P * x).sum(1) - x[n, y]).mean() for x in X])
        return nll + lam * (((w - w0) / s) ** 2).sum(), g + 2 * lam * (w - w0) / s ** 2

    return minimize(f, w0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(w0)).x


def family_terms(X, labels):
    """X split into its between-family part and one within-family part per family."""
    fams = sorted({FAM(l) for l in labels})
    parts = []
    for f in fams:
        idx = [i for i, l in enumerate(labels) if FAM(l) == f]
        if len(idx) < 2:
            continue
        Z = np.zeros_like(X)
        Z[:, :, idx] = X[:, :, idx] - X[:, :, idx].mean(2, keepdims=True)
        parts.append((f, Z))
    return parts


def main():
    r = load(*sys.argv[1:4])
    X, names, w0 = features(r)
    y, prompt = r.y, r.prompt
    print("members", dict(zip(names, w0.round(4))))
    M = len(names)
    fixed = np.tensordot(w0, X, 1)
    n = np.arange(len(y))
    nll = lambda s: float(-F.lsm(s)[n, y].mean())
    print(f"fixed: BA {r.ba(fixed):.4f} NLL {nll(fixed):.4f}")
    parts = family_terms(X, r.labels)
    XF = np.concatenate([X] + [p for _, p in parts])                          # additive corrections inside each family
    w0F = np.concatenate([w0] + [np.zeros(M) for _ in parts])
    C = X.transpose(1, 0, 2).reshape(len(y), -1)                              # rows x (members * 18)
    ups = np.unique(prompt)
    res = {}
    for rep in range(5):
        fold = dict(zip(ups, np.random.default_rng(rep).permutation(len(ups)) % 10))
        k = np.array([fold[p] for p in prompt])
        out = {}
        for f in range(10):
            a, b = np.flatnonzero(k != f), np.flatnonzero(k == f)
            for lam in (1e-4, 1e-3, 1e-2):
                w = fit_global(X[:, a], y[a], w0, lam)
                out.setdefault(f"global {lam:g}", np.zeros_like(fixed))[b] = np.tensordot(w, X[:, b], 1)
            wg = fit_global(X[:, a], y[a], w0, 1e-3)
            for lam in (1e-3, 1e-2, 1e-1):
                s = np.concatenate([np.maximum(wg, 0.02)] + [np.maximum(wg, 0.02)] * len(parts))
                n_a = np.arange(len(a))
                x_a, start = XF[:, a], np.concatenate([wg, np.zeros(M * len(parts))])

                def fun(w):
                    P = np.exp(F.lsm(np.tensordot(w, x_a, 1)))
                    g = np.array([((P * x).sum(1) - x[n_a, y[a]]).mean() for x in x_a])
                    return -np.log(P[n_a, y[a]]).mean() + lam * (((w - start) / s) ** 2).sum(), g + 2 * lam * (w - start) / s ** 2

                w = minimize(fun, start, jac=True, method="L-BFGS-B").x
                out.setdefault(f"family {lam:g}", np.zeros_like(fixed))[b] = np.tensordot(w, XF[:, b], 1)
        for key, s in out.items():
            res.setdefault(key, []).append((r.ba(s), nll(s), s))
    boots = [np.concatenate([np.flatnonzero(prompt == p) for p in np.random.default_rng(100 + i).choice(ups, len(ups))]) for i in range(200)]
    ba_rows = lambda pred, i: np.mean([(pred[i][y[i] == c] == c).mean() for c in r.cls if (y[i] == c).any()])
    for key, v in res.items():
        d = [ba_rows(v[0][2].argmax(1), i) - ba_rows(fixed.argmax(1), i) for i in boots]
        print(f"{key:14s} BA {np.mean([a for a, _, _ in v]):.4f} (repeats {min(a for a, _, _ in v):.4f}-{max(a for a, _, _ in v):.4f}) "
              f"NLL {np.mean([b for _, b, _ in v]):.4f} | minus fixed {np.mean([a for a, _, _ in v]) - r.ba(fixed):+.4f} [{np.quantile(d, .05):+.4f}, {np.quantile(d, .95):+.4f}]")
    w = fit_global(X, y, w0, 1e-3)
    print("weights fitted on all rows (lam 1e-3):", {a: (round(b, 3), round(c, 3)) for a, b, c in zip(names, w0, w)})


if __name__ == "__main__":
    main()
