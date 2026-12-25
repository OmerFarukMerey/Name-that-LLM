"""exp130: what do independent public readers (ntl-newreaders: two Qwen3.8-27B adapters, three folds of a Qwen3-14B pair reader) add
to the submissions' mix on the 1,460 fresh rows (12 of 18 classes)?

Every mix is judged twice: deciding over all 18 classes, and inside the 12 classes that occur (exp128: a learned mix wins most of its
gain over 18 by avoiding the absent classes, which says nothing about the hidden test).
  fixed    the submissions' mix; the new reader joins the base blend's members (weight scan) or the readers' average
  learned  one weight per member, or per member and family, fitted by prompt-grouped cross-validation
  open     the new reader is read only where the mix so far stays below 0.8 (its cost on the hidden test falls to about a third)

    PYTHONPATH=src:experiments python experiments/exp130_new_readers.py <fe_s3> <re_mistral> <qwen32_nf4> <newreaders output dir>
"""
import sys

import numpy as np
from scipy.optimize import minimize

import exp095_fresh_blend as F
from exp128_learned_stack import FAM, features, load


def prep(X, labels, idx):
    """The members on the classes idx, centred, followed by one within-family copy of all members per family."""
    Z = X[:, :, idx]
    Z = Z - Z.mean(2, keepdims=True)
    fam = [FAM(labels[i]) for i in idx]
    parts = []
    for f in sorted(set(fam)):
        j = [k for k, v in enumerate(fam) if v == f]
        if len(j) > 1:
            P = np.zeros_like(Z)
            P[:, :, j] = Z[:, :, j] - Z[:, :, j].mean(2, keepdims=True)
            parts.append(P)
    return Z, np.concatenate([Z] + parts), len(parts)


def fit(x, y, start, size, lam, nonneg=0, weight=None):
    k, N = np.arange(len(y)), len(y)
    u = np.ones(N) if weight is None else weight / weight.mean()
    flat = np.ascontiguousarray(x).reshape(len(x), -1)          # one matrix product instead of a loop over the members
    truth = (x[:, k, y] * u).sum(1) / N

    def fun(w):
        P = np.exp(F.lsm((w @ flat).reshape(N, -1)))
        g = flat @ (u[:, None] * P).ravel() / N - truth
        return -(u * np.log(P[k, y])).mean() + lam * (((w - start) / size) ** 2).sum(), g + 2 * lam * (w - start) / size ** 2

    return minimize(fun, start, jac=True, method="L-BFGS-B", bounds=[(0, None)] * nonneg + [(None, None)] * (len(start) - nonneg)).x


def cross_fit(X, w0, labels, y, prompt, idx, family=True, reps=3, K=10, lam=1e-3):
    """Out-of-fold scores of the learned mix (list over repeats) on the classes idx."""
    Z, ZF, n = prep(X, labels, idx)
    pos = {c: i for i, c in enumerate(idx)}
    yy, M, ups, outs = np.array([pos[c] for c in y]), len(w0), np.unique(prompt), []
    for rep in range(reps):
        fold = dict(zip(ups, np.random.default_rng(rep).permutation(len(ups)) % K))
        k, s = np.array([fold[p] for p in prompt]), np.zeros((len(y), len(idx)))
        for f in range(K):
            a, b = k != f, k == f
            w = fit(Z[:, a], yy[a], w0, np.maximum(w0, 0.02), 1e-3, nonneg=M)
            if family:
                w = fit(ZF[:, a], yy[a], np.concatenate([w, np.zeros(M * n)]), np.concatenate([np.maximum(w, 0.02)] * (1 + n)), lam)
                s[b] = np.tensordot(w, ZF[:, b], 1)
            else:
                s[b] = np.tensordot(w, Z[:, b], 1)
        outs.append(s)
    return outs


class Judge:
    def __init__(self, r):
        self.r, self.y, self.n = r, r.y, np.arange(len(r.y))
        self.cls = np.array(r.cls)
        ups = np.unique(r.prompt)
        where = {p: np.flatnonzero(r.prompt == p) for p in ups}
        rng = np.random.default_rng(1)
        self.boots = [np.concatenate([where[p] for p in rng.choice(ups, len(ups))]) for _ in range(300)]

    def ba(self, pred, rows=None):
        y = self.y if rows is None else self.y[rows]
        p = pred if rows is None else pred[rows]
        return float(np.mean([(p[y == c] == c).mean() for c in self.cls if (y == c).any()]))

    def line(self, s18, ref18=None):
        """BA over 18 and inside the 12 classes present, NLL inside, and the bootstrap of the inside difference to ref."""
        a, ins = s18.argmax(1), self.cls[s18[:, self.cls].argmax(1)]
        lp = F.lsm(s18[:, self.cls])
        t = f"BA18 {self.ba(a):.4f}  BA12 {self.ba(ins):.4f}  NLL12 {-lp[self.n, np.searchsorted(self.cls, self.y)].mean():.4f}"
        if ref18 is not None:
            ref = self.cls[ref18[:, self.cls].argmax(1)]
            d = [self.ba(ins, b) - self.ba(ref, b) for b in self.boots]
            t += (f" | BA18 {self.ba(a) - self.ba(ref18.argmax(1)):+.4f}, BA12 {self.ba(ins) - self.ba(ref):+.4f} [{np.quantile(d, .05):+.4f}, {np.quantile(d, .95):+.4f}]"
                  f", fixed {int(((ins == self.y) & (ref != self.y)).sum())} broken {int(((ins != self.y) & (ref == self.y)).sum())}")
        return t


def main():
    d, dm, dq, dn = sys.argv[1:5]
    r = load(d, dm, dq)
    J = Judge(r)
    X, names, w0 = features(r)
    fixed = np.tensordot(w0, X, 1)
    rows = np.load(f"{dn}/rows.npz")
    n0, lab = int(rows["official"]), rows["labels"].astype(str).tolist()
    assert lab == r.labels and (rows["y"][n0:] == r.y).all()
    new = {}
    for name, path in ((k, f"r27/{k}.npz") for k in ("run6a_soup", "run6a_closest", "run6a", "e152")):
        try:
            z = np.load(f"{dn}/{path}")
        except FileNotFoundError:
            continue
        new[name] = F.lsm(z["logits"][n0:][:, [z["labels"].astype(str).tolist().index(l) for l in lab]].astype(np.float64))
    try:
        z = np.load(f"{dn}/pair.npz")
        at = [z["labels"].astype(str).tolist().index(l) for l in lab]
        folds = [k for k in z.files if k.startswith("fold")]
        for k in folds[:1]:
            new["pair_" + k] = F.lsm(z[k][n0:][:, at].astype(np.float64))
        new["pair_mean"] = F.lsm(sum(z[k][n0:][:, at].astype(np.float64) for k in folds) / len(folds))
    except FileNotFoundError:
        pass
    for a, b in (("run6a_soup", "e152"), ("run6a_soup", "pair_mean")):
        if a in new and b in new:
            new[a + "+" + b] = F.lsm((new[a] + new[b]) / 2)
    print("submissions' mix:", J.line(fixed))
    print("\nalone"), print(f"  {'r27 (in use)':22s}", J.line(r.lp["r27"]))
    for k, v in new.items():
        print(f"  {k:22s}", J.line(v))
    print("\njoined to the fixed mix with weight w of the whole (the rest scaled by 1 - w)")
    for k, v in new.items():
        for w in (0.05, 0.10, 0.15, 0.20, 0.30):
            print(f"  {k:22s} w {w:.2f}", J.line((1 - w) * fixed + w * v, fixed))
    p = np.exp(F.lsm(fixed / 1.15)).max(1)
    open_ = p < 0.8
    print(f"\nread only where the mix so far is below 0.8 ({open_.mean():.3f} of the passages), w 0.15")
    for k, v in new.items():
        print(f"  {k:22s}", J.line(np.where(open_[:, None], 0.85 * fixed + 0.15 * v, fixed), fixed))
    print("\nlearned weights (cross-fitted; three repeats, first shown), inside the 12 classes")
    ref = None
    for extra in [None] + list(new):
        X2, w2 = (X, w0) if extra is None else (np.concatenate([X, (new[extra] - new[extra].mean(1, keepdims=True))[None]]), np.append(w0, 0.06))
        for fam in (False, True):
            outs = cross_fit(X2, w2, r.labels, r.y, r.prompt, J.cls, family=fam)
            full = [np.full_like(fixed, -99.0) for _ in outs]
            for f, s in zip(full, outs):
                f[:, J.cls] = s
            if extra is None and fam:
                ref = full[0]
            print(f"  {'+ ' + extra if extra else 'members in use':18s} {'family' if fam else 'global'}: BA12 mean {np.mean([J.ba(J.cls[s.argmax(1)]) for s in outs]):.4f} |", J.line(full[0], fixed if ref is None else ref))


if __name__ == "__main__":
    main()
