"""exp134c: the topic-twin vote, variants and learned weights, from exp134b's pair table.

vote(view, top, power, shrink): for a passage, the similarity to each model's answers minus the prompt's mean, weighted by the
prompt's closeness ^ power, summed over the `top` closest prompts and divided by (weight + shrink). Learned: a conditional logit
over the 18 models on several votes, fitted on pool passages (their own prompt left out).
Judged alone on every set and on top of the submissions' mix on the fresh rows whose prompt is in no source of the pool (878 of
1,460: 250 of kirderf's 623 prompts are other people's, with answers in the pool), coefficient by prompt-grouped cross-validation.

    PYTHONPATH=src:experiments python experiments/exp134c_vote.py <scratch dir>
"""
import sys

import numpy as np
from scipy.optimize import minimize

import exp095_fresh_blend as B
import exp128_learned_stack as E

S = sys.argv[1]
lsm = lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True)


class Table:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.q, self.g, self.close, self.label = z["q"], z["g"].astype(np.int64), z["close"].astype(np.float64), z["label"].astype(np.int64)
        self.v = {k[2:]: z[k].astype(np.float32) for k in z.files if k.startswith("v_")}
        self.ratio = z["ratio"].astype(np.float32)
        self.y, self.set, self.labels = z["query_label"].astype(int), z["query_set"].astype(str), z["labels"].astype(str)
        self.n = len(self.y)
        self.k = self.q.astype(np.int64) * 80 + self.g
        self.cell = self.q.astype(np.int64) * 18 + self.label

    def vote(self, view, top=30, least=0.12, power=2.0, shrink=0.0, scaled=False, near=None):
        s = (self.v[view] if isinstance(view, str) else view).astype(np.float64)
        on = (self.g < top) & (self.close >= least)
        k, w = self.k[on], self.close[on] ** power
        s = s[on]
        if near is not None:                                # passages of a length unlike the query's count less
            w = w * np.exp(-np.abs(self.ratio[on]) * near)
        c = np.bincount(k, minlength=self.n * 80)
        m = np.bincount(k, s, minlength=self.n * 80) / np.maximum(c, 1)
        d = s - m[k]
        if scaled:
            sd = np.sqrt(np.bincount(k, d * d, minlength=self.n * 80) / np.maximum(c, 1))
            d = d / np.maximum(sd[k], 1e-3)
        a = np.bincount(self.cell[on], w * d, minlength=self.n * 18).reshape(-1, 18)
        b = np.bincount(self.cell[on], w, minlength=self.n * 18).reshape(-1, 18)
        return a / (b + shrink + 1e-9), b


def alone(T, z, name):
    out = []
    for s in ("official", "stack", "exam", "fresh", "pool"):
        i = np.flatnonzero(T.set == s)
        cls = sorted(set(T.y[i]))
        p = np.array(cls)[z[np.ix_(i, cls)].argmax(1)]
        out.append(np.mean([(p[T.y[i] == c] == c).mean() for c in cls]))
    return f"{name:44s}" + " ".join(f"{v:.4f}" for v in out)


def main():
    T = Table(S + "/exp134_pairs.npz")
    print("queries", {s: int((T.set == s).sum()) for s in sorted(set(T.set))}, "pairs", len(T.q))
    r = E.load(S + "/fe_s3", S + "/re_mistral", S + "/qwen32_nf4")
    X, _, w0 = E.features(r)
    base, y = lsm(np.tensordot(w0, X, 1)), r.y
    fresh = np.flatnonzero(T.set == "fresh")
    assert (T.y[fresh] == y).all() and list(T.labels) == list(r.labels)
    new = ~np.load(S + "/fresh_known.npy")                   # scratch clean_fresh.py
    base, y, fresh, prompt = base[new], y[new], fresh[new], np.asarray(r.prompt)[new]
    prompts = np.unique(prompt)
    fold = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(prompts))}
    fold = np.array([fold[p] for p in prompt])
    n = np.arange(len(y))
    nll = lambda z, i=slice(None): -lsm(z)[n, y][i].mean()
    cls = sorted(set(y))
    ba = lambda z: float(np.mean([(z[y == c].argmax(1) == c).mean() for c in cls]))
    grid = np.arange(0, 2.01, 0.05)

    def added(z, name):
        """The mix plus b * z, b by five-fold cross-validation on prompts; and the best b on all rows."""
        z = z[fresh]
        z = (z - z.mean(1, keepdims=True)) / z.std()
        L = np.stack([-lsm(base + b * z)[n, y] for b in grid])
        out = base.copy()
        for f in range(5):
            b = grid[L[:, fold != f].mean(1).argmin()]
            out[fold == f] += b * z[fold == f]
        b = grid[L.mean(1).argmin()]
        return f"{name:44s}| on the mix: BA {ba(out) - ba(base):+.4f}, NLL {nll(out) - nll(base):+.4f} (b {b:.2f}, NLL {nll(base + b * z) - nll(base):+.4f})"

    print(f"mix on the fresh rows: BA {ba(base):.4f}, NLL {nll(base):.4f}\n")
    print(" " * 44 + "official stack exam fresh pool (accuracy of the vote alone)")
    votes = {}
    for view in T.v:
        z, _ = T.vote(view)
        print(alone(T, z, view), added(z, "")[44:])
    print()
    for top, least, power, shrink, scaled in ((10, .12, 2, 0, False), (80, .08, 2, 0, False), (80, .08, 3, 0, False), (80, .08, 4, 0, False), (30, .12, 2, .05, False), (30, .12, 2, .2, False), (30, .12, 2, 1.0, False),
                                              (80, .08, 3, .1, False), (30, .12, 2, 0, True), (80, .08, 3, 0.1, True)):
        z, _ = T.vote("words13", top, least, power, shrink, scaled)
        print(alone(T, z, f"words13 top {top} least {least} ^{power} shrink {shrink}{' scaled' if scaled else ''}"), added(z, "")[44:])
    # learned on the pool passages
    F, names = [], []
    for view in T.v:
        for top, power, shrink, scaled in ((80, 3, 0.1, False), (10, 1, 0.3, True)):
            z, b = T.vote(view, top, 0.08, power, shrink, scaled)
            F.append(z), names.append(f"{view} {top}{'s' if scaled else ''}")
    F.append(np.log1p(b)), names.append("weight found")
    F = np.stack(F, 2)
    pool = np.flatnonzero(T.set == "pool")
    sd = F[pool].std((0, 1))
    F = F / sd
    yy = T.y[pool]

    def fit(cols, lam=1e-3):
        G = F[pool][:, :, cols]

        def f(t):
            z = G @ t[: len(cols)] + t[len(cols):]
            P = np.exp(lsm(z))
            i = np.arange(len(yy))
            loss = -np.log(P[i, yy]).mean() + lam * (t[: len(cols)] ** 2).sum()
            D = P.copy()
            D[i, yy] -= 1
            return loss, np.r_[np.einsum("nc,ncf->f", D, G) / len(yy) + 2 * lam * t[: len(cols)], D.mean(0)]

        t = minimize(f, np.zeros(len(cols) + 18), jac=True, method="L-BFGS-B", options=dict(maxiter=500)).x
        return t[: len(cols)], t[len(cols):], f(t)[0]

    print()
    sets = {"all views": list(range(F.shape[2])), "words13 only": [i for i, m in enumerate(names) if m.startswith("words13")] + [F.shape[2] - 1],
            "without style": [i for i, m in enumerate(names) if not m.startswith("style")]}
    keep = {}
    for name, cols in sets.items():
        w, a, loss = fit(cols)
        z = F[:, :, cols] @ w                                 # the class offsets belong to the pool's own label mix: left out
        print(alone(T, z, f"learned, {name} (NLL {loss:.3f})"), added(z, "")[44:])
        if name == "all views":
            print("   weights", {names[c]: round(float(x), 3) for c, x in zip(cols, w)})
        keep[name] = z
    np.savez_compressed(S + "/exp134_learned.npz", **{k.replace(" ", "_"): v.astype(np.float32) for k, v in keep.items()}, set=T.set, y=T.y)
    # where the gain is: by the closeness of the nearest prompt
    z = keep["all views"][fresh]
    z = (z - z.mean(1, keepdims=True)) / z.std()
    close = np.zeros(T.n)
    np.maximum.at(close, T.q, T.close)
    c = close[fresh]
    b = grid[np.argmin([nll(base + b * z) for b in grid])]
    for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, 1.01)):
        i = (c >= lo) & (c < hi)
        print(f"   closest prompt {lo:.1f}-{hi:.1f}: {i.sum()} rows, NLL {nll(base, i):.4f} -> {nll(base + b * z, i):.4f}, accuracy {(base[i].argmax(1) == y[i]).mean():.4f} -> {((base + b * z)[i].argmax(1) == y[i]).mean():.4f}")


if __name__ == "__main__":
    main()
