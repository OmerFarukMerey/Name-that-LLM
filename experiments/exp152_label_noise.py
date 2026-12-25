"""exp152: mislabelled passages in the pool. Many sources used proxies or routers that may have served another model than the one asked.

The n-gram model (exp150) is cross-fitted over the pool by prompt (each part scored by a model that saw neither the passage nor its
prompt). A passage whose label's vendor gets almost no probability is suspect; so is a cell (source, label) whose passages are read as
another model far more often than the same label's elsewhere. Then the test: fit on the pool without the suspects, judge on the official,
stack and exam passages.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp152_label_noise.py <scratch dir> oof | drop
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import exp150_ngram_data as N
import ngram_model as M

HOW = dict(lam=0.5, share=0.3, lr=0.3, epochs=8)


def lsm(z):
    return z - np.logaddexp.reduce(z, 1, keepdims=True)


if __name__ == "__main__":
    M.guard()
    S, what = Path(sys.argv[1]) / "ngram", sys.argv[2]
    T0 = time.time()
    say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
    p = pd.read_parquet(S / "pool.parquet")
    sets = {n: pd.read_parquet(S / f"{n}.parquet") for n in ("official", "stack", "exam", "fresh")}
    labels = sorted(sets["official"].model.unique())
    L = {l: i for i, l in enumerate(labels)}
    fam = np.unique([l.split("-")[0] for l in labels], return_inverse=True)[1]
    code, names = pd.factorize(p.key)
    y = p.model.map(L).to_numpy()
    panel = np.zeros((len(names), 18), bool)
    panel[code, y] = True
    space = N.Space(["char", "word", "shape"], p.text.tolist(), dict(char=8), log=say)
    X = space(p.text.tolist(), space.most)
    XS = {n: space(d.text.tolist()) for n, d in sets.items()}
    q = {n: d.model.map(L).to_numpy() for n, d in sets.items()}
    ba = lambda y, z: float(np.mean([(z.argmax(1)[y == c] == c).mean() for c in np.unique(y)]))
    style = np.clip(np.exp(0.7 * p["style"].to_numpy(float)), 0.15, 5)

    def weights(r, w):
        return w / np.bincount(y[r], w[r], 18)[y] * len(r) / 18

    if what == "oof":
        K = 4
        fold = np.random.default_rng(0).permutation(len(names))[code] % K
        O = np.zeros((len(p), 18), np.float32)
        for f in range(K):
            r = np.flatnonzero(fold != f)
            W, b = M.fit(X, y, weights(r, np.ones(len(p))), panel, code, rows=r, **HOW)
            t = np.flatnonzero(fold == f)
            for i in range(0, len(t), 40000):
                j = t[i:i + 40000]
                ptr = np.concatenate([[0], np.cumsum(X[0][j + 1] - X[0][j])])
                at = np.concatenate([np.arange(X[0][k], X[0][k + 1]) for k in j])
                O[j] = lsm(M.predict(ptr, X[1][at], X[2][at], W, b).astype(float))
            say(f"fold {f}: accuracy {np.mean(O[t].argmax(1) == y[t]):.4f}, vendor {np.mean(fam[O[t].argmax(1)] == fam[y[t]]):.4f}")
        np.savez_compressed(S / "pool_oof.npz", lp=O.astype(np.float16), y=y, labels=np.array(labels))
    else:
        O = lsm(np.load(S / "pool_oof.npz")["lp"].astype(float))
        own = np.stack([np.logaddexp.reduce(O[:, fam == f], 1) for f in range(fam.max() + 1)], 1)[np.arange(len(y)), fam[y]]      # log-probability of the label's vendor
        inside = O[np.arange(len(y)), y] - own
        say("probability of the label's vendor below 0.5 / 0.1 / 0.02 / 0.005:", [round(float((own < np.log(t)).mean()), 4) for t in (0.5, 0.1, 0.02, 0.005)])
        d = pd.DataFrame(dict(source=p.source, model=p.model, bad=own < np.log(0.1), nll=-O[np.arange(len(y)), y], right=O.argmax(1) == y))
        g = d.groupby(["source", "model"]).agg(n=("bad", "size"), bad=("bad", "mean"), nll=("nll", "mean"), right=("right", "mean")).reset_index()
        g["usual"] = g.groupby("model").right.transform("median")
        print(g[g.n >= 100].sort_values("bad", ascending=False).head(25).round(3).to_string())
        runs = {"all": np.ones(len(y), bool), "all, again": np.ones(len(y), bool)}
        for t in (0.005, 0.02, 0.1, 0.3):
            runs[f"without vendor below {t}"] = own >= np.log(t)
        rng = np.random.default_rng(0)
        k = (own < np.log(0.1)).sum()
        runs["without as many at random (0.1)"] = ~np.isin(np.arange(len(y)), rng.choice(len(y), k, replace=False))
        runs["without the worst 5% inside the vendor"] = inside >= np.quantile(inside, 0.05)
        for title, use in runs.items():
            for s, w in (("", np.ones(len(y))), (", style 0.7", style)):
                r = np.flatnonzero(use)
                W, b = M.fit(X, y, weights(r, w), panel, code, rows=r, **HOW)
                z = {n: lsm(M.predict(*XS[n][:3], W, b).astype(float)) for n in sets}
                say(f"{title + s:46s} {len(r)} | " + " | ".join(f"{n} {ba(q[n], z[n]):.4f} {-z[n][np.arange(len(q[n])), q[n]].mean():.4f}" for n in sets))
