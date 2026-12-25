"""exp151: does drawing the pool by its official style still help when the budget is large? The TPU trainer's sampling, replayed with the
n-gram model (exp150) as a stand-in for a reader.

exp133 found +0.017 on the official passages for style-weighted draws of 3,000 passages per label; the TPU sessions read far more. Here
whole prompts are drawn with a chance that follows their passages' mean worth (style likeness ^ power, clipped as in tpu_run.py), the
rest of the worth goes into the loss, and the draw is scaled to a budget of B passages. No official text is in the training.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp151_style_budget.py <scratch dir> <budgets> <powers> <seeds>
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import exp150_ngram_data as N
import ngram_model as M

if __name__ == "__main__":
    M.guard()
    S = Path(sys.argv[1]) / "ngram"
    budgets, powers, seeds = ([float(v) for v in a.split(",")] for a in sys.argv[2:5])
    T0 = time.time()
    say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
    p = pd.read_parquet(S / "pool.parquet")
    p = p[~p.source.str.startswith("coltondowning/")].reset_index(drop=True)
    sets = {n: pd.read_parquet(S / f"{n}.parquet") for n in ("official", "stack", "exam", "fresh")}
    labels = sorted(sets["official"].model.unique())
    L = {l: i for i, l in enumerate(labels)}
    fam = np.array([l.split("-")[0] for l in labels])
    code, names = pd.factorize(p.key)
    y, s = p.model.map(L).to_numpy(), p["style"].to_numpy(float)
    panel = np.zeros((len(names), 18), bool)
    panel[code, y] = True
    space = N.Space(["char", "word", "shape"], p.text.tolist(), dict(char=8), log=say)
    X = space(p.text.tolist(), space.most)
    XS = {n: space(d.text.tolist()) for n, d in sets.items()}
    q = {n: d.model.map(L).to_numpy() for n, d in sets.items()}
    ba = lambda y, z: float(np.mean([(z.argmax(1)[y == c] == c).mean() for c in np.unique(y)]))
    nll = lambda y, z: float(-(z - np.logaddexp.reduce(z, 1, keepdims=True))[np.arange(len(y)), y].mean())
    n_c = np.bincount(y, minlength=18)
    base = np.clip(n_c.mean() / n_c, 0.5, 3.0)[y]
    rows = []
    for B in budgets:
        for power in powers:
            v = pd.Series(np.exp(np.clip(power * s, -8, 8)))
            worth = np.clip((v / v.groupby(y).transform("mean")).to_numpy(), 0.15, 5.0)
            mean = pd.Series(worth).groupby(code).transform("mean").to_numpy()
            lo, hi = 0.0, 1e3
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if np.clip(mid * mean, 0, 1).sum() < B else (lo, mid)
            keep = np.clip(hi * mean, 0.02, 1.0)
            for seed in seeds:
                draw = np.random.default_rng(int(seed)).random(len(names)) < pd.Series(keep).groupby(code).first().to_numpy()
                r = np.flatnonzero(draw[code])
                u = base * np.clip(np.minimum(hi * worth, 1e9) / keep, 0.25, 4.0) if power else base.copy()
                u = u / u[r].mean()
                W, b = M.fit(X, y, u, panel, code, rows=r, lam=0.5, share=0.3, lr=0.3, epochs=8, seed=int(seed))
                z = {n: M.predict(*XS[n][:3], W, b).astype(float) for n in sets}
                rows.append(dict(B=B, power=power, seed=seed, n=len(r), prompts=int(draw.sum()), **{n: ba(q[n], z[n]) for n in sets}, **{n + "_nll": nll(q[n], z[n]) for n in sets}))
                say(" ".join(f"{k} {v:.4f}" if isinstance(v, float) and k not in ("B", "power", "seed") else f"{k} {v:g}" for k, v in rows[-1].items()))
    d = pd.DataFrame(rows)
    d.to_csv(S / "exp151.csv", index=False)
    print(d.groupby(["B", "power"])[["n", "official", "official_nll", "stack", "stack_nll", "exam", "fresh"]].mean().round(4).to_string())
