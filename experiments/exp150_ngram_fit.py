"""exp150: how good does an n-gram model get on the whole pool? Fitted on pool passages only, judged on official, stack, exam, fresh.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp150_ngram_fit.py <scratch dir> <views, comma> <share of the pool's prompts> <runs as json>
runs: {"name": {"lam": 1, "share": 0.3, "style": 0.7, "lr": 0.05, "epochs": 6}, ...}
"""
import json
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
    views, part, runs = sys.argv[2].split(","), float(sys.argv[3]), json.loads(sys.argv[4])
    T0 = time.time()
    say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
    p = pd.read_parquet(S / "pool.parquet")
    sets = {n: pd.read_parquet(S / f"{n}.parquet") for n in ("official", "stack", "exam", "fresh")}
    labels = sorted(sets["official"].model.unique())
    L = {l: i for i, l in enumerate(labels)}
    code, names = pd.factorize(p.key)
    if part < 1:
        pick = np.isin(code, np.random.default_rng(0).permutation(len(names))[: int(part * len(names))])
        p = p[pick].reset_index(drop=True)
        code, names = pd.factorize(p.key)
    y = p.model.map(L).to_numpy()
    panel = np.zeros((len(names), 18), bool)
    panel[code, y] = True
    fam = np.array([l.split("-")[0] for l in labels])
    space = N.Space(views, p.text.tolist(), dict(char=8), log=say)
    X = space(p.text.tolist(), space.most)
    XS = {n: space(d.text.tolist()) for n, d in sets.items()}
    say(len(p), "passages,", len(names), "prompts, columns", X[3], "nonzeros", len(X[1]))
    say_ba = lambda y, z: float(np.mean([(z.argmax(1)[y == c] == c).mean() for c in np.unique(y)]))
    for name, k in runs.items():
        k = dict(k)
        w = np.clip(np.exp(k.pop("style", 0.0) * p["style"].to_numpy(float)), 0.15, 5)
        u = w / np.bincount(y, w, 18)[y] * len(y) / 18
        t = time.time()
        W, b = M.fit(X, y, u, panel, code, fam=np.unique(fam, return_inverse=True)[1], **k)
        out = []
        for n, d in sets.items():
            Z, q = M.predict(*XS[n][:3], W, b), d.model.map(L).to_numpy()
            inner = np.where(fam[q][:, None] == fam[None, :], 0.0, -1e9)
            lp = Z - Z.max(1, keepdims=True)
            lp -= np.log(np.exp(lp).sum(1, keepdims=True))
            out.append(f"{n} {say_ba(q, Z):.4f} (inside {say_ba(q, Z + inner):.4f}, NLL {-lp[np.arange(len(q)), q].mean():.3f})")
        say(f"{name:28s} {time.time() - t:4.0f} s | " + " | ".join(out))
