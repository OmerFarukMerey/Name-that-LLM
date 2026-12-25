"""exp150b: the n-gram model with official passages in the training, and what it adds to the mix.

Runs (each one fit on the whole pool, about a minute): the official passages of the other prompt folds join the pool with weight k;
`without`: source prefixes left out (kirderf's own passages when the judged rows are his). Predictions are written to
<scratch>/ngram/pred_<name>.npz (log-probabilities for official [out of fold], stack, exam, fresh).

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp150b_ngram_final.py <scratch dir> '<runs as json>'
Version 2 (exp150f): NGRAM_V2=1 adds the view of sentence openings (x 0.25) and gives the words 1.5 times the scale.
runs: {"name": {"official": 3.0, "folds": 5, "without": ["kirderf/"], "lam": .., "share": .., "style": .., "lr": .., "epochs": ..}, ...}
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import exp150_ngram_data as N
import ngram_model as M

LEAST = dict(char=8)
SCALE = dict(char=1.0, word=1.5, shape=1.0, open=0.25) if os.environ.get("NGRAM_V2") else dict(char=1.0, word=1.0, shape=1.0)


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


if __name__ == "__main__":
    M.guard()
    S, runs = Path(sys.argv[1]) / "ngram", json.loads(sys.argv[2])
    views = list(SCALE)
    T0 = time.time()
    say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
    p = pd.read_parquet(S / "pool.parquet")
    sets = {n: pd.read_parquet(S / f"{n}.parquet") for n in ("official", "stack", "exam", "fresh")}
    off = sets["official"]
    labels = sorted(off.model.unique())
    L = {l: i for i, l in enumerate(labels)}
    fam = np.array([l.split("-")[0] for l in labels])
    al = pd.concat([p[["text", "model", "key", "source", "style"]], pd.DataFrame(dict(text=off.text, model=off.model, key="T:" + off.prompt, source="official", style=0.0))], ignore_index=True)
    texts = al.text.tolist()
    space = N.Space(views, texts, LEAST, log=say)
    X = space(texts, space.most)
    code, names = pd.factorize(al.key)
    y = al.model.map(L).to_numpy()
    panel = np.zeros((len(names), 18), bool)
    panel[code, y] = True
    say(len(al), "passages, columns", X[3], "nonzeros", len(X[1]))
    XS = {n: space(d.text.tolist()) for n, d in sets.items()}
    ends = np.cumsum([int((m[0] >= 0).sum()) for m in space.maps])
    for A in [X] + list(XS.values()):
        M.rescale(A[1], A[2], ends, np.array([SCALE[v] for v in views], np.float32))
    q = {n: d.model.map(L).to_numpy() for n, d in sets.items()}
    ba = lambda y, z: float(np.mean([(z.argmax(1)[y == c] == c).mean() for c in np.unique(y)]))
    inner = {n: np.where(fam[v][:, None] == fam[None, :], 0.0, -1e9) for n, v in q.items()}
    ofold = pd.Series(off.prompt).map({k: i for i, k in enumerate(np.random.default_rng(0).permutation(off.prompt.unique()))}).to_numpy()
    for name, k in runs.items():
        k = dict(k)
        kw, K, out = k.pop("official", 0.0), k.pop("folds", 5), k.pop("without", [])
        w = np.clip(np.exp(k.pop("style", 0.0) * al["style"].to_numpy(float)), 0.15, 5)
        ispool = np.arange(len(al)) < len(p)
        use = ~al.source.str.startswith(tuple(out)).to_numpy() if out else np.ones(len(al), bool)
        w[~ispool] = kw
        Z = {n: np.zeros((len(d), 18)) for n, d in sets.items()}
        t = time.time()
        for f in range(K if kw > 0 else 1):
            rows = use.copy()
            rows[len(p):] = (ofold % K != f) if kw > 0 else False
            r = np.flatnonzero(rows)
            v = w / np.bincount(y[r], w[r], 18)[y] * len(r) / 18
            W, b = M.fit(X, y, v, panel, code, rows=r, **k)
            for n in sets:
                z = lsm(M.predict(*XS[n][:3], W, b).astype(float))
                if n == "official" and kw > 0:
                    Z[n][ofold % K == f] = z[ofold % K == f]
                else:
                    Z[n] += z / (K if kw > 0 else 1)
        line = [f"{n} {ba(q[n], z):.4f} (inside {ba(q[n], z + inner[n]):.4f}, NLL {-lsm(z)[np.arange(len(z)), q[n]].mean():.3f})" for n, z in Z.items()]
        say(f"{name:26s} {time.time() - t:4.0f} s | " + " | ".join(line))
        np.savez_compressed(S / f"pred_{name.replace(' ', '_')}.npz", labels=np.array(labels), **{n: z.astype(np.float32) for n, z in Z.items()}, **{n + "__id": sets[n].id.to_numpy(str) for n in sets})
