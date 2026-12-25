"""exp150d: the final n-gram model for the submissions, and a check that ngram_own.py computes what was fitted.

Fitted on the whole pool with style power 0.35 plus all official passages (weight 3), the mean of several lock-free runs; columns with
little weight are left out, weights stored as float16. The stack passages stay out of the training.

    NGRAM_BITS=22 PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp150d_ngram_export.py <scratch dir> <runs> <columns to keep, millions>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import exp150_ngram_data as N
import ngram_model as M
import ngram_own as OWN
from exp150b_ngram_final import SCALE

if __name__ == "__main__":
    M.guard()
    S, runs, most = Path(sys.argv[1]) / "ngram", int(sys.argv[2]), float(sys.argv[3])
    T0 = time.time()
    say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
    p = pd.read_parquet(S / "pool.parquet")
    sets = {n: pd.read_parquet(S / f"{n}.parquet") for n in ("official", "stack", "exam", "fresh")}
    off = sets["official"]
    labels = sorted(off.model.unique())
    L = {l: i for i, l in enumerate(labels)}
    al = pd.concat([p[["text", "model", "key", "source", "style"]], pd.DataFrame(dict(text=off.text, model=off.model, key="T:" + off.prompt, source="official", style=0.0))], ignore_index=True)
    views = list(SCALE)
    space = N.Space(views, al.text.tolist(), dict(char=8), log=say)
    X = space(al.text.tolist(), space.most)
    ends = np.cumsum([int((m[0] >= 0).sum()) for m in space.maps])
    M.rescale(X[1], X[2], ends, np.array([SCALE[v] for v in views], np.float32))
    code, names = pd.factorize(al.key)
    y = al.model.map(L).to_numpy()
    panel = np.zeros((len(names), 18), bool)
    panel[code, y] = True
    w = np.clip(np.exp(0.35 * al["style"].to_numpy(float)), 0.15, 5)
    w[len(p):] = 3.0
    u = w / np.bincount(y, w, 18)[y] * len(y) / 18
    W, b = 0.0, 0.0
    for seed in range(runs):
        q = M.fit(X, y, u, panel, code, lam=0.5, share=0.3, lr=0.5 if len(views) > 3 else 0.3, epochs=8, seed=seed)
        W, b = W + q[0] / runs, b + q[1] / runs
        say("run", seed)
    ba = lambda y, z: float(np.mean([(z.argmax(1)[y == c] == c).mean() for c in np.unique(y)]))
    nll = lambda y, z: float(-(z - np.logaddexp.reduce(z, 1, keepdims=True))[np.arange(len(y)), y].mean())
    # columns by the size of their weights, centred over the classes, times how strongly they appear
    V = W - W.mean(1, keepdims=True)
    n, s = M.columns(np.arange(len(y)), *X[:3], len(W))
    size = np.sqrt((V ** 2).sum(1)) * np.sqrt(s / np.maximum(n, 1))
    del X
    cut = np.sort(size)[::-1][min(len(size) - 1, int(most * 1e6))]
    keep = size > cut
    out, back = dict(labels=np.array(labels), bits=N.BITS, views=np.array(views), b=(b - b.mean()).astype(np.float32)), {}
    for v, (new, idf) in zip(views, space.maps):
        used = np.flatnonzero(new >= 0)
        k = used[keep[new[used]]]
        out["cols_" + v], out["W_" + v] = k.astype(np.int32), (V[new[k]] * SCALE[v]).astype(np.float16)            # the scale goes into the weights
        out["idf_" + v] = np.where(new >= 0, idf, 0).astype(np.float16)
        say(v, len(k), "of", len(used), "columns kept")
    folder = S / ("model2" if len(views) > 3 else "model")
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / "ngram_own.npz", **out)
    say("written", round((folder / "ngram_own.npz").stat().st_size / 2 ** 20), "MB")
    m = OWN.Model(folder / "ngram_own.npz")
    assert m.labels == labels
    report = {}
    for n, d in sets.items():
        t = time.time()
        z, q = m(d.text.tolist()), d.model.map(L).to_numpy()
        A = space(d.text.tolist())
        M.rescale(A[1], A[2], ends, np.array([SCALE[v] for v in views], np.float32))
        full = M.predict(*A[:3], W, b).astype(float)
        report[n] = dict(ba=ba(q, z), nll=nll(q, z), ba_full=ba(q, full), nll_full=nll(q, full), same=float((z.argmax(1) == full.argmax(1)).mean()), seconds=time.time() - t)
        say(n, {k: round(v, 4) for k, v in report[n].items()})
    (folder / "report.json").write_text(json.dumps(report, indent=1))
