"""exp140: a classifier of its own for every passage, a ridge fitted on the labelled answers to the prompts on its subject (twins.py's
index), beside the votes. Kernel form; every answer minus its prompt's mean, weighted by the prompt's closeness."""
import multiprocessing as mp

import numpy as np
import pandas as pd

import twins

VIEWS = ("words1", "words13", "phrases23", "style")
LAM = 0.03
# the spread of the scores on the official passages (120 closest prompts): brings the four views to one scale
SPREAD = (0.15117, 0.07449, 0.03444, 0.17663)
JOB = {}


def ridge(K, k, y, g, w, lam=LAM, classes=18):
    from scipy.linalg import cho_factor, cho_solve

    n = np.bincount(g)
    M = np.zeros((len(n), len(g)))
    M[g, np.arange(len(g))] = 1.0 / n[g]                                    # the prompts' means
    K = K - (M @ K)[g]
    K = K - (K @ M.T)[:, g]
    k = k - (M @ k)[g]
    Y = np.zeros((len(y), classes))
    Y[np.arange(len(y)), y] = 1.0
    Y = Y - (M @ Y)[g]
    s = np.sqrt(w)
    B = s[:, None] * K * s[None, :]
    B[np.diag_indices_from(B)] += lam
    return (k * s) @ cho_solve(cho_factor(B, lower=True, overwrite_a=True, check_finite=False), s[:, None] * Y, check_finite=False)


def _one(i):
    a, b = JOB["at"][i], JOB["at"][i + 1]
    out = np.zeros((len(VIEWS), 18), np.float32)
    if b - a < 4:
        return out
    row, y, w = JOB["row"][a:b], JOB["label"][a:b], JOB["close"][a:b].astype(float)
    g = np.unique(JOB["rank"][a:b], return_inverse=True)[1]
    for v, name in enumerate(VIEWS):
        A = JOB["index"].mat[name][row]
        out[v] = ridge((A @ A.T).toarray().astype(float), np.asarray((A @ JOB["query"][name][i].T).todense()).ravel().astype(float), y, g, w)
    return out


def _quiet():
    try:
        from threadpoolctl import threadpool_limits

        JOB["limit"] = threadpool_limits(1)                                 # one thread per process
    except Exception:  # noqa: BLE001
        pass


def scores(index, texts, top=120, least=0.03, workers=4, log=print, **who):
    """[passages, 18]: the mean over the views, each in units of its usual spread. who: home / source as in Index.pairs."""
    mat, index.mat = index.mat, {}
    try:
        P = index.pairs(texts, top=top, least=least, **who)
    finally:
        index.mat = mat
    o = np.argsort(P["q"], kind="stable")
    t = pd.Series(list(texts)).astype(str)
    JOB.update({k: P[k][o] for k in ("row", "rank", "label", "close")}, at=np.searchsorted(P["q"][o], np.arange(len(t) + 1)), index=index,
               query={v: index.vec[v].transform(t.map(twins.VIEWS[v][0])).tocsr() for v in VIEWS})
    log(f"ridge: {len(o) / max(1, len(t)):.0f} answers per passage, {workers} processes")
    if workers <= 1:
        R = np.stack([_one(i) for i in range(len(t))])
    else:
        with mp.get_context("fork").Pool(workers, initializer=_quiet) as pool:
            R = np.stack(list(pool.imap(_one, range(len(t)), chunksize=16)))
    JOB.clear()
    return (R / np.array(SPREAD)[None, :, None]).mean(1).astype(np.float64)
