"""exp140: a classifier of its own for every passage, fitted on the labelled answers to the prompts on its subject.

exp134's votes are mean similarities, i.e. a nearest-centroid rule. Here the answers to a passage's closest prompts are the training set
of a small ridge classifier (kernel form; every answer minus its prompt's mean, weighted by the prompt's closeness), which discounts
wording that many answers share and wording that one author repeats.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp140_local_ridge.py index <scratch dir>        builds and stores the local index
    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp140_local_ridge.py try <scratch dir> [passages]
try: pool passages (own prompt and source left out): the choice inside the true author's family by one view's votes and by the ridge.
"""
import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd

import twins
import twins_fit as T

VIEWS = ("words1", "words13", "phrases23", "style")
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def ridge(K, k, y, g, w, lams, classes=18):
    """K (m, m), k (m,): kernel among the answers and with the passage; y, g: author and prompt of every answer; w: weight of every
    answer. -> [len(lams), classes]: the passage's scores."""
    n = np.bincount(g)
    M = np.zeros((len(n), len(g)))
    M[g, np.arange(len(g))] = 1.0 / n[g]                                    # the prompts' means
    K = K - (M @ K)[g]
    K = K - (K @ M.T)[:, g]
    k = k - (M @ k)[g]
    Y = np.zeros((len(y), classes))
    Y[np.arange(len(y)), y] = 1.0
    Y = Y - (M @ Y)[g]
    s = np.sqrt(w)                                                          # weighted ridge in symmetric form
    e, V = np.linalg.eigh(s[:, None] * K * s[None, :])
    a, b = V.T @ (s[:, None] * Y), (k * s) @ V
    return np.stack([(b / (np.maximum(e, 0) + lam)) @ a for lam in lams])


INDEX, PAIRS, QUERY, STARTS, ARGS = None, None, None, None, None


def one(i):
    top, power, lams, views = ARGS
    a, b = STARTS[i], STARTS[i + 1]
    r = PAIRS["rank"][a:b]
    on = np.flatnonzero(r < top) + a
    out = np.zeros((len(views), len(lams), 18))
    if len(on) < 4:
        return out
    row, y = PAIRS["row"][on], PAIRS["label"][on]
    g, w = np.unique(PAIRS["rank"][on], return_inverse=True)[1], PAIRS["close"][on].astype(float) ** power
    for v, name in enumerate(views):
        A = INDEX.mat[name][row]
        K, k = (A @ A.T).toarray().astype(float), np.asarray((A @ QUERY[name][i].T).todense()).ravel().astype(float)
        out[v] = ridge(K, k, y, g, w, lams)
    return out


def scores(index, texts, P, top=40, power=1.0, lams=(0.1, 0.3, 1.0), views=VIEWS, workers=8):
    """[passages, views, lams, 18]"""
    global INDEX, PAIRS, QUERY, STARTS, ARGS
    n = len(texts)
    o = np.argsort(P["q"], kind="stable")
    PAIRS = {k: P[k][o] for k in ("row", "rank", "label", "close")}
    STARTS = np.searchsorted(P["q"][o], np.arange(n + 1))
    t = pd.Series(list(texts)).astype(str)
    QUERY = {v: index.vec[v].transform(t.map(twins.VIEWS[v][0])).tocsr() for v in views}
    INDEX, ARGS = index, (top, power, lams, views)
    if workers <= 1:
        return np.stack([one(i) for i in range(n)])
    with mp.get_context("fork").Pool(workers) as pool:
        return np.stack(pool.map(one, range(n), chunksize=20))


def main():
    S = sys.argv[2]
    folder = S + "/localindex"
    if sys.argv[1] == "index":
        import exp134b_pairs as E

        pool, key, sets = E.load(S)
        labels = sorted(sets["official"].model.unique())
        x = twins.Index.build(pd.DataFrame(dict(text=pool.text, model=pool.model, source=pool.source_dataset, key=key)), labels, VIEWS, log=say)
        x.save(folder)
        pool[["text", "model", "source_dataset"]].assign(key=key).to_parquet(folder + "/passages.parquet", index=False)
        say("saved", {f: round(os.path.getsize(f"{folder}/{f}") / 2**20) for f in sorted(os.listdir(folder))})
        return
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    x = twins.Index.load(folder)
    p = pd.read_parquet(folder + "/passages.parquet")
    fam = twins.families(x.labels)
    three = np.isin(x.group, np.flatnonzero(pd.Series(x.label).groupby(x.group).nunique() >= 3))
    own = np.random.default_rng(7).choice(np.flatnonzero(three), n, replace=False)
    y, texts = x.label[own].astype(int), p.text.iloc[own]
    P = x.pairs(texts, home=x.group[own], source=x.source[own])
    say(n, "passages,", len(P["q"]), "pairs; answers per passage", round(len(P["q"]) / n))
    F, names = twins.features(P, n, x.labels)
    off, w = T.shut(fam)[y], T.balance(y)

    def judge(name, z):
        ts = np.geomspace(0.05, 60, 60) / (T.inside(z, fam).std() + 1e-12)
        L = [T.nll(z * t, y, fam) for t in ts]
        acc = np.average((T.inside(z, fam) + off).argmax(1) == y, weights=w)
        print(f"   {name:44s} NLL {min(L):.4f}  accuracy {acc:.4f}", flush=True)
        return z * ts[int(np.argmin(L))]

    print("chance inside the family: NLL", round(T.nll(np.zeros((n, 18)), y, fam), 4))
    for v in VIEWS:
        for s in ("all", "mid", "near", "all_family"):
            judge(f"votes {v}/{s}", F[:, :, names.index(f"{v}/{s}")])
    for top, power in ((20, 1.0), (40, 1.0), (60, 1.0), (60, 2.0)):
        t = time.time()
        lams = (0.03, 0.1, 0.3, 1.0)
        R = scores(x, texts, P, top, power, lams)
        say(f"ridge: {top} prompts, closeness^{power:g}, {time.time() - t:.0f} s")
        for v, name in enumerate(VIEWS):
            for l, lam in enumerate(lams):
                judge(f"ridge {name} lam {lam:g}", R[:, v, l])
        best = [judge(f"ridge, {len(VIEWS)} views summed, lam {lam:g}", sum(R[:, v, l] / R[:, v, l].std() for v in range(len(VIEWS)))) for l, lam in enumerate(lams)]


if __name__ == "__main__":
    main()
