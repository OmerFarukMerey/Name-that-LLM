"""exp150: multinomial logistic regression on hashed n-gram views, fitted by lock-free parallel Adagrad (numba).

Every view is tf-idf (1 + log tf, idf from the pool, unit length per passage); the score is the sum over the views. Loss of a passage:
(1 - share) * softmax over the 18 models + share * softmax over the models that answered its prompt (exp147). L2 penalty lam per unit of
squared weight, spread over a column's passages, so that it does not depend on how often the column is touched.
"""
import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange


def prune(X, keep):
    """Columns renumbered to the kept ones (keep: bool per column)."""
    new = np.full(X.shape[1], -1, np.int32)
    new[keep] = np.arange(int(keep.sum()), dtype=np.int32)
    j = new[X.indices]
    ok = j >= 0
    ptr = np.concatenate([[0], np.cumsum(ok)])[X.indptr].astype(np.int64)
    return ptr, j[ok], X.data[ok], int(keep.sum())


@njit(parallel=True, cache=True)
def scale(ptr, idx, val, idf):
    for i in prange(len(ptr) - 1):
        s = 0.0
        for k in range(ptr[i], ptr[i + 1]):
            val[k] *= idf[idx[k]]
            s += val[k] * val[k]
        if s > 0:
            s = 1.0 / np.sqrt(s)
            for k in range(ptr[i], ptr[i + 1]):
                val[k] *= s


@njit(parallel=True, cache=True, fastmath=True)
def epoch(order, ptr, idx, val, W, H, b, y, u, panel, code, share, fam, inside, lr, decay, blocks):
    """One pass in the given order; W, H: [columns, 18] weights and squared-gradient sums. Returns the mean loss."""
    C = W.shape[1]
    n = len(order)
    loss = np.zeros(blocks)
    for t in prange(blocks):
        z, g, p = np.zeros(C, np.float32), np.zeros(C, np.float32), np.zeros(C, np.float32)
        for q in range(t, n, blocks):
            i = order[q]
            for c in range(C):
                z[c] = b[c]
            for k in range(ptr[i], ptr[i + 1]):
                w, v = W[idx[k]], val[k]
                for c in range(C):
                    z[c] += w[c] * v
            m = z.max()
            s = np.float32(0.0)
            for c in range(C):
                p[c] = np.exp(z[c] - m)
                s += p[c]
            for c in range(C):
                g[c] = (1 - share) * p[c] / s
            l = -(1 - share) * np.log(p[y[i]] / s + 1e-12)
            if share > 0:
                r = np.float32(0.0)
                for c in range(C):
                    if panel[code[i], c]:
                        r += p[c]
                for c in range(C):
                    if panel[code[i], c]:
                        g[c] += share * p[c] / r
                l -= share * np.log(p[y[i]] / r + 1e-12)
            if inside > 0:                                              # and the choice among the models of the author's vendor
                r = np.float32(0.0)
                for c in range(C):
                    if fam[c] == fam[y[i]]:
                        r += p[c]
                for c in range(C):
                    if fam[c] == fam[y[i]]:
                        g[c] += inside * p[c] / r
                g[y[i]] -= inside
                l -= inside * np.log(p[y[i]] / r + 1e-12)
            g[y[i]] -= 1.0
            loss[t] += u[i] * l
            for c in range(C):
                g[c] *= u[i]
                b[c] -= lr * 0.02 * g[c]
            for k in range(ptr[i], ptr[i + 1]):
                j, v = idx[k], val[k]
                w, h, d = W[j], H[j], decay[j]
                for c in range(C):
                    e = g[c] * v + d * w[c] * u[i]
                    h[c] += e * e
                    w[c] -= lr * e / np.sqrt(h[c] + 1e-8)
    return loss.sum() / n


@njit(parallel=True, cache=True, fastmath=True)
def predict(ptr, idx, val, W, b):
    n, C = len(ptr) - 1, W.shape[1]
    Z = np.zeros((n, C), np.float32)
    for i in prange(n):
        for c in range(C):
            Z[i, c] = b[c]
        for k in range(ptr[i], ptr[i + 1]):
            w, v = W[idx[k]], val[k]
            for c in range(C):
                Z[i, c] += w[c] * v
    return Z


def join(parts):
    """Views side by side: [(ptr, idx, val, columns)] -> one."""
    n = len(parts[0][0]) - 1
    count = sum(np.diff(p[0]) for p in parts)
    ptr = np.concatenate([[0], np.cumsum(count)]).astype(np.int64)
    idx, val = np.empty(ptr[-1], np.int32), np.empty(ptr[-1], np.float32)
    start, off = ptr[:-1].copy(), 0
    for q, j, v, F in parts:
        fill(start, q, j, v, off, idx, val)
        start += np.diff(q)
        off += F
    return ptr, idx, val, off


@njit(parallel=True, cache=True)
def fill(start, q, j, v, off, idx, val):
    for i in prange(len(q) - 1):
        k = start[i]
        for r in range(q[i], q[i + 1]):
            idx[k], val[k] = j[r] + off, v[r]
            k += 1


def fit(X, y, u, panel, code, lam=1.0, share=0.3, lr=0.05, epochs=6, seed=0, rows=None, log=None, tail=2, fam=None, inside=0.0):
    """X: (ptr, idx, val, columns). lam: penalty in units of one average passage. Returns W, b (the mean of the last `tail` passes)."""
    ptr, idx, val, F = X
    rows = np.arange(len(ptr) - 1) if rows is None else rows
    df = columns(np.asarray(rows, np.int64), ptr, idx, val, F)[0]
    decay = (lam / np.maximum(df, 1)).astype(np.float32)
    W, H, b = np.zeros((F, panel.shape[1]), np.float32), np.full((F, panel.shape[1]), 1e-6, np.float32), np.zeros(panel.shape[1], np.float32)
    rng, mean = np.random.default_rng(seed), None
    fam = np.arange(panel.shape[1]) if fam is None else np.asarray(fam)
    for e in range(epochs):
        step = lr * (1 - e / epochs) ** 1.0
        l = epoch(rng.permutation(rows), ptr, idx, val, W, H, b, y.astype(np.int32), u.astype(np.float32), panel, code.astype(np.int64), np.float32(share), fam.astype(np.int64), np.float32(inside), np.float32(step), decay, get_num_threads() * 4)
        if e >= epochs - tail:
            mean = (W / tail, b / tail) if mean is None else (mean[0] + W / tail, mean[1] + b / tail)
        if log:
            log(f"    pass {e + 1}: loss {l:.4f}")
    return mean


@njit(cache=True)
def columns(rows, ptr, idx, val, F):
    """Passages and sum of squared values per column over the given rows. (np.bincount would copy the billion indices to 64 bit.)"""
    n, s = np.zeros(F, np.int64), np.zeros(F, np.float64)
    for i in rows:
        for k in range(ptr[i], ptr[i + 1]):
            n[idx[k]] += 1
            s[idx[k]] += val[k] * val[k]
    return n, s


def guard(limit_gb=17.0):
    """Ends this process before the machine starts to swap (24 GB; other jobs run on it)."""
    import os
    import resource
    import threading
    import time

    def watch():
        while True:
            if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9 > limit_gb:         # bytes on macOS
                print(f"MEMORY GUARD: more than {limit_gb} GB in use, stopping", flush=True)
                os._exit(9)
            time.sleep(0.5)

    threading.Thread(target=watch, daemon=True).start()


@njit(parallel=True, cache=True)
def rescale(idx, val, ends, factor):
    """Multiplies the values of every view (columns below ends[v]) by its factor."""
    for k in prange(len(idx)):
        v = 0
        while idx[k] >= ends[v]:
            v += 1
        val[k] *= factor[v]
