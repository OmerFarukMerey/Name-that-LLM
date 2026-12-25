"""exp134e: the model that turns topic-twin votes (kaggle/bicluster/twins.py) into one log-odds per author.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp134e_model.py table <scratch dir> [pool queries]
    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp134e_model.py fit <scratch dir>

table: index of the local pool, features of the fresh / stack / exam / official passages and of pool passages (their own prompt and
       their own source left out: a hidden passage never comes from a pool source).
fit:   a conditional logit (linear) and boosted trees under the same softmax loss, both fitted on pool passages only; judged alone and
       on top of the submissions' mix on the fresh rows whose prompt no pool source holds (coefficient cross-validated by prompt).
"""
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import twins

T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
lsm = lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True)


VIEWS = ("words1", "words13", "phrases23", "opening", "closing", "style", "syntax")          # chars35: 442 million entries for little


def table(S, n_pool):
    import exp134b_pairs as E

    pool, key, sets = E.load(S)
    labels = sorted(sets["official"].model.unique())
    ix = {l: i for i, l in enumerate(labels)}
    x = twins.Index.build(pd.DataFrame(dict(text=pool.text, model=pool.model, source=pool.source_dataset, key=key)), labels, VIEWS, log=say)

    def save(name, P, y, **more):
        v = {f"v_{k}": a.astype(np.float16) for k, a in P["views"].items()}
        np.savez(f"{S}/twin_pairs_{name}.npz", q=P["q"].astype(np.int32), rank=P["rank"].astype(np.int16), close=P["close"], label=P["label"].astype(np.int8), y=y, labels=np.array(labels), **v, **more)
        say(name, len(y), "passages,", len(P["q"]), "pairs")

    for name, d in sets.items():
        save(name, x.pairs(d.text), d.model.map(ix).to_numpy())
    own = np.random.default_rng(1).choice(len(pool), n_pool, replace=False)
    for k, a in enumerate(range(0, n_pool, 8000)):
        i = own[a:a + 8000]
        save(f"pool{k}", x.pairs(pool.text.iloc[i], home=x.group[i], source=x.source[i]), x.label[i].astype(int), group=x.group[i], source=x.source[i])


def read_pairs(path):
    z = np.load(path, allow_pickle=False)
    P = dict(q=z["q"].astype(np.int64), rank=z["rank"].astype(np.int64), close=z["close"], label=z["label"].astype(np.int64), views={k[2:]: z[k] for k in z.files if k.startswith("v_")})
    return P, z["y"], {k: z[k] for k in ("group", "source") if k in z.files}, z["labels"].astype(str).tolist()


def tables(S):
    """{set: (features, y)} and the pool's (features, y, prompt), feature names."""
    import glob

    out, parts, names = {}, [], None
    for s in ("official", "stack", "exam", "fresh"):
        P, y, _, labels = read_pairs(f"{S}/twin_pairs_{s}.npz")
        F, names = twins.features(P, len(y), labels)
        out[s] = (F.astype(np.float32), y)
    for f in sorted(glob.glob(f"{S}/twin_pairs_pool*.npz")):
        P, y, more, labels = read_pairs(f)
        parts.append((twins.features(P, len(y), labels)[0].astype(np.float32), y, more["group"]))
    return out, tuple(np.concatenate([p[i] for p in parts]) for i in range(3)), names


def balance(y):
    """Every author counts the same, as in the metric; the pool's own label mix must not become a prior."""
    c = np.bincount(y, minlength=18)
    return (len(y) / 18 / np.maximum(c, 1))[y]


def logit(F, y, lam=1e-3):
    n, k = np.arange(len(y)), F.shape[2]
    u = balance(y) / len(y)

    def f(t):
        z = F @ t[:k] + t[k:]
        P = np.exp(lsm(z))
        D = P.copy()
        D[n, y] -= 1
        D *= u[:, None]
        return -(u * np.log(P[n, y])).sum() + lam * (t[:k] ** 2).sum(), np.r_[np.einsum("nc,ncf->f", D, F) + 2 * lam * t[:k], D.sum(0)]

    t = minimize(f, np.zeros(k + 18), jac=True, method="L-BFGS-B", options=dict(maxiter=400)).x
    return t[:k], t[k:]


def boosted(F, y, valid, rounds=1500, **over):
    """LightGBM over (passage, model) rows with the softmax over a passage's 18 rows as the objective."""
    import lightgbm as lgb

    par = dict(dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=400, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=8, seed=0), **over)
    cols = F.shape[2]

    def rows(G):
        return np.concatenate([G.reshape(-1, cols), np.tile(np.arange(18), len(G))[:, None]], 1).astype(np.float32)

    def loss(pred, data):
        z = pred.reshape(-1, 18)
        P = np.exp(lsm(z))
        Y, u = data.get_label().reshape(-1, 18), weight[len(z)][:, None]
        return (u * (P - Y)).ravel(), np.maximum(2 * u * P * (1 - P), 1e-3).ravel()

    def nll(pred, data):
        z = lsm(pred.reshape(-1, 18))
        u = weight[len(z)]
        return "nll", float(-(u * (z * data.get_label().reshape(-1, 18)).sum(1)).sum() / u.sum()), False

    one = lambda v: np.eye(18)[v].ravel()
    assert (~valid).sum() != valid.sum()
    weight = {int((~valid).sum()): balance(y[~valid]), int(valid.sum()): balance(y[valid])}          # by the size of the set
    tr = lgb.Dataset(rows(F[~valid]), one(y[~valid]), categorical_feature=[cols], free_raw_data=False)
    va = lgb.Dataset(rows(F[valid]), one(y[valid]), reference=tr, categorical_feature=[cols], free_raw_data=False)
    log = {}
    m = lgb.train(dict(par, objective=loss), tr, rounds, valid_sets=[va], feval=nll, callbacks=[lgb.early_stopping(40, verbose=False), lgb.record_evaluation(log)])
    return m, (lambda G: m.predict(rows(G), num_iteration=m.best_iteration).reshape(-1, 18)), min(log["valid_0"]["nll"])


class Judge:
    """The gain over the submissions' mix on the fresh rows with a prompt that is in no source of the pool."""

    def __init__(self, S):
        import exp128_learned_stack as E

        r = E.load(S + "/fe_s3", S + "/re_mistral", S + "/qwen32_nf4")
        X, _, w0 = E.features(r)
        self.new = ~np.load(S + "/fresh_known.npy")
        self.base, self.y, prompt = lsm(np.tensordot(w0, X, 1))[self.new], r.y[self.new], np.asarray(r.prompt)[self.new]
        u = np.unique(prompt)
        f = {p: i % 5 for i, p in enumerate(np.random.default_rng(0).permutation(u))}
        self.fold = np.array([f[p] for p in prompt])
        self.cls = sorted(set(self.y))

    def ba(self, z):
        return float(np.mean([(z[self.y == c].argmax(1) == c).mean() for c in self.cls]))

    def nll(self, z):
        return -lsm(z)[np.arange(len(self.y)), self.y]

    def __call__(self, z):
        """z: log-odds for all fresh rows; the coefficient b comes from the other folds."""
        z = twins.centred(z[self.new])
        grid = np.arange(0, 2.01, 0.05)
        L = np.stack([self.nll(self.base + b * z) for b in grid])
        out = self.base.copy()
        for f in range(5):
            out[self.fold == f] += grid[L[:, self.fold != f].mean(1).argmin()] * z[self.fold == f]
        d = self.nll(out) - self.nll(self.base)
        return f"BA {self.ba(self.base):.4f} {self.ba(out) - self.ba(self.base):+.4f}, NLL {self.nll(self.base).mean():.4f} {d.mean():+.4f} (se {d.std() / np.sqrt(len(d)):.4f}), best b {grid[L.mean(1).argmin()]:.2f}"


def fit(S):
    sets, (F, y, g), names = tables(S)
    names = np.array(names)
    sd = F.std((0, 1)) + 1e-9
    j = Judge(S)
    say("pool passages", len(y), "features", len(names))

    def report(name, f):
        acc = []
        for s, (H, t) in sets.items():
            v = f(H)
            cls = sorted(set(t))
            p = np.array(cls)[v[:, cls].argmax(1)]
            acc.append(f"{s} {np.mean([(p[t == c] == c).mean() for c in cls]):.4f}")
        print(f"{name:46s} alone: {', '.join(acc)} | on the mix: {j(f(sets['fresh'][0]))}", flush=True)

    u = np.unique(g)
    valid = np.isin(g, np.random.default_rng(0).permutation(u)[: len(u) // 6])
    yv, uv = y[valid], balance(y[valid])
    nll = lambda z: float(-(uv * lsm(z)[np.arange(len(yv)), yv]).sum() / uv.sum())
    cols = np.flatnonzero(names != "closest")
    old = np.array([i for i in cols if names[i].split("/")[1] in ("all", "near", "mid")])
    res = {}
    for label, c in (("linear, the three first settings", old), ("linear, all", cols)):
        w, a = logit(F[~valid][:, :, c] / sd[c], y[~valid])
        res[label] = lambda H, w=w, c=c: H[:, :, c] / sd[c] @ w
        report(f"{label} (pool NLL {nll(res[label](F[valid]) + a):.4f})", res[label])
    for label, c, over in (("trees, the three first settings", np.r_[old, len(names) - 1], {}), ("trees, all", np.arange(len(names)), {}), ("trees, all, small steps", np.arange(len(names)), dict(learning_rate=0.03, num_leaves=63, min_data_in_leaf=800))):
        m, f, v = boosted(F[:, :, c], y, valid, **over)
        res[label] = lambda H, f=f, c=c: f(H[:, :, c])
        report(f"{label} (pool NLL {v:.4f}, {m.best_iteration} rounds)", res[label])
    imp = sorted(zip(m.feature_importance("gain"), list(names) + ["model"]), reverse=True)[:16]
    print("   gain", {str(n): int(g_) for g_, n in imp})
    report("linear + trees", lambda H: (twins.centred(res["linear, all"](H)) + twins.centred(res["trees, all"](H))) / 2)


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 48000)
    else:
        fit(sys.argv[2])
