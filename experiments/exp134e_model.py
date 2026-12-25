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


def table(S, n_pool):
    import exp134b_pairs as E

    pool, key, sets = E.load(S)
    labels = sorted(sets["official"].model.unique())
    ix = {l: i for i, l in enumerate(labels)}
    x = twins.Index.build(pd.DataFrame(dict(text=pool.text, model=pool.model, source=pool.source_dataset, key=key)), labels, log=say)
    out = dict(labels=np.array(labels))
    for name, d in sets.items():
        P = x.pairs(d.text)
        F, names = twins.features(P, len(d))
        out[f"{name}__F"], out[f"{name}__y"] = F.astype(np.float32), d.model.map(ix).to_numpy()
        say(name, F.shape, "pairs", len(P["q"]))
    own = np.random.default_rng(1).choice(len(pool), n_pool, replace=False)
    parts = []
    for a in range(0, n_pool, 8000):
        i = own[a:a + 8000]
        P = x.pairs(pool.text.iloc[i], home=x.group[i], source=x.source[i])
        parts.append(twins.features(P, len(i))[0].astype(np.float32))
        say("pool passages", a + len(i))
        out.update(pool__F=np.concatenate(parts), pool__y=x.label[own[: a + len(i)]].astype(int), pool__group=x.group[own[: a + len(i)]], pool__source=x.source[own[: a + len(i)]], names=np.array(names))
        np.savez(S + "/exp134_features.npz", **out)


def logit(F, y, lam=1e-3, offset=True):
    n, k = np.arange(len(y)), F.shape[2]

    def f(t):
        z = F @ t[:k] + t[k:]
        P = np.exp(lsm(z))
        D = P.copy()
        D[n, y] -= 1
        g = np.r_[np.einsum("nc,ncf->f", D, F) / len(y) + 2 * lam * t[:k], D.mean(0) if offset else np.zeros(18)]
        return -np.log(P[n, y]).mean() + lam * (t[:k] ** 2).sum(), g

    t = minimize(f, np.zeros(k + 18), jac=True, method="L-BFGS-B", options=dict(maxiter=400)).x
    return t[:k], t[k:]


def boosted(F, y, valid, rounds=600, **over):
    """LightGBM over (passage, model) rows with the softmax over a passage's 18 rows as the objective."""
    import lightgbm as lgb

    par = dict(dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=400, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=8, seed=0), **over)
    cols = F.shape[2]

    def rows(G):
        return np.concatenate([G.reshape(-1, cols), np.tile(np.arange(18), len(G))[:, None]], 1).astype(np.float32)

    def loss(pred, data):
        z = pred.reshape(-1, 18)
        P = np.exp(lsm(z))
        Y = data.get_label().reshape(-1, 18)
        return (P - Y).ravel(), np.maximum(2 * P * (1 - P), 1e-3).ravel()

    def nll(pred, data):
        z = lsm(pred.reshape(-1, 18))
        return "nll", float(-(z * data.get_label().reshape(-1, 18)).sum(1).mean()), False

    one = lambda v: np.eye(18)[v].ravel()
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
    z = np.load(S + "/exp134_features.npz", allow_pickle=False)
    names, F, y, g = z["names"].astype(str), z["pool__F"], z["pool__y"], z["pool__group"]
    sd = F.std((0, 1)) + 1e-9
    j = Judge(S)
    sets = ("official", "stack", "exam", "fresh")
    G = {s: z[s + "__F"] for s in sets}

    def report(name, f):
        acc = []
        for s in sets:
            v, t = f(G[s]), z[s + "__y"]
            cls = sorted(set(t))
            p = np.array(cls)[v[:, cls].argmax(1)]
            acc.append(f"{s} {np.mean([(p[t == c] == c).mean() for c in cls]):.4f}")
        print(f"{name:42s} alone: {', '.join(acc)} | on the mix: {j(f(G['fresh']))}", flush=True)

    print("pool passages", len(y), "features", len(names))
    u = np.unique(g)
    valid = np.isin(g, np.random.default_rng(0).permutation(u)[: len(u) // 5])
    views = sorted({n.split("/")[0] for n in names if "/" in n})
    for label, cols in (("linear, all", [i for i, n in enumerate(names) if n != "closest"]), ("linear, words13 + phrases23", [i for i, n in enumerate(names) if n.split("/")[0] in ("words13", "phrases23", "found")]),
                        ("linear, no chars35 / style", [i for i, n in enumerate(names) if n.split("/")[0] not in ("chars35", "style", "closest")])):
        w, a = logit(F[~valid][:, :, cols] / sd[cols], y[~valid])
        v = -lsm(F[valid][:, :, cols] / sd[cols] @ w + a)[np.arange(valid.sum()), y[valid]].mean()
        report(f"{label} (pool NLL {v:.4f})", lambda H: H[:, :, cols] / sd[cols] @ w)
        if label == "linear, all":
            o = np.argsort(-np.abs(w))[:14]
            print("   largest weights", {names[cols[i]]: round(float(w[i]), 3) for i in o})
    m, f, v = boosted(F, y, valid)
    report(f"trees (pool NLL {v:.4f}, {m.best_iteration} rounds)", f)
    imp = sorted(zip(m.feature_importance("gain"), list(names) + ["model"]), reverse=True)[:14]
    print("   gain", {n: int(g_) for g_, n in imp})
    w, a = logit(F[~valid][:, :, :-1] / sd[:-1], y[~valid])
    report("linear + trees", lambda H: (H[:, :, :-1] / sd[:-1] @ w + twins.centred(f(H))) / 2)


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40000)
    else:
        fit(sys.argv[2])
