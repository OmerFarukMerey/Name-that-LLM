"""The models behind the topic-twin votes (exp134e, exp134i): a conditional logit and boosted trees with a softmax over the models of a
passage, either over all 18 or, with `fam`, over the true author's family only."""
import numpy as np
from scipy.optimize import minimize


def lsm(z):
    return z - np.logaddexp.reduce(z, 1, keepdims=True)


def balance(y):
    """Every author counts the same, as in the metric; the pool's own label mix must not become a prior."""
    c = np.bincount(y, minlength=18)
    return (len(y) / 18 / np.maximum(c, 1))[y]


def shut(fam):
    """[author, model]: 0 inside the author's family, -1e9 outside; without families nothing is shut out."""
    return np.zeros((18, 18)) if fam is None else np.where(fam[:, None] == fam[None, :], 0.0, -1e9)


def inside(z, fam):
    """Centred inside every family."""
    out = np.zeros_like(z)
    for k in np.unique(fam):
        out[:, fam == k] = z[:, fam == k] - z[:, fam == k].mean(1, keepdims=True)
    return out


def between(z, fam):
    """What is left of the votes, centred, when the choice inside the families is taken out."""
    return z - inside(z, fam) - z.mean(1, keepdims=True)


def nll(z, y, fam=None):
    w = balance(y)
    return float(-(w * lsm(z + shut(fam)[y])[np.arange(len(y)), y]).sum() / w.sum())


def logit(F, y, lam=1e-3, fam=None, rounds=400):
    n, k, off = np.arange(len(y)), F.shape[2], shut(fam)[y]
    u = balance(y) / len(y)

    def f(t):
        P = np.exp(lsm(F @ t[:k] + t[k:] + off))
        D = P.copy()
        D[n, y] -= 1
        D *= u[:, None]
        return -(u * np.log(P[n, y])).sum() + lam * (t[:k] ** 2).sum(), np.r_[np.einsum("nc,ncf->f", D, F) + 2 * lam * t[:k], D.sum(0)]

    t = minimize(f, np.zeros(k + 18), jac=True, method="L-BFGS-B", options=dict(maxiter=rounds)).x
    return t[:k], t[k:]


def rows(F):
    """One row per passage and model, the model's number as the last column."""
    return np.concatenate([F.reshape(-1, F.shape[2]), np.tile(np.arange(18), len(F))[:, None]], 1).astype(np.float32)


def boosted(F, y, valid, fam=None, rounds=2500, log=None, **over):
    import lightgbm as lgb

    par = dict(dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=400, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=8, seed=0), **over)
    off, cat = shut(fam), [F.shape[2]]
    assert (~valid).sum() != valid.sum()
    part = {int((~valid).sum()): y[~valid], int(valid.sum()): y[valid]}                      # by the size of the set

    def loss(pred, data):
        t = part[data.num_data() // 18]
        P, w = np.exp(lsm(pred.reshape(-1, 18) + off[t])), balance(t)[:, None]
        h = np.maximum(2 * w * P * (1 - P), 1e-3)
        return (w * (P - np.eye(18)[t])).ravel(), (h if fam is None else np.where(off[t] < 0, 1e-6, h)).ravel()

    def score(pred, data):
        return "nll", nll(pred.reshape(-1, 18), part[data.num_data() // 18], fam), False

    a = lgb.Dataset(rows(F[~valid]), np.eye(18)[y[~valid]].ravel(), categorical_feature=cat, free_raw_data=False)
    b = lgb.Dataset(rows(F[valid]), np.eye(18)[y[valid]].ravel(), reference=a, categorical_feature=cat, free_raw_data=False)
    calls = [lgb.early_stopping(40, verbose=False)] + ([lambda env: log(f"round {env.iteration}: {env.evaluation_result_list[0][2]:.4f}") if env.iteration % 200 == 0 else None] if log else [])
    m = lgb.train(dict(par, objective=loss), a, rounds, valid_sets=[b], feval=score, callbacks=calls)
    return m, (lambda G: m.predict(rows(G), num_iteration=m.best_iteration).reshape(-1, 18))
