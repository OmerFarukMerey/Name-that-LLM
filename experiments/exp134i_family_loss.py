"""exp134i: the topic-twin votes fitted inside the author's family only.

The mix names the vendor in 97% of the passages; what the votes can add is the choice between siblings. exp134e fits them with a softmax
over all 18 models and spends most of its capacity on telling vendors apart. Here the softmax runs over the true author's family (GLM,
Kimi and Qwen count as one), and the votes are centred inside each family before they are added to the mix.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp134i_family_loss.py <scratch dir>
Judged on held-out pool passages (loss inside the family), on the clean fresh rows (on top of the submissions' mix) and on the official
passages (on top of the 0.771 team's out-of-fold predictions). Writes exp134i_z.npz.
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import exp134e_model as M
import twins

S = sys.argv[1]
lsm, say = M.lsm, M.say
sets, (F, y, g), names = M.tables(S)
names = np.array(names)
labels = M.read_pairs(f"{S}/twin_pairs_fresh.npz")[3]
FAM = twins.families(labels)
SAME = FAM[:, None] == FAM[None, :]                       # [author, model]
OUT = np.where(SAME, 0.0, -1e9)
sd = F.std((0, 1)) + 1e-9
cols = np.flatnonzero(names != "closest")
u = np.unique(g)
valid = np.isin(g, np.random.default_rng(0).permutation(u)[: len(u) // 6])


def inside(z):
    """Centred inside every family."""
    out = np.zeros_like(z)
    for k in np.unique(FAM):
        out[:, FAM == k] = z[:, FAM == k] - z[:, FAM == k].mean(1, keepdims=True)
    return out


def logit(F, y, lam=1e-3):
    n, k = np.arange(len(y)), F.shape[2]
    w = M.balance(y) / len(y)

    def f(t):
        P = np.exp(lsm(F @ t[:k] + t[k:] + OUT[y]))
        D = P.copy()
        D[n, y] -= 1
        D *= w[:, None]
        return -(w * np.log(P[n, y])).sum() + lam * (t[:k] ** 2).sum(), np.r_[np.einsum("nc,ncf->f", D, F) + 2 * lam * t[:k], D.sum(0)]

    t = minimize(f, np.zeros(k + 18), jac=True, method="L-BFGS-B", options=dict(maxiter=400)).x
    return t[:k], t[k:]


def boosted(F, y, valid, rounds=1500, **over):
    import lightgbm as lgb

    par = dict(dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=400, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=8, seed=0), **over)
    cols = F.shape[2]
    rows = lambda G: np.concatenate([G.reshape(-1, cols), np.tile(np.arange(18), len(G))[:, None]], 1).astype(np.float32)
    part = {int((~valid).sum()): y[~valid], int(valid.sum()): y[valid]}
    keep = lambda t: SAME[t].ravel()                      # only the rows of the author's family carry a loss

    def loss(pred, data):
        t = part[data.num_data() // 18]
        P = np.exp(lsm(pred.reshape(-1, 18) + OUT[t]))
        Y, w = np.eye(18)[t], M.balance(t)[:, None]
        return (w * (P - Y)).ravel(), np.where(keep(t), np.maximum(2 * w * P * (1 - P), 1e-3).ravel(), 1e-6)

    def nll(pred, data):
        t = part[data.num_data() // 18]
        w = M.balance(t)
        return "nll", float(-(w * lsm(pred.reshape(-1, 18) + OUT[t])[np.arange(len(t)), t]).sum() / w.sum()), False

    tr = lgb.Dataset(rows(F[~valid]), np.eye(18)[y[~valid]].ravel(), categorical_feature=[cols], free_raw_data=False)
    va = lgb.Dataset(rows(F[valid]), np.eye(18)[y[valid]].ravel(), reference=tr, categorical_feature=[cols], free_raw_data=False)
    m = lgb.train(dict(par, objective=loss), tr, rounds, valid_sets=[va], feval=nll, callbacks=[lgb.early_stopping(40, verbose=False)])
    return m, (lambda G: m.predict(rows(G), num_iteration=m.best_iteration).reshape(-1, 18))


yv = y[valid]
wv, nv = M.balance(yv), np.arange(len(yv))
fam_nll = lambda z: float(-(wv * lsm(z + OUT[yv])[nv, yv]).sum() / wv.sum())
fam_acc = lambda z: float(np.average((z + OUT[yv]).argmax(1) == yv, weights=wv))
j = M.Judge(S)
# the official passages under the e11b out-of-fold predictions (exp134g)
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
rows = pd.read_parquet(S + "/dl/e11b/e11b_oof_rows.parquet")
base = lsm(rows[[f"logp__{l}" for l in labels]].to_numpy(float))
t = rows.true_model.map({l: i for i, l in enumerate(labels)}).to_numpy()
at = rows.id.astype(str).map(dict(zip(tr.id, range(len(tr))))).to_numpy()
prompt, n = tr.prompt_id.to_numpy()[at], np.arange(len(t))


def official(z, b):
    d = -lsm(base + b * z[at])[n, t] + base[n, t]
    per = pd.Series(d).groupby(prompt).mean()
    return f"{d.mean():+.4f} (se {per.std() / np.sqrt(len(per)):.4f})"


def report(name, f):
    z = {s: f(H) for s, (H, _) in sets.items()}
    v = f(F[valid])
    print(f"{name:44s} pool, inside the family: NLL {fam_nll(v):.4f} accuracy {fam_acc(v):.4f} | fresh: {j(inside(z['fresh']))}, uncentred {j(z['fresh'])} | official: b 0.2 {official(inside(z['official']), 0.2)}, 0.3 {official(inside(z['official']), 0.3)}", flush=True)
    return z


say("pool passages", len(y), "| chance inside the family: NLL", round(fam_nll(np.zeros((len(yv), 18))), 4))
w0, _ = M.logit(F[~valid][:, :, cols] / sd[cols], y[~valid])
m0, f0, _ = M.boosted(F, y, valid)
lin0 = lambda H: H[:, :, cols] / sd[cols] @ w0
report("as submitted (18-way): linear", lin0), report("as submitted (18-way): trees", f0)
z0 = report("as submitted (18-way): both", lambda H: (twins.centred(lin0(H)) + twins.centred(f0(H))) / 2)
w1, _ = logit(F[~valid][:, :, cols] / sd[cols], y[~valid])
m1, f1 = boosted(F, y, valid)
lin1 = lambda H: H[:, :, cols] / sd[cols] @ w1
report("inside the family: linear", lin1), report(f"inside the family: trees ({m1.best_iteration} rounds)", f1)
z1 = report("inside the family: both", lambda H: (inside(lin1(H)) + inside(f1(H))) / 2)
report("both losses averaged (trees)", lambda H: (inside(f0(H)) + inside(f1(H))) / 2)
report("all four averaged", lambda H: (inside(lin0(H)) + inside(f0(H)) + inside(lin1(H)) + inside(f1(H))) / 4)
between = lambda z: z - inside(z) - z.mean(1, keepdims=True)
both0 = lambda H: (twins.centred(lin0(H)) + twins.centred(f0(H))) / 2
for name, f in (("family trees", lambda H: inside(f1(H))), ("family both", lambda H: (inside(lin1(H)) + inside(f1(H))) / 2),
                ("family trees x 2/3 + 18-way trees x 1/3", lambda H: (2 * inside(f1(H)) + inside(f0(H))) / 3)):
    for k in (0.5, 1.0, 1.5):
        report(f"{name} + {k} x between vendors", lambda H: f(H) + k * between(both0(H)))
final = {s: inside(f1(H)) + between(both0(H)) for s, (H, _) in sets.items()}
np.savez(S + "/exp134i_z.npz", **{f"{s}__z": z for s, z in final.items()}, **{f"{s}__y": sets[s][1] for s in sets}, **{f"{s}__closest": sets[s][0][:, 0, -1] for s in sets},
         **{f"{s}__inside": inside(f1(H)) for s, (H, _) in sets.items()}, **{f"{s}__between": between(both0(H)) for s, (H, _) in sets.items()})
