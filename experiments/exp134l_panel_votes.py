"""exp134l: the vote model fitted against the models that answered the training passage's own prompt (exp147's panel loss).

A pool passage's subject says something about its author because every source asked some of the models only; the votes' feature "found"
(how often a model answered the prompts nearby) picks that up, and hidden prompts have no such ties.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp134l_panel_votes.py <scratch dir>
Family-fitted trees and linear model on the local index (48,000 pool passages), with and without the panel, with and without "found";
judged inside the family on the official and stack passages (full panels) and on top of the ensemble (exp134i's judges).
"""
import sys

import numpy as np
import pandas as pd

import exp134e_model as M
import twins
import twins_fit as T

S = sys.argv[1]
lsm, say = T.lsm, M.say
sets, (F, y, g), names = M.tables(S)
names = np.array(names)
labels = M.read_pairs(f"{S}/twin_pairs_fresh.npz")[3]
fam = twins.families(labels)
with np.load(S + "/localindex/meta.npz", allow_pickle=False) as z:
    group, label = z["group"], z["label"].astype(int)
there = np.zeros((group.max() + 1, 18), bool)
there[group, label] = True
assert there[g, y].all(), "the prompts are numbered differently"
SAME = fam[:, None] == fam[None, :]
u = np.unique(g)
valid = np.isin(g, np.random.default_rng(0).permutation(u)[: len(u) // 6])
say("siblings that answered the prompt of a training passage", np.quantile((there[g] & SAME[y]).sum(1), [.1, .25, .5, .75, .9]).tolist())
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
rows = pd.read_parquet(S + "/dl/e11b/e11b_oof_rows.parquet")
base = lsm(rows[[f"logp__{l}" for l in labels]].to_numpy(float))
t = rows.true_model.map({l: i for i, l in enumerate(labels)}).to_numpy()
at = rows.id.astype(str).map(dict(zip(tr.id, range(len(tr))))).to_numpy()
n = np.arange(len(t))
j = M.Judge(S)


def fit(cols, panel, rounds=1500):
    import lightgbm as lgb

    par = dict(learning_rate=0.05, num_leaves=31, min_data_in_leaf=400, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=8, seed=0)
    ok = SAME[y] & (there[g] if panel else True)
    a, b = np.flatnonzero(~valid), np.flatnonzero(valid)
    part = {len(a): a, len(b): b}

    def loss(pred, data):
        i = part[data.num_data() // 18]
        m, w = ok[i], T.balance(y[i])[:, None]
        P = np.exp(lsm(np.where(m, pred.reshape(-1, 18), -1e9)))
        return (w * (P - np.eye(18)[y[i]]) * m).ravel(), np.where(m, np.maximum(2 * w * P * (1 - P), 1e-3), 1e-6).ravel()

    def nll(pred, data):
        i = part[data.num_data() // 18]
        w = T.balance(y[i])
        return "nll", float(-(w * lsm(np.where(ok[i], pred.reshape(-1, 18), -1e9))[np.arange(len(i)), y[i]]).sum() / w.sum()), False

    G = F[:, :, cols]
    A = lgb.Dataset(T.rows(G[a]), np.eye(18)[y[a]].ravel(), categorical_feature=[len(cols)], free_raw_data=False)
    B = lgb.Dataset(T.rows(G[b]), np.eye(18)[y[b]].ravel(), reference=A, categorical_feature=[len(cols)], free_raw_data=False)
    m = lgb.train(dict(par, objective=loss), A, rounds, valid_sets=[B], feval=nll, callbacks=[lgb.early_stopping(40, verbose=False)])
    return m, lambda H: m.predict(T.rows(H[:, :, cols]), num_iteration=m.best_iteration).reshape(-1, 18)


every = np.arange(len(names))
without = np.flatnonzero(~np.char.startswith(names.astype(str), "found/"))
for title, cols, panel in (("family (as now)", every, False), ("family and panel", every, True), ("family, no counts", without, False), ("family and panel, no counts", without, True)):
    m, f = fit(cols, panel)
    imp = pd.Series(m.feature_importance("gain"), index=list(names[cols]) + ["model"])
    Z = {s: T.inside(f(H), fam) for s, (H, _) in sets.items()}
    line = f"{title:28s} {m.best_iteration:4d} rounds, share of the gain from counts {imp[[i for i in imp.index if i.startswith('found/')]].sum() / imp.sum():.3f}, from the model's number {imp['model'] / imp.sum():.3f} |"
    for s in ("official", "stack", "exam"):
        q = sets[s][1]
        off = np.where(SAME[q], 0.0, -1e9)
        z = Z[s]
        best = min((float(-lsm(b * z + off)[np.arange(len(q)), q].mean()), round(float(b), 1)) for b in np.arange(0, 2.6, 0.1))
        line += f" {s} {np.mean([((z + off).argmax(1)[q == c] == c).mean() for c in range(18)]):.4f} / {best[0]:.4f}"
    o = min((float((-lsm(base + b * Z["official"][at])[n, t] + base[n, t]).mean()), round(float(b), 1)) for b in np.arange(0, 1.01, 0.1))
    say(line + f" | on the mix: official {o[0]:+.4f} at {o[1]}, fresh {j(Z['fresh'])}")
