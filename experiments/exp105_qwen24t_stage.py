"""exp105: what a Qwen3.8-max (2.4T) likelihood stage adds to a pipeline that already has the Bi-Cluster readers, the GLM
stage and Kimi-K3.

Base: stupidxie/ntl-e11b-audit-oofs, the 0.771 team's end-to-end out-of-fold log-probabilities (five readers, GLM, Kimi,
marginals, typography) in four test-like regimes of 10-20 draws. Features: the per-passage scores of the 2.4T model on the
2,699 train passages (stupidxie/ntl-v24-assets, qwen24t_train_2699.parquet) with the four other likelihood tables of the
bundle as references. Heads are fitted on the folds that do not hold a row's prompt (folds_pub.csv).

    python experiments/exp105_qwen24t_stage.py <scratchpad/dl>
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from ntl.metrics import balanced_accuracy  # noqa: E402

warnings.filterwarnings("ignore")
D = sys.argv[1]
E = f"{D}/e11b/"
BASE = ["lp_mean", "lp_std", "lp_q10", "lp_q25", "lp_q50", "lp_q75", "lp_q90", "ent_mean", "ent_std", "fdg", "surprise_mean",
        "z_mean", "logrank_mean", "top1", "top5", "top20", "rank_ge100", "lp_mean_first", "lp_mean_second", "bpc", "tok_per_char"]
DIFF = ["bpc", "lp_mean", "fdg", "ent_mean", "surprise_mean", "logrank_mean", "top1", "top5"]
folds = pd.read_csv(E + "folds_pub.csv", dtype={"id": str})
rd = lambda p: (pd.read_parquet(p) if p.endswith("parquet") else pd.read_csv(p, dtype={"id": str})).assign(id=lambda d: d.id.astype(str)).set_index("id")
T = {"qwen": rd(f"{D}/q24t/v24/qwen24t_train_2699.parquet"), "kimi": rd(E + "kimi_q2_train_2699.parquet"),
     "glm": rd(E + "pb115_glm53_features.csv"), "flash": rd(E + "pb115_flash_features.csv"),
     "phi4": rd(E + "ref_train_phi4_192.csv"), "q14": rd(E + "ref_train_q14base_192.csv")}
ids = folds.id.tolist()
T = {k: v.loc[ids] for k, v in T.items()}
fold = folds.fold.to_numpy()
model = folds["model"] if "model" in folds else None
rows = pd.read_parquet(E + "e11b_oof_rows.parquet")
rows["id"] = rows.id.astype(str)
y_of = rows.drop_duplicates("id").set_index("id").true_model
if model is None:
    tr = pd.read_csv("data/raw/train.csv", dtype={"id": str}).set_index("id")
    model = tr.loc[ids, "model"]
y = np.asarray(model)
LAB = sorted(set(y))


def feats(tgt, refs):
    a = T[tgt]
    X = [a[BASE].to_numpy(float), np.log(a[["n_tok"]].to_numpy(float)), (a.lp_mean_second - a.lp_mean_first).to_numpy()[:, None]]
    for r in refs:
        b = T[r]
        X += [(a[DIFF] - b[DIFF]).to_numpy(float), (a.bpc / b.bpc).to_numpy()[:, None]]
    return np.nan_to_num(np.hstack(X))


def head(tgt, refs, label, C=0.05, w=0.4):
    X, t, p = feats(tgt, refs), (y == label).astype(int), np.zeros(len(y))
    for f in np.unique(fold):
        a, b = fold != f, fold == f
        s = StandardScaler().fit(X[a])
        lr = LogisticRegression(C=C, max_iter=3000).fit(s.transform(X[a]), t[a])
        hg = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, max_leaf_nodes=10, l2_regularization=5.0, random_state=0).fit(X[a], t[a])
        p[b] = (1 - w) * lr.predict_proba(s.transform(X[b]))[:, 1] + w * hg.predict_proba(X[b])[:, 1]
    lo = np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
    pi = t.mean()
    return roc_auc_score(t, p), average_precision_score(t, p), pd.Series(np.clip(lo - np.log(pi / (1 - pi)), -6, 6), index=ids)


logp = rows[[f"logp__{l}" for l in LAB]].to_numpy(float)
ty = rows.true_model.to_numpy()


def score(z, by=False):
    pred = np.asarray(LAB)[z.argmax(1)]
    out = {}
    for reg, g in rows.assign(p=pred).groupby("regime"):
        out[reg] = np.mean([balanced_accuracy(d.true_model, d.p) for _, d in g.groupby("draw")])
    return out


b0 = score(logp)
print("base", {k: round(v, 4) for k, v in b0.items()}, "mean", round(np.mean(list(b0.values())), 4))
for refs in (["phi4", "q14"], ["phi4", "q14", "kimi"], ["phi4", "q14", "kimi", "glm", "flash"]):
    auc, ap, llr = head("qwen", refs, "qwen3.8-max")
    L = llr.loc[rows.id].to_numpy()
    j = LAB.index("qwen3.8-max")
    line = []
    for a in (0.2, 0.35, 0.55, 0.8, 1.0):
        z = logp.copy(); z[:, j] += a * L
        s = score(z); pr = np.asarray(LAB)[z.argmax(1)]
        line.append(f"{a}: {np.mean(list(s.values())) - np.mean(list(b0.values())):+.4f} (recall {np.mean(pr[ty == 'qwen3.8-max'] == 'qwen3.8-max'):.3f}, false {int((pr[ty != 'qwen3.8-max'] == 'qwen3.8-max').sum())})")
    pr = np.asarray(LAB)[logp.argmax(1)]
    print(refs, f"AUC {auc:.3f} AP {ap:.3f} | base recall {np.mean(pr[ty == 'qwen3.8-max'] == 'qwen3.8-max'):.3f} false {int((pr[ty != 'qwen3.8-max'] == 'qwen3.8-max').sum())} |", " | ".join(line))
