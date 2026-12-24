"""exp110: does the GLM stage gain from reference models?

The public line's head sees 115 features of GLM-5.3 (INT4) and GLM-5.3-Flash per passage. The 0.771 team's head also sees
the same passage under models that did not write it (Phi-4, Qwen3-14B-Base) and under Kimi-K3. All tables cover the 2,699
official passages. Base: six honest out-of-fold readers (siddhantrajhans/name-that-llm-pipeline-code) in a nested stack.
The stage is the notebook's own update (v1_stage.py): top 40% by GLM mass, entropy-matched 18-class term and 3-way
marginal term. Everything is fitted without the prompts it is scored on.

    PYTHONPATH=src python experiments/exp110_glm_refs.py <scratchpad/dl> [seeds]
"""
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
D, SEEDS = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
labels = sorted(tr.model.unique())
y = tr.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
prompt = tr.prompt_id.to_numpy()
G53, GF, FAB = (labels.index(k) for k in ("glm-5.3", "glm-5.3-flash", "claude-fable-5"))
n = len(y)
readers = ["q14_gfl__stage1_on_train", "q14_seth__stage1_on_train", "q25_v5e2__stage1_on_train", "q38_mix__stage1_on_train", "q8_mix__stage1_on_train", "q38r4__oof"]
LP = [np.load(f"{D}/sidd/oof__{r}.npz")["lp"].astype(float) for r in readers]
rd = lambda p: (pd.read_parquet(p) if p.endswith("parquet") else pd.read_csv(p, dtype={"id": str})).set_index("id").loc[tr.id]
pb = rd(f"{D}/sidd/pb_train_int4_d9.parquet")
REF = {"phi4": rd(f"{D}/e11b/ref_train_phi4_192.csv"), "q14": rd(f"{D}/e11b/ref_train_q14base_192.csv")}
KIMI = rd(f"{D}/e11b/kimi_q2_train_2699.parquet")
DIFF = ["bpc", "lp_mean", "fdg", "ent_mean", "surprise_mean", "logrank_mean", "top1", "lp_q50", "lp_q10", "lp_std"]
SELF = ["lp_mean", "lp_std", "bpc", "ent_mean", "fdg", "top1", "logrank_mean", "tok_per_char"]
part = lambda t: pb[[c for c in pb.columns if c.startswith(t + ":")]].rename(columns=lambda c: c.split(":", 1)[1])
T = {"flash": part("flash"), "glm53": part("glm53")}
X0 = pb.to_numpy(float)


def contrasts(models, refs):
    out = []
    for a in models:
        for b in refs:
            out += [a[DIFF].to_numpy(float) - b[DIFF].to_numpy(float), (a.bpc / b.bpc).to_numpy(float)[:, None]]
    return out


refs = np.hstack(contrasts(T.values(), REF.values()) + [r[SELF].to_numpy(float) for r in REF.values()])
kimi = np.hstack(contrasts(T.values(), [KIMI]) + contrasts([KIMI], REF.values()) + [KIMI[SELF].to_numpy(float)])
HEADS = {"PB-115 (today)": X0, "+ references": np.hstack([X0, refs]), "+ references + Kimi": np.hstack([X0, refs, kimi]), "+ Kimi only": np.hstack([X0, kimi])}


def folds(seed):
    u = np.random.default_rng(seed).permutation(np.unique(prompt))
    f = {p: i % 5 for i, p in enumerate(u)}
    return np.array([f[p] for p in prompt])


def stack(fold):
    Z, P = np.hstack(LP), np.zeros((n, 18))
    for f in range(5):
        a, b = fold != f, fold == f
        s = StandardScaler().fit(Z[a])
        P[b] = LogisticRegression(C=0.01, max_iter=2000).fit(s.transform(Z[a]), y[a]).predict_log_proba(s.transform(Z[b]))
    return P


def head(X, fold, seeds=(42, 1042)):
    P = np.zeros((n, 18))
    for f in range(5):
        a, b = fold != f, fold == f
        s = StandardScaler().fit(X[a])
        A, Bx = s.transform(X[a]), s.transform(X[b])
        lr = LogisticRegression(C=0.025, max_iter=1000).fit(A, y[a]).predict_proba(Bx)
        gb = np.mean([lgb.LGBMClassifier(objective="multiclass", num_class=18, n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=25, subsample=0.8,
                                         colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, random_state=sd, verbose=-1, n_jobs=8).fit(A, y[a]).predict_proba(Bx) for sd in seeds], 0)
        P[b] = np.clip(0.55 * lr + 0.45 * gb, 1e-8, 1)
    return np.log(P)


ent = lambda z: float(-(np.exp(z) * z).sum(1).mean())


def temp(z, h):
    lo, hi = 1e-3, 1e3
    for _ in range(80):
        m = np.sqrt(lo * hi)
        lo, hi = (m, hi) if ent(log_softmax(z * m, 1)) > h else (lo, m)
    return np.sqrt(lo * hi)


def marginal(ll):
    p = np.clip(np.exp(ll), 1e-8, 1)
    non = np.ones(18, bool)
    non[[G53, GF]] = False
    o = np.clip(p[:, non].sum(1), 1e-8, 1)
    out = np.zeros_like(ll)
    for g in (G53, GF):
        out[:, g] = np.log(p[:, g]) - np.log(o) - np.log(1 / 16)
    return out


def stage(zl, ll, alpha=0.55, marg_w=1.2, cover=0.40, W=1.5, h=0.5692304, mh=0.90):
    mass = np.exp(zl[:, [G53, GF]]).sum(1)
    order = np.argsort(-mass, kind="stable")
    sel = order[: int(cover * n)]
    w18, w3 = W / temp(zl, h), marg_w / temp(zl, mh)
    d = (1 - alpha) * w18 * ll[sel] + alpha * w3 * marginal(ll[sel])
    pos = np.empty(n, int)
    pos[order] = np.arange(n)
    ramp = np.clip((pos[sel] / n - 0.30) / 0.10, 0, 1)
    d += 0.10 * ramp[:, None] * (w3 * marginal(ll[sel]) - w18 * ll[sel])
    out = zl.copy()
    out[sel] += d
    return log_softmax(out, 1)


ba = lambda z: float(np.mean([(z[y == c].argmax(1) == c).mean() for c in range(18)]))
res = {k: [] for k in HEADS}
base = []
for sd in range(SEEDS):
    fold = folds(sd)
    B = stack(fold)
    base.append(ba(B))
    # sharper bases: the same decisions pulled towards the truth on a random part of the passages stand in for today's
    # stronger readers
    pull = {b: log_softmax(B + b * np.eye(18)[y] * (np.random.default_rng(sd).random(n) < 0.5)[:, None], 1) for b in (0.0, 1.5, 3.0)}
    print(f"split {sd}: base {ba(B):.4f}; pulled bases", {b: round(ba(z), 4) for b, z in pull.items()}, flush=True)
    for k, X in HEADS.items():
        ll = head(X, fold)
        p = np.exp(ll)
        g = p[:, [G53, GF]].sum(1)
        any_ = np.isin(y, [G53, GF])
        fg = np.isin(y, [G53, GF, FAB])
        line = dict(auc=roc_auc_score(any_, g), ap=average_precision_score(any_, g), fable=roc_auc_score(any_[fg], g[fg]), own=ba(ll))
        for b, z in pull.items():
            for a, m in ((0.55, 1.2), (0.60, 0.72), (0.55, 0.9), (0.55, 1.6), (0.35, 1.2)):
                line[f"b{b} a{a} m{m}"] = ba(stage(z, ll, a, m)) - ba(z)
        res[k].append(line)
        print(f"  {k:22s} AUC any GLM {line['auc']:.4f} AP {line['ap']:.4f} | GLM vs Fable {line['fable']:.4f} | head alone {line['own']:.4f} | stage gain {line['b0.0 a0.55 m1.2']:+.4f}", flush=True)
print("\nmean over", SEEDS, "splits; stage gain by base strength and by (alpha, marginal weight)")
t = pd.DataFrame({k: pd.DataFrame(v).mean() for k, v in res.items()}).T
print(t[["auc", "ap", "fable", "own"]].round(4).to_string())
for b in (0.0, 1.5, 3.0):
    print(t[[c for c in t.columns if c.startswith(f"b{b} ")]].round(4).to_string())
