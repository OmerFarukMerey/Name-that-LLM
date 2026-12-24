"""exp110c: the cheapest useful form of the Kimi-K3 features in the GLM stage.

First update as today (head on the 115 GLM features). Then only the passages whose GLM decision is still uncertain after
it get Kimi's mean log-probabilities, and their update is redone from the base with a head that sees them: the 18-class
term stays today's, the 3-way marginal term (GLM-5.3, Flash, anything else) comes from the new head. That head is fitted
on all train rows or only on `sub`, the rows an INT3 pass could cover (largest GLM + Fable + Kimi mass in the base).

    PYTHONPATH=src:experiments python experiments/exp110c_uncertain.py <scratchpad/dl> <splits>
"""
import sys

import numpy as np

SPLITS = int(sys.argv[2])
src = open("experiments/exp110_glm_refs.py").read().split("res = {k: [] for k in HEADS}")[0]
sys.argv[2] = "0"
exec(compile(src, "exp110", "exec"))
KIM = labels.index("kimi-k3")
MEANS = np.column_stack([KIMI.lp_mean - t.lp_mean for t in T.values()] + [KIMI.lp_mean_second - t.lp_mean_second for t in T.values()] + [KIMI.lp_mean, KIMI.lp_mean_second])
XK = np.hstack([X0, MEANS])
three = np.select([y == G53, y == GF], [0, 1], 2)


def head3(X, fold, rows, seeds=(42,)):
    """P(GLM-5.3), P(Flash), P(other), out of fold; fitted on `rows` with the other class brought to today's 16 : 2."""
    P = np.zeros((n, 3))
    for f in range(5):
        a, b = (fold != f) & rows, fold == f
        s = StandardScaler().fit(X[a])
        A, Bx, t = s.transform(X[a]), s.transform(X[b]), three[a]
        w = np.where(t == 2, 16 * np.mean(t < 2) / 2 / max(np.mean(t == 2), 1e-9), 1.0)
        lr = LogisticRegression(C=0.05, max_iter=2000).fit(A, t, sample_weight=w).predict_proba(Bx)
        gb = np.mean([lgb.LGBMClassifier(objective="multiclass", num_class=3, n_estimators=200, learning_rate=0.03, num_leaves=11, min_child_samples=25, subsample=0.8, subsample_freq=1,
                                         colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, random_state=sd, verbose=-1, n_jobs=8).fit(A, t, sample_weight=w).predict_proba(Bx) for sd in seeds], 0)
        P[b] = np.clip(0.55 * lr + 0.45 * gb, 1e-8, 1)
    return np.log(P)


def update(zl, ll, m3, alpha, marg_w, rows, W=1.5):
    w18, w3 = W / temp(zl, 0.5692304), marg_w / temp(zl, 0.90)
    out = zl.copy()
    out[rows] += (1 - alpha) * w18 * ll[rows] + alpha * w3 * m3[rows]
    return log_softmax(out, 1)


def m3_of(p3):
    out = np.zeros((n, 18))
    for j, g in enumerate((G53, GF)):
        out[:, g] = p3[:, j] - p3[:, 2] + np.log(16.0)
    return out


tot, size = {}, {}
for sd in range(SPLITS):
    fold = folds(sd)
    z = np.load(f"outputs/exp110/heads_{sd}.npz")
    B, LL, LK = z["B"], z["today"], z["kimi_means_only"]
    mass = np.exp(B)[:, [G53, GF, FAB, KIM]].sum(1)
    sub = mass >= np.quantile(mass, 0.60)                    # 40% of the train rows: one INT3 pass
    H = {"kimi head on all rows": head3(XK, fold, np.ones(n, bool)), "kimi head on 40%": head3(XK, fold, sub), "today's features, 40%": head3(X0, fold, sub)}
    for b in (0.0, 1.5, 3.0):
        zl = log_softmax(B + b * np.eye(18)[y] * (np.random.default_rng(sd).random(n) < 0.5)[:, None], 1)
        order = np.argsort(-np.exp(zl[:, [G53, GF]]).sum(1), kind="stable")
        queue = np.zeros(n, bool)
        queue[order[: int(0.4 * n)]] = True
        a, m = 0.60, 0.72
        M0 = marginal(LL)
        first = update(zl, LL, M0, a, m, queue)
        tot.setdefault((b, "today"), []).append(ba(first) - ba(zl))
        p = np.exp(first)[:, [G53, GF]].sum(1)
        unsure = -np.abs(np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)))
        unsure[~queue] = -np.inf
        rank = np.argsort(np.argsort(-unsure)) / n
        for cov in (0.04, 0.08, 0.12, 0.16, 0.20, 0.40):
            for name, p3 in H.items():
                M = np.where((rank < cov)[:, None], m3_of(p3), M0)
                tot.setdefault((b, name, cov), []).append(ba(update(zl, LL, M, a, m, queue)) - ba(zl))
            L2 = np.where((rank < cov)[:, None], LK, LL)
            tot.setdefault((b, "18-class kimi head", cov), []).append(ba(update(zl, L2, marginal(L2), a, m, queue)) - ba(zl))
    print("split", sd, "rows an INT3 pass would read", int(sub.sum()), "GLM and Fable rows among them", round(float(np.isin(y[sub], [G53, GF, FAB]).sum() / np.isin(y, [G53, GF, FAB]).sum()), 3), flush=True)
print("\nstage gain (alpha 0.60, marginal weight 0.72), mean of", SPLITS, "splits; columns: share of all passages read by Kimi, the least certain first")
for b in (0.0, 1.5, 3.0):
    print(f"base +{b}: today {np.mean(tot[b, 'today']):+.4f}")
    for name in ("18-class kimi head", "kimi head on all rows", "kimi head on 40%", "today's features, 40%"):
        print(f"   {name:24s}", " ".join(f"{cov:.0%} {np.mean(tot[b, name, cov]):+.4f}" for cov in (0.04, 0.08, 0.12, 0.16, 0.20, 0.40)))
