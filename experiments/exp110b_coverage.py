"""exp110b: how much of the GLM queue needs Kimi-K3 features, and which update weights go with them.

Heads as in exp110_glm_refs.py (imported: its tables and functions), fitted once per split and kept in outputs/exp110.
Rows of the queue (top 40% by GLM mass) use the head with Kimi features when they are among the first `cov` of all rows,
today's head otherwise.

    PYTHONPATH=src:experiments python experiments/exp110b_coverage.py <scratchpad/dl> <splits>
"""
import os
import sys

import numpy as np

SPLITS = int(sys.argv[2])
src = open("experiments/exp110_glm_refs.py").read().split("res = {k: [] for k in HEADS}")[0]
sys.argv[2] = "0"
exec(compile(src, "exp110", "exec"))
KSELF = np.hstack(contrasts(T.values(), [KIMI]) + [KIMI[SELF].to_numpy(float)])
MEANS = np.column_stack([KIMI.lp_mean - t.lp_mean for t in T.values()] + [KIMI.lp_mean_second - t.lp_mean_second for t in T.values()] + [KIMI.lp_mean, KIMI.lp_mean_second])
X = {"today": X0, "kimi": np.hstack([X0, KSELF]), "kimi means only": np.hstack([X0, MEANS])}
glm = [G53, GF]


def apply(zl, ll, alpha, marg_w):
    return stage(zl, ll, alpha, marg_w)


tot = {}
for sd in range(SPLITS):
    fold = folds(sd)
    f = f"outputs/exp110/heads_{sd}.npz"
    if os.path.exists(f):
        z = np.load(f)
        B, LL = z["B"], {k: z[k.replace(" ", "_")] for k in X}
    else:
        B, LL = stack(fold), {k: head(v, fold, seeds=(42,)) for k, v in X.items()}
        np.savez(f, B=B, **{k.replace(" ", "_"): v for k, v in LL.items()})
    for b in (0.0, 1.5, 3.0):
        zl = log_softmax(B + b * np.eye(18)[y] * (np.random.default_rng(sd).random(n) < 0.5)[:, None], 1)
        order = np.argsort(-np.exp(zl[:, glm]).sum(1), kind="stable")
        rank = np.empty(n)
        rank[order] = np.arange(n) / n
        for a, m in ((0.55, 1.2), (0.60, 0.72), (0.60, 0.5), (0.8, 0.9), (0.3, 0.72)):
            for name in ("today", "kimi", "kimi means only"):
                tot.setdefault((b, a, m, name + " 40%"), []).append(ba(apply(zl, LL[name], a, m)) - ba(zl))
            for cov in (0.12, 0.16, 0.20, 0.25, 0.30):
                mixed = np.where((rank < cov)[:, None], LL["kimi"], LL["today"])
                tot.setdefault((b, a, m, f"kimi {cov:.0%}"), []).append(ba(apply(zl, mixed, a, m)) - ba(zl))
    print("split", sd, "base", round(ba(B), 4), flush=True)
names = ["today 40%", "kimi 12%", "kimi 16%", "kimi 20%", "kimi 25%", "kimi 30%", "kimi 40%", "kimi means only 40%"]
print("\ngain of the stage over the base, mean over splits:", SPLITS)
print(f"{'base  alpha marg_w':22s}" + "".join(f"{x:>21s}" for x in names))
for b in (0.0, 1.5, 3.0):
    for a, m in ((0.55, 1.2), (0.60, 0.72), (0.60, 0.5), (0.8, 0.9), (0.3, 0.72)):
        print(f"+{b:<4} {a:5} {m:6}     " + "".join(f"{np.mean(tot[b, a, m, x]):+21.4f}" for x in names))
