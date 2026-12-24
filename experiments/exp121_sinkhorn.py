"""exp121: the Sinkhorn step of the base ensemble when the test's class counts are unequal.

infer.py's decide_scores moves the blend 30% of the way (in log space) to a table whose class totals are 65% the predicted
ones and 35% uniform. Balanced accuracy wants argmax p(x | c) whatever the counts. Draws of 4,000 official passages with
class weights exp(N(0, s)) from honest out-of-fold posteriors: the stack of six readers (exp110), as it is and sharpened by
the GLM stage, and the 0.771 team's end-to-end posteriors (their own Sinkhorn at 0.25 / 0.40 is already inside).

    PYTHONPATH=src:experiments python experiments/exp121_sinkhorn.py <scratchpad/dl>
"""
import sys

import numpy as np

sys.argv = [sys.argv[0], sys.argv[1], "0"]
src = open("experiments/exp110_glm_refs.py").read().split("res = {k: [] for k in HEADS}")[0]
exec(compile(src, "exp110", "exec"))
z = np.load("outputs/exp110/heads_0.npz")
SETS = {"six-reader stack": (log_softmax(z["B"], 1), y), "stack + GLM stage": (stage(log_softmax(z["B"], 1), z["today"], 0.60, 0.72), y)}
r = pd.read_parquet(f"{D}/e11b/e11b_oof_rows.parquet")
r = r[r.regime == "neu"].drop_duplicates("id")
L = np.maximum(r[[f"logp__{c}" for c in labels]].to_numpy(float), -15)
SETS["the 0.771 team, end to end"] = (log_softmax(L, 1), r.true_model.map({l: i for i, l in enumerate(labels)}).to_numpy())


def decide(P, s, rho):
    Q = P.copy()
    m = np.clip(P.mean(0), 1e-6, None)
    t = (1 - rho) * m / m.sum() + rho / 18
    t /= t.sum()
    for _ in range(60):
        Q *= len(Q) * t[None] / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
        Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    return (1 - s) * np.log(P + 1e-12) + s * np.log(Q + 1e-12)


GRID = [(0.30, 0.35), (0.15, 0.35), (0.50, 0.35), (0.30, 0.0), (0.30, 1.0), (1.0, 1.0)]
print("balanced accuracy against no Sinkhorn step, mean of 40 draws (standard error of the mean below 0.0004)")
for name, (lp, t) in SETS.items():
    by = [np.flatnonzero(t == c) for c in range(18)]
    print(f"\n{name}")
    for sd in (0.0, 0.3, 0.5, 0.8):
        gain = {g: [] for g in GRID}
        b0 = []
        for k in range(40):
            rng = np.random.default_rng(k)
            w = np.exp(rng.normal(0, sd, 18))
            cnt = np.maximum(20, np.round(4000 * w / w.sum())).astype(int)
            i = np.concatenate([rng.choice(by[c], cnt[c]) for c in range(18)])
            P, tt = np.exp(lp[i]), t[i]
            f = lambda v: np.mean([(v[tt == c].argmax(1) == c).mean() for c in range(18)])
            b = f(P)
            b0.append(b)
            for g in GRID:
                gain[g].append(f(decide(P, *g)) - b)
        print(f"  class weights exp(N(0, {sd})): {np.mean(b0):.4f}  " + "  ".join(f"s {g[0]} mix {g[1]}: {np.mean(v):+.4f}" for g, v in gain.items()))
