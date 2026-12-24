"""exp120: kaggle/bicluster/glm_second.py on the offline replica of the stage (exp110), with public Kimi features.

The 0.771 team's Kimi features (another quantisation) stand in for the INT3 build's; the head is fitted on the passages one
INT3 pass reads (build_kimi_train.py's list: every GLM, Fable and Kimi passage, then the highest GLM mass).

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp120_second_look.py <scratchpad/dl> <splits>
"""
import sys

import numpy as np

SPLITS = int(sys.argv[2])
src = open("experiments/exp110_glm_refs.py").read().split("res = {k: [] for k in HEADS}")[0]
sys.argv[2] = "0"
exec(compile(src, "exp110", "exec"))
import glm_second as G  # noqa: E402

KIM = labels.index("kimi-k3")
cols, K2 = list(pb.columns), KIMI[["lp_mean", "lp_mean_second"]].to_numpy(float)
Xall = G.design(X0, cols, K2)
model = np.array(labels)[y]
tot = {}
for sd in range(SPLITS):
    fold = folds(sd)
    z = np.load(f"outputs/exp110/heads_{sd}.npz")
    B, LL = z["B"], z["today"]
    mass = np.exp(B)[:, [G53, GF, FAB, KIM]].sum(1)
    first = np.isin(y, [G53, GF, FAB, KIM])
    read = np.zeros(n, bool)
    read[np.lexsort((-mass, ~first))[:1081]] = True
    lp3 = np.zeros((n, 3))
    for f in range(5):
        a, b = (fold != f) & read, fold == f
        lp3[b] = G.head(Xall[a], model[a], Xall[b], seeds=(42,))
    for pull in (0.0, 1.5, 3.0):
        zl = log_softmax(B + pull * np.eye(18)[y] * (np.random.default_rng(sd).random(n) < 0.5)[:, None], 1)
        for name, alpha, mw in (("0.55 / 1.2", 0.55, 1.2), ("0.60 / 0.72", 0.60, 0.72)):
            order = np.argsort(-np.exp(zl[:, [G53, GF]]).sum(1), kind="stable")
            sel = order[: int(0.4 * n)]
            ramp = np.clip((np.arange(len(sel)) / n - 0.30) / 0.10, 0, 1)
            w18, w3 = 1.5 / temp(zl, 0.5692304), mw / temp(zl, 0.90)
            post = zl.copy()
            m0 = marginal(LL[sel])
            al = (alpha + 0.1 * ramp)[:, None]
            post[sel] = zl[sel] + (1 - al) * w18 * LL[sel] + al * w3 * m0
            assert np.allclose(log_softmax(post, 1), stage(zl, LL, alpha, mw))         # the replica of the notebook's stage
            mask = np.zeros(n, bool)
            mask[sel] = True
            where = np.empty(n, int)
            where[sel] = np.arange(len(sel))
            tot.setdefault((pull, name, 0.0), []).append((ba(zl), ba(post), 0, 0, 0))
            for share in (0.04, 0.08, 0.12, 0.20):
                rows = G.uncertain(post, mask, labels, share)
                new = post.copy()
                new[rows] = G.update(zl[rows], LL[rows], lp3[rows], labels, w18, w3, alpha, ramp[where[rows]])
                p0, p1 = post.argmax(1), new.argmax(1)
                tot.setdefault((pull, name, share), []).append((ba(zl), ba(new), (p0 != p1).sum(), ((p1 == y) & (p0 != y)).sum(), ((p1 != y) & (p0 == y)).sum()))
print("stage weights, sharpness of the base: base, after the stage, then with the second look at a share of the passages (gain over the stage; changed / fixed / broken per 2,699)")
for name in ("0.55 / 1.2", "0.60 / 0.72"):
    for pull in (0.0, 1.5, 3.0):
        b, s0 = np.mean([v[0] for v in tot[pull, name, 0.0]]), np.mean([v[1] for v in tot[pull, name, 0.0]])
        print(f"{name}  +{pull}: {b:.4f} {s0:.4f} | " + "  ".join(f"{sh:.0%} {np.mean([v[1] for v in tot[pull, name, sh]]) - s0:+.4f} ({np.mean([v[2] for v in tot[pull, name, sh]]):.0f} / {np.mean([v[3] for v in tot[pull, name, sh]]):.0f} / {np.mean([v[4] for v in tot[pull, name, sh]]):.0f})" for sh in (0.04, 0.08, 0.12, 0.20)))
