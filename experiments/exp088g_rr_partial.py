"""exp088g (exp088h with "grid": the B cover traded for R reads, pairs (cover, f) against the upstream's 0.40 / 0): exp088f's B+RR head (+0.0059 replay at the full 40% queue) needs a Qwen3-8B request pass plus a second
Flash and GLM-5.3 pass, ~3.3 h at cover 0.40, more than the stage's ~1.7 h slack. Here R is read only on the top
fraction f of the GLM queue (texts ranked by the stack's GLM-pair mass, as the stage ranks them): those rows take the
B+RR head (entropy-matched to B), the rest of the queue keeps PB-115 under B. Same run (ours -> ours), queue-ramp replay
as exp087 over 4 splits and k2 / mix draws (the fraction is taken within each draw's own queue).

    python experiments/exp088g_rr_partial.py [grid]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp079_lv724_clean as C  # noqa: E402
import exp081_lv727_knobs as K  # noqa: E402
import exp083_queue_ramp_cover as Q  # noqa: E402
import exp087_prefix_r as R87  # noqa: E402
import numpy as np  # noqa: E402
from exp072_test_mix import draw  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E = C.X, C.B, C.E
GR = C.R / "outputs" / "glm_runs"
FRACS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40)
GRID = [(c, f) for c in (0.25, 0.30, 0.35, 0.40) for f in (0.0, 0.10, 0.15, 0.20) if (c, f) != (0.40, 0.0) and f <= c]


def mix(zl, LB, LR, f):
    """LB with the top f of the GLM queue (by the stack's GLM-pair mass) taken from LR."""
    top = np.argsort(-np.exp(zl[:, C.G]).sum(1), kind="stable")[:int(f * len(zl))]
    L = LB.copy()
    L[top] = LR[top]
    return L


def main():
    MB, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    MR, _ = C.run_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out")
    MBR = np.hstack([MB, MR])
    y, prompts, texts = C.y, C.prompts, C.texts
    S = E.style(texts)
    flags = (np.array([" — " in t for t in texts]), np.array(["’" in t for t in texts]), np.array(["—" in t for t in texts]))
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    pb = X.E.blend(members, X.E.CORE)
    zl = np.log(np.clip(X.E.sinkhorn(pb), 1e-12, None))
    h0 = X.HIS["entropy_ref"]
    score = lambda p, yy=C.train.model: balanced_accuracy(yy, np.asarray(C.LABELS)[p])
    every = np.ones(len(y), bool)
    run = lambda z, L, ev, fl, c=0.40: C.pipeline(z, Q.update(z, L, B.m3_from_ll18(L), 0.50, True, h0, c), ev, fl, "broad",
                                                  True)
    sets = GRID if "grid" in sys.argv[1:] else [(0.40, f) for f in FRACS]
    acc, keep0 = {}, None
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        LB = K.ll18(folds, MB, MB, every)
        LR = R87.match_entropy(K.ll18(folds, MBR, MBR, every), float(-(np.exp(LB) * LB).sum(1).mean()))
        ref = score(run(zl, LB, ev, flags))
        parts = []
        for c, f in sets:
            d = score(run(zl, mix(zl, LB, LR, f), ev, flags, c)) - ref
            acc.setdefault((c, f), []).append(d)
            parts.append(f"c {c:.2f} f {f:.2f} {d:+.4f}")
        print(f"folds {seed}: B {ref:.4f} | " + " | ".join(parts), flush=True)
        if seed is None:
            keep0 = (LB, LR, ev)
    print("\nreplay vs B at cover 0.40, 4 splits: " + " | ".join(
        f"c {c:.2f} f {f:.2f} {np.mean(v):+.4f} ({sum(d > 0 for d in v)}/4)" for (c, f), v in acc.items()), flush=True)
    LB, LR, ev0 = keep0
    for how in ("k2", "mix"):
        rng = np.random.default_rng(0)
        res = {}
        for _ in range(200):
            idx = draw(rng, prompts, y, how)
            z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
            yy = np.asarray(C.LABELS)[y[idx]]
            fl = tuple(a[idx] for a in flags)
            r0 = score(run(z, LB[idx], ev0[idx], fl), yy)
            for c, f in sets:
                res.setdefault((c, f), []).append(score(run(z, mix(z, LB[idx], LR[idx], f), ev0[idx], fl, c), yy) - r0)
        print(f"{how} draws vs B: " + "  ".join(
            f"c {c:.2f} f {f:.2f} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%}, <0 {np.mean(np.array(v) < 0):.0%})"
            for (c, f), v in res.items()), flush=True)


if __name__ == "__main__":
    main()
