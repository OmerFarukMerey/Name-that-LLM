"""exp090t: which passages should get the R reading? #143 rereads the top f of the GLM queue (largest stack GLM-pair
mass). The choice has to be made before the GLM passes, so only the stack's probabilities can drive it. Within the
cover 0.40, f 0.20 of the test, rereads go to:
  top      queue positions [0, f)                         (#143)
  skipK    queue positions [K, K + f)                     (leave the most certain GLM passages on B)
  bottom   the bottom f of the cover
  ent3     the f most uncertain in the stack's 3-way split (glm-5.3 / glm-5.3-flash / the rest)
  pair     the f with the closest glm-5.3 vs glm-5.3-flash odds, among the top 0.30
Cross-run as exp090x ("reverse" swaps the sides), heads entropy-matched to B.

    python experiments/exp090t_rr_which.py [reverse]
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
LUMI = C.R / "outputs" / "pb115_lumibee"
F, COVER = 0.20, 0.40


def picks(zl):
    """Row indices of the rereads for each rule (all inside the cover's queue)."""
    n = len(zl)
    p = np.exp(zl)
    q = np.argsort(-p[:, C.G].sum(1), kind="stable")
    k, kc = int(F * n), int(COVER * n)
    cov = q[:kc]
    i53, ifl = C.LABELS.index("glm-5.3"), C.LABELS.index("glm-5.3-flash")
    three = np.stack([p[cov, i53], p[cov, ifl], 1 - p[cov, i53] - p[cov, ifl]], 1).clip(1e-9, 1)
    ent = -(three * np.log(three)).sum(1)
    top30 = q[:int(0.30 * n)]
    odds = np.abs(np.log(p[top30, i53].clip(1e-9)) - np.log(p[top30, ifl].clip(1e-9)))
    out = {"top": q[:k]}
    for s in (0.05, 0.10, 0.15):
        out[f"skip{round(100 * s):02d}"] = q[int(s * n):int(s * n) + k]
    out["bottom"] = cov[-k:]
    out["ent3"] = cov[np.argsort(-ent, kind="stable")[:k]]
    out["pair"] = top30[np.argsort(odds, kind="stable")[:k]]
    return out


def main():
    M_l, _ = C.lumi_design(LUMI)
    M_o, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    R_a, _ = C.run_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out")
    R_b, _ = C.run_design(GR / "dl_ntl_glmllpr160s1_flash/out", GR / "dl_ntl_glmllpr160s1_glm53/out")
    fitB, scB, fitBR, scBR = M_l, M_o, np.hstack([M_l, R_a]), np.hstack([M_o, R_b])
    if "reverse" in sys.argv[1:]:
        fitB, scB, fitBR, scBR = scB, fitB, scBR, fitBR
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
    run = lambda z, L, ev, fl: C.pipeline(z, Q.update(z, L, B.m3_from_ll18(L), 0.50, True, h0, COVER), ev, fl, "broad", True)

    def variants(z, LB, LR):
        out = {}
        for tag, idx in picks(z).items():
            L = LB.copy()
            L[idx] = LR[idx]
            out[tag] = L
        return out

    P0 = picks(zl)
    print("overlap with top: " + " ".join(f"{t} {np.isin(v, P0['top']).mean():.2f}" for t, v in P0.items()), flush=True)
    acc, keep0 = {}, None
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        LB = K.ll18(folds, fitB, scB, every)
        LR = R87.match_entropy(K.ll18(folds, fitBR, scBR, every), float(-(np.exp(LB) * LB).sum(1).mean()))
        ref = score(run(zl, LB, ev, flags))
        parts = []
        for tag, Lv in variants(zl, LB, LR).items():
            d = score(run(zl, Lv, ev, flags)) - ref
            acc.setdefault(tag, []).append(d)
            parts.append(f"{tag} {d:+.4f}")
        print(f"folds {seed}: B {ref:.4f} | " + " | ".join(parts), flush=True)
        if seed is None:
            keep0 = (LB, LR, ev)
    print(f"\nreplay vs B at cover {COVER:.2f}, R f {F:.2f}, 4 splits: " + " | ".join(
        f"{t} {np.mean(v):+.4f} ({sum(d > 0 for d in v)}/4)" for t, v in acc.items()), flush=True)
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
            for tag, Lv in variants(z, LB[idx], LR[idx]).items():
                res.setdefault(tag, []).append(score(run(z, Lv, ev0[idx], fl), yy) - r0)
        print(f"{how} draws vs B: " + "  ".join(f"{t} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%})"
                                                for t, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
