"""exp090x: does exp090's partial R (the top f of the GLM queue read again after the reconstructed request, B+RR head
entropy-matched to B; replay +0.005, same run) survive a new GLM-5.3 run? Fitted and scored as the fork deploys it:
  fitted on  lumibee's prefix-B run (the payload's PB-115 train features) + our prefix-R run (ntl-glmllpr-{flash,glm53})
  scored on  our prefix-B run (ntl-glmllp)              + R: the shuffled R runs (ntl-glmllpr160s1-{flash,glm53}:
             new decode neighbours for every text); "trainflash" keeps the fitting run's Flash R reading
Pairs (cover, f) against the upstream's 0.40 / 0, as exp088h; replay over 4 splits and k2 / mix draws.

    python experiments/exp090x_rr_xrun.py [reverse] [same] [trainflash] [grid2]
reverse: fitted on the scored side and scored on the fitting side; same: our runs on both sides (exp088h's setup with
the s1 GLM-5.3 R run in place of the first), a control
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
from exp088g_rr_partial import mix  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E = C.X, C.B, C.E
GR = C.R / "outputs" / "glm_runs"
LUMI = C.R / "outputs" / "pb115_lumibee"
SETS = [(0.40, 0.10), (0.40, 0.15), (0.40, 0.20), (0.35, 0.20), (0.30, 0.20), (0.25, 0.20), (0.25, 0.15), (0.40, 0.40)]
# grid2: the planner's trade at the R cap 0.30 vs 0.20 (time ~ 4.8 c + 5.7 f per text: B read, R read + request)
SETS2 = [(0.40, 0.20), (0.35, 0.20), (0.40, 0.30), (0.35, 0.30), (0.30, 0.30), (0.35, 0.25), (0.30, 0.25),
         (0.27, 0.27)]


def main():
    M_l, _ = C.lumi_design(LUMI)
    M_o, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    R_a, _ = C.run_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out")
    fs1 = GR / "dl_ntl_glmllpr160s1_flash/out"   # the shuffled Flash R run, when it is in (else the train run's Flash)
    fs1 = fs1 if (fs1 / "flash_scores.npz").is_file() and "trainflash" not in sys.argv[1:] else GR / "dl_glmllpr_flash/out"
    print("scored-side R Flash:", fs1.parent.name, flush=True)
    R_b, _ = C.run_design(fs1, GR / "dl_ntl_glmllpr160s1_glm53/out")
    print(f"R design, run a vs s1: median |diff| {np.median(np.abs(R_a - R_b)):.4f}, "
          f"columns identical {np.mean((R_a == R_b).all(0)):.2f}", flush=True)
    fitB, scB, fitBR, scBR = M_l, M_o, np.hstack([M_l, R_a]), np.hstack([M_o, R_b])
    if "same" in sys.argv[1:]:
        fitB, fitBR = M_o, np.hstack([M_o, R_a])
    if "reverse" in sys.argv[1:]:
        fitB, scB, fitBR, scBR = scB, fitB, scBR, fitBR
    for M in (fitB, scB, fitBR, scBR):
        assert np.isfinite(M).all()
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
    SETS = SETS2 if "grid2" in sys.argv[1:] else globals()["SETS"]
    acc, keep0 = {}, None
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        LB = K.ll18(folds, fitB, scB, every)
        LR = R87.match_entropy(K.ll18(folds, fitBR, scBR, every), float(-(np.exp(LB) * LB).sum(1).mean()))
        ref = score(run(zl, LB, ev, flags))
        parts = []
        for c, f in SETS:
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
            for c, f in SETS:
                res.setdefault((c, f), []).append(score(run(z, mix(z, LB[idx], LR[idx], f), ev0[idx], fl, c), yy) - r0)
        print(f"{how} draws vs B: " + "  ".join(
            f"c {c:.2f} f {f:.2f} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%}, <0 {np.mean(np.array(v) < 0):.0%})"
            for (c, f), v in res.items()), flush=True)


if __name__ == "__main__":
    main()
