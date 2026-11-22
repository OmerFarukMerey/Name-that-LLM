"""exp070: the 0.716's V1 time planner. It sizes the stage from V1_COST (fixed 1350 s Flash + 1820 s GLM-5.3, then
0.0113 + 0.0199 s per row) with a 10% margin, and never grows the selection later, so time it overestimates is cover
lost. Measured against that model:
  his rehearsal (1,200-text commit, 360 texts, ~55k rows): Flash 908 s / GLM-5.3 2,057 s vs 1,952 / 2,878 estimated;
  our ntl-glmllp runs (2,699 train texts, 474,046 rows; segments copied to local disk first, so no input reads):
  Flash 6,264 s / GLM-5.3 10,915 s vs 6,711 / 11,247 estimated.
A line through both: Flash 199 s + 0.01280 s/row, GLM-5.3 884 s + 0.02116 s/row ("fit").

This simulates v1_stage.py's plan + run_pipeline.py's S14 shrink (phi 0.5 projection, 10% margin, the last segment
counted double) for a session that runs `speed` times the fit (his note: +-30% between sessions), per time left, for a
few V1_COST settings, and reads the resulting cover through exp069's out-of-fold curve (C 0.3 member, 1.5x, return).
Two changes to the stage beyond the constants: "adapt" re-plans GLM-5.3 after Flash with its costs scaled by Flash's
measured time over its estimate (a slow session is slow for both models), and phi 0.2 (run_pipeline --shrink-fixed)
for a shrink projection closer to the fit's per-segment fixed share (Flash ~0.1, GLM-5.3 ~0.2 at ~150k rows).
The per-segment time is the fit's (fixed and row parts split evenly over the segments; the last segment as the rest:
the fit already averages it). Test lengths = train's (rows per text at 160 tokens + 30 prefix rows).

    python -I experiments/exp070_planner_calibration.py <ntl-glmllp-flash output dir> <ntl-glmllp-glm53 output dir>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp050_glm_ll_head as X  # noqa: E402
import exp065_user_prefix as P  # noqa: E402
import exp069_single_model_cover as S  # noqa: E402
import numpy as np  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

FIT = {"flash": (199.0, 0.01280, 6), "glm53": (884.0, 0.02116, 19)}   # fixed s, s per row, segments
SETTINGS = {
    "his": dict(fixed_s_flash=1350.0, row_s_flash=0.011308, fixed_s_glm53=1819.9, row_s_glm53=0.019887),
    "fit": dict(fixed_s_flash=199.0, row_s_flash=0.01280, fixed_s_glm53=884.0, row_s_glm53=0.02116),
    "fit+15%": dict(fixed_s_flash=229.0, row_s_flash=0.01472, fixed_s_glm53=1017.0, row_s_glm53=0.02433),
    "mid": dict(fixed_s_flash=775.0, row_s_flash=0.01205, fixed_s_glm53=1352.0, row_s_glm53=0.02052),
    "his fixed/2": dict(fixed_s_flash=675.0, row_s_flash=0.011308, fixed_s_glm53=910.0, row_s_glm53=0.019887),
}
SPEEDS = (0.8, 0.9, 1.0, 1.15, 1.3)
LEFT_H = (1.6, 1.8, 2.1, 2.4, 2.7)
MIN_TEXTS, MAX_COVER, RESERVE, PHI = 50, 0.30, 180.0, 0.5


def run_model(tag, rows_sorted, n, budget, speed, phi=PHI, shrink_min=MIN_TEXTS):
    """run_pipeline.py with --budget-s and --shrink-min on the top n texts (rows_sorted in priority order). Returns
    (texts kept, seconds used), or (0, seconds) for exit code 3."""
    fixed, row, n_seg = FIT[tag]
    t, kept = 0.0, n
    seg_t, seg_rows = [], []
    rows0 = rows_sorted[:n].sum()
    cum = np.cumsum(rows_sorted[:n])
    for k in range(n_seg):
        dt = speed * (fixed / n_seg + row * cum[kept - 1] / n_seg)
        if t + dt > budget:   # ntl-segrun's timeout
            return 0, budget
        t += dt
        seg_t.append(dt)
        seg_rows.append(cum[kept - 1])
        rest = n_seg - k - 1
        unit = np.mean([s / (phi + (1 - phi) * r / rows0) for s, r in zip(seg_t, seg_rows)])
        proj_all = unit * (phi + (1 - phi) * cum[:kept] / rows0) * (rest + (1 if rest > 0 else 0))
        left = budget - t
        if proj_all[-1] > left:
            m = int((proj_all <= 0.9 * left).sum())
            if m < shrink_min:
                return 0, t
            kept = m
    return kept, t


def stage(rows_sorted, left_s, speed, c, n_test, adapt=False, phi=PHI):
    """v1_stage.py's plan, Flash (with its reserve for GLM-5.3's minimum), GLM-5.3's re-plan, shrinks."""
    left = left_s - RESERVE
    cum = np.cumsum(rows_sorted)
    fits = 1.1 * (c["fixed_s_flash"] + c["fixed_s_glm53"] + (c["row_s_flash"] + c["row_s_glm53"]) * cum) <= left
    n = int(min(fits.sum(), int(MAX_COVER * n_test)))
    if n < MIN_TEXTS:
        return 0
    reserve_flash = 1.05 * (c["fixed_s_glm53"] + c["row_s_glm53"] * cum[min(MIN_TEXTS, n) - 1])
    kept, used = run_model("flash", rows_sorted, n, left - reserve_flash, speed, phi)
    if kept == 0:
        return 0
    left -= used
    r = used / (c["fixed_s_flash"] + c["row_s_flash"] * cum[n - 1]) if adapt else 1.0
    m = int(min(kept, (1.1 * r * (c["fixed_s_glm53"] + c["row_s_glm53"] * cum[:kept]) <= left).sum()))
    if m < MIN_TEXTS:
        return 0
    kept, used = run_model("glm53", rows_sorted, m, left, speed, phi)
    return kept


def main():
    dflash, dglm = sys.argv[1], sys.argv[2]
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({l: i for i, l in enumerate(X.LABELS)}).to_numpy()
    folds = prompt_folds(train.prompt_id.to_numpy())
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    zl = np.log(np.clip(X.E.sinkhorn(X.E.blend(members, X.E.CORE)), 1e-12, None))
    score = lambda p: balanced_accuracy(train.model, np.asarray(X.LABELS)[p])
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    nf, ng = P.load_prefix(dflash, "flash", ids), P.load_prefix(dglm, "glm53", ids)
    D = X.design(X.features(nf, texts, S.CUT), X.features(ng, texts, S.CUT), names, X.HIS["diff_features"])[0]
    h0 = X.HIS["entropy_ref"]
    head = P.oof_head(D, y, folds, 0.3)
    curve = {c: score(S.run(zl, [head], [c / 100], 1.5, h0)) for c in range(0, 31)}
    print("OOF after the stage by cover (C 0.3, 1.5x, return): "
          + " ".join(f"{c}%:{v:.4f}" for c, v in curve.items() if c % 3 == 0), flush=True)

    # test rows: train lengths, resampled to 4,000 texts, in the stand-in's GLM-mass order (the planner's rows
    # estimate is what the plan uses; the simulated run uses the same rows)
    rng = np.random.default_rng(0)
    n_test = 4000
    lens = np.array([len(t) for t in texts])
    rows_all = np.minimum(lens * P.P716["tok_per_char"] * 1.05, S.CUT) + 30
    rows_test = rng.choice(rows_all, n_test, replace=True)
    for name, c in SETTINGS.items():
      for adapt, phi in ((False, 0.5), (True, 0.5), (True, 0.2)):
        if name == "his" and adapt:
            continue
        print(f"\n{name}, adapt {adapt}, phi {phi}: {c}", flush=True)
        for left_h in LEFT_H:
            covs = [stage(rows_test, left_h * 3600, sp, c, n_test, adapt, phi) / n_test for sp in SPEEDS]
            gains = [curve[min(30, int(round(100 * v)))] - curve[0] for v in covs]
            print(f"  {left_h} h left: cover " + " ".join(f"x{sp:g}:{v:5.1%}" for sp, v in zip(SPEEDS, covs))
                  + "   OOF gain " + " ".join(f"{g:+.4f}" for g in gains) + f"   mean {np.mean(gains):+.4f}",
                  flush=True)


if __name__ == "__main__":
    main()
