"""exp067: the 0.716 forks under the 0.716's own stage order, at the covers its time planner can reach.

estopadilla's 0.716 ranks the test by GLM mass only (no Fable routing) and scores as many top texts as fit in the time
left before 8.8 h, at most 30%. A 320-token head costs 19% more rows per text, so where time binds it buys fewer
texts. The hidden run's time left is unknown, so three regimes, each a (160-token cover, 320-token cover) pair from
his planner on train lengths:
  RUN_LIMIT (1.8 h left):  13.3% / 11.2%
  his S10 note (2.1 h):    18.4% / 15.5%
  cap (>= 2.7 h):          30%   / 28%
Compared at each regime, against the 0.716's setting (his recipe at 160 tokens, revert = lumibee's residual
overwrites non-GLM stage calls, 1.5x): dennis6886's 0.719 (160 + return), our ntl-f716-p320 (320, revert) and
ntl-f716-p320-fr (320 + return), at 1.5x and 3x; and whether Fable routing would help the 0.716's order.

    python -I experiments/exp067_f716_regimes.py <ntl-glmllp-flash output dir> <ntl-glmllp-glm53 output dir>
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp050_glm_ll_head as X  # noqa: E402
import exp065_user_prefix as P  # noqa: E402
import numpy as np  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402
from ntl.oofbank import paired_bootstrap  # noqa: E402

REGIMES = {"RUN_LIMIT": (0.133, 0.112), "S10 note": (0.184, 0.155), "cap": (0.30, 0.28)}
COST = (1350.0 + 1819.9, 0.011308 + 0.019887)   # the 0.716's V1_COST: fixed s, s per row (both models)
LEFT = {"1.8 h": 1.8 * 3600, "2.1 h": 2.1 * 3600, "2.4 h": 2.4 * 3600, "2.7 h": 2.7 * 3600}


def planner_cover(texts, cut, left, n_test=4000):
    """The 0.716 planner's cover at a given time left: mean rows per text (his tok_per_char x 1.05, + 30 prefix rows)
    into (left - 180 s reserve) / 1.1, capped at 30%."""
    rows = (np.minimum(np.array([len(t) for t in texts]) * P.P716["tok_per_char"] * 1.05, cut) + 30).mean()
    return min(0.30, max(0.0, ((left - 180) / 1.1 - COST[0]) / COST[1]) / rows / n_test)


def main():
    dflash, dglm = sys.argv[1], sys.argv[2]
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({l: i for i, l in enumerate(X.LABELS)}).to_numpy()
    prompts = train.prompt_id.to_numpy()
    folds = prompt_folds(prompts)
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    zl = np.log(np.clip(X.E.sinkhorn(X.E.blend(members, X.E.CORE)), 1e-12, None))
    score = lambda p: balanced_accuracy(train.model, np.asarray(X.LABELS)[p])
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    nf, ng = P.load_prefix(dflash, "flash", ids), P.load_prefix(dglm, "glm53", ids)
    heads = {}
    for cut in (160, 256, 320):
        D = X.design(X.features(nf, texts, cut), X.features(ng, texts, cut), names, X.HIS["diff_features"])[0]
        heads[cut] = P.oof_head(D, y, folds, P.NEW_C)
    h0 = X.HIS["entropy_ref"]
    st = lambda cut, cover, mult, mode, fable=False: P.stage(zl, heads[cut], cover, mult, h0, fable, mode)
    print(f"stand-in {score(zl.argmax(1)):.4f}", flush=True)

    print("\nGLM-mass order (the 0.716's), balanced accuracy by cover:", flush=True)
    covers = (0.112, 0.133, 0.155, 0.184, 0.20, 0.25, 0.28, 0.30)
    for cut in (160, 320):
        for mult in (1.5, 3):
            for mode in ("revert", "return"):
                row = "  ".join(f"{c:.3f}:{score(st(cut, c, mult, mode)):.4f}" for c in covers)
                print(f"  {cut} {mult:>3g}x {mode:6s} {row}", flush=True)

    print("\nper regime, paired bootstrap by prompt (1000 draws) vs the 0.716's setting (160, revert, 1.5x):", flush=True)
    for reg, (c160, c320) in REGIMES.items():
        ref = st(160, c160, 1.5, "revert")
        print(f"  {reg} (160 at {c160:.1%}, 320 at {c320:.1%}): 0.716 setting {score(ref):.4f}", flush=True)
        for label, p in (("dennis6886 (160, return, 1.5x)", st(160, c160, 1.5, "return")),
                         ("ntl-f716-p320 (320, revert, 1.5x)", st(320, c320, 1.5, "revert")),
                         ("ntl-f716-p320-fr (320, return, 1.5x)", st(320, c320, 1.5, "return")),
                         ("320, return, 3x", st(320, c320, 3, "return")),
                         ("160, return, 3x", st(160, c160, 3, "return"))):
            g = paired_bootstrap(y, p, ref, prompts, n=1000)
            print(f"    {label:38s} {score(p):.4f} {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]", flush=True)

    print("\nplanner covers at a given time left, and the 256 / 320 heads (return) vs 160 + return (dennis6886):", flush=True)
    for lab, left in LEFT.items():
        cov = {cut: planner_cover(texts, cut, left) for cut in (160, 256, 320)}
        ref = st(160, cov[160], 1.5, "return")
        out = [f"  {lab}: covers " + " ".join(f"{c}:{v:.3f}" for c, v in cov.items()) + f"; 160+return {score(ref):.4f}"]
        for cut in (256, 320):
            for mult in (1.5, 3):
                g = paired_bootstrap(y, st(cut, cov[cut], mult, "return"), ref, prompts, n=1000)
                out.append(f"    {cut} {mult:g}x {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]")
        print("\n".join(out), flush=True)

    print("\nFable routing (mass + 0.35 min(P(fable), mass)) vs the GLM-mass order, same head / cover / mode:", flush=True)
    for reg, (c160, c320) in REGIMES.items():
        for cut, c in ((160, c160), (320, c320)):
            a, b = st(cut, c, 1.5, "return", True), st(cut, c, 1.5, "return")
            g = paired_bootstrap(y, a, b, prompts, n=1000)
            print(f"  {reg:9s} {cut} at {c:.1%}, return 1.5x: {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]", flush=True)


if __name__ == "__main__":
    main()
