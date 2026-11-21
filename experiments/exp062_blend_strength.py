"""exp062: the GLM stage's effective blend weight w = W / T' at the 320-token cut, out of fold.

sanpier's public 0.709 (the soft 0.702 + a 320-token head) ships entropy_ref 2.37 where estopadilla's head has 0.569.
v1_stage.py tempers the stack to entropy_ref to get T' and blends zl + (W / T') * ll, so the higher entropy_ref is a
~6x stronger blend (stand-in: w 2.33 vs 0.37). This sweeps w with his recipe refitted at L320 (out of fold) under the
soft's stage (GLM-mass order, cover 0.15, non-GLM stage results reverted) and the 0.704's (Fable routing).

    python -I experiments/exp062_blend_strength.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv.append("revert")
import exp058_stage_w_fable as S  # noqa: E402
import numpy as np  # noqa: E402

X = S.X
from ntl.cv import prompt_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402
from ntl.oofbank import paired_bootstrap  # noqa: E402

H = {"his 0.569": X.HIS["entropy_ref"], "sanpier 2.368": 2.3677449936232726}


def main():
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({l: i for i, l in enumerate(X.LABELS)}).to_numpy()
    prompts = train.prompt_id.to_numpy()
    sf, _ = X.load_scores("flash", ids)
    sg, _ = X.load_scores("glm53", ids)
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    folds = prompt_folds(prompts)
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    zl = np.log(np.clip(X.E.sinkhorn(X.E.blend(members, X.E.CORE)), 1e-12, None))
    score = lambda p: balanced_accuracy(train.model, np.asarray(X.LABELS)[p])
    heads = {}
    for cut in (160, 320):
        Xc, _ = X.design(X.features(sf, texts, cut), X.features(sg, texts, cut), names, X.HIS["diff_features"])
        heads[cut] = X.oof_head(Xc, y, folds, X.HIS["C"])
    h0 = X.HIS["entropy_ref"]
    t0 = X.match_temperature(zl, h0)
    print(f"stand-in stack {score(zl.argmax(1)):.4f}; T' at entropy_ref 0.569 = {t0:.3f} (w = {1 / t0:.3f}), at 2.368 = "
          f"{X.match_temperature(zl, H['sanpier 2.368']):.3f}", flush=True)
    for fable in (False, True):
        ref = S.blend(zl, heads[160], 0.15, 1.0, h0, fable)
        print(f"\n{'Fable routing' if fable else 'GLM-mass order (soft)'}: L160 his W (w {1 / t0:.2f}) {score(ref):.4f}",
              flush=True)
        for cut in (160, 320):
            for mult in (1, 2, 3, 4.5, 6.4, 9, 13):
                p = S.blend(zl, heads[cut], 0.15, mult, h0, fable)   # W = mult at his entropy_ref: w = mult / T'
                g = paired_bootstrap(y, p, ref, prompts, n=1000)
                print(f"  L{cut} w {mult / t0:5.2f} ({mult:>4g}x) {score(p):.4f}  vs L160 x1: {g[0]:+.4f} "
                      f"[{g[1]:+.4f},{g[2]:+.4f}]  ({int((p != ref).sum())} rows differ, "
                      f"{int(np.isin(p, X.GLM).sum())} GLM calls)", flush=True)


if __name__ == "__main__":
    main()
