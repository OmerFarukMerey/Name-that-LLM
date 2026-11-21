"""exp063: the GLM stage's cover under a stronger blend, out of fold.

exp062 found the 320-token head gains from a blend ~2-4.5x stronger than estopadilla's (sanpier's entropy_ref is ~6x).
The stage still scores only the top 15% by GLM mass. A stronger blend overturns the stack more often, so a wider (or
narrower) cover may now pay. This sweeps cover x strength at L320 under the soft's stage (GLM-mass order) and the
0.704's (Fable routing), non-GLM stage results reverted; reference: L320 at 15% and 6.4x (sanpier's 0.709 recipe).

    python -I experiments/exp063_cover_strength.py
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

COVERS = (0.10, 0.12, 0.15, 0.16, 0.18, 0.20, 0.22, 0.30)
MULTS = (1, 2, 3, 6.4)
TEST_ROWS = 4000  # the hidden rerun's size (docs/competition.md)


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
    X320, _ = X.design(X.features(sf, texts, 320), X.features(sg, texts, 320), names, X.HIS["diff_features"])
    ll = X.oof_head(X320, y, folds, X.HIS["C"])
    h0 = X.HIS["entropy_ref"]
    glm = np.isin(y, X.GLM)
    print(f"stand-in stack {score(zl.argmax(1)):.4f}; GLM share {glm.mean():.3f}", flush=True)
    # v1_stage.py's work bound: estimated token rows per text, summed in stage order, must stay <= 130,000
    rows_i = np.minimum(np.array([len(t) for t in texts]) * 0.235 * 1.05, 320) + 13
    order = np.argsort(-np.exp(zl[:, X.GLM]).sum(1), kind="stable")
    for cover in COVERS:
        k = int(cover * len(zl))
        print(f"  cover {cover:.2f}: {rows_i[order[:k]].mean():.0f} token rows per text, ~"
              f"{rows_i[order[:k]].mean() * cover * TEST_ROWS / 1000:.0f}k on {TEST_ROWS} test texts", flush=True)
    for fable in (False, True):
        ref = S.blend(zl, ll, 0.15, 6.4, h0, fable)
        print(f"\n{'Fable routing' if fable else 'GLM-mass order (soft)'}: L320 cover 0.15 6.4x {score(ref):.4f}",
              flush=True)
        for mult in MULTS:
            for cover in COVERS:
                p = S.blend(zl, ll, cover, mult, h0, fable)
                g = paired_bootstrap(y, p, ref, prompts, n=1000)
                print(f"  {mult:>4g}x cover {cover:.2f} {score(p):.4f}  vs ref: {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]  "
                      f"({int((p != ref).sum())} rows differ, {int(np.isin(p, X.GLM).sum())} GLM calls)", flush=True)


if __name__ == "__main__":
    main()
