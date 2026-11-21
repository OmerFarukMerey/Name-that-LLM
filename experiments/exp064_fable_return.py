"""exp064: areebbb's "fable_return" rule, out of fold.

areebbb's public notebook (titled 0.709) runs the 0.704's apex post-processing on the pre-stage logits, so the stage's
output survives only where it says GLM (exp058's "revert"); its rule also keeps a stage call of claude-fable-5 when the
base said GLM, the stage raised the Fable-minus-best-GLM margin by >= 0.30 and that margin ends >= 0.25. This scores the
rule (and nearby thresholds) at L320 under Fable routing against plain revert and against no revert (our #128 line uses
the post-stage logits, so nothing is reverted). Caveat: the margins are on the stand-in stack's log-probabilities; the
notebook's are on the real stack's logits, so the thresholds need not transfer one to one.

    python -I experiments/exp064_fable_return.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp058_stage_w_fable as S  # noqa: E402
import numpy as np  # noqa: E402

X = S.X
from ntl.cv import prompt_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402
from ntl.oofbank import paired_bootstrap  # noqa: E402

RULES = ((0.30, 0.25), (0.0, 0.0), (0.15, 0.0), (0.30, 0.0), (0.50, 0.25), (0.30, 0.50), (1.0, 0.5))


def stage(zl, ll, cover, mult, h_ref):
    """v1_stage.py under Fable routing: (stage argmax, blended log-probs on the selected rows, selected mask)."""
    mass = np.exp(zl[:, X.GLM]).sum(1)
    priority = mass + 0.35 * np.minimum(np.exp(zl[:, S.FABLE]), mass)
    sel = np.argsort(-priority, kind="stable")[:int(cover * len(zl))]
    post = zl.copy()
    post[sel] = zl[sel] + mult / X.match_temperature(zl, h_ref) * ll[sel]
    return post.argmax(1), post


def margin(z):
    return z[:, S.FABLE] - z[:, X.GLM].max(1)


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
    base = zl.argmax(1)
    base_glm = np.isin(base, X.GLM)
    print(f"stand-in stack {score(base):.4f}", flush=True)
    for cover in (0.15, 0.20):
        for mult in (6.4, 9.6):
            out, post = stage(zl, ll, cover, mult, h0)
            keep = np.isin(out, X.GLM)
            revert = np.where(keep, out, base)
            fab = (out == S.FABLE) & base_glm
            d, a = margin(post) - margin(zl), margin(post)
            print(f"\ncover {cover:.2f} {mult:g}x: no revert {score(out):.4f}, revert {score(revert):.4f}; "
                  f"{int(fab.sum())} stage GLM->Fable flips ({int((y[fab] == S.FABLE).sum())} right)", flush=True)
            g = paired_bootstrap(y, out, revert, prompts, n=1000)
            print(f"  no revert vs revert: {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]", flush=True)
            for dmin, amin in RULES:
                ret = fab & (d >= dmin) & (a >= amin)
                p = np.where(keep | ret, out, base)
                g = paired_bootstrap(y, p, revert, prompts, n=1000)
                print(f"  return d>={dmin:.2f} a>={amin:.2f}: {score(p):.4f} vs revert {g[0]:+.4f} "
                      f"[{g[1]:+.4f},{g[2]:+.4f}]  ({int(ret.sum())} kept, {int((y[ret] == S.FABLE).sum())} right)",
                      flush=True)


if __name__ == "__main__":
    main()
