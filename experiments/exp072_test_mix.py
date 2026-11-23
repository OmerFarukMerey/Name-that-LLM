"""exp072: does a test-like draw of train explain the board? Train has 18 answers per prompt and 150 texts per class; the
hidden test has 1-3 answers per prompt and unequal, different public/private class mixes (docs/competition.md; GoPain:
out of fold on 2 answers per prompt tracked the LB at correlation 0.91 over 15 submissions, all 18 at 0.13). The
stage's 30% cover, its temperature match and the stack's Sinkhorn all depend on the set they run on, so each draw
re-runs them on the drawn texts only.

The board so far, on the 0.716 (his 160-token member, C 0.05, W 1.5, 30%, revert): 0.716 itself; + dennis6886's
guarded return 0.719 (return copies 0.717-0.719); + our C 0.3 refit + unguarded return 0.714 (#134). Full out of fold
ranks them the other way (C 0.3 +0.002, return +0.001, guard -0.001). Variants, out-of-fold heads (default folds), the
stand-in stack, mass order, 30%, 1.5x, all against 160 return:
  160rev   his recipe, revert (the 0.716)        160grd   + guarded return (the 0.719)
  160c03   C 0.3 refit, return (#134)            320      our 320-token refit, return (#135)
Draws: "full" (all texts, once); "k2" (2 answers per prompt, uniform); "mix" (1-3 answers per prompt, drawn with class
weights exp(N(0, 0.5)) fresh per draw). Mean difference over the draws, its standard error, and the share of draws > 0.

    python -I experiments/exp072_test_mix.py <ntl-glmllp-flash out> <ntl-glmllp-glm53 out> [draws]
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

COVER, MULT = 0.30, 1.5
G, F = list(X.GLM), P.FABLE


def stage(zl, ll, h0, mode, cover=COVER, mult=MULT):
    """v1_stage.py + the apex step on one set: revert / return / guard (dennis6886: Fable's margin over the best GLM
    grew by >= 0.30 and ends >= 0.25)."""
    mass = np.exp(zl[:, G]).sum(1)
    sel = np.argsort(-mass, kind="stable")[:int(cover * len(zl))]
    post = zl.copy()
    post[sel] = zl[sel] + mult / X.match_temperature(zl, h0) * ll[sel]
    out, base = post.argmax(1), zl.argmax(1)
    keep = np.isin(out, G)
    if mode == "return":
        keep |= (out == F) & np.isin(base, G)
    elif mode == "guard":
        before, after = zl[:, F] - zl[:, G].max(1), post[:, F] - post[:, G].max(1)
        keep |= (out == F) & np.isin(base, G) & (after - before >= 0.30) & (after >= 0.25)
    return np.where(keep, out, base)


def draw(rng, prompts, y, how):
    if how == "full":
        return np.arange(len(y))
    w = np.exp(rng.normal(0, 0.5, 18)) if how == "mix" else np.ones(18)
    idx = []
    for p in np.unique(prompts):
        rows = np.flatnonzero(prompts == p)
        k = 2 if how == "k2" else rng.integers(1, 4)
        pr = w[y[rows]] / w[y[rows]].sum()
        idx.extend(rng.choice(rows, k, replace=False, p=pr))
    return np.sort(np.array(idx))


def main():
    dflash, dglm = sys.argv[1], sys.argv[2]
    n_draws = int(sys.argv[3]) if len(sys.argv) > 3 else 600
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({l: i for i, l in enumerate(X.LABELS)}).to_numpy()
    prompts = train.prompt_id.to_numpy()
    folds = prompt_folds(prompts)
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    pb = X.E.blend(members, X.E.CORE)   # row-wise; the Sinkhorn runs per drawn set
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    nf, ng = P.load_prefix(dflash, "flash", ids), P.load_prefix(dglm, "glm53", ids)
    D = {cut: X.design(X.features(nf, texts, cut), X.features(ng, texts, cut), names, X.HIS["diff_features"])[0]
         for cut in (160, 320)}
    H = {"c05": P.oof_head(D[160], y, folds, 0.05), "c03": P.oof_head(D[160], y, folds, 0.3),
         "320": P.oof_head(D[320], y, folds, 0.05)}
    h0 = X.HIS["entropy_ref"]
    variants = {"160": ("c05", "return"), "160rev": ("c05", "revert"), "160grd": ("c05", "guard"),
                "160c03": ("c03", "return"), "320": ("320", "return")}
    for how in ("full", "k2", "mix"):
        rng = np.random.default_rng(0)
        res = {k: [] for k in variants}
        for _ in range(1 if how == "full" else n_draws):
            idx = draw(rng, prompts, y, how)
            zl = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
            yy = np.asarray(X.LABELS)[y[idx]]
            for k, (h, mode) in variants.items():
                res[k].append(balanced_accuracy(yy, np.asarray(X.LABELS)[stage(zl, H[h][idx], h0, mode)]))
        ref = np.array(res["160"])
        print(f"\n{how}: {len(idx)} texts per draw; 160 return {ref.mean():.4f}", flush=True)
        for k in variants:
            if k == "160":
                continue
            d = np.array(res[k]) - ref
            se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
            print(f"  {k:<7} {d.mean():+.4f} (se {se:.4f}, > 0 in {np.mean(d > 0):.0%}, < 0 in {np.mean(d < 0):.0%})",
                  flush=True)


if __name__ == "__main__":
    main()
