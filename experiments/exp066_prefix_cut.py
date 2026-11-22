"""exp066: longer and multi-cut heads under estopadilla's user-turn prefix, at the cover the row budget allows.

exp065's best head was new320 (alone 0.239 vs new256 0.231, new160 0.208). Our ntl-glmllp-{flash,glm53} run keeps 512
tokens, so two cheap follow-ups need no new GPU run:
  new512: the same 54 features of the first 512 tokens (nearly the whole text: passages are 36-274 words);
  multi:  new160's and new320's features side by side in one logistic regression (108 columns). At test time both come
          from the same 320-token scores, so the stage costs the same as new320.
A longer cut buys fewer texts: the stage scores texts in priority order until 130,000 GLM rows (text tokens up to the
cut + 30 prefix rows) on the ~4,000-text test. The train stand-in scales the budget to its 2,699 texts and reports the
cover each cut reaches. Every head is blended under Fable routing with fable_return, as the 11-22 candidates.

    python -I experiments/exp066_prefix_cut.py <ntl-glmllp-flash output dir> <ntl-glmllp-glm53 output dir>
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

ROWS, N_TEST = 130000, 4000
MULTS = (1.5, 2, 3, 4.5, 6.4)
COVERS = (0.15, 0.18, 0.20)


def budget_cover(zl, texts, cut, fable):
    """The cover the stage reaches on the train stand-in: texts in priority order while their rows fit the budget."""
    mass = np.exp(zl[:, X.GLM]).sum(1)
    priority = mass + 0.35 * np.minimum(np.exp(zl[:, P.FABLE]), mass) if fable else mass
    order = np.argsort(-priority, kind="stable")
    rows = np.minimum(np.array([len(t) for t in texts]) * P.P716["tok_per_char"] * 1.05, cut) + P.P716["prefix_rows"]
    return (np.cumsum(rows[order]) <= ROWS * len(texts) / N_TEST).sum() / len(texts)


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
    of, og = X.load_scores("flash", ids)[0], X.load_scores("glm53", ids)[0]
    ntok = np.array([len(s) for s in nf])
    print(f"text tokens: median {np.median(ntok):.0f}, > 160: {(ntok > 160).mean():.3f}, > 320: {(ntok > 320).mean():.3f},"
          f" > 512: {(ntok > 512).mean():.3f}", flush=True)
    M = {}
    for cut in (160, 320, 512):
        M[cut] = X.design(X.features(nf, texts, cut), X.features(ng, texts, cut), names, X.HIS["diff_features"])[0]
    designs = {"new320": M[320], "new512": M[512], "multi": np.hstack([M[160], M[320]]),
               "multi512": np.hstack([M[160], M[512]])}
    cuts = {"new320": 320, "new512": 512, "multi": 320, "multi512": 512}
    heads = {}
    for name, D in designs.items():
        heads[name] = P.oof_head(D, y, folds, P.NEW_C)
        print(f"  head {name}: alone {score(heads[name].argmax(1)):.4f}", flush=True)
    old320 = X.design(X.features(of, texts, 320), X.features(og, texts, 320), names, X.HIS["diff_features"])[0]
    h0 = X.HIS["entropy_ref"]
    ref = P.stage(zl, P.oof_head(old320, y, folds, X.HIS["C"]), 0.15, 6.4, h0, True, "revert")
    cand = P.stage(zl, heads["new320"], 0.18, 3, h0, True, "return")
    print(f"stand-in {score(zl.argmax(1)):.4f}; reference (old320, 0.15, 6.4x, revert) {score(ref):.4f}; "
          f"p320-fr stand-in (new320, 0.18, 3x, return) {score(cand):.4f}", flush=True)
    for name, D in designs.items():
        bc = min(budget_cover(zl, texts, cuts[name], True), 0.20)
        print(f"\n{name}: budget cover {bc:.3f}; balanced accuracy minus the reference (fable_return)", flush=True)
        for mult in MULTS:
            row = [score(P.stage(zl, heads[name], c, mult, h0, True, "return")) - score(ref) for c in COVERS + (bc,)]
            print(f"  {mult:>4g}x  " + "  ".join(f"{c:.3f}:{r:+.4f}" for c, r in zip(COVERS + (bc,), row)), flush=True)
    print("\npaired bootstraps vs the p320-fr stand-in (1000 draws, by prompt), at each head's budget cover:", flush=True)
    for name in ("new512", "multi", "multi512"):
        bc = min(budget_cover(zl, texts, cuts[name], True), 0.20)
        for mult in (2, 3, 4.5):
            p = P.stage(zl, heads[name], bc, mult, h0, True, "return")
            g = paired_bootstrap(y, p, cand, prompts, n=1000)
            print(f"  {name} cover {bc:.3f} {mult:g}x: {score(p):.4f} {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]", flush=True)


if __name__ == "__main__":
    main()
