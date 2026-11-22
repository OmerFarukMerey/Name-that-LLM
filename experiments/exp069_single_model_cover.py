"""exp069: time, not the member, may bind the 0.716's stage. Its planner pays both GLMs per text (V1_COST: fixed 1350 s
Flash + 1820 s GLM-5.3, then 0.0113 + 0.0199 s per row), so 2.1 h left buys ~18% of the test at 160 tokens. Flash alone
costs 36% as much per row and 43% of the fixed time: the same hours buy over half the test. Out of fold by prompt, with
the stand-in stack, mass order, return (as #134):
  both    his 54-feature layout on both models, at the planner's cover (capped at 30% as his);
  flash   the 24 Flash features only, at Flash's cover (uncapped, and capped at 30 / 45%);
  glm53   the 24 GLM-5.3 features only, at GLM-5.3's cover;
  hybrid  Flash on the top n_f texts, GLM-5.3 on the top n_b <= n_f; texts both scored get the 54-feature head, the rest
          of the Flash texts the Flash head; n_b swept over the split of the same time.
Heads at C 0.3 (exp068) and C 0.05 (his); blend 1x to 3x.

    python -I experiments/exp069_single_model_cover.py <ntl-glmllp-flash output dir> <ntl-glmllp-glm53 output dir>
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

FIX = {"flash": 1350.0, "glm53": 1819.9}       # the 0.716's V1_COST
ROW = {"flash": 0.011308, "glm53": 0.019887}
LEFT = (1.8, 2.1, 2.4, 2.7)                    # hours the stage has on the hidden run (unknown)
MULTS = (1, 1.5, 2, 3)
CUT = 160


def budget_rows(left_h):
    """Rows of model time the planner can spend: (left - 180 s reserve) / 1.1 margin, in seconds."""
    return (left_h * 3600 - 180) / 1.1


def cover_for(left_h, models, rows_per_text, n_test=4000):
    t = budget_rows(left_h) - sum(FIX[m] for m in models)
    return max(0.0, t / sum(ROW[m] for m in models) / rows_per_text / n_test)


def hybrid_split(left_h, frac_b, rows_per_text, n_test=4000):
    """Covers (n_f, n_b) when GLM-5.3 runs on frac_b of the Flash texts: rows*(cf*n_f + cg*n_b) = time left."""
    t = budget_rows(left_h) - FIX["flash"] - FIX["glm53"]
    n_f = max(0.0, t / (ROW["flash"] + frac_b * ROW["glm53"]) / rows_per_text)
    return n_f / n_test, frac_b * n_f / n_test


def run(zl, ll_by_tier, covers, mult, h0):
    """Stage with nested tiers: ll_by_tier = [(ll, cover)] from the widest to the narrowest; each text in the top
    `cover` by GLM mass gets the narrowest tier that covers it. Return mode (a base-GLM text moved to Fable keeps it)."""
    mass = np.exp(zl[:, X.GLM]).sum(1)
    order = np.argsort(-mass, kind="stable")
    base = zl.argmax(1)
    out = base.copy()
    T = X.match_temperature(zl, h0)
    for ll, cover in zip(ll_by_tier, covers):
        sel = order[:int(cover * len(zl))]
        out[sel] = (zl[sel] + mult / T * ll[sel]).argmax(1)
    keep = np.isin(out, X.GLM) | ((out == P.FABLE) & np.isin(base, X.GLM))
    return np.where(keep, out, base)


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
    D, cols = X.design(X.features(nf, texts, CUT), X.features(ng, texts, CUT), names, X.HIS["diff_features"])
    is_f = np.array([c.startswith("flash:") for c in cols])
    is_g = np.array([c.startswith("glm53:") for c in cols])
    rows = (np.minimum(np.array([len(t) for t in texts]) * P.P716["tok_per_char"] * 1.05, CUT) + 30).mean()
    h0 = X.HIS["entropy_ref"]
    print(f"stand-in stack {score(zl.argmax(1)):.4f}; planner rows per text {rows:.1f}", flush=True)
    heads = {}
    for C in (0.05, 0.3):
        for name, m in (("both", slice(None)), ("flash", is_f), ("glm53", is_g)):
            heads[name, C] = P.oof_head(D[:, m], y, folds, C)
            print(f"  head {name} C{C:g} alone {score(heads[name, C].argmax(1)):.4f}", flush=True)
    mass = np.exp(zl[:, X.GLM]).sum(1)
    order = np.argsort(-mass, kind="stable")
    glm_true = np.isin(y, X.GLM)
    for c in (0.1, 0.2, 0.3, 0.45, 0.6, 0.8):
        n = int(c * len(y))
        print(f"  top {c:.0%} by GLM mass holds {glm_true[order[:n]].sum() / glm_true.sum():.1%} of the GLM texts",
              flush=True)

    for left in LEFT:
        cb = min(0.30, cover_for(left, ("flash", "glm53"), rows))
        cf, cg = cover_for(left, ("flash",), rows), cover_for(left, ("glm53",), rows)
        print(f"\n{left} h left: both {cb:.1%} (cap 30%), flash {cf:.1%}, glm53 {cg:.1%}", flush=True)
        ref = run(zl, [heads["both", 0.05]], [cb], 1.5, h0)
        print(f"  his setting (both, C0.05, 1.5x, return) {score(ref):.4f}", flush=True)
        for C in (0.05, 0.3):
            for mult in MULTS:
                r = {"both": run(zl, [heads["both", C]], [cb], mult, h0),
                     "flash": run(zl, [heads["flash", C]], [min(1, cf)], mult, h0),
                     "flash30": run(zl, [heads["flash", C]], [min(0.30, cf)], mult, h0),
                     "flash45": run(zl, [heads["flash", C]], [min(0.45, cf)], mult, h0),
                     "glm53": run(zl, [heads["glm53", C]], [min(1, cg)], mult, h0)}
                for fb in (0.25, 0.5, 0.75):
                    hf, hb = hybrid_split(left, fb, rows)
                    r[f"hyb{fb:g}"] = run(zl, [heads["flash", C], heads["both", C]], [min(1, hf), min(1, hb)],
                                          mult, h0)
                print(f"  C{C:g} {mult:>3g}x  " + "  ".join(f"{k}:{score(v) - score(ref):+.4f}" for k, v in r.items()),
                      flush=True)
        hf, hb = hybrid_split(left, 0.5, rows)
        print(f"  (hyb0.5 = flash {hf:.1%} + both {hb:.1%})", flush=True)
        for name, p in (("flash C0.3 1.5x", run(zl, [heads["flash", 0.3]], [min(1, cf)], 1.5, h0)),
                        ("hyb0.5 C0.3 1.5x", run(zl, [heads["flash", 0.3], heads["both", 0.3]], [min(1, hf), hb],
                                                 1.5, h0)),
                        ("both C0.3 1.5x", run(zl, [heads["both", 0.3]], [cb], 1.5, h0))):
            g = paired_bootstrap(y, p, ref, prompts, n=1000)
            print(f"  {name} vs his: {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]", flush=True)


if __name__ == "__main__":
    main()
