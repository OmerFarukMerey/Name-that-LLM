"""exp071: estopadilla's prefix C for GLM-5.3-Flash only. His "0.717 | Robust GLM V1 on Two Bases" (3.4) reads the texts
after the 0.716's prefix with a one-sentence reasoning block in place of the empty <think></think>: +0.0056 at W 1 on
800 texts (both models, 160 tokens), +0.0033 nested, parked below his +0.008 rule. Both models on all train would take
~18,000 s of GPU, more than this week's quota left, so ntl-glmllpc-flash scores Flash only (cut 512, the same settings
and row order as ntl-glmllp-flash), and GLM-5.3 keeps prefix B.

Out of fold by prompt, 4 fold splits, the stand-in stack, mass order, unguarded return, 30% cover (the hidden run's
cap): his-recipe heads (54 features, C 0.05) on
  B     Flash B + GLM-5.3 B (our refit of the 0.716's member, at 160 / 320 tokens; #135 is B at 320)
  CB    Flash C + GLM-5.3 B
  BCB   both Flash views + GLM-5.3 B (Flash read twice: twice Flash's test time)
alone and blended at 1.5x / 2x / 3x; paired bootstrap against B at the same cut, 1.5x.

    python -I experiments/exp071_prefix_c_flash.py <ntl-glmllp-flash out> <ntl-glmllpc-flash out> <ntl-glmllp-glm53 out>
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
from ntl.oofbank import paired_bootstrap  # noqa: E402

COVER, SEEDS, MULTS = 0.30, (None, 1, 2, 3), (1.5, 2, 3)


def main():
    dflash, dflash_c, dglm = sys.argv[1], sys.argv[2], sys.argv[3]
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({l: i for i, l in enumerate(X.LABELS)}).to_numpy()
    prompts = train.prompt_id.to_numpy()
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    zl = np.log(np.clip(X.E.sinkhorn(X.E.blend(members, X.E.CORE)), 1e-12, None))
    score = lambda p: balanced_accuracy(train.model, np.asarray(X.LABELS)[p])
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    nf, nfc, ng = (P.load_prefix(dflash, "flash", ids), P.load_prefix(dflash_c, "flash", ids),
                   P.load_prefix(dglm, "glm53", ids))
    h0 = X.HIS["entropy_ref"]
    gap = np.array([a[:, 0].astype(np.float64).mean() - b[:, 0].astype(np.float64).mean() for a, b in zip(nfc, nf)])
    print(f"Flash C - B mean log-prob per text: median {np.median(gap):+.4f}, mean {gap.mean():+.4f}", flush=True)
    for cut in (160, 320):
        fb, fc, g = X.features(nf, texts, cut), X.features(nfc, texts, cut), X.features(ng, texts, cut)
        D = {"B": X.design(fb, g, names, X.HIS["diff_features"])[0],
             "CB": X.design(fc, g, names, X.HIS["diff_features"])[0]}
        D["BCB"] = np.hstack([D["B"], X.design(fc, g, names, X.HIS["diff_features"])[0][:, :len(names)]])
        corr = [np.corrcoef([r[c] for r in fb], [r[c] for r in fc])[0, 1] for c in names]
        print(f"\ncut {cut}: Flash B/C feature correlation median {np.median(corr):.3f} (min {np.min(corr):.3f})",
              flush=True)
        for seed in SEEDS:
            folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
            H = {k: P.oof_head(v, y, folds, 0.05) for k, v in D.items()}
            ref = S.run(zl, [H["B"]], [COVER], 1.5, h0)
            row = " ".join(f"{k}:{score(h.argmax(1)):.4f}" for k, h in H.items())
            row += "  stage " + " ".join(f"{k}@{m:g}x:{score(S.run(zl, [H[k]], [COVER], m, h0)) - score(ref):+.4f}"
                                         for k in ("B", "CB", "BCB") for m in MULTS)
            print(f"  folds {seed}: B@1.5x {score(ref):.4f}; alone {row}", flush=True)
            if seed is None:
                for k in ("CB", "BCB"):
                    g_ = paired_bootstrap(y, S.run(zl, [H[k]], [COVER], 1.5, h0), ref, prompts, n=1000)
                    print(f"    {k} 1.5x vs B 1.5x: {g_[0]:+.4f} [{g_[1]:+.4f},{g_[2]:+.4f}]", flush=True)


if __name__ == "__main__":
    main()
