"""exp068: the prefix head's regularisation. His member and our refits use C = 0.05 (his ll_model.json); train has all
18 models for every prompt, so class weights are moot and C is the one free knob of the recipe. Out of fold by prompt,
the head alone and after the stage (return, 1.5x and 3x) in both orders: GLM mass (the 0.716) at 20% and 30%, Fable
routing (our 0.704 line) at 18% (the 130k-row budget at 320 tokens) and 20%.
Exports heads/prefix_new160_c03.json: the 160-token refit at C 0.3 on all train (exp065's export, his prefix keys).

    python -I experiments/exp068_prefix_head_c.py <ntl-glmllp-flash output dir> <ntl-glmllp-glm53 output dir>
        [--export C ...]   only export heads/prefix_new160_c<C>.json (e.g. --export 1 writes prefix_new160_c1.json)
"""

import json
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

CS = (0.01, 0.02, 0.05, 0.1, 0.3, 1.0)


def export_160(D, cols, y, C):
    """heads/prefix_new160_c<C>.json (C 0.3 -> c03): the 160-token refit at C on all train, with his prefix keys."""
    name = f"prefix_new160_c{C:g}".replace("0.", "0")
    keys = {k: P.P716[k] for k in ("prefix", "user_template", "prefix_rows", "tok_per_char")}
    X.export(name, D, cols, y, C, P.P716["W"],
             note=f": user-turn prefix (estopadilla's 0.716), 160 tokens, C {C:g} (exp068), our ntl-glmllp run")
    path = X.OUT / "heads" / f"{name}.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), max_text_tokens=160, **keys)), encoding="utf-8")


def main():
    dflash, dglm = sys.argv[1], sys.argv[2]
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({l: i for i, l in enumerate(X.LABELS)}).to_numpy()
    prompts = train.prompt_id.to_numpy()
    folds = prompt_folds(prompts)
    print("rows per class:", np.bincount(y).min(), "-", np.bincount(y).max(), flush=True)
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    zl = np.log(np.clip(X.E.sinkhorn(X.E.blend(members, X.E.CORE)), 1e-12, None))
    score = lambda p: balanced_accuracy(train.model, np.asarray(X.LABELS)[p])
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    nf, ng = P.load_prefix(dflash, "flash", ids), P.load_prefix(dglm, "glm53", ids)
    if "--export" in sys.argv:
        D, cols = X.design(X.features(nf, texts, 160), X.features(ng, texts, 160), names, X.HIS["diff_features"])
        assert cols == P.P716["features"]
        for C in map(float, sys.argv[sys.argv.index("--export") + 1:]):
            export_160(D, cols, y, C)
        return
    h0 = X.HIS["entropy_ref"]
    settings = [("mass", False, 0.20), ("mass", False, 0.30), ("routing", True, 0.18), ("routing", True, 0.20)]
    for cut in (160, 320):
        D, cols = X.design(X.features(nf, texts, cut), X.features(ng, texts, cut), names, X.HIS["diff_features"])
        if cut == 160:
            assert cols == P.P716["features"]
            export_160(D, cols, y, 0.3)
        heads = {C: P.oof_head(D, y, folds, C) for C in CS}
        print(f"\n{cut} tokens: head alone " + "  ".join(f"C{C:g}:{score(h.argmax(1)):.4f}" for C, h in heads.items()),
              flush=True)
        for order, fable, cover in settings:
            for mult in (1.5, 3):
                ref = P.stage(zl, heads[0.05], cover, mult, h0, fable, "return")
                row = []
                for C in CS:
                    p = P.stage(zl, heads[C], cover, mult, h0, fable, "return")
                    row.append(f"C{C:g}:{score(p) - score(ref):+.4f}")
                print(f"  {order:7s} {cover:.2f} {mult:>3g}x  (C0.05 {score(ref):.4f})  " + "  ".join(row), flush=True)
        best = max(CS, key=lambda C: np.mean([score(P.stage(zl, heads[C], c, m, h0, f, "return"))
                                              for _, f, c in settings for m in (1.5, 3)]))
        if best != 0.05:
            for order, fable, cover in settings:
                a = P.stage(zl, heads[best], cover, 1.5, h0, fable, "return")
                b = P.stage(zl, heads[0.05], cover, 1.5, h0, fable, "return")
                g = paired_bootstrap(y, a, b, prompts, n=1000)
                print(f"  best C{best:g} vs C0.05, {order} {cover:.2f} 1.5x: {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]",
                      flush=True)


if __name__ == "__main__":
    main()
