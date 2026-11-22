"""exp065: estopadilla's user-turn GLM prefix (his public 0.716), out of fold.

His 0.716 changes the GLM likelihood stage of the 0.701: the stage keeps what fits instead of falling back, and GLM
reads each text after '<|system|>Reasoning Effort: Low<|user|>Write a single paragraph of about {n_words} words, with no
title or headings.' (prvsiyan's idea), with a 160-token head refit on train features under that prefix.

Our kernels ntl-glmllp-{flash,glm53} (kaggle/glmll/build_glmll.py prefix) score every train text under that prefix
with his run_pipeline.py and ntl-segrun, cut at 512. Heads fitted out of fold by prompt:
  old160 / old320: our "Reasoning Effort: Max", empty user turn (the 0.704's and our 0.710's features);
  new160 / new256 / new320: the user-turn prefix (C 0.05, his member's).
Each is blended into the stand-in stack over cover x strength under Fable routing, with the apex step's revert
(non-GLM stage calls go back to the base) and with exp064's fable_return. Reference: old320 at cover 0.15, 6.4x,
Fable routing, revert (our 0.710's stage). Strength is relative to his entropy_ref 0.569 at W 1 (his member: 1.5x).
Exports heads/prefix_new160.json and prefix_new320.json (fit on all train, with his prefix keys) for build_ntl40.py.

    python -I experiments/exp065_user_prefix.py <ntl-glmllp-flash output dir> <ntl-glmllp-glm53 output dir>
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp050_glm_ll_head as X  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402
from ntl.oofbank import paired_bootstrap  # noqa: E402

FABLE = X.LABELS.index("claude-fable-5")
COVERS = (0.15, 0.18, 0.20, 0.22, 0.25, 0.30)
MULTS = (1, 1.5, 2, 3, 4.5, 6.4, 9.6)
NEW_C = 0.05   # his prefix member's C (ll_model.json)
P716 = json.loads((Path(__file__).resolve().parents[1] / "kaggle" / "glmll" / "v1src716" / "ll_model.json").read_text())


def load_prefix(d, tag, ids):
    """Per-token scores of `ids` from a run_pipeline.py output dir (the npz's ids are an object array, never unpickled:
    the features CSV lists the same texts in the same order)."""
    z = np.load(Path(d) / f"{tag}_scores.npz", allow_pickle=False)
    order = pd.read_csv(Path(d) / f"{tag}_features.csv", dtype={"id": str}, usecols=["id", "n_tok"])
    off = z["offsets"]
    assert len(order) == len(off) - 1 and (np.diff(off) == order.n_tok.to_numpy()).all()
    pos = {k: i for i, k in enumerate(order.id)}
    scores = z["scores"]   # read once: each z["scores"] decompresses a new copy that every slice would keep alive
    return [scores[off[pos[i]]:off[pos[i] + 1]] for i in ids]


def oof_head(M, y, folds, C):
    """X.oof_head, with the classes a fold's train part lacks left at log 1e-6."""
    ll = np.full((len(y), 18), np.log(1e-6))
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        sc, lr = X.fit(M[tr], y[tr], C)
        ll[np.ix_(va, lr.classes_)] = lr.predict_log_proba(sc.transform(M[va]))
    return ll


def stage(zl, ll, cover, mult, h_ref, fable, mode):
    """v1_stage.py on one test; mode: 'plain' (stage argmax), 'revert' (non-GLM stage calls revert to the base, as the
    apex step does), 'return' (revert, but a base-GLM text the stage calls claude-fable-5 keeps it: exp064)."""
    mass = np.exp(zl[:, X.GLM]).sum(1)
    priority = mass + 0.35 * np.minimum(np.exp(zl[:, FABLE]), mass) if fable else mass
    sel = np.argsort(-priority, kind="stable")[:int(cover * len(zl))]
    base = zl.argmax(1)
    out = base.copy()
    out[sel] = (zl[sel] + mult / X.match_temperature(zl, h_ref) * ll[sel]).argmax(1)
    if mode == "plain":
        return out
    keep = np.isin(out, X.GLM)
    if mode == "return":
        keep |= (out == FABLE) & np.isin(base, X.GLM)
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
    of, og = X.load_scores("flash", ids)[0], X.load_scores("glm53", ids)[0]
    nf, ng = load_prefix(dflash, "flash", ids), load_prefix(dglm, "glm53", ids)
    agree = np.mean([len(a) == len(b) for a, b in zip(nf, of)])
    print(f"token counts agree with our old-prefix run on {agree:.3f} of the texts", flush=True)
    for t, s in (("flash", nf), ("glm53", ng)):
        o = of if t == "flash" else og
        d = np.mean([abs(a[:160, 0].mean() - b[:160, 0].mean()) for a, b in zip(s, o)])
        print(f"  {t}: mean |lp_mean(new) - lp_mean(old)| at 160 tokens {d:.3f} nats", flush=True)
    designs, heads = {}, {}
    for name, (fl, gl, cut, C) in {"old160": (of, og, 160, X.HIS["C"]), "old320": (of, og, 320, X.HIS["C"]),
                                   "new160": (nf, ng, 160, NEW_C), "new256": (nf, ng, 256, NEW_C),
                                   "new320": (nf, ng, 320, NEW_C)}.items():
        M, cols = X.design(X.features(fl, texts, cut), X.features(gl, texts, cut), names, X.HIS["diff_features"])
        designs[name] = M
        heads[name] = oof_head(M, y, folds, C)
        print(f"  head {name}: alone {score(heads[name].argmax(1)):.4f}", flush=True)
    assert cols == P716["features"]
    # his member (fit on his own run of all train) on our features: in-sample for him, so only agreement is checked
    z = ((designs["new160"] - np.asarray(P716["mean"])) / np.asarray(P716["scale"])) @ np.asarray(P716["coef"]).T \
        + np.asarray(P716["intercept"])
    his = z[:, [P716["classes"].index(c) for c in X.LABELS]].argmax(1)
    sc, lr = X.fit(designs["new160"], y, NEW_C)
    ours = lr.predict(sc.transform(designs["new160"]))
    print(f"his prefix member on our new160 features: argmax agrees with our all-train refit on {(his == ours).mean():.3f}"
          f", in-sample balanced accuracy {score(his):.4f} (ours {score(ours):.4f})", flush=True)

    h0 = X.HIS["entropy_ref"]
    print(f"stand-in stack {score(zl.argmax(1)):.4f}", flush=True)
    ref = stage(zl, heads["old320"], 0.15, 6.4, h0, True, "revert")
    print(f"reference (old320, 0.15, 6.4x, Fable routing, revert) {score(ref):.4f}", flush=True)
    for mode in ("revert", "return"):
        print(f"\nFable routing, {mode}: balanced accuracy minus the reference", flush=True)
        for name in ("new160", "new256", "new320", "old160", "old320"):
            for mult in MULTS:
                row = [score(stage(zl, heads[name], c, mult, h0, True, mode)) - score(ref) for c in COVERS]
                print(f"  {name} {mult:>4g}x  " + "  ".join(f"{c:.2f}:{r:+.4f}" for c, r in zip(COVERS, row)),
                      flush=True)
    print("\npaired bootstraps vs the reference (1000 draws, by prompt):", flush=True)
    for name, cover, mult, mode in (("new160", 0.20, 1.5, "revert"), ("new160", 0.20, 1.5, "return"),
                                    ("new160", 0.20, 3, "revert"), ("new160", 0.20, 3, "return"),
                                    ("new160", 0.20, 6.4, "revert"), ("new160", 0.20, 6.4, "return"),
                                    ("new320", 0.20, 3, "return"), ("new320", 0.20, 6.4, "return"),
                                    ("old320", 0.20, 6.4, "revert"), ("old320", 0.20, 6.4, "return")):
        p = stage(zl, heads[name], cover, mult, h0, True, mode)
        g = paired_bootstrap(y, p, ref, prompts, n=1000)
        print(f"  {name} cover {cover:.2f} {mult:g}x {mode}: {score(p):.4f} {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]",
              flush=True)
    # heads for build_ntl40.py: our refits on our own prefix run (all train), carrying his prefix keys and their cut
    keys = {k: P716[k] for k in ("prefix", "user_template", "prefix_rows", "tok_per_char")}
    for name, cut in (("new160", 160), ("new320", 320)):
        X.export(f"prefix_{name}", designs[name], cols, y, NEW_C, P716["W"],
                 note=f": user-turn prefix (estopadilla's 0.716), {cut} tokens, our ntl-glmllp-{{flash,glm53}} run")
        path = X.OUT / "heads" / f"prefix_{name}.json"
        path.write_text(json.dumps(dict(json.loads(path.read_text()), max_text_tokens=cut, **keys)), encoding="utf-8")


if __name__ == "__main__":
    main()
