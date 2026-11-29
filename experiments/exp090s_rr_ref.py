"""exp090s: a third reader inside the GLM head. The top of the GLM queue holds most claude-fable-5 passages (122 of 149
in the top 0.20) and #143's reread gains mainly by moving Fable / Opus-4.8 passages off GLM. A neutral reference
likelihood may separate "predictable to every model" from "predictable to GLM": Qwen3-4B-Base (attached to the
queue-ramp notebook; ntl-refll's train run, text only, first 160 tokens) gives 24 PB-115 single-model columns, the 13
extra single-model columns, and GLM - reference contrasts on 8 features for each GLM model (tokenizers differ, so
per-text aggregates only): Q, 61 columns. exp050 found nothing for it outside the GLM rows; here it joins the heads:
  BQ         PB-115 + Q on the whole cover
  RR         B+RR on the top f, B elsewhere (#143)
  RRQ        B+RR+Q on the top f, B elsewhere
  RRQ|BQ     B+RR+Q on the top f, B+Q on the rest of the cover
Cross-run as exp090x for the GLM columns (the reference run is deterministic, the same on both sides), cover 0.40,
heads entropy-matched to B. "reverse" swaps the sides.

    python experiments/exp090s_rr_ref.py [reverse]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp079_lv724_clean as C  # noqa: E402
import exp081_lv727_knobs as K  # noqa: E402
import exp083_queue_ramp_cover as Q  # noqa: E402
import exp087_prefix_r as R87  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from exp072_test_mix import draw  # noqa: E402
from exp088g_rr_partial import mix  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E, P = C.X, C.B, C.E, C.P
GR = C.R / "outputs" / "glm_runs"
LUMI = C.R / "outputs" / "pb115_lumibee"
FRACS = (0.20,)


def feats(scores):
    return X.features(scores, C.texts, B.CUT)


def ref_block(rf, flash, glm):
    """Q: the reference's single-model columns + GLM - reference contrasts (per-text features of each run)."""
    single = pd.DataFrame(rf)[C.names].to_numpy(np.float64)
    contrast = [np.array([[a[n] - b[n] for n in X.RDIFF] for a, b in zip(g, rf)]) for g in (flash, glm)]
    return single, np.hstack(contrast)


def main():
    ids = C.ids
    q4 = X.load_ref("q4b", ids)
    rf = feats(q4)
    extra = np.asarray([B.single_extra(s[:B.CUT]) for s in q4], dtype=np.float64)
    lumi = {t: pd.read_csv(LUMI / f"{t}_features.csv", dtype={"id": str}).set_index("id").loc[ids] for t in ("flash", "glm53")}
    lumi_rows = {t: lumi[t].to_dict("records") for t in lumi}
    ours = {t: feats(P.load_prefix(GR / f"dl_glmllp_{t}/out", t, ids)) for t in ("flash", "glm53")}

    def qcols(fl, gl):
        single, con = ref_block(rf, fl, gl)
        M = np.hstack([single, extra, con])
        assert np.isfinite(M).all()
        return M

    side = {"fit": dict(B=C.lumi_design(LUMI)[0], R=C.run_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out")[0],
                        Q=qcols(lumi_rows["flash"], lumi_rows["glm53"])),
            "sc": dict(B=C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")[0],
                       R=C.run_design(GR / "dl_ntl_glmllpr160s1_flash/out", GR / "dl_ntl_glmllpr160s1_glm53/out")[0],
                       Q=qcols(ours["flash"], ours["glm53"]))}
    if "reverse" in sys.argv[1:]:
        side = {"fit": side["sc"], "sc": side["fit"]}
    des = {"B": lambda s: s["B"], "BQ": lambda s: np.hstack([s["B"], s["Q"]]),
           "BR": lambda s: np.hstack([s["B"], s["R"]]), "BRQ": lambda s: np.hstack([s["B"], s["R"], s["Q"]])}
    y, prompts, texts = C.y, C.prompts, C.texts
    S = E.style(texts)
    flags = (np.array([" — " in t for t in texts]), np.array(["’" in t for t in texts]), np.array(["—" in t for t in texts]))
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    pb = X.E.blend(members, X.E.CORE)
    zl = np.log(np.clip(X.E.sinkhorn(pb), 1e-12, None))
    h0 = X.HIS["entropy_ref"]
    score = lambda p, yy=C.train.model: balanced_accuracy(yy, np.asarray(C.LABELS)[p])
    every = np.ones(len(y), bool)
    run = lambda z, L, ev, fl: C.pipeline(z, Q.update(z, L, B.m3_from_ll18(L), 0.50, True, h0, 0.40), ev, fl, "broad", True)

    def variants(z, L):
        out = {"BQ": L["BQ"]}
        for f in FRACS:
            out[f"RR f{f:.2f}"] = mix(z, L["B"], L["BR"], f)
            out[f"RRQ f{f:.2f}"] = mix(z, L["B"], L["BRQ"], f)
            out[f"RRQ|BQ f{f:.2f}"] = mix(z, L["BQ"], L["BRQ"], f)
        return out

    lab = np.asarray(C.LABELS)
    acc, keep0 = {}, None
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        L = {k: K.ll18(folds, d(side["fit"]), d(side["sc"]), every) for k, d in des.items()}
        h = float(-(np.exp(L["B"]) * L["B"]).sum(1).mean())
        L = {k: v if k == "B" else R87.match_entropy(v, h) for k, v in L.items()}
        p0 = run(zl, L["B"], ev, flags)
        ref = score(p0)
        parts = []
        for tag, Lv in variants(zl, L).items():
            p = run(zl, Lv, ev, flags)
            d = score(p) - ref
            acc.setdefault(tag, []).append(d)
            parts.append(f"{tag} {d:+.4f}")
            if seed is None:
                rec = {l: np.mean(p[y == i] == i) - np.mean(p0[y == i] == i) for i, l in enumerate(lab)}
                print(f"  {tag} recall moves: " + " ".join(f"{l} {v:+.3f}" for l, v in rec.items() if abs(v) >= 0.01),
                      flush=True)
        print(f"folds {seed}: B {ref:.4f} | " + " | ".join(parts), flush=True)
        if seed is None:
            keep0 = (L, ev)
    print("\nreplay vs B at cover 0.40, 4 splits: " + " | ".join(
        f"{t} {np.mean(v):+.4f} ({sum(d > 0 for d in v)}/4)" for t, v in acc.items()), flush=True)
    L, ev0 = keep0
    for how in ("k2", "mix"):
        rng = np.random.default_rng(0)
        res = {}
        for _ in range(200):
            idx = draw(rng, prompts, y, how)
            z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
            yy = np.asarray(C.LABELS)[y[idx]]
            fl = tuple(a[idx] for a in flags)
            Li = {k: v[idx] for k, v in L.items()}
            r0 = score(run(z, Li["B"], ev0[idx], fl), yy)
            for tag, Lv in variants(z, Li).items():
                res.setdefault(tag, []).append(score(run(z, Lv, ev0[idx], fl), yy) - r0)
        print(f"{how} draws vs B: " + "  ".join(f"{t} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%})"
                                                for t, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
