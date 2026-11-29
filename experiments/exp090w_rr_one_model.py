"""exp090w: does the reread need both models? An R row read by GLM-5.3-Flash alone costs ~37% of one read by Flash and
GLM-5.3 (0.0117 vs 0.0312 s per row in the stage's cost model, plus the request), so a Flash-only reread could cover
~2.5x the texts in the same time. exp089 found one-model conditioning negative as a *replacement* reading; here it is
*extra* columns on top of PB-115 under B. Cross-run as exp090x ("reverse" swaps the sides), cover 0.40, heads
entropy-matched to B:
  B+RR   PB-115 + the R reading's 115 columns (both models; exp090, #143)
  B+RF   PB-115 + R Flash's 24 columns + their contrasts against B's Flash reading (diff features)
  B+RG   PB-115 + R GLM-5.3's 24 columns + their contrasts against B's GLM-5.3 reading
each on the top f of the GLM queue.

    python experiments/exp090w_rr_one_model.py [reverse]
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
FRACS = (0.20, 0.40)


def cols(d, t):
    return pd.DataFrame(X.features(P.load_prefix(d, t, C.ids), C.texts, B.CUT))[C.names].to_numpy(np.float64)


def main():
    ids = C.ids
    dj = [C.names.index(c) for c in X.HIS["diff_features"]]
    lumi = {t: pd.read_csv(LUMI / f"{t}_features.csv", dtype={"id": str}).set_index("id").loc[ids][C.names]
            .to_numpy(np.float64) for t in ("flash", "glm53")}
    side = {"fit": dict(B=C.lumi_design(LUMI)[0], Bf=lumi["flash"], Bg=lumi["glm53"],
                        R=C.run_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out")[0],
                        Rf=cols(GR / "dl_glmllpr_flash/out", "flash"), Rg=cols(GR / "dl_glmllpr_glm53/out", "glm53")),
            "sc": dict(B=C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")[0],
                       Bf=cols(GR / "dl_glmllp_flash/out", "flash"), Bg=cols(GR / "dl_glmllp_glm53/out", "glm53"),
                       R=C.run_design(GR / "dl_ntl_glmllpr160s1_flash/out", GR / "dl_ntl_glmllpr160s1_glm53/out")[0],
                       Rf=cols(GR / "dl_ntl_glmllpr160s1_flash/out", "flash"),
                       Rg=cols(GR / "dl_ntl_glmllpr160s1_glm53/out", "glm53"))}
    if "reverse" in sys.argv[1:]:
        side = {"fit": side["sc"], "sc": side["fit"]}
    des = {"B": lambda s: s["B"], "B+RR": lambda s: np.hstack([s["B"], s["R"]]),
           "B+RF": lambda s: np.hstack([s["B"], s["Rf"], s["Rf"][:, dj] - s["Bf"][:, dj]]),
           "B+RG": lambda s: np.hstack([s["B"], s["Rg"], s["Rg"][:, dj] - s["Bg"][:, dj]])}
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
    variants = lambda z, L: {f"{k} f{f:.2f}": mix(z, L["B"], L[k], f) for k in ("B+RR", "B+RF", "B+RG") for f in FRACS}
    acc, keep0 = {}, None
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        L = {k: K.ll18(folds, d(side["fit"]), d(side["sc"]), every) for k, d in des.items()}
        h = float(-(np.exp(L["B"]) * L["B"]).sum(1).mean())
        L = {k: v if k == "B" else R87.match_entropy(v, h) for k, v in L.items()}
        ref = score(run(zl, L["B"], ev, flags))
        parts = []
        for tag, Lv in variants(zl, L).items():
            d = score(run(zl, Lv, ev, flags)) - ref
            acc.setdefault(tag, []).append(d)
            parts.append(f"{tag} {d:+.4f}")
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
