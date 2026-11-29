"""exp091: prefix X (the request with its tone / style clause cut, both models; kaggle/glmll/build_glmll.py prefixx) vs
prefix R (#143's full request). One X run exists, so each R-type run is fitted and scored on itself (the B columns stay
cross-run: lumibee's B run on one side, ours on the other; "reverse" swaps them):
  RR a     B+RR, our first R runs (train order, as the X run)
  RR s1    B+RR, the shuffled R runs
  RR a>s1  B+RR fitted on the first R runs, scored on the shuffled ones (as deployed; anchor)
  RX       B+RX
  RR+RX    B+RR(a)+RX on the top f (two rereads)
cover 0.40, f 0.20 (and 0.30), heads entropy-matched to B.

    python experiments/exp091_rx_topic.py [reverse]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp079_lv724_clean as C  # noqa: E402
import exp081_lv727_knobs as K  # noqa: E402
import exp083_queue_ramp_cover as Q  # noqa: E402
import exp087_prefix_r as R87  # noqa: E402
import numpy as np  # noqa: E402
from exp072_test_mix import draw  # noqa: E402
from exp088g_rr_partial import mix  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E = C.X, C.B, C.E
GR = C.R / "outputs" / "glm_runs"
LUMI = C.R / "outputs" / "pb115_lumibee"
FRACS = (0.20, 0.30)


def main():
    M_l, _ = C.lumi_design(LUMI)
    M_o, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    R_a, _ = C.run_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out")
    R_s, _ = C.run_design(GR / "dl_ntl_glmllpr160s1_flash/out", GR / "dl_ntl_glmllpr160s1_glm53/out")
    R_x, _ = C.run_design(GR / "dl_ntl_glmllpx160_flash/out", GR / "dl_ntl_glmllpx160_glm53/out")
    print(f"X vs R (first runs): median |diff| {np.median(np.abs(R_x - R_a)):.4f}; R a vs s1 {np.median(np.abs(R_s - R_a)):.4f}",
          flush=True)
    fB, sB = (M_o, M_l) if "reverse" in sys.argv[1:] else (M_l, M_o)
    des = {"B": (fB, sB), "RR a": (np.hstack([fB, R_a]), np.hstack([sB, R_a])),
           "RR s1": (np.hstack([fB, R_s]), np.hstack([sB, R_s])),
           "RR a>s1": (np.hstack([fB, R_a]), np.hstack([sB, R_s])) if "reverse" not in sys.argv[1:]
           else (np.hstack([fB, R_s]), np.hstack([sB, R_a])),
           "RX": (np.hstack([fB, R_x]), np.hstack([sB, R_x])),
           "RR+RX": (np.hstack([fB, R_a, R_x]), np.hstack([sB, R_a, R_x]))}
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
    variants = lambda z, L: {f"{k} f{f:.2f}": mix(z, L["B"], L[k], f) for k in des if k != "B" for f in FRACS}
    lab = np.asarray(C.LABELS)
    acc, keep0 = {}, None
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        L = {k: K.ll18(folds, a, b, every) for k, (a, b) in des.items()}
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
            if seed is None and tag.endswith("f0.20"):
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
