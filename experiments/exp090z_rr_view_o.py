"""exp090z: do exp090's R rows (#143) and exp088's view O (#142) stack? Cross-run (exp088b's view O runs: fitted on
exp050's 512-cut old-prefix run, scored on exp051's 160-cut run; exp090x's B and R runs; "reverse" swaps the sides),
cover 0.40, heads entropy-matched to B:
  O64        B+O64 on the whole queue (#142)
  RR         B+RR on the top f, B elsewhere (#143)
  RR|O64     B+RR on the top f, B+O64 on the rest of the queue (two heads)
  RRO|O64    B+RR+O64 on the top f, B+O64 on the rest

    python experiments/exp090z_rr_view_o.py [reverse]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp051_glm_cut160 as Y  # noqa: E402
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
FRACS = (0.15, 0.20, 0.30)


def cols(scores, cut):
    return pd.DataFrame(X.features(scores, C.texts, cut))[C.names].to_numpy(np.float64)


def main():
    ids = C.ids
    M_l, _ = C.lumi_design(LUMI)
    M_o, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    R_a, _ = C.run_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out")
    R_b, _ = C.run_design(GR / "dl_ntl_glmllpr160s1_flash/out", GR / "dl_ntl_glmllpr160s1_glm53/out")
    lf = pd.read_csv(LUMI / "flash_features.csv", dtype={"id": str}).set_index("id").loc[ids][C.names].to_numpy(np.float64)
    of = cols(P.load_prefix(GR / "dl_glmllp_flash/out", "flash", ids), B.CUT)
    dj = [C.names.index(c) for c in X.HIS["diff_features"]]
    o_fit, o_sc = cols(Y.load(Y.D512, "flash", ids), 64), cols(Y.load(Y.D160, "flash", ids), 64)
    O_fit, O_sc = np.hstack([o_fit, o_fit[:, dj] - lf[:, dj]]), np.hstack([o_sc, o_sc[:, dj] - of[:, dj]])
    side = {"fit": dict(B=M_l, R=R_a, O=O_fit), "sc": dict(B=M_o, R=R_b, O=O_sc)}
    if "reverse" in sys.argv[1:]:
        side = {"fit": side["sc"], "sc": side["fit"]}
    des = {"B": lambda s: s["B"], "BO": lambda s: np.hstack([s["B"], s["O"]]),
           "BR": lambda s: np.hstack([s["B"], s["R"]]), "BRO": lambda s: np.hstack([s["B"], s["R"], s["O"]])}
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
        out = {"O64": L["BO"]}
        for f in FRACS:
            out[f"RR f{f:.2f}"] = mix(z, L["B"], L["BR"], f)
            out[f"RR|O64 f{f:.2f}"] = mix(z, L["BO"], L["BR"], f)
            out[f"RRO|O64 f{f:.2f}"] = mix(z, L["BO"], L["BRO"], f)
        return out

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
