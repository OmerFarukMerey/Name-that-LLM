"""exp090r: how strongly should the reread rows move the stack? #143 gives the B+RR rows the upstream update (hybrid
alpha 0.50 + ramp, blend weight W 1.5) with the head matched to PB-115's entropy. The B+RR head is more accurate, so it
may deserve more weight on its rows: per-row alpha / W on the top f only, and a sharper entropy target for the B+RR
head (x0.9 / x0.8 of PB-115's). Cross-run as exp090x ("reverse" swaps the sides), cover 0.40, f 0.20.

    python experiments/exp090r_rr_strength.py [reverse]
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

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E = C.X, C.B, C.E
GR = C.R / "outputs" / "glm_runs"
LUMI = C.R / "outputs" / "pb115_lumibee"
F, COVER = 0.20, 0.40
# (alpha on the R rows, W on the R rows, entropy target factor of the B+RR head)
GRID = {"RR": (0.50, 1.5, 1.0), "a0.40": (0.40, 1.5, 1.0), "a0.30": (0.30, 1.5, 1.0), "a0.60": (0.60, 1.5, 1.0),
        "W1.8": (0.50, 1.8, 1.0), "W2.1": (0.50, 2.1, 1.0), "W1.2": (0.50, 1.2, 1.0), "h0.9": (0.50, 1.5, 0.9),
        "h0.8": (0.50, 1.5, 0.8), "a0.40 W1.8": (0.40, 1.8, 1.0)}


def main():
    M_l, _ = C.lumi_design(LUMI)
    M_o, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    R_a, _ = C.run_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out")
    R_b, _ = C.run_design(GR / "dl_ntl_glmllpr160s1_flash/out", GR / "dl_ntl_glmllpr160s1_glm53/out")
    fitB, scB, fitBR, scBR = M_l, M_o, np.hstack([M_l, R_a]), np.hstack([M_o, R_b])
    if "reverse" in sys.argv[1:]:
        fitB, scB, fitBR, scBR = scB, fitB, scBR, fitBR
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

    def variants(z, LB, LRs, ev, fl):
        top = np.argsort(-np.exp(z[:, C.G]).sum(1), kind="stable")[:int(F * len(z))]
        out = {}
        for tag, (a, W, hf) in GRID.items():
            L = LB.copy()
            L[top] = LRs[hf][top]
            m3 = B.m3_from_ll18(L)
            upd = Q.update(z, L, m3, 0.50, True, h0, COVER)
            upd[top] = Q.update(z, L, m3, a, True, h0, COVER, W=W)[top]
            out[tag] = C.pipeline(z, upd, ev, fl, "broad", True)
        return out

    base = lambda z, LB, ev, fl: C.pipeline(z, Q.update(z, LB, B.m3_from_ll18(LB), 0.50, True, h0, COVER), ev, fl, "broad",
                                            True)
    acc, keep0 = {}, None
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        LB = K.ll18(folds, fitB, scB, every)
        h = float(-(np.exp(LB) * LB).sum(1).mean())
        LR = K.ll18(folds, fitBR, scBR, every)
        LRs = {hf: R87.match_entropy(LR, h * hf) for hf in {g[2] for g in GRID.values()}}
        ref = score(base(zl, LB, ev, flags))
        parts = []
        for tag, p in variants(zl, LB, LRs, ev, flags).items():
            d = score(p) - ref
            acc.setdefault(tag, []).append(d)
            parts.append(f"{tag} {d:+.4f}")
        print(f"folds {seed}: B {ref:.4f} | " + " | ".join(parts), flush=True)
        if seed is None:
            keep0 = (LB, LRs, ev)
    print(f"\nreplay vs B at cover {COVER:.2f}, R f {F:.2f}, 4 splits: " + " | ".join(
        f"{t} {np.mean(v):+.4f} ({sum(d > 0 for d in v)}/4)" for t, v in acc.items()), flush=True)
    LB, LRs, ev0 = keep0
    for how in ("k2", "mix"):
        rng = np.random.default_rng(0)
        res = {}
        for _ in range(200):
            idx = draw(rng, prompts, y, how)
            z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
            yy = np.asarray(C.LABELS)[y[idx]]
            fl = tuple(a[idx] for a in flags)
            r0 = score(base(z, LB[idx], ev0[idx], fl), yy)
            for tag, p in variants(z, LB[idx], {k: v[idx] for k, v in LRs.items()}, ev0[idx], fl).items():
                res.setdefault(tag, []).append(score(p, yy) - r0)
        print(f"{how} draws vs B: " + "  ".join(f"{t} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%})"
                                                for t, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
