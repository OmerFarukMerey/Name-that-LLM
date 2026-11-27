"""exp083: the Code-tab top (11-27: mathleteutd's "GLM Queue Ramp from Alpha 0.50" = lightningv08's 0.727 with dennis6886's
queue calibration: hybrid alpha 0.50 on the first 30% of the GLM queue, +0.10 ramped in over queue positions 30-40%, GSQ
3.25%) replayed as deployed (PB-115 fitted on every row, no skip: #139 / #140 put the corruption fix 0.005 under on this
line), with the GLM cover cap at 0.40 / 0.50 / 0.60. The ramp's clip keeps +0.10 past 40%, so a 50% cover runs its tail
at alpha 0.60. Board trail for reference: flat alpha 0.40 / 0.50 = 0.726-0.727 / 0.728, flat 0.60 below the 0.727.
Same replay, setups and draws as exp081.

    python -I experiments/exp083_queue_ramp_cover.py <ntl-prefixb-full-115 dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp079_lv724_clean as C  # noqa: E402
import exp081_lv727_knobs as K  # noqa: E402
import numpy as np  # noqa: E402
from exp072_test_mix import draw  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E = C.X, C.B, C.E
REF = "ramp.50 c.40"
# tag: (alpha, ramp on, cover)
GRID = {"a.40 c.40": (0.40, False, 0.40), "a.50 c.40": (0.50, False, 0.40), "a.60 c.40": (0.60, False, 0.40),
        "ramp.35 c.40": (0.35, True, 0.40), REF: (0.50, True, 0.40), "ramp.50 c.50": (0.50, True, 0.50),
        "ramp.50 c.60": (0.50, True, 0.60), "a.50 c.50": (0.50, False, 0.50), "a.40 c.50": (0.40, False, 0.50)}


def update(zl, ll18, m3, alpha, ramp, h0, cover, W=1.5):
    """B.update with dennis6886's queue ramp: alpha + 0.10 * clip((queue position / N - 0.30) / 0.10, 0, 1)."""
    n = len(zl)
    sel = np.argsort(-np.exp(zl[:, C.G]).sum(1), kind="stable")[:int(cover * n)]
    a = alpha + (0.10 * np.clip((np.arange(len(sel)) / n - 0.30) / 0.10, 0.0, 1.0) if ramp else 0.0)
    a = np.broadcast_to(a, (len(sel),))[:, None]
    upd = np.zeros_like(zl)
    upd[sel] = (1 - a) * W / X.match_temperature(zl, h0) * ll18[sel] + a * 1.2 / X.match_temperature(zl, 0.90) * m3[sel]
    return upd


def variants(z, L, ev, fl, h0):
    m3 = B.m3_from_ll18(L)
    return {tag: C.pipeline(z, update(z, L, m3, a, r, h0, c), ev, fl, "broad", True) for tag, (a, r, c) in GRID.items()}


def main():
    lb = Path(sys.argv[1])
    gr, e51 = C.R / "outputs" / "glm_runs", C.R / "outputs" / "exp051_glm_cut160"
    M_l, f54 = C.lumi_design(lb)
    M_o, cols = C.run_design(gr / "dl_glmllp_flash/out", gr / "dl_glmllp_glm53/out")
    assert cols == f54
    M_a, _ = C.run_design(e51, e51)
    M_b, _ = C.run_design(e51, e51 / "s1")
    setups = {"lumi->ours": (M_l, M_o), "A->B": (M_a, M_b)}
    y, prompts, texts = C.y, C.prompts, C.texts
    S = E.style(texts)
    flags = (np.array([" — " in t for t in texts]), np.array(["’" in t for t in texts]), np.array(["—" in t for t in texts]))
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    pb = X.E.blend(members, X.E.CORE)
    zl = np.log(np.clip(X.E.sinkhorn(pb), 1e-12, None))
    h0 = X.HIS["entropy_ref"]
    # the update with ramp off and cover / alpha as B.update must match B.update itself
    _ll = np.log(np.full((len(zl), 18), 1 / 18))
    assert np.allclose(update(zl, _ll, B.m3_from_ll18(_ll), 0.4, False, h0, 0.4),
                       B.update(zl, _ll, B.m3_from_ll18(_ll), 0.4, h0, cover=0.4))
    score = lambda p, yy=C.train.model: balanced_accuracy(yy, np.asarray(C.LABELS)[p])
    every = np.ones(len(y), bool)
    acc, keep0 = {}, {}
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        lines = []
        for tag, (Mf, Ms) in setups.items():
            L = K.ll18(folds, Mf, Ms, every)
            out = variants(zl, L, ev, flags, h0)
            ref = score(out[REF])
            for k, p in out.items():
                acc.setdefault((tag, k), []).append(score(p) - ref)
            lines.append(f"{tag}: {REF} {ref:.4f} " + " ".join(f"| {k} {score(p) - ref:+.4f}" for k, p in out.items()
                                                            if k != REF))
            if seed is None:
                keep0[tag] = (L, ev)
        print(f"folds {seed}:\n  " + "\n  ".join(lines), flush=True)
    print(f"\nmeans vs {REF} (the Code-tab top) over 4 splits:", flush=True)
    for tag in setups:
        print(f"  {tag}: " + " ".join(f"| {k} {np.mean(v):+.4f}" for (t, k), v in acc.items() if t == tag), flush=True)
    for tag in setups:
        L, ev0 = keep0[tag]
        for how in ("k2", "mix"):
            rng = np.random.default_rng(0)
            res = {}
            for _ in range(200):
                idx = draw(rng, prompts, y, how)
                z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
                yy = np.asarray(C.LABELS)[y[idx]]
                out = variants(z, L[idx], ev0[idx], tuple(f[idx] for f in flags), h0)
                r0 = score(out[REF], yy)
                for k, p in out.items():
                    res.setdefault(k, []).append(score(p, yy) - r0)
            print(f"{tag} {how} draws vs {REF}: " + "  ".join(
                f"{k} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%})" for k, v in res.items() if k != REF),
                flush=True)


if __name__ == "__main__":
    main()
