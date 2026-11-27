"""exp080: the legacy-head pool weight of lightningv08's 0.724 (ll = logaddexp(log (1 - p) + pb115, log p + legacy), p 0.25
as published), on exp079's replay of the 0.724 (hybrid 0.25 with the direct 3-class head, broad return, sibling odds):
p in 0 / 0.15 / 0.25 / 0.40 / 0.55, with PB-115 fitted on all rows and without the K 4 rows (+clean, plus the K 6 test
skip: +cs). Head changes are what this replay has predicted well on the board (PB-115: cross-run +0.002, board +0.002).
Setups as exp079: lumi->ours (as deployed) and A->B. 4 fold splits + test-like draws.

    python -I experiments/exp080_pool_weight.py <ntl-prefixb-full-115 dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp079_lv724_clean as C  # noqa: E402
import numpy as np  # noqa: E402
from exp072_test_mix import draw  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E = C.X, C.B, C.E
POOL = (0.0, 0.15, 0.25, 0.40, 0.55)


def variants(z, H, Hc, skip, ev, fl, h0):
    out = {}
    for tag, (ll, p3, leg) in (("", H), (" +cs", Hc)):
        m3 = B.m3_from_p3(p3)
        for p in POOL:
            pooled = ll if p == 0 else np.logaddexp(np.log(1 - p) + ll, np.log(p) + leg)
            upd = B.update(z, pooled, m3, 0.25, h0)
            if tag:
                upd[skip] = 0.0
            out[f"p{p:.2f}{tag}"] = C.pipeline(z, upd, ev, fl, "broad", True)
    return out


def main():
    lb = Path(sys.argv[1])
    gr, e51 = C.R / "outputs" / "glm_runs", C.R / "outputs" / "exp051_glm_cut160"
    M_l, f54 = C.lumi_design(lb)
    M_o, cols = C.run_design(gr / "dl_glmllp_flash/out", gr / "dl_glmllp_glm53/out")
    assert cols == f54
    M_a, _ = C.run_design(e51, e51)
    M_b, _ = C.run_design(e51, e51 / "s1")
    j = cols.index("d:lp_mean")
    setups = {"lumi->ours": (M_l, M_o), "A->B": (M_a, M_b)}
    fl4 = {tag: C.flags_of(Mf, Ms, j)[:2] for tag, (Mf, Ms) in setups.items()}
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
    acc, keep0 = {}, {}
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        lines = []
        for tag, (Mf, Ms) in setups.items():
            k4, k6 = fl4[tag]
            H = C.heads(folds, Mf, Ms, every)
            Hc = C.heads(folds, Mf, Ms, ~k4)[:2] + H[2:]
            out = variants(zl, H, Hc, k6, ev, flags, h0)
            ref = score(out["p0.25"])
            for k, p in out.items():
                acc.setdefault((tag, k), []).append(score(p) - ref)
            lines.append(f"{tag}: p0.25 {ref:.4f} " + " ".join(f"| {k} {score(p) - ref:+.4f}" for k, p in out.items()
                                                                 if k != "p0.25"))
            if seed is None:
                keep0[tag] = (H, Hc, ev)
        print(f"folds {seed}:\n  " + "\n  ".join(lines), flush=True)
    print("\nmeans vs p0.25 (the 0.724) over 4 splits:", flush=True)
    for tag in setups:
        print(f"  {tag}: " + " ".join(f"| {k} {np.mean(v):+.4f}" for (t, k), v in acc.items() if t == tag), flush=True)
    for tag in setups:
        H, Hc, ev0 = keep0[tag]
        k6 = fl4[tag][1]
        for how in ("k2", "mix"):
            rng = np.random.default_rng(0)
            res = {}
            for _ in range(300):
                idx = draw(rng, prompts, y, how)
                z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
                yy = np.asarray(C.LABELS)[y[idx]]
                out = variants(z, tuple(a[idx] for a in H), tuple(a[idx] for a in Hc), k6[idx], ev0[idx],
                               tuple(f[idx] for f in flags), h0)
                r0 = score(out["p0.25"], yy)
                for k, p in out.items():
                    res.setdefault(k, []).append(score(p, yy) - r0)
            print(f"{tag} {how} draws vs p0.25: " + "  ".join(
                f"{k} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%})" for k, v in res.items() if k != "p0.25"),
                flush=True)


if __name__ == "__main__":
    main()
