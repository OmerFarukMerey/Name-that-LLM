"""exp081: lightningv08's public 0.727 replayed (PB-115 ll18 only: no legacy pool, m3 = the 18-class head's GLM-pair
marginal log-odds, hybrid alpha 0.40, 40% cover by the stack's GLM mass, broad return, sibling odds) with our clean + skip
(#139, ntl-lv727cs) as the reference, and the two stage knobs the 0.727 moved on one run each: hybrid alpha (0.35 -> 0.40)
and cover (0.30 -> 0.40). Both are head / stage changes, the kind this replay has tracked on the board.
Setups as exp079: lumi->ours (as deployed) and A->B. 4 fold splits + test-like draws.

    python -I experiments/exp081_lv727_knobs.py <ntl-prefixb-full-115 dir>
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
REF = "a.40 c.40 cs"
GRID = [("lv727", 0.40, 0.40, False, False), ("a.40 c.40 clean", 0.40, 0.40, True, False), (REF, 0.40, 0.40, True, True),
        ("a.25 c.40 cs", 0.25, 0.40, True, True), ("a.55 c.40 cs", 0.55, 0.40, True, True),
        ("a.70 c.40 cs", 0.70, 0.40, True, True), ("a.40 c.30 cs", 0.40, 0.30, True, True),
        ("a.40 c.50 cs", 0.40, 0.50, True, True), ("a.40 c.60 cs", 0.40, 0.60, True, True),
        ("a.55 c.50 cs", 0.55, 0.50, True, True)]


def ll18(folds, Mfit, Msc, keep):
    """Out of fold PB-115 ll18 (55% LR + 45% 3-seed LightGBM, the stage's settings), fitted on Mfit rows in keep."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    y = C.y
    gb = dict(learning_rate=0.03, num_leaves=15, subsample=0.8, subsample_freq=0, colsample_bytree=0.7,
              reg_alpha=1.0, reg_lambda=5.0, verbose=-1, n_jobs=4)
    ll = np.full((len(y), 18), np.log(1e-8))
    for k in np.unique(folds):
        tr, va = (folds != k) & keep, folds == k
        s = StandardScaler().fit(Mfit[tr])
        a, b = s.transform(Mfit[tr]), s.transform(Msc[va])
        g18 = np.mean([lgb.LGBMClassifier(objective="multiclass", n_estimators=220, min_child_samples=25,
                                          random_state=sd, **gb).fit(a, y[tr]).predict_proba(b) for sd in B.SEEDS], 0)
        lr = LogisticRegression(C=0.025, max_iter=1000).fit(a, y[tr])
        ll[va] = np.log(np.clip(0.55 * lr.predict_proba(b) + 0.45 * g18, 1e-8, 1))
    return ll


def variants(z, L, Lc, skip, ev, fl, h0):
    out = {}
    for tag, a, c, clean, sk in GRID:
        ll = Lc if clean else L
        upd = B.update(z, ll, B.m3_from_ll18(ll), a, h0, cover=c)
        if sk:
            upd[skip] = 0.0
        out[tag] = C.pipeline(z, upd, ev, fl, "broad", True)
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
    acc, keep0 = {}, {}
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        lines = []
        for tag, (Mf, Ms) in setups.items():
            k4, k6 = fl4[tag]
            L, Lc = ll18(folds, Mf, Ms, np.ones(len(y), bool)), ll18(folds, Mf, Ms, ~k4)
            out = variants(zl, L, Lc, k6, ev, flags, h0)
            ref = score(out[REF])
            for k, p in out.items():
                acc.setdefault((tag, k), []).append(score(p) - ref)
            lines.append(f"{tag}: {REF} {ref:.4f} " + " ".join(f"| {k} {score(p) - ref:+.4f}" for k, p in out.items()
                                                            if k != REF))
            if seed is None:
                keep0[tag] = (L, Lc, ev)
        print(f"folds {seed}:\n  " + "\n  ".join(lines), flush=True)
    print(f"\nmeans vs {REF} (#139) over 4 splits:", flush=True)
    for tag in setups:
        print(f"  {tag}: " + " ".join(f"| {k} {np.mean(v):+.4f}" for (t, k), v in acc.items() if t == tag), flush=True)
    for tag in setups:
        L, Lc, ev0 = keep0[tag]
        k6 = fl4[tag][1]
        for how in ("k2", "mix"):
            rng = np.random.default_rng(0)
            res = {}
            for _ in range(200):
                idx = draw(rng, prompts, y, how)
                z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
                yy = np.asarray(C.LABELS)[y[idx]]
                out = variants(z, L[idx], Lc[idx], k6[idx], ev0[idx], tuple(f[idx] for f in flags), h0)
                r0 = score(out[REF], yy)
                for k, p in out.items():
                    res.setdefault(k, []).append(score(p, yy) - r0)
            print(f"{tag} {how} draws vs {REF}: " + "  ".join(
                f"{k} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%})" for k, v in res.items() if k != REF),
                flush=True)


if __name__ == "__main__":
    main()
