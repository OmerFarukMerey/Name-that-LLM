"""exp090u: fit the heads on two GLM runs stacked (each training text twice, once per run's decode noise) instead of one.
The hidden run reads every text with new decode neighbours; a head that has seen two noise draws per text may lean
less on run-specific detail. Scored on our B run + the shuffled R runs ("reverse": lumibee's B + our first R runs);
fitted on
  dep    the other side (as deployed: lumibee B + first R runs; reverse: ours + shuffled)
  same   the scored side's runs (other texts only; control: same-run fitting)
  aug    both sides stacked
For the B head (PB-115, every covered text) and the B+RR head (top f). The reference is the upstream: B head fitted
on the other side, cover 0.40, no reread. Heads entropy-matched to the reference head.

    python experiments/exp090u_rr_stack_runs.py [reverse]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp079_lv724_clean as C  # noqa: E402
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
F = 0.20


def ll18(folds, fits, Msc):
    """Out of fold PB-115 ll18 (the stage's head), fitted on the training-fold rows of every matrix in fits."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    y = C.y
    gb = dict(learning_rate=0.03, num_leaves=15, subsample=0.8, subsample_freq=0, colsample_bytree=0.7,
              reg_alpha=1.0, reg_lambda=5.0, verbose=-1, n_jobs=4)
    ll = np.full((len(y), 18), np.log(1e-8))
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        A, yt = np.vstack([M[tr] for M in fits]), np.concatenate([y[tr]] * len(fits))
        s = StandardScaler().fit(A)
        a, b = s.transform(A), s.transform(Msc[va])
        g18 = np.mean([lgb.LGBMClassifier(objective="multiclass", n_estimators=220, min_child_samples=25 * len(fits),
                                          random_state=sd, **gb).fit(a, yt).predict_proba(b) for sd in B.SEEDS], 0)
        lr = LogisticRegression(C=0.025 / len(fits), max_iter=1000).fit(a, yt)   # same penalty per text
        ll[va] = np.log(np.clip(0.55 * lr.predict_proba(b) + 0.45 * g18, 1e-8, 1))
    return ll


def main():
    M_l, _ = C.lumi_design(LUMI)
    M_o, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    R_a, _ = C.run_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out")
    R_b, _ = C.run_design(GR / "dl_ntl_glmllpr160s1_flash/out", GR / "dl_ntl_glmllpr160s1_glm53/out")
    other, sc = dict(B=M_l, BR=np.hstack([M_l, R_a])), dict(B=M_o, BR=np.hstack([M_o, R_b]))
    if "reverse" in sys.argv[1:]:
        other, sc = sc, other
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
    run = lambda z, L, ev, fl: C.pipeline(z, Q.update(z, L, B.m3_from_ll18(L), 0.50, True, h0, 0.40), ev, fl, "broad", True)

    def variants(z, L):
        out = {f"B {w}": L[f"B {w}"] for w in ("same", "aug")}
        for w in ("dep", "same", "aug"):
            out[f"RR {w}"] = mix(z, L["B dep"], L[f"BR {w}"], F)
        out["B aug + RR aug"] = mix(z, L["B aug"], L["BR aug"], F)
        return out

    acc, keep0 = {}, None
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        L = {}
        for d in ("B", "BR"):
            L[f"{d} dep"] = ll18(folds, [other[d]], sc[d])
            L[f"{d} same"] = ll18(folds, [sc[d]], sc[d])
            L[f"{d} aug"] = ll18(folds, [other[d], sc[d]], sc[d])
        h = float(-(np.exp(L["B dep"]) * L["B dep"]).sum(1).mean())
        L = {k: v if k == "B dep" else R87.match_entropy(v, h) for k, v in L.items()}
        ref = score(run(zl, L["B dep"], ev, flags))
        parts = []
        for tag, Lv in variants(zl, L).items():
            d = score(run(zl, Lv, ev, flags)) - ref
            acc.setdefault(tag, []).append(d)
            parts.append(f"{tag} {d:+.4f}")
        print(f"folds {seed}: B dep {ref:.4f} | " + " | ".join(parts), flush=True)
        if seed is None:
            keep0 = (L, ev)
    print(f"\nreplay vs the upstream (B dep, cover 0.40), R f {F:.2f}, 4 splits: " + " | ".join(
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
            r0 = score(run(z, Li["B dep"], ev0[idx], fl), yy)
            for tag, Lv in variants(z, Li).items():
                res.setdefault(tag, []).append(score(run(z, Lv, ev0[idx], fl), yy) - r0)
        print(f"{how} draws vs B dep: " + "  ".join(f"{t} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%})"
                                                    for t, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
