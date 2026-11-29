"""exp092: ozertuu's PB-115 "quad head" (0-730-residual-sibling-gating-pb115-hybrid, 11-29: 28% LR C=0.04 + 14%
shrinkage LDA + 34% 5-config LightGBM + 24% 2-seed Platt RBF-SVC C=2) in place of the stage's 55% LR C=0.025 + 45%
3-seed LightGBM. Their head is used raw (the stage's temperature is matched on the stack, not on the head), so both the
raw quad head and the quad head entropy-matched to B are replayed. Cross-run as exp090x (lumibee's B run fitted, ours
scored; "reverse" swaps the sides), cover 0.40, queue-ramp update.
  Q      quad head, raw
  Qm     quad head, entropy-matched to B
  Q-svc  the quad head without its SVC (LR + LDA + LGB renormalised), raw

    python experiments/exp092_quad_head.py [reverse]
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
LGB_CFG = ((42, 15, 0.7, 220, 0.03, 1.0, 5.0), (1042, 15, 0.7, 220, 0.03, 1.0, 5.0), (2042, 15, 0.7, 220, 0.03, 1.0, 5.0),
           (3042, 11, 0.5, 260, 0.025, 1.2, 6.0), (4042, 19, 0.6, 260, 0.025, 1.2, 6.0))


def quad(folds, Mfit, Msc):
    """Out of fold quad-head probabilities, split by part: (lr, lda, lgb, svc)."""
    import lightgbm as lgb
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    y = C.y
    parts = {k: np.zeros((len(y), 18)) for k in ("lr", "lda", "lgb", "svc")}
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        s = StandardScaler().fit(Mfit[tr])
        a, b = s.transform(Mfit[tr]), s.transform(Msc[va])
        parts["lr"][va] = LogisticRegression(C=0.04, max_iter=1000).fit(a, y[tr]).predict_proba(b)
        parts["lda"][va] = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(a, y[tr]).predict_proba(b)
        parts["lgb"][va] = np.mean([lgb.LGBMClassifier(
            objective="multiclass", n_estimators=ne, learning_rate=lr, num_leaves=nl, min_child_samples=25, subsample=0.8,
            colsample_bytree=cs, reg_alpha=ra, reg_lambda=rl, random_state=sd, verbose=-1, n_jobs=4).fit(a, y[tr])
            .predict_proba(b) for sd, nl, cs, ne, lr, ra, rl in LGB_CFG], 0)
        parts["svc"][va] = np.mean([SVC(C=2.0, kernel="rbf", gamma="scale", probability=True, random_state=sd)
                                    .fit(a, y[tr]).predict_proba(b) for sd in (42, 142)], 0)
    return parts


def mixlog(parts, w):
    p = np.clip(sum(w[k] * parts[k] for k in w), 1e-8, 1.0)
    return np.log(p / p.sum(1, keepdims=True))


def main():
    M_l, _ = C.lumi_design(LUMI)
    M_o, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    fB, sB = (M_o, M_l) if "reverse" in sys.argv[1:] else (M_l, M_o)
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
    ent = lambda L: float(-(np.exp(L) * L).sum(1).mean())
    acc, keep0 = {}, None
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        LB = K.ll18(folds, fB, sB, every)
        parts = quad(folds, fB, sB)
        Lq = mixlog(parts, {"lr": 0.28, "lda": 0.14, "lgb": 0.34, "svc": 0.24})
        L = {"Q": Lq, "Qm": R87.match_entropy(Lq, ent(LB)),
             "Q-svc": mixlog(parts, {"lr": 0.28, "lda": 0.14, "lgb": 0.34})}
        print(f"  entropy B {ent(LB):.3f} Q {ent(Lq):.3f} Q-svc {ent(L['Q-svc']):.3f}; head acc B "
              f"{balanced_accuracy(y, LB.argmax(1)):.4f} Q {balanced_accuracy(y, Lq.argmax(1)):.4f} "
              + " ".join(f"{k} {balanced_accuracy(y, v.argmax(1)):.4f}" for k, v in parts.items()), flush=True)
        ref = score(run(zl, LB, ev, flags))
        out = []
        for tag, Lv in L.items():
            d = score(run(zl, Lv, ev, flags)) - ref
            acc.setdefault(tag, []).append(d)
            out.append(f"{tag} {d:+.4f}")
        print(f"folds {seed}: B {ref:.4f} | " + " | ".join(out), flush=True)
        if seed is None:
            keep0 = (LB, L, ev)
    print("\nreplay vs B at cover 0.40, 4 splits: " + " | ".join(
        f"{t} {np.mean(v):+.4f} ({sum(d > 0 for d in v)}/4)" for t, v in acc.items()), flush=True)
    LB, L, ev0 = keep0
    for how in ("k2", "mix"):
        rng = np.random.default_rng(0)
        res = {}
        for _ in range(200):
            idx = draw(rng, prompts, y, how)
            z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
            yy = np.asarray(C.LABELS)[y[idx]]
            fl = tuple(a[idx] for a in flags)
            r0 = score(run(z, LB[idx], ev0[idx], fl), yy)
            for tag, Lv in L.items():
                res.setdefault(tag, []).append(score(run(z, Lv[idx], ev0[idx], fl), yy) - r0)
        print(f"{how} draws vs B: " + "  ".join(f"{t} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%})"
                                                for t, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
