"""exp084: how much of the board's run-to-run noise on the PB-115 line is the head's own draw? The stage fits PB-115 at run
time as 55% LR + 45% of a 3-seed LightGBM (seeds 42 / 1042 / 2042; subsample_freq 0, so the seed only moves the 0.7
column sample). #139 / #140 refitted it without ~1% of the train rows and read 0.005-0.006 under the same code without
the refit, so a refit may be a different draw rather than a different model.
Replays the Code-tab top (exp083's queue ramp: alpha 0.50, +0.10 over queue 30-40%) at cover 0.40 and at 0.22 (the
share areebbb's 0.729 notes say fits the stage's time, which leaves the ramp off), with the LightGBM part as:
  - five seed triplets (the stage's own and four others),
  - the mean of all 15 seeds,
  - the stage's triplet refitted on a random 99% of the train rows (3 draws), the size of #139's refit.
Same setups and splits as exp081 / exp083.

    python -I experiments/exp084_pb115_seed_draws.py <ntl-prefixb-full-115 dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp079_lv724_clean as C  # noqa: E402
import exp083_queue_ramp_cover as Q  # noqa: E402
import numpy as np  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E = C.X, C.B, C.E
TRIPLETS = [(42, 1042, 2042), (1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12)]
SEEDS = sorted({s for t in TRIPLETS for s in t})
COVERS = (0.40, 0.22)
DROP, N_DROP = 0.01, 3


def heads(folds, Mfit, Msc):
    """Out of fold LR and per-seed LightGBM probabilities (the stage's settings), plus the stage's triplet refitted
    without a random 1% of each fold's train rows."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    y = C.y
    gb = dict(objective="multiclass", n_estimators=220, learning_rate=0.03, num_leaves=15, min_child_samples=25,
              subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0, verbose=-1, n_jobs=4)
    lr = np.zeros((len(y), 18))
    g = {s: np.zeros((len(y), 18)) for s in SEEDS}
    dropped = [np.zeros((len(y), 18)) for _ in range(N_DROP)]
    rng = np.random.default_rng(84)
    for k in np.unique(folds):
        tr, va = np.flatnonzero(folds != k), folds == k
        s = StandardScaler().fit(Mfit[tr])
        a, b = s.transform(Mfit[tr]), s.transform(Msc[va])
        lr[va] = LogisticRegression(C=0.025, max_iter=1000).fit(a, y[tr]).predict_proba(b)
        for sd in SEEDS:
            g[sd][va] = lgb.LGBMClassifier(random_state=sd, **gb).fit(a, y[tr]).predict_proba(b)
        for d in range(N_DROP):
            keep = np.sort(rng.choice(len(tr), int(round(len(tr) * (1 - DROP))), replace=False))
            tk = tr[keep]
            s2 = StandardScaler().fit(Mfit[tk])
            a2, b2 = s2.transform(Mfit[tk]), s2.transform(Msc[va])
            p_lr = LogisticRegression(C=0.025, max_iter=1000).fit(a2, y[tk]).predict_proba(b2)
            p_g = np.mean([lgb.LGBMClassifier(random_state=sd, **gb).fit(a2, y[tk]).predict_proba(b2)
                           for sd in TRIPLETS[0]], 0)
            dropped[d][va] = 0.55 * p_lr + 0.45 * p_g
    ll = lambda p: np.log(np.clip(p, 1e-8, 1))
    out = {f"t{t[0]}": ll(0.55 * lr + 0.45 * np.mean([g[s] for s in t], 0)) for t in TRIPLETS}
    out["s15"] = ll(0.55 * lr + 0.45 * np.mean([g[s] for s in SEEDS], 0))
    for d in range(N_DROP):
        out[f"drop{d}"] = ll(dropped[d])
    return out


def run(z, L, ev, fl, h0, cover):
    m3 = B.m3_from_ll18(L)
    return C.pipeline(z, Q.update(z, L, m3, 0.50, True, h0, cover), ev, fl, "broad", True)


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
    score = lambda p: balanced_accuracy(C.train.model, np.asarray(C.LABELS)[p])
    acc = {}
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        for tag, (Mf, Ms) in setups.items():
            H = heads(folds, Mf, Ms)
            for cover in COVERS:
                preds = {k: run(zl, L, ev, flags, h0, cover) for k, L in H.items()}
                ba = {k: score(p) for k, p in preds.items()}
                trip = np.array([ba[f"t{t[0]}"] for t in TRIPLETS])
                ref = preds[f"t{TRIPLETS[0][0]}"]
                flips = {k: int((p != ref).sum()) for k, p in preds.items() if k != f"t{TRIPLETS[0][0]}"}
                for k, v in ba.items():
                    acc.setdefault((tag, cover, k), []).append(v)
                print(f"folds {seed} {tag} c{cover:.2f}: triplets " + " ".join(f"{v:.4f}" for v in trip)
                      + f" (spread {trip.max() - trip.min():.4f}, mean {trip.mean():.4f}) | s15 {ba['s15']:.4f}"
                      + f" ({ba['s15'] - trip.mean():+.4f} vs mean) | drop1% "
                      + " ".join(f"{ba[f'drop{d}'] - trip[0]:+.4f}" for d in range(N_DROP))
                      + " vs t42 | rows changed vs t42: " + " ".join(f"{k} {n}" for k, n in flips.items()), flush=True)
    print("\nmeans over 4 splits:", flush=True)
    for tag in setups:
        for cover in COVERS:
            trip = np.array([acc[(tag, cover, f"t{t[0]}")] for t in TRIPLETS])  # (5, 4)
            sd_trip = trip.std(0, ddof=1).mean()
            s15 = np.array(acc[(tag, cover, "s15")])
            drop = np.array([acc[(tag, cover, f"drop{d}")] for d in range(N_DROP)]) - trip[0]
            print(f"  {tag} c{cover:.2f}: triplet sd within split {sd_trip:.4f}, mean spread "
                  f"{(trip.max(0) - trip.min(0)).mean():.4f}; t42 vs other triplets {np.mean(trip[0] - trip[1:].mean(0)):+.4f};"
                  f" s15 vs triplet mean {np.mean(s15 - trip.mean(0)):+.4f} (>0 in {int((s15 > trip.mean(0)).sum())}/4),"
                  f" vs t42 {np.mean(s15 - trip[0]):+.4f}; drop1% vs t42 mean {drop.mean():+.4f}, |d| {np.abs(drop).mean():.4f}",
                  flush=True)


if __name__ == "__main__":
    main()
