"""exp079: lightningv08's public 0.724 ("GLM PB115 + Sibling Odds + Qwen3.8-27B", 11-25) = lumibee's v66 (PB-115 head,
hybrid 0.25 with the direct 3-class head, broad Fable return, comp stack off) + ranjeet258's sibling odds + the PB-115
18-class log-probs pooled with 25% of the legacy 54-feature head (ll = logaddexp(log .75 + pb115, log .25 + legacy)).
Neither v66 nor the 0.724 handles GLM-5.3's slot corruption (exp073: ~1% of texts per run, Flash minus GLM-5.3 mean
log p far above the rest). Variants on exp078's replay:
  v66            PB-115 + h25d, broad return, no sibling odds                       (board 0.721)
  sopb           PB-115 + h25d, dennis6886's guard, sibling odds (our #138)          (board 0.722)
  lv724          PB-115 pooled 25% legacy + h25d, broad return, sibling odds        (board 0.724)
  lv724 +clean   PB-115 fitted without the fitting run's K 4 rows (the legacy head as shipped: all rows)
  lv724 +skip    the scored run's K 6 rows (constants from the fitting run) keep the stack's call
  lv724 +cs      both
Setups (the hidden test is always a new GLM run): lumi->ours (heads fitted on lumibee's ntl-prefixb-full-115 run, as
deployed, scored on our independent prefix run) and A->B (exp051's two old-prefix runs). 4 fold splits + test-like draws.

    python -I experiments/exp079_lv724_clean.py <ntl-prefixb-full-115 dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
import exp050_glm_ll_head as X  # noqa: E402
import exp065_user_prefix as P  # noqa: E402
import exp074_sibling_odds as E  # noqa: E402
import exp078_pb115_hybrid as B  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from exp072_test_mix import draw  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

R = Path(__file__).resolve().parents[1]
LABELS, G = X.LABELS, list(X.GLM)
train = load_train()
ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
y = train.model.map({lab: i for i, lab in enumerate(LABELS)}).to_numpy()
prompts = train.prompt_id.to_numpy()
names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]


def run_design(dflash, dglm):
    nf, ng = P.load_prefix(dflash, "flash", ids), P.load_prefix(dglm, "glm53", ids)
    D, cols = X.design(X.features(nf, texts, B.CUT), X.features(ng, texts, B.CUT), names, X.HIS["diff_features"])
    return np.hstack([D, B.extra61(nf, ng)]), cols


def lumi_design(lb):
    spec = pd.read_json(lb / "spec.json", typ="series")
    f54, f61 = list(spec["features_54"]), list(spec["features_61"])
    lf = {t: pd.read_csv(lb / f"{t}_features.csv", dtype={"id": str}).set_index("id").loc[ids] for t in ("flash", "glm53")}
    L = pd.concat([lf[t].add_prefix(f"{t}:") for t in ("flash", "glm53")], axis=1)
    for c in spec["diff_features"]:
        L[f"d:{c}"] = L[f"flash:{c}"] - L[f"glm53:{c}"]
    return np.hstack([L[f54].to_numpy(np.float64),
                      pd.read_parquet(lb / "paired_token_features.parquet").loc[ids][f61].to_numpy(np.float64)]), f54


def flags_of(Mfit, Msc, j):
    """K 4 rows of the fitting run, K 6 rows of the scored run (median / MAD-sd of the fitting run's d:lp_mean)."""
    d = Mfit[:, j]
    med = np.median(d)
    sd = np.median(np.abs(d - med)) * 1.4826
    return d > med + 4 * sd, Msc[:, j] > med + 6 * sd, (med, sd)


def heads(folds, Mfit, Msc, keep):
    """Out of fold, fitted on Mfit (rows in keep), scored on Msc: PB-115 ll18 and p3 (v66's settings), and the legacy
    54-feature head (his recipe, LR C 0.05, standing in for ll_model.json)."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    y3 = np.where(y == LABELS.index("glm-5.3"), 1, np.where(y == LABELS.index("glm-5.3-flash"), 2, 0))
    gb = dict(learning_rate=0.03, num_leaves=15, subsample=0.8, subsample_freq=0, colsample_bytree=0.7,
              reg_alpha=1.0, reg_lambda=5.0, verbose=-1, n_jobs=4)
    ll, p3, leg = np.full((len(y), 18), np.log(1e-8)), np.zeros((len(y), 3)), np.full((len(y), 18), np.log(1e-6))
    for k in np.unique(folds):
        tr, va = (folds != k) & keep, folds == k
        s = StandardScaler().fit(Mfit[tr])
        a, b = s.transform(Mfit[tr]), s.transform(Msc[va])
        g18 = np.mean([lgb.LGBMClassifier(objective="multiclass", n_estimators=220, min_child_samples=25,
                                          random_state=sd, **gb).fit(a, y[tr]).predict_proba(b) for sd in B.SEEDS], 0)
        lr = LogisticRegression(C=0.025, max_iter=1000).fit(a, y[tr])
        ll[va] = np.log(np.clip(0.55 * lr.predict_proba(b) + 0.45 * g18, 1e-8, 1))
        g3 = np.mean([lgb.LGBMClassifier(objective="multiclass", n_estimators=240, min_child_samples=20,
                                         random_state=sd, **gb).fit(a, y3[tr]).predict_proba(b) for sd in B.SEEDS], 0)
        p3[va] = np.clip(0.5 * LogisticRegression(C=0.03, max_iter=1000).fit(a, y3[tr]).predict_proba(b) + 0.5 * g3,
                         1e-8, 1)
        sc, lr54 = X.fit(Mfit[tr][:, :54], y[tr], 0.05)
        leg[np.ix_(va, lr54.classes_)] = lr54.predict_log_proba(sc.transform(Msc[va][:, :54]))
    return ll, p3, leg


def pipeline(z, upd, ev, fl, ret, so):
    post = z + upd
    cur, base = post.argmax(1), z.argmax(1)
    keep = np.isin(cur, G)
    if ret == "guard":
        fable = np.isin(base, G) & (cur == E.F)
        before, after = z[:, E.F] - z[:, G].max(1), post[:, E.F] - post[:, G].max(1)
        keep |= fable & (after - before >= 0.30) & (after >= 0.25)
    else:
        keep |= np.isin(base, G) & ~np.isin(cur, G)
    refined = E.refine(z, ev)
    rp = refined.argmax(1)
    if so:
        delta, adj = post - z, refined.copy()
        for c in E.FAMILIES[:3]:
            w = delta[:, c]
            adj[:, c] += 0.55 * np.clip(w - w.mean(1, keepdims=True), -3.0, 3.0)
        other, top = adj.argmax(1), np.sort(refined, axis=1)
        rp = np.where((E.FAMILY[rp] == E.FAMILY[other]) & (top[:, -1] - top[:, -2] < 0.8), other, rp)
    return E.typography(np.where(keep, cur, rp), refined, fl)


def variants(z, H, Hc, skip, ev, fl, h0):
    """H / Hc: heads fitted on all rows / without the K 4 rows; skip: the scored run's K 6 rows."""
    out = {}
    for tag, (ll, p3, leg) in (("", H), (" +clean", Hc)):
        m3 = B.m3_from_p3(p3)
        pooled = np.logaddexp(np.log(0.75) + ll, np.log(0.25) + leg)
        if not tag:
            upd = B.update(z, ll, m3, 0.25, h0)
            out["v66"] = pipeline(z, upd, ev, fl, "broad", False)
            out["sopb"] = pipeline(z, upd, ev, fl, "guard", True)
        upd = B.update(z, pooled, m3, 0.25, h0)
        out[f"lv724{tag}"] = pipeline(z, upd, ev, fl, "broad", True)
        upd[skip] = 0.0
        out[f"lv724{tag} +skip" if not tag else "lv724 +cs"] = pipeline(z, upd, ev, fl, "broad", True)
    return out


def main():
    lb = Path(sys.argv[1])
    gr, e51 = R / "outputs" / "glm_runs", R / "outputs" / "exp051_glm_cut160"
    M_l, f54 = lumi_design(lb)
    M_o, cols = run_design(gr / "dl_glmllp_flash/out", gr / "dl_glmllp_glm53/out")
    assert cols == f54
    M_a, _ = run_design(e51, e51)
    M_b, _ = run_design(e51, e51 / "s1")
    j = cols.index("d:lp_mean")
    setups = {"lumi->ours": (M_l, M_o), "A->B": (M_a, M_b)}
    fl4 = {}
    for tag, (Mf, Ms) in setups.items():
        k4, k6, (med, sd) = flags_of(Mf, Ms, j)
        fl4[tag] = (k4, k6)
        print(f"{tag}: fitting run d:lp_mean median {med:.4f} MAD-sd {sd:.4f}; K4 rows in the fitting run {k4.sum()}, "
              f"K6 rows in the scored run {k6.sum()} (K6 in the fitting run {(Mf[:, j] > med + 6 * sd).sum()})",
              flush=True)
    S = E.style(texts)
    flags = (np.array([" — " in t for t in texts]), np.array(["’" in t for t in texts]), np.array(["—" in t for t in texts]))
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    pb = X.E.blend(members, X.E.CORE)
    zl = np.log(np.clip(X.E.sinkhorn(pb), 1e-12, None))
    h0 = X.HIS["entropy_ref"]
    score = lambda p, yy=train.model: balanced_accuracy(yy, np.asarray(LABELS)[p])
    every = np.ones(len(y), bool)
    acc, keep0 = {}, {}
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        lines = []
        for tag, (Mf, Ms) in setups.items():
            k4, k6 = fl4[tag]
            H = heads(folds, Mf, Ms, every)
            Hc = heads(folds, Mf, Ms, ~k4)[:2] + H[2:]   # the legacy head stays as shipped (all rows)
            out = variants(zl, H, Hc, k6, ev, flags, h0)
            ref = score(out["lv724"])
            for k, p in out.items():
                acc.setdefault((tag, k), []).append(score(p) - ref)
            lines.append(f"{tag}: lv724 {ref:.4f} " + " ".join(f"| {k} {score(p) - ref:+.4f}" for k, p in out.items()
                                                                 if k != "lv724"))
            if seed is None:
                keep0[tag] = (H, Hc, ev)
        print(f"folds {seed}:\n  " + "\n  ".join(lines), flush=True)
    print("\nmeans vs lv724 over 4 splits:", flush=True)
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
                yy = np.asarray(LABELS)[y[idx]]
                out = variants(z, tuple(a[idx] for a in H), tuple(a[idx] for a in Hc), k6[idx], ev0[idx],
                               tuple(f[idx] for f in flags), h0)
                r0 = score(out["lv724"], yy)
                for k, p in out.items():
                    res.setdefault(k, []).append(score(p, yy) - r0)
            print(f"{tag} {how} draws vs lv724: " + "  ".join(
                f"{k} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%}, <0 {np.mean(np.array(v) < 0):.0%})"
                for k, v in res.items() if k != "lv724"), flush=True)


if __name__ == "__main__":
    main()
