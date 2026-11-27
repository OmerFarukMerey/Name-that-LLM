"""exp078: lumibee's "NTL Kiro v66 PB115 Hybrid Apex" (team 0.721, 11-24) GLM stage changes out of fold, on exp074's
replay of the 0.720 (ranjeet258's Sibling Odds: the 160 member at his run's corruption level, dennis6886's guard,
sibling odds 0.55 / 0.8, lumibee's residual and typography). v66 changes two things in the stage:
  - the head: PB-115 = his 54 features + 61 token-aligned ones (13 per model on high/low-entropy tokens, head/tail
    32 tokens, z quantiles; 35 paired Flash - GLM-5.3 per-token differences; v1_token_features.py, transcribed below),
    55% LR18 (C 0.025) + 45% 3-seed LightGBM18, and a direct 3-class head (other / glm-5.3 / flash: 50% LR3 C 0.03 +
    50% 3-seed LGB3);
  - the update: zl + (1 - a) W/T' ll18 + a 1.2/T3 m3 on the selected texts (a 0.25; T3 matches entropy 0.90; m3 = the
    GLM pair's log-odds against the 16 others, zero on those 16, so their order is untouched).
Variants (all on the 0.720 recipe; cover 0.30, mass order, W 1.5 as the 0.720):
  his            the 0.720: his 54-feature LR, 18-class update
  his +h25       + the hybrid update, m3 from ll18 (a 0.25)
  his +m100      the marginal update only (a 1)
  pb115          the PB-115 18-class head, 18-class update
  pb115 +h25d    + the hybrid with the direct 3-class head (v66 as shipped)
  pb115 +h25     + the hybrid, m3 from its ll18
Heads are fitted on the other folds at his run's corruption level (exp074's keep_his) and, as a check, on all rows.
4 fold splits, then the test-like draws of exp072.

    python -I experiments/exp078_pb115_hybrid.py <ntl-glmllp-flash out> <ntl-glmllp-glm53 out>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp050_glm_ll_head as X  # noqa: E402
import exp065_user_prefix as P  # noqa: E402
import exp074_sibling_odds as E  # noqa: E402
import numpy as np  # noqa: E402
from exp072_test_mix import draw  # noqa: E402
from exp073_slot0_clean import HIS_SD, head  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402
from ntl.oofbank import paired_bootstrap  # noqa: E402

LABELS, G = X.LABELS, list(X.GLM)
CUT = 160
SEEDS = (42, 1042, 2042)


def single_extra(s):
    lp, h, m2, rk = (s[:, j].astype(np.float64) for j in range(4))
    var = np.maximum(m2 - h * h, 1e-9)
    z = (lp + h) / np.sqrt(var)
    k = min(32, len(lp))
    hi = h > 1.5
    lo = ~hi
    zq = np.quantile(z, [0.10, 0.50, 0.90])
    m = lambda a, mask: float(a[mask].mean()) if mask.any() else float(a.mean())
    return [lp[:k].mean(), lp[-k:].mean(), (lp[:k] + h[:k]).sum() / np.sqrt(var[:k].sum()),
            (lp[-k:] + h[-k:]).sum() / np.sqrt(var[-k:].sum()), m(lp, hi), m(z, hi), m((rk == 0).astype(float), hi),
            m(np.log1p(rk), hi), m(lp, lo), m(z, lo), zq[0], zq[1], zq[2]]


def paired(sf, sg):
    n = min(len(sf), len(sg))
    sf, sg = sf[:n], sg[:n]
    lpf, hf, m2f, rkf = (sf[:, j].astype(np.float64) for j in range(4))
    lpg, hg, m2g, rkg = (sg[:, j].astype(np.float64) for j in range(4))
    zf = (lpf + hf) / np.sqrt(np.maximum(m2f - hf * hf, 1e-9))
    zg = (lpg + hg) / np.sqrt(np.maximum(m2g - hg * hg, 1e-9))
    dlp, dlrk, dz, dent = lpf - lpg, np.log1p(rkf) - np.log1p(rkg), zf - zg, hf - hg
    sqn, dq, half, k = np.sqrt(float(n)), np.quantile(dlp, [0.10, 0.25, 0.50, 0.75, 0.90]), max(n // 2, 1), min(32, n)
    hi = 0.5 * (hf + hg) > 1.5
    t1f, t1g = ((rkf == 0) & (rkg > 0)).mean(), ((rkg == 0) & (rkf > 0)).mean()
    t5f, t5g = ((rkf < 5) & (rkg >= 5)).mean(), ((rkg < 5) & (rkf >= 5)).mean()
    t = lambda a: a.mean() * sqn / (a.std() + 1e-6)
    return [dlp.mean(), dlp.std(), t(dlp), (dlp > 0).mean(), (dlp > 1).mean(), (dlp < -1).mean(), *dq,
            dlp[:half].mean(), dlp[half:].mean() if n > half else dlp.mean(), dlp[:k].mean(), dlp[-k:].mean(),
            t1f, t1g, ((rkf == 0) & (rkg == 0)).mean(), t1f - t1g, t5f, t5g, t5f - t5g,
            dlrk.mean(), dlrk.std(), t(dlrk), dz.mean(), dz.std(), t(dz), (dz > 0).mean(),
            dent.mean(), dent.std(), (dent > 0).mean(),
            dlp[hi].mean() if hi.any() else dlp.mean(), (dlp[hi] > 0).mean() if hi.any() else (dlp > 0).mean(),
            dz[hi].mean() if hi.any() else dz.mean()]


def extra61(nf, ng):
    rows = [single_extra(f[:CUT]) + single_extra(g[:CUT]) + paired(f[:CUT], g[:CUT]) for f, g in zip(nf, ng)]
    A = np.asarray(rows, dtype=np.float64)
    assert A.shape[1] == 61 and np.isfinite(A).all()
    return A


def pb115_heads(M, y, folds, keep):
    """Out of fold: ll18 = log(0.55 LR18 + 0.45 mean LGB18), p3 = 0.5 LR3 + 0.5 mean LGB3 (v66's settings)."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    y3 = np.where(y == LABELS.index("glm-5.3"), 1, np.where(y == LABELS.index("glm-5.3-flash"), 2, 0))
    ll18, p3 = np.full((len(y), 18), np.log(1e-8)), np.zeros((len(y), 3))
    gb = dict(learning_rate=0.03, num_leaves=15, subsample=0.8, subsample_freq=0, colsample_bytree=0.7,
              reg_alpha=1.0, reg_lambda=5.0, verbose=-1, n_jobs=4)
    for k in np.unique(folds):
        tr, va = (folds != k) & keep, folds == k
        sc = StandardScaler().fit(M[tr])
        a, b = sc.transform(M[tr]), sc.transform(M[va])
        lr = LogisticRegression(C=0.025, max_iter=1000).fit(a, y[tr])
        assert list(lr.classes_) == list(range(18))
        g18 = np.mean([lgb.LGBMClassifier(objective="multiclass", n_estimators=220, min_child_samples=25,
                                          random_state=s, **gb).fit(a, y[tr]).predict_proba(b) for s in SEEDS], 0)
        ll18[va] = np.log(np.clip(0.55 * lr.predict_proba(b) + 0.45 * g18, 1e-8, 1))
        lr3 = LogisticRegression(C=0.03, max_iter=1000).fit(a, y3[tr])
        g3 = np.mean([lgb.LGBMClassifier(objective="multiclass", n_estimators=240, min_child_samples=20,
                                         random_state=s, **gb).fit(a, y3[tr]).predict_proba(b) for s in SEEDS], 0)
        p3[va] = np.clip(0.5 * lr3.predict_proba(b) + 0.5 * g3, 1e-8, 1)
    return ll18, p3


NON = np.ones(18, bool)
NON[G] = False


def m3_from_ll18(ll):
    p = np.clip(np.exp(ll), 1e-8, 1)
    out = np.zeros_like(ll)
    rest = np.log(np.clip(p[:, NON].sum(1), 1e-8, 1)) + np.log(1 / NON.sum())
    out[:, G] = np.log(p[:, G]) - rest[:, None]
    return out


def m3_from_p3(p3):
    out = np.zeros((len(p3), 18))
    rest = np.log(p3[:, 0]) + np.log(1 / NON.sum())
    out[:, LABELS.index("glm-5.3")] = np.log(p3[:, 1]) - rest
    out[:, LABELS.index("glm-5.3-flash")] = np.log(p3[:, 2]) - rest
    return out


def pipeline(zl, upd, ev, flags):
    """exp074's pipeline (guard + sibling odds) with the stage's update given per text (zero off the selection)."""
    post = zl + upd
    cur, base = post.argmax(1), zl.argmax(1)
    keep = np.isin(cur, G)
    fable = np.isin(base, G) & (cur == E.F)
    before, after = zl[:, E.F] - zl[:, G].max(1), post[:, E.F] - post[:, G].max(1)
    keep |= fable & (after - before >= 0.30) & (after >= 0.25)
    refined = E.refine(zl, ev)
    rp = refined.argmax(1)
    delta, adj = post - zl, refined.copy()
    for cols in E.FAMILIES[:3]:
        w = delta[:, cols]
        adj[:, cols] += 0.55 * np.clip(w - w.mean(1, keepdims=True), -3.0, 3.0)
    other, top = adj.argmax(1), np.sort(refined, axis=1)
    rp = np.where((E.FAMILY[rp] == E.FAMILY[other]) & (top[:, -1] - top[:, -2] < 0.8), other, rp)
    return E.typography(np.where(keep, cur, rp), refined, flags)


def update(zl, ll18, m3, alpha, h0, cover=0.30, W=1.5):
    sel = np.argsort(-np.exp(zl[:, G]).sum(1), kind="stable")[:int(cover * len(zl))]
    upd = np.zeros_like(zl)
    d = (1 - alpha) * W / X.match_temperature(zl, h0) * ll18[sel]
    if alpha > 0:
        d = d + alpha * 1.2 / X.match_temperature(zl, 0.90) * m3[sel]
    upd[sel] = d
    return upd


def main():
    dflash, dglm = sys.argv[1], sys.argv[2]
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({lab: i for i, lab in enumerate(LABELS)}).to_numpy()
    prompts = train.prompt_id.to_numpy()
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    nf, ng = P.load_prefix(dflash, "flash", ids), P.load_prefix(dglm, "glm53", ids)
    D, cols = X.design(X.features(nf, texts, CUT), X.features(ng, texts, CUT), names, X.HIS["diff_features"])
    assert D.shape[1] == 54, D.shape
    M = np.hstack([D, extra61(nf, ng)])
    d = D[:, cols.index("d:lp_mean")]
    med = np.median(d)
    bad6 = d > med + 6 * np.median(np.abs(d - med)) * 1.4826
    keep_his = ~bad6                     # exp074: his run's corruption level
    for i in np.flatnonzero(bad6)[np.argsort(d[bad6])]:
        trial = keep_his.copy()
        trial[i] = True
        if d[trial].std() > HIS_SD:
            break
        keep_his = trial
    print(f"rows: {len(y)}, his-level keep {keep_his.sum()}, design 54 + 61 = {M.shape[1]}", flush=True)
    S = E.style(texts)
    flags = (np.array([" — " in t for t in texts]), np.array(["’" in t for t in texts]),
             np.array(["—" in t for t in texts]))
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    pb = X.E.blend(members, X.E.CORE)
    zl = np.log(np.clip(X.E.sinkhorn(pb), 1e-12, None))
    h0 = X.HIS["entropy_ref"]
    score = lambda p, yy=train.model: balanced_accuracy(yy, np.asarray(LABELS)[p])

    def variants(z, H, ev, fl):
        out = {}
        for tag in [t for t in H if t.endswith("his")]:
            ll = H[tag]
            m3 = m3_from_ll18(ll)
            out[f"{tag}"] = pipeline(z, update(z, ll, m3, 0.0, h0), ev, fl)
            out[f"{tag} +h25"] = pipeline(z, update(z, ll, m3, 0.25, h0), ev, fl)
            out[f"{tag} +m100"] = pipeline(z, update(z, ll, m3, 1.0, h0), ev, fl)
        for tag in [t for t in H if t.endswith("pb115")]:
            ll, p3 = H[tag]
            out[f"{tag}"] = pipeline(z, update(z, ll, m3_from_ll18(ll), 0.0, h0), ev, fl)
            out[f"{tag} +h25"] = pipeline(z, update(z, ll, m3_from_ll18(ll), 0.25, h0), ev, fl)
            out[f"{tag} +h25d"] = pipeline(z, update(z, ll, m3_from_p3(p3), 0.25, h0), ev, fl)
        return out

    every = np.ones(len(y), bool)
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        H = {"his": head(D, y, folds, keep_his), "all:his": head(D, y, folds, every),
             "pb115": pb115_heads(M, y, folds, keep_his), "all:pb115": pb115_heads(M, y, folds, every)}
        out = variants(zl, H, ev, flags)
        ref = score(out["his"])
        print(f"\nfolds {seed}: the 0.720 replay ('his') {ref:.4f}; stack {score(zl.argmax(1)):.4f}", flush=True)
        for k, p in out.items():
            if k != "his":
                print(f"  {k:<18} {score(p) - ref:+.4f}  (moves vs his: {int((p != out['his']).sum())})", flush=True)
        if seed is None:
            for a in ("his +h25", "pb115", "pb115 +h25d", "all:pb115 +h25d"):
                g = paired_bootstrap(y, out[a], out["his"], prompts, n=1000)
                print(f"    {a} vs his: {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]", flush=True)
            H0, ev0 = H, ev

    for how in ("k2", "mix"):
        rng = np.random.default_rng(0)
        res = {}
        for _ in range(300):
            idx = draw(rng, prompts, y, how)
            z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
            yy = np.asarray(LABELS)[y[idx]]
            Hd = {k: (v[idx] if not isinstance(v, tuple) else tuple(a[idx] for a in v)) for k, v in H0.items()}
            out = variants(z, Hd, ev0[idx], tuple(f[idx] for f in flags))
            r0 = score(out["his"], yy)
            for k, p in out.items():
                res.setdefault(k, []).append(score(p, yy) - r0)
        print(f"\n{how} draws vs his:", flush=True)
        for k, v in res.items():
            if k == "his":
                continue
            v = np.array(v)
            print(f"  {k:<18} {v.mean():+.4f} (se {v.std(ddof=1) / np.sqrt(len(v)):.4f}, > 0 in {np.mean(v > 0):.0%}, "
                  f"< 0 in {np.mean(v < 0):.0%})", flush=True)


if __name__ == "__main__":
    main()
