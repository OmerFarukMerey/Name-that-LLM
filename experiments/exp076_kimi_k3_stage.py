"""exp076: a Kimi-K3 likelihood stage in front of the public 0.720's post-processing.

Kimi-K3 (2.8T MoE, open weights) is one of the 18 classes. teddybrown414/kimi-k3-likelihood-name-that-llm holds its
per-token scores (log p, entropy, E_p[log p^2], rank) of 1,934 train passages: unsloth's UD-Q1_0 cut into 23 segments by
xerneas (kimik3-q1-ntl-segs-a/b/c), streamed with ntl-segrun on 2x T4, an empty user turn and an empty thinking channel
before the passage, at most 192 tokens, ~12.7 s per passage. All 150 kimi-k3 passages are scored; the other 1,784 are
random. Raw K3 likelihood does not single out kimi-k3 (its passages rank 10th of 18), but the contrast with a small base
model does (lp_mean - Qwen3-4B-Base: AUC 0.839 kimi vs rest, against 0.72-0.74 for the same contrast under Kimi-Linear
or Qwen3.8-27B in exp054: a self signal, not the generic chat-model effect).

Stage: on rows outside the GLM stage's selection (top 30% by GLM mass) with P(kimi-k3) above a threshold, an 18-class
head on K3 features + contrasts (exp054's columns) is added as zl + W / T' ll and re-normalised; everything after it
(GLM stage, guarded Fable return, sibling odds, lumibee's residual and typography: exp074) runs unchanged on the new
logits. Rows are chosen by threshold, not by a share, so the estimate on the scored subset is unbiased: kimi-k3 is fully
scored and the other classes are random samples, so each class's recall change is estimated without bias. The share
of all 2,699 rows above each threshold (outside the GLM rows) is what the stage would have to read on the test.

    python -I experiments/exp076_kimi_k3_stage.py <ntl-glmllp-flash out> <ntl-glmllp-glm53 out> <kimi_k3_train_scores.npz>
    python -I experiments/exp076_kimi_k3_stage.py export <kimi_k3_train_scores.npz> <dest.npz>
    python -I experiments/exp076_kimi_k3_stage.py noise <flash out> <glm53 out> <k3 scores.npz> <gaps.npy>
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("OMP_NUM_THREADS", "4")
import exp050_glm_ll_head as X  # noqa: E402
import exp051_glm_cut160 as Y  # noqa: E402
import exp052_qwen_sibling_ll as Q52  # noqa: E402
import exp054_kimi_sibling_ll as E54  # noqa: E402
import exp065_user_prefix as P  # noqa: E402
import exp074_sibling_odds as SO  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from exp073_slot0_clean import HIS_SD, head  # noqa: E402
from scipy.special import log_softmax  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402
from ntl.oofbank import paired_bootstrap  # noqa: E402

LABELS, G = SO.LABELS, SO.G
KI = list(LABELS).index("kimi-k3")
CUT = int(os.environ.get("EXP076_CUT", "160"))
THRESHOLDS = tuple(float(t) for t in os.environ.get("EXP076_T", "0.05,0.10,0.15,0.20,0.30").split(","))
WEIGHTS = (0.75, 1.0, 1.25, 1.5)


def k3_stage(zl, llk, rows, W, h0):
    """zl + W / T' llk on `rows`, re-normalised (T' = the stage temperature to entropy_ref, as the GLM stage)."""
    out = zl.copy()
    out[rows] = log_softmax(zl[rows] + W / X.match_temperature(zl, h0) * llk[rows], axis=1)
    return out


def main():
    dflash, dglm, k3path = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({lab: i for i, lab in enumerate(LABELS)}).to_numpy()
    prompts = train.prompt_id.to_numpy()
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    nf, ng = P.load_prefix(dflash, "flash", ids), P.load_prefix(dglm, "glm53", ids)
    D, cols = X.design(X.features(nf, texts, 160), X.features(ng, texts, 160), names, X.HIS["diff_features"])
    d = D[:, cols.index("d:lp_mean")]
    med = np.median(d)
    sd = np.median(np.abs(d - med)) * 1.4826
    bad6 = d > med + 6 * sd
    keep_his = ~bad6
    for i in np.flatnonzero(bad6)[np.argsort(d[bad6])]:
        trial = keep_his.copy()
        trial[i] = True
        if d[trial].std() > HIS_SD:
            break
        keep_his = trial

    k3 = E54.load_scores(k3path)
    sc = np.array([i in k3 for i in ids])
    si = np.flatnonzero(sc)
    sids, stexts = [ids[i] for i in si], [texts[i] for i in si]
    F = lambda s: pd.DataFrame(X.features(s, stexts, CUT))[names]
    K = F([k3[i] for i in sids])
    refs = {"q4b": F(X.load_ref("q4b", sids)), "flash": F(Y.load(Y.D512, "flash", sids)), "q38": F(Q52.load_q38(sids))}
    dd = {k: (K[Q52.DIFF] - v[Q52.DIFF]).to_numpy(np.float64) for k, v in refs.items()}
    k = K.to_numpy(np.float64)
    SETS = {"k3+d(q4b)": np.hstack([k, dd["q4b"]]), "k3+d(q4b,q38)": np.hstack([k, dd["q4b"], dd["q38"]]),
            "k3+d(q4b,flash,q38)": np.hstack([k, dd["q4b"], dd["flash"], dd["q38"]])}
    print(f"cut {CUT}: {sc.sum()} texts with K3 scores (kimi-k3 {np.sum(y[sc] == KI)} of {np.sum(y == KI)})", flush=True)

    S = SO.style(texts)
    flags = (np.array([" — " in t for t in texts]), np.array(["’" in t for t in texts]),
             np.array(["—" in t for t in texts]))
    nlm = np.load(X.E.NLM_OOF)
    members = {m: nlm[f"oof_{m}"].astype(np.float64) for m in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    zl = np.log(np.clip(X.E.sinkhorn(X.E.blend(members, X.E.CORE)), 1e-12, None))
    h0 = X.HIS["entropy_ref"]
    lab = np.asarray(LABELS)
    ba = lambda p, m=sc: balanced_accuracy(lab[y[m]], lab[p[m]])

    glm_rows = np.zeros(len(y), bool)
    glm_rows[np.argsort(-np.exp(zl[:, G]).sum(1), kind="stable")[:int(0.30 * len(y))]] = True
    pk = np.exp(zl[:, KI])
    for t in THRESHOLDS:
        above = (pk > t) & ~glm_rows
        print(f"P(kimi) > {t:.2f} outside the GLM rows: {above.mean():.3f} of all rows ({above.sum()}), "
              f"{np.mean(above[y == KI]):.3f} of kimi-k3 rows; scored {np.sum(above & sc)}", flush=True)

    seeds = [None if v == "none" else int(v) for v in os.environ.get("EXP076_SEEDS", "none,1,2,3").split(",")]
    for seed in seeds:
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = SO.evidence_oof(S, y, folds)
        his = head(D, y, folds, keep_his)
        base = SO.pipeline(zl, his, h0, ev, flags, "guard", (0.55, 0.8))
        r0 = ba(base)
        print(f"\nfolds {seed}: 0.720 recipe on the scored rows {r0:.4f} (all rows {ba(base, slice(None)):.4f}); "
              f"kimi recall {np.mean(base[y == KI] == KI):.3f}", flush=True)
        sfolds = prompt_folds(prompts[si]) if seed is None else prompt_folds(prompts[si], seed=seed)
        for nm, A in SETS.items():
            lr = X.oof_head(A, y[si], sfolds, 0.05)
            for hn, v in (("lr", lr), ("gbm", X.mix(lr, X.oof_gbm(A, y[si], sfolds)))):
                llk = np.zeros_like(zl)
                llk[si] = v
                res = []
                for t in THRESHOLDS:
                    rows = (pk > t) & ~glm_rows & sc
                    for W in WEIGHTS:
                        p = SO.pipeline(k3_stage(zl, llk, rows, W, h0), his, h0, ev, flags, "guard", (0.55, 0.8))
                        txt = f"{t:.2f}/{W:g} {ba(p) - r0:+.4f} k{np.mean(p[y == KI] == KI):.2f}"
                        if seed is None and nm == "k3+d(q4b,q38)" and hn == "gbm" and W == 1.0:
                            g = paired_bootstrap(y[sc], p[sc], base[sc], prompts[sc], n=1000)
                            txt += f" [{g[1]:+.4f},{g[2]:+.4f}]"
                        res.append(txt)
                print(f"  {nm:20s} {hn:3s} | " + " | ".join(res), flush=True)


def export(k3path, dest):
    """The head's training matrix for the notebook (fitted there: StandardScaler + LR C 0.05, HistGBM, mixed 0.5):
    K3 features at CUT tokens + d(q4b) [+ d(q38)] on the 1,934 scored train texts, labels as class indices."""
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    k3 = E54.load_scores(Path(k3path))
    si = np.flatnonzero([i in k3 for i in ids])
    sids, stexts = [ids[i] for i in si], [texts[i] for i in si]
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    F = lambda s: pd.DataFrame(X.features(s, stexts, CUT))[names]
    K, q4, q38 = F([k3[i] for i in sids]), F(X.load_ref("q4b", sids)), F(Q52.load_q38(sids))
    cols = names + [f"d_q4b:{c}" for c in Q52.DIFF]
    A = np.hstack([K.to_numpy(np.float64), (K[Q52.DIFF] - q4[Q52.DIFF]).to_numpy(np.float64)])
    B = np.hstack([A, (K[Q52.DIFF] - q38[Q52.DIFF]).to_numpy(np.float64)])
    y = train.model.map({lab: i for i, lab in enumerate(LABELS)}).to_numpy()[si]
    np.savez(dest, ids=np.asarray(sids, dtype="U32"), y=y.astype(np.int64), labels=np.asarray(LABELS, dtype="U32"),
             x_q4b=A, x_q38=B, cols_q4b=np.asarray(cols, dtype="U48"),
             cols_q38=np.asarray(cols + [f"d_q38:{c}" for c in Q52.DIFF], dtype="U48"), cut=np.int64(CUT),
             diff=np.asarray(Q52.DIFF, dtype="U32"), names=np.asarray(names, dtype="U32"))
    print(f"exported {A.shape} / {B.shape} to {dest}", flush=True)



def noise(dflash, dglm, k3path, gap_npy, reps=5):
    """The stage when the test-time K3 features differ from the train run's as ntl-k3check measured: each held-out
    text gets the per-text K3 feature gap (ours - his, raw units, a random row of gap_npy) added before the contrasts;
    the head is still fitted on the train run's clean features (as in the notebook). k3+d(q4b,q38) and k3+d(q4b),
    LR + GBM, W 1, thresholds 0.05 / 0.10 / 0.15, the 0.720 recipe, default folds; `reps` noise draws."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    gaps = np.load(gap_npy)
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({lab: i for i, lab in enumerate(LABELS)}).to_numpy()
    prompts = train.prompt_id.to_numpy()
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    nf, ng = P.load_prefix(dflash, "flash", ids), P.load_prefix(dglm, "glm53", ids)
    D, cols = X.design(X.features(nf, texts, 160), X.features(ng, texts, 160), names, X.HIS["diff_features"])
    d = D[:, cols.index("d:lp_mean")]
    med = np.median(d)
    sd = np.median(np.abs(d - med)) * 1.4826
    bad6 = d > med + 6 * sd
    keep_his = ~bad6
    for i in np.flatnonzero(bad6)[np.argsort(d[bad6])]:
        trial = keep_his.copy()
        trial[i] = True
        if d[trial].std() > HIS_SD:
            break
        keep_his = trial
    k3 = E54.load_scores(Path(k3path))
    sc = np.array([i in k3 for i in ids])
    si = np.flatnonzero(sc)
    sids, stexts = [ids[i] for i in si], [texts[i] for i in si]
    F = lambda s: pd.DataFrame(X.features(s, stexts, CUT))[names].to_numpy(np.float64)
    K, q4, q38 = F([k3[i] for i in sids]), F(X.load_ref("q4b", sids)), F(Q52.load_q38(sids))
    if os.environ.get("EXP076_F32"):   # the notebook ships the matrix as float32 (Kaggle's 1 MB source limit)
        K, q4, q38 = (a.astype(np.float32).astype(np.float64) for a in (K, q4, q38))
    di = [names.index(c) for c in Q52.DIFF]
    design = lambda k, r, use38: np.hstack([k[r], k[r][:, di] - q4[r][:, di]]
                                           + ([k[r][:, di] - q38[r][:, di]] if use38 else []))
    S = SO.style(texts)
    flags = (np.array([" — " in t for t in texts]), np.array(["’" in t for t in texts]),
             np.array(["—" in t for t in texts]))
    nlm = np.load(X.E.NLM_OOF)
    members = {m: nlm[f"oof_{m}"].astype(np.float64) for m in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    zl = np.log(np.clip(X.E.sinkhorn(X.E.blend(members, X.E.CORE)), 1e-12, None))
    h0 = X.HIS["entropy_ref"]
    lab = np.asarray(LABELS)
    ba = lambda p: balanced_accuracy(lab[y[sc]], lab[p[sc]])
    glm_rows = np.zeros(len(y), bool)
    glm_rows[np.argsort(-np.exp(zl[:, G]).sum(1), kind="stable")[:int(0.30 * len(y))]] = True
    pk = np.exp(zl[:, KI])
    folds = prompt_folds(prompts)
    ev = SO.evidence_oof(S, y, folds)
    his = head(D, y, folds, keep_his)
    base = SO.pipeline(zl, his, h0, ev, flags, "guard", (0.55, 0.8))
    r0 = ba(base)
    sfolds = prompt_folds(prompts[si])
    rng = np.random.default_rng(0)
    print(f"noise: {len(gaps)} measured per-text K3 feature gaps; 0.720 recipe on the scored rows {r0:.4f}", flush=True)
    for use38 in (True, False):
        for rep in range(reps + 1):
            kv = K if rep == 0 else K + gaps[rng.integers(0, len(gaps), len(K))]
            v = np.zeros((len(si), 18))
            for f in np.unique(sfolds):
                tr, va = sfolds != f, sfolds == f
                A, B = design(K, tr, use38), design(kv, va, use38)
                s1 = StandardScaler().fit(A)
                lr = LogisticRegression(C=0.05, max_iter=5000).fit(s1.transform(A), y[si][tr])
                s2 = StandardScaler().fit(A)
                gb = HistGradientBoostingClassifier(**X.GBM).fit(s2.transform(A), y[si][tr])
                v[va] = np.log(0.5 * lr.predict_proba(s1.transform(B))
                               + 0.5 * np.clip(gb.predict_proba(s2.transform(B)), 1e-12, None))
            llk = np.zeros_like(zl)
            llk[si] = v
            res = []
            for t in (0.05, 0.10, 0.15):
                rows = (pk > t) & ~glm_rows & sc
                p = SO.pipeline(k3_stage(zl, llk, rows, 1.0, h0), his, h0, ev, flags, "guard", (0.55, 0.8))
                res.append(f"t {t:.2f} {ba(p) - r0:+.4f} k{np.mean(p[y == KI] == KI):.2f}")
            print(f"  {'k3+d(q4b,q38)' if use38 else 'k3+d(q4b)':14s} {'clean' if rep == 0 else f'noise {rep}':8s} | "
                  + " | ".join(res), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "noise":
        noise(*sys.argv[2:6])
    else:
        main()
