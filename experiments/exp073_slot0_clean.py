"""exp073: GLM-5.3's batch-slot corruption. In every GLM-5.3 run of ntl-segrun we have (exp050 old prefix, exp051 160 cut
and its shuffled twin, exp053 pool texts, ntl-glmllp prefix B, and estopadilla's own prefix A/B run), ~1% of texts get
log-probs far below Flash's (mean log p -5 to -8.5 per token where Flash reads -1.5 to -3), 20 of the 27 worst in the
first slot of an 8-text decode batch and the rest in slots 1-2. Flash never shows it. The flagged texts repeat across
two runs with the same order (23 of 26), so the hidden run has its own ~1% at its own slot-0 texts.

Flag: d = d:lp_mean (Flash minus GLM-5.3 mean log p at the cut) above median + K x MAD-sd, train constants per cut.
  train  the head is fitted without the flagged rows (his recipe: 54 features, C 0.05)
  skip   the stage leaves flagged texts at the stack's call
Reference ("his"): the 160-token head fitted with only the mildest corrupted rows kept, until d:lp_mean's sd reaches
his scaler's 0.2446 (ll_model.json: his run's corruption level; ours with every row is 0.350, clean 0.201).
Out of fold, stand-in stack, mass order, 30%, return, 4 fold splits; then the test-like draws of exp072.

    python -I experiments/exp073_slot0_clean.py <ntl-glmllp-flash out> <ntl-glmllp-glm53 out> grid
    python -I experiments/exp073_slot0_clean.py <ntl-glmllp-flash out> <ntl-glmllp-glm53 out> export <K train> <K skip>
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp050_glm_ll_head as X  # noqa: E402
import exp065_user_prefix as P  # noqa: E402
import numpy as np  # noqa: E402
from exp072_test_mix import draw, stage  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402
from ntl.oofbank import paired_bootstrap  # noqa: E402

HIS_SD = 0.2446   # ll_model.json scale of d:lp_mean


def head(D, y, folds, keep, C=0.05):
    ll = np.full((len(y), 18), np.log(1e-6))
    for k in np.unique(folds):
        tr, va = (folds != k) & keep, folds == k
        sc, lr = X.fit(D[tr], y[tr], C)
        ll[np.ix_(va, lr.classes_)] = lr.predict_log_proba(sc.transform(D[va]))
    return ll


def main():
    dflash, dglm, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({l: i for i, l in enumerate(X.LABELS)}).to_numpy()
    prompts = train.prompt_id.to_numpy()
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    nf, ng = P.load_prefix(dflash, "flash", ids), P.load_prefix(dglm, "glm53", ids)
    D, d, const = {}, {}, {}
    for cut in (160, 320):
        D[cut], cols = X.design(X.features(nf, texts, cut), X.features(ng, texts, cut), names, X.HIS["diff_features"])
        d[cut] = D[cut][:, cols.index("d:lp_mean")]
        med = np.median(d[cut])
        const[cut] = (med, np.median(np.abs(d[cut] - med)) * 1.4826)
        print(f"cut {cut}: d:lp_mean median {const[cut][0]:.4f} MAD-sd {const[cut][1]:.4f}; flagged at K 3/4/5/6/8/10: "
              + "/".join(str(int((d[cut] > const[cut][0] + K * const[cut][1]).sum())) for K in (3, 4, 5, 6, 8, 10)),
              flush=True)
    flag = lambda cut, K: d[cut] > const[cut][0] + K * const[cut][1]

    if mode == "export":
        K, K_skip = float(sys.argv[4]), float(sys.argv[5])
        keys = {k: P.P716[k] for k in ("prefix", "user_template", "prefix_rows", "tok_per_char")}
        for cut in (160, 320):
            keep = ~flag(cut, K)
            name = f"prefix_new{cut}_clean"
            X.export(name, D[cut][keep], cols, y[keep], P.NEW_C, P.P716["W"],
                     note=f": user-turn prefix, {cut} tokens, our ntl-glmllp run without the {int((~keep).sum())} "
                          f"GLM-5.3 slot-corrupted rows (d:lp_mean > median + {K:g} MAD-sd, exp073); the stage skips "
                          f"texts above median + {K_skip:g} MAD-sd")
            path = X.OUT / "heads" / f"{name}.json"
            thr = float(const[cut][0] + K_skip * const[cut][1])
            path.write_text(json.dumps(dict(json.loads(path.read_text()), max_text_tokens=cut, **keys,
                                            skip_d_lp_mean=thr)), encoding="utf-8")
            print(f"{name}: {keep.sum()} rows, skip_d_lp_mean {thr:.4f}", flush=True)
        return

    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    pb = X.E.blend(members, X.E.CORE)
    zl = np.log(np.clip(X.E.sinkhorn(pb), 1e-12, None))
    base = zl.argmax(1)
    h0 = X.HIS["entropy_ref"]
    score = lambda p: balanced_accuracy(train.model, np.asarray(X.LABELS)[p])

    bad6 = flag(160, 6)
    order = np.flatnonzero(bad6)[np.argsort(d[160][bad6])]   # mildest first
    keep_his = ~bad6
    for i in order:
        trial = keep_his.copy()
        trial[i] = True
        if d[160][trial].std() > HIS_SD:
            break
        keep_his = trial
    print(f"his-level: {(keep_his & bad6).sum()} of {bad6.sum()} corrupted rows kept, d:lp_mean sd "
          f"{d[160][keep_his].std():.4f}", flush=True)

    TRAIN_K, SKIP_K = (3, 4, 5, 6, 8), (None, 6, 10)
    kept = {}
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        H = {"his": head(D[160], y, folds, keep_his), "dirty320": head(D[320], y, folds, np.ones(len(y), bool))}
        ref = stage(zl, H["his"], h0, "return")
        out = {"dirty 320": stage(zl, H["dirty320"], h0, "return")}
        for cut in (160, 320):
            for tk in TRAIN_K:
                ll = head(D[cut], y, folds, ~flag(cut, tk))
                for sk in SKIP_K:
                    p = stage(zl, ll, h0, "return")
                    out[f"{cut} train K{tk} skip {sk}"] = p if sk is None else np.where(flag(cut, sk), base, p)
                if seed is None:
                    kept[cut, tk] = ll
        print(f"\nfolds {seed}: his-level 160 {score(ref):.4f}", flush=True)
        for k, p in out.items():
            print(f"  {k:<26} {score(p) - score(ref):+.4f}", flush=True)
        if seed is None:
            for k in ("dirty 320", "160 train K6 skip 6", "320 train K4 skip 6", "320 train K6 skip 6",
                      "320 train K6 skip 10"):
                g = paired_bootstrap(y, out[k], ref, prompts, n=1000)
                print(f"    {k} vs his-level: {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]", flush=True)
            H0 = H

    # test-like draws (exp072): default folds, the stage and Sinkhorn re-run on each drawn set
    folds = prompt_folds(prompts)
    cands = {"dirty 320": (H0["dirty320"], None), "320 K6 skip 6": (kept[320, 6], (320, 6)),
             "320 K4 skip 6": (kept[320, 4], (320, 6)), "160 K6 skip 6": (kept[160, 6], (160, 6))}
    for how in ("k2", "mix"):
        rng = np.random.default_rng(0)
        res = {k: [] for k in cands}
        for _ in range(600):
            idx = draw(rng, prompts, y, how)
            z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
            yy = np.asarray(X.LABELS)[y[idx]]
            r0 = balanced_accuracy(yy, np.asarray(X.LABELS)[stage(z, H0["his"][idx], h0, "return")])
            for k, (ll, sk) in cands.items():
                p = stage(z, ll[idx], h0, "return")
                if sk is not None:
                    p = np.where(flag(*sk)[idx], z.argmax(1), p)
                res[k].append(balanced_accuracy(yy, np.asarray(X.LABELS)[p]) - r0)
        print(f"\n{how} draws vs his-level:", flush=True)
        for k, v in res.items():
            v = np.array(v)
            print(f"  {k:<16} {v.mean():+.4f} (se {v.std(ddof=1) / np.sqrt(len(v)):.4f}, > 0 in {np.mean(v > 0):.0%}, "
                  f"< 0 in {np.mean(v < 0):.0%})", flush=True)


if __name__ == "__main__":
    main()
