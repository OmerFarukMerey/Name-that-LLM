"""exp090y: a shorter R reading for more R texts. exp090's R rows read the first 160 tokens (the B rows' cut, same pass);
an R row cut at k tokens costs (prefix + request + k) / (prefix + request + 160) of one at 160, so in the same time the
R share f can grow. Cross-run as exp090x (fitted on lumibee's B + our first R runs, scored on our B + the shuffled R
runs; "reverse" swaps the sides): the B+RR head with R's 115 columns computed on the first k tokens of each R reading,
on the top f of the GLM queue, B cover c, vs the upstream's c 0.40 / f 0. Prints each R cut's mean row cost relative
to 160 (from the shuffled runs' prefix lengths), so pairs at equal time can be read off.

    python experiments/exp090y_rr_cut.py [reverse]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp065_user_prefix as P  # noqa: E402
import exp079_lv724_clean as C  # noqa: E402
import exp081_lv727_knobs as K  # noqa: E402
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
CUTS = (48, 64, 96, 160)
SETS = [(c, f) for c in (0.40, 0.25) for f in (0.20, 0.30, 0.40)]


def r_design(dflash, dglm, k):
    nf = [s[:k] for s in P.load_prefix(dflash, "flash", C.ids)]
    ng = [s[:k] for s in P.load_prefix(dglm, "glm53", C.ids)]
    D, _ = X.design(X.features(nf, C.texts, k), X.features(ng, C.texts, k), C.names, X.HIS["diff_features"])
    return np.hstack([D, B.extra61(nf, ng)])


def row_cost():
    """Mean R row length (prefix with request + text tokens up to k) relative to k = 160, from the shuffled runs."""
    out = {}
    for t in ("flash", "glm53"):
        with np.load(GR / f"dl_ntl_glmllpr160s1_{t}/out/{t}_scores.npz", allow_pickle=False) as z:
            pre, n = z["n_prefix"].astype(float), np.diff(z["offsets"]).astype(float)
        out[t] = {k: float((pre + np.minimum(n, k)).mean() / (pre + np.minimum(n, 160)).mean()) for k in CUTS}
        print(f"{t}: mean prefix {pre.mean():.1f} tokens, text {n.mean():.1f}; R row cost vs 160: " +
              " ".join(f"{k}: {v:.2f}" for k, v in out[t].items()), flush=True)
    return out


def main():
    row_cost()
    M_l, _ = C.lumi_design(LUMI)
    M_o, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    Rs = {k: (r_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out", k),
              r_design(GR / "dl_ntl_glmllpr160s1_flash/out", GR / "dl_ntl_glmllpr160s1_glm53/out", k)) for k in CUTS}
    fitB, scB = (M_o, M_l) if "reverse" in sys.argv[1:] else (M_l, M_o)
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
    run = lambda z, L, ev, fl, c=0.40: C.pipeline(z, Q.update(z, L, B.m3_from_ll18(L), 0.50, True, h0, c), ev, fl, "broad",
                                                  True)
    acc, keep0 = {}, None
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        LB = K.ll18(folds, fitB, scB, every)
        h = float(-(np.exp(LB) * LB).sum(1).mean())
        ref = score(run(zl, LB, ev, flags))
        LRs = {}
        for k, (Ra, Rb) in Rs.items():
            fitR, scR = (Rb, Ra) if "reverse" in sys.argv[1:] else (Ra, Rb)
            LRs[k] = R87.match_entropy(K.ll18(folds, np.hstack([fitB, fitR]), np.hstack([scB, scR]), every), h)
        parts = []
        for k, LR in LRs.items():
            for c, f in SETS:
                d = score(run(zl, mix(zl, LB, LR, f), ev, flags, c)) - ref
                acc.setdefault((k, c, f), []).append(d)
                parts.append(f"R{k} c {c:.2f} f {f:.2f} {d:+.4f}")
        print(f"folds {seed}: B {ref:.4f} | " + " | ".join(parts), flush=True)
        if seed is None:
            keep0 = (LB, LRs, ev)
    print("\nreplay vs B at cover 0.40, 4 splits:", flush=True)
    for k in CUTS:
        print(f"  R{k}: " + " | ".join(f"c {c:.2f} f {f:.2f} {np.mean(acc[(k, c, f)]):+.4f} "
                                      f"({sum(d > 0 for d in acc[(k, c, f)])}/4)" for c, f in SETS), flush=True)
    LB, LRs, ev0 = keep0
    for how in ("k2", "mix"):
        rng = np.random.default_rng(0)
        res = {}
        for _ in range(200):
            idx = draw(rng, prompts, y, how)
            z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
            yy = np.asarray(C.LABELS)[y[idx]]
            fl = tuple(a[idx] for a in flags)
            r0 = score(run(z, LB[idx], ev0[idx], fl), yy)
            for k, LR in LRs.items():
                for c, f in SETS:
                    res.setdefault((k, c, f), []).append(score(run(z, mix(z, LB[idx], LR[idx], f), ev0[idx], fl, c), yy) - r0)
        print(f"{how} draws vs B:", flush=True)
        for k in CUTS:
            print(f"  R{k}: " + "  ".join(f"c {c:.2f} f {f:.2f} {np.mean(res[(k, c, f)]):+.4f} "
                                          f"(>0 {np.mean(np.array(res[(k, c, f)]) > 0):.0%})" for c, f in SETS), flush=True)


if __name__ == "__main__":
    main()
