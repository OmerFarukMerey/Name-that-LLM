"""exp090v: per-token contrasts between a model's two readings. The B+RR head (#143) sees each reading's PB-115 columns,
but the request's effect on each token (R log-prob minus B log-prob, the same text token under the two user turns) only
through aggregates. Here the paired-token block of PB-115 (35 columns: log-prob / rank / z / entropy differences and
their spread) is computed between R and B for each model:
  B+RR     PB-115 under B + under R (#143)
  B+RR+G   + paired(R Flash, B Flash) + paired(R GLM-5.3, B GLM-5.3) (70 columns)
  B+G      PB-115 under B + the 70 gain columns only
on the top f of the GLM queue, cover 0.40, heads entropy-matched to B. lumibee's B run has no token scores, so the gain
columns use our B run's tokens on both sides (fit: vs our first R runs; scored: vs the shuffled R runs); the B and R
columns are cross-run as exp090x. "reverse" swaps the sides.

    python experiments/exp090v_rr_gain.py [reverse]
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
from exp088g_rr_partial import mix  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E, P = C.X, C.B, C.E, C.P
GR = C.R / "outputs" / "glm_runs"
LUMI = C.R / "outputs" / "pb115_lumibee"
FRACS = (0.20, 0.30)


def gain(dr, db, t):
    nr, nb = P.load_prefix(dr, t, C.ids), P.load_prefix(db, t, C.ids)
    same = np.mean([len(a) == len(b) for a, b in zip(nr, nb)])
    print(f"{t} {dr.parent.name}: R and B text lengths equal for {same:.1%} of texts", flush=True)
    A = np.asarray([B.paired(a[:B.CUT], b[:B.CUT]) for a, b in zip(nr, nb)], dtype=np.float64)
    assert np.isfinite(A).all()
    return A


def main():
    ob = {t: GR / f"dl_glmllp_{t}/out" for t in ("flash", "glm53")}
    ra = {t: GR / f"dl_glmllpr_{t}/out" for t in ("flash", "glm53")}
    rb = {t: GR / f"dl_ntl_glmllpr160s1_{t}/out" for t in ("flash", "glm53")}
    side = {"fit": dict(B=C.lumi_design(LUMI)[0], R=C.run_design(ra["flash"], ra["glm53"])[0],
                        G=np.hstack([gain(ra[t], ob[t], t) for t in ("flash", "glm53")])),
            "sc": dict(B=C.run_design(ob["flash"], ob["glm53"])[0], R=C.run_design(rb["flash"], rb["glm53"])[0],
                       G=np.hstack([gain(rb[t], ob[t], t) for t in ("flash", "glm53")]))}
    if "reverse" in sys.argv[1:]:
        side = {"fit": side["sc"], "sc": side["fit"]}
    des = {"B": lambda s: s["B"], "B+RR": lambda s: np.hstack([s["B"], s["R"]]),
           "B+RR+G": lambda s: np.hstack([s["B"], s["R"], s["G"]]), "B+G": lambda s: np.hstack([s["B"], s["G"]])}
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
    variants = lambda z, L: {f"{k} f{f:.2f}": mix(z, L["B"], L[k], f) for k in ("B+RR", "B+RR+G", "B+G") for f in FRACS}
    acc, keep0 = {}, None
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        L = {k: K.ll18(folds, d(side["fit"]), d(side["sc"]), every) for k, d in des.items()}
        h = float(-(np.exp(L["B"]) * L["B"]).sum(1).mean())
        L = {k: v if k == "B" else R87.match_entropy(v, h) for k, v in L.items()}
        ref = score(run(zl, L["B"], ev, flags))
        parts = []
        for tag, Lv in variants(zl, L).items():
            d = score(run(zl, Lv, ev, flags)) - ref
            acc.setdefault(tag, []).append(d)
            parts.append(f"{tag} {d:+.4f}")
        print(f"folds {seed}: B {ref:.4f} | " + " | ".join(parts), flush=True)
        if seed is None:
            keep0 = (L, ev)
    print("\nreplay vs B at cover 0.40, 4 splits: " + " | ".join(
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
            r0 = score(run(z, Li["B"], ev0[idx], fl), yy)
            for tag, Lv in variants(z, Li).items():
                res.setdefault(tag, []).append(score(run(z, Lv, ev0[idx], fl), yy) - r0)
        print(f"{how} draws vs B: " + "  ".join(f"{t} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%})"
                                                for t, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
