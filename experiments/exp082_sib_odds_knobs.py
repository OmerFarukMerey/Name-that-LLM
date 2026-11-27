"""exp082: ranjeet258's sibling-odds pass on the 0.727 + clean + skip (#139, cover 0.40; #140, cover 0.50), one knob at a
time: the weight on the GLM-stage update's within-family log-odds (0.55 as published), its clip (3) and the refined
margin under which the sibling may take the call (0.8); plus the pass off. Same replay, setups and draws as exp081.

    python -I experiments/exp082_sib_odds_knobs.py <ntl-prefixb-full-115 dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp079_lv724_clean as C  # noqa: E402
import exp081_lv727_knobs as K  # noqa: E402
import numpy as np  # noqa: E402
from exp072_test_mix import draw  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E = C.X, C.B, C.E
REF = "c.40 so"
# tag: (cover, weight, clip, margin); weight None = the pass off
GRID = {"c.40 so": (0.40, 0.55, 3.0, 0.8), "c.40 off": (0.40, None, 3.0, 0.8), "c.40 w.35": (0.40, 0.35, 3.0, 0.8),
        "c.40 w.80": (0.40, 0.80, 3.0, 0.8), "c.40 clip2": (0.40, 0.55, 2.0, 0.8), "c.40 clip5": (0.40, 0.55, 5.0, 0.8),
        "c.40 m.5": (0.40, 0.55, 3.0, 0.5), "c.40 m1.2": (0.40, 0.55, 3.0, 1.2), "c.50 so": (0.50, 0.55, 3.0, 0.8),
        "c.50 w.80": (0.50, 0.80, 3.0, 0.8), "c.50 m1.2": (0.50, 0.55, 3.0, 1.2)}


def pipeline(z, upd, ev, fl, w0, clip, margin):
    """C.pipeline with ret "broad" and the sibling-odds knobs exposed."""
    post = z + upd
    cur, base = post.argmax(1), z.argmax(1)
    keep = np.isin(cur, C.G) | (np.isin(base, C.G) & ~np.isin(cur, C.G))
    refined = E.refine(z, ev)
    rp = refined.argmax(1)
    if w0 is not None:
        delta, adj = post - z, refined.copy()
        for c in E.FAMILIES[:3]:
            w = delta[:, c]
            adj[:, c] += w0 * np.clip(w - w.mean(1, keepdims=True), -clip, clip)
        other, top = adj.argmax(1), np.sort(refined, axis=1)
        rp = np.where((E.FAMILY[rp] == E.FAMILY[other]) & (top[:, -1] - top[:, -2] < margin), other, rp)
    return E.typography(np.where(keep, cur, rp), refined, fl)


def variants(z, Lc, skip, ev, fl, h0):
    out, upd = {}, {}
    for tag, (c, w0, clip, margin) in GRID.items():
        if c not in upd:
            upd[c] = B.update(z, Lc, B.m3_from_ll18(Lc), 0.40, h0, cover=c)
            upd[c][skip] = 0.0
        out[tag] = pipeline(z, upd[c], ev, fl, w0, clip, margin)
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
            Lc = K.ll18(folds, Mf, Ms, ~k4)
            out = variants(zl, Lc, k6, ev, flags, h0)
            ref = score(out[REF])
            for k, p in out.items():
                acc.setdefault((tag, k), []).append(score(p) - ref)
            lines.append(f"{tag}: {REF} {ref:.4f} " + " ".join(f"| {k} {score(p) - ref:+.4f}" for k, p in out.items()
                                                            if k != REF))
            if seed is None:
                keep0[tag] = (Lc, ev)
        print(f"folds {seed}:\n  " + "\n  ".join(lines), flush=True)
    print(f"\nmeans vs {REF} (#139) over 4 splits:", flush=True)
    for tag in setups:
        print(f"  {tag}: " + " ".join(f"| {k} {np.mean(v):+.4f}" for (t, k), v in acc.items() if t == tag), flush=True)
    for tag in setups:
        Lc, ev0 = keep0[tag]
        k6 = fl4[tag][1]
        for how in ("k2", "mix"):
            rng = np.random.default_rng(0)
            res = {}
            for _ in range(200):
                idx = draw(rng, prompts, y, how)
                z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
                yy = np.asarray(C.LABELS)[y[idx]]
                out = variants(z, Lc[idx], k6[idx], ev0[idx], tuple(f[idx] for f in flags), h0)
                r0 = score(out[REF], yy)
                for k, p in out.items():
                    res.setdefault(k, []).append(score(p, yy) - r0)
            print(f"{tag} {how} draws vs {REF}: " + "  ".join(
                f"{k} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%})" for k, v in res.items() if k != REF),
                flush=True)


if __name__ == "__main__":
    main()
