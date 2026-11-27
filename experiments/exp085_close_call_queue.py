"""exp085: flexonafft's "GLM Queue Ramp | Prioritize Close Calls" (11-27, unscored when written) on our replay of the
Code-tab top (exp083's queue ramp, PB-115 fitted on every row). The V1 stage reads the test passages in queue order until
its time runs out; the top ranks the queue by the stack's GLM mass, the fork by GLM mass x closeness, closeness =
min(best GLM, strongest rival) / max(...), the rival being the other GLM or the best non-GLM label. Their proxy (TF-IDF
base, PB-115 OOF head, no sibling / typography stages): +0.0048 BA at a 22% budget (4 of 5 folds), picked from 7
heuristics. Here each queue reads the same estimated token budget as the mass queue at that cover (the stage's own row
estimate: min(chars x 0.235 x 1.05, 160) + prefix rows), and the queue ramp follows the new queue positions as in the fork.
Covers 0.15 / 0.22 (areebbb's estimate of what fits) / 0.30 / 0.40. "close.5" (mass x sqrt(closeness)) checks the shape.
Same setups, splits and draws as exp081 / exp083.

    python -I experiments/exp085_close_call_queue.py <ntl-prefixb-full-115 dir>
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
COVERS = (0.15, 0.22, 0.30, 0.40)
POLICIES = ("mass", "close", "close.5")
REF = "mass"
TPC, MAX_TOK, PREFIX_ROWS = 0.235, 160, 30


def order(zl, policy):
    p = np.exp(zl)
    glm = p[:, C.G]
    mass = glm.sum(1)
    if policy == "mass":
        return np.argsort(-mass, kind="stable")
    best = glm.max(1)
    non = np.ones(18, bool)
    non[C.G] = False
    rival = np.maximum(glm.min(1), p[:, non].max(1))
    close = np.minimum(best, rival) / np.maximum(best, rival)
    return np.argsort(-mass * (close if policy == "close" else np.sqrt(close)), kind="stable")


def update(zl, ll18, m3, rows, cover, policy, h0, alpha=0.50, W=1.5):
    """Queue-ramp update on the rows a policy's queue reads within the mass queue's token budget at this cover."""
    n = len(zl)
    n_ref = int(cover * n)
    budget = np.cumsum(rows[order(zl, "mass")])[n_ref - 1]
    q = order(zl, policy)
    sel = q[:int((np.cumsum(rows[q]) <= budget).sum())]
    a = (alpha + 0.10 * np.clip((np.arange(len(sel)) / n - 0.30) / 0.10, 0.0, 1.0))[:, None]
    upd = np.zeros_like(zl)
    upd[sel] = (1 - a) * W / X.match_temperature(zl, h0) * ll18[sel] + a * 1.2 / X.match_temperature(zl, 0.90) * m3[sel]
    return upd, len(sel)


def variants(z, L, rows, ev, fl, h0):
    m3 = B.m3_from_ll18(L)
    out, ns = {}, {}
    for c in COVERS:
        for pol in POLICIES:
            upd, ns[(c, pol)] = update(z, L, m3, rows, c, pol, h0)
            out[(c, pol)] = C.pipeline(z, upd, ev, fl, "broad", True)
    return out, ns


def main():
    import exp083_queue_ramp_cover as Q
    lb = Path(sys.argv[1])
    gr, e51 = C.R / "outputs" / "glm_runs", C.R / "outputs" / "exp051_glm_cut160"
    M_l, f54 = C.lumi_design(lb)
    M_o, cols = C.run_design(gr / "dl_glmllp_flash/out", gr / "dl_glmllp_glm53/out")
    assert cols == f54
    M_a, _ = C.run_design(e51, e51)
    M_b, _ = C.run_design(e51, e51 / "s1")
    setups = {"lumi->ours": (M_l, M_o), "A->B": (M_a, M_b)}
    y, prompts, texts = C.y, C.prompts, C.texts
    rows = np.minimum(np.array([len(t) for t in texts]) * TPC * 1.05, MAX_TOK) + PREFIX_ROWS
    S = E.style(texts)
    flags = (np.array([" — " in t for t in texts]), np.array(["’" in t for t in texts]), np.array(["—" in t for t in texts]))
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    pb = X.E.blend(members, X.E.CORE)
    zl = np.log(np.clip(X.E.sinkhorn(pb), 1e-12, None))
    h0 = X.HIS["entropy_ref"]
    # the mass policy with constant row costs is exp083's queue ramp
    _ll = np.log(np.full((len(zl), 18), 1 / 18)) + np.random.default_rng(0).normal(0, 0.3, (len(zl), 18))
    assert np.allclose(update(zl, _ll, B.m3_from_ll18(_ll), np.ones(len(zl)), 0.40, "mass", h0)[0],
                       Q.update(zl, _ll, B.m3_from_ll18(_ll), 0.50, True, h0, 0.40))
    score = lambda p, yy=C.train.model: balanced_accuracy(yy, np.asarray(C.LABELS)[p])
    every = np.ones(len(y), bool)
    acc, keep0 = {}, {}
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        for tag, (Mf, Ms) in setups.items():
            L = K.ll18(folds, Mf, Ms, every)
            out, ns = variants(zl, L, rows, ev, flags, h0)
            parts = []
            for c in COVERS:
                ref = score(out[(c, REF)])
                parts.append(f"c{c:.2f} mass {ref:.4f} (n {ns[(c, REF)]}) " + " ".join(
                    f"{pol} {score(out[(c, pol)]) - ref:+.4f} (n {ns[(c, pol)]})" for pol in POLICIES if pol != REF))
                for pol in POLICIES:
                    acc.setdefault((tag, c, pol), []).append(score(out[(c, pol)]) - ref)
            print(f"folds {seed} {tag}: " + " | ".join(parts), flush=True)
            if seed is None:
                keep0[tag] = (L, ev)
    print(f"\nmeans vs the mass queue over 4 splits:", flush=True)
    for tag in setups:
        print(f"  {tag}: " + " | ".join(
            f"c{c:.2f} " + " ".join(f"{pol} {np.mean(acc[(tag, c, pol)]):+.4f} ({sum(v > 0 for v in acc[(tag, c, pol)])}/4)"
                                    for pol in POLICIES if pol != REF) for c in COVERS), flush=True)
    for tag in setups:
        L, ev0 = keep0[tag]
        for how in ("k2", "mix"):
            rng = np.random.default_rng(0)
            res = {}
            for _ in range(200):
                idx = draw(rng, prompts, y, how)
                z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
                yy = np.asarray(C.LABELS)[y[idx]]
                out, _ = variants(z, L[idx], rows[idx], ev0[idx], tuple(f[idx] for f in flags), h0)
                for c in COVERS:
                    r0 = score(out[(c, REF)], yy)
                    for pol in POLICIES:
                        if pol != REF:
                            res.setdefault((c, pol), []).append(score(out[(c, pol)], yy) - r0)
            print(f"{tag} {how} draws vs mass: " + "  ".join(
                f"c{c:.2f} {pol} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%}, <0 {np.mean(np.array(v) < 0):.0%})"
                for (c, pol), v in res.items()), flush=True)


if __name__ == "__main__":
    main()
