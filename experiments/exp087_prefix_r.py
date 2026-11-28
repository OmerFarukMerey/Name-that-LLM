"""exp087: a request-conditioned GLM likelihood (prefix R). The GLM stage reads each text after the 0.716's user turn,
which asks only for "a single paragraph of about N words"; the competition's prompts ask for a topic in a tone
("a lyrical paragraph about the Voyager Golden Record"), so every text's opening is scored without its request.
ntl-promptrec (kaggle/glmll/build_promptrec.py) reconstructs the request from each passage alone with Qwen3-8B, as a
test-time stage could; ntl-glmllpr-{flash,glm53} (build_glmll.py prefixr) score the train texts after
"<request> Write a single paragraph of about N words, with no title or headings.".

exp086 found no likelihood that helps the non-GLM sibling blocks; the GLM pair's own block (claude-fable-5 vs the
pair, ~65 errors left after the queue ramp) is where conditioning can pay. Compared here, all heads fitted and scored
out of fold on the same run (ours -> ours, no cross-run noise for any of them):
  B   Flash B + GLM-5.3 B  (our ntl-glmllp runs: the deployed prefix)
  CB  Flash C + GLM-5.3 B  (estopadilla's prefix C, exp071's null: a negative control)
  RB  Flash R + GLM-5.3 B
  RR  Flash R + GLM-5.3 R  (when ntl-glmllpr-glm53 exists)
  TB  Flash T + GLM-5.3 B  (exp089: only the tone the request names, "... about N words in a <tone> tone, ...")
Readouts: the PB-115 head alone (18-class BA, GLM-trio block BA, GLM pair vs rest AUC), and the Code-tab top's
queue-ramp replay (exp083 REF: alpha 0.50 ramped, cover 0.40) over 4 fold splits and test-like draws.

    python -I experiments/exp087_prefix_r.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp079_lv724_clean as C  # noqa: E402
import exp081_lv727_knobs as K  # noqa: E402
import exp083_queue_ramp_cover as Q  # noqa: E402
import numpy as np  # noqa: E402
from exp072_test_mix import draw  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E = C.X, C.B, C.E
GR = C.R / "outputs" / "glm_runs"
RUNS = {"B": ("dl_glmllp_flash", "dl_glmllp_glm53"), "CB": ("dl_glmllpc_flash", "dl_glmllp_glm53"),
        "RB": ("dl_glmllpr_flash", "dl_glmllp_glm53"), "RR": ("dl_glmllpr_flash", "dl_glmllpr_glm53"),
        "TB": ("dl_glmllpt_flash", "dl_glmllp_glm53")}   # exp089's prefix T: the request's tone only
REF = "B"
TRIO = ["claude-fable-5", "glm-5.3", "glm-5.3-flash"]


def main():
    designs = {}
    for tag, (fl, gl) in RUNS.items():
        if (GR / fl / "out").is_dir() and (GR / gl / "out").is_dir():
            designs[tag], _ = C.run_design(GR / fl / "out", GR / gl / "out")
    evaluate(designs)


def match_entropy(L, h):
    """log_softmax(t L) with the mean entropy h (entropy falls as t grows)."""
    from scipy.special import log_softmax
    ent = lambda t: float(-(np.exp(log_softmax(t * L, 1)) * log_softmax(t * L, 1)).sum(1).mean())
    lo, hi = 0.05, 20.0
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if ent(mid) > h else (lo, mid)
    return log_softmax(np.sqrt(lo * hi) * L, 1)


def evaluate(designs, temper=False):
    """designs: {tag: train design, or (fitting run's design, scored run's design)}, REF first; each fitted and scored
    out of fold, then replayed. temper: every head is first scaled to REF's mean entropy, so a design that only makes
    the head softer or sharper reads 0."""
    y, prompts, texts = C.y, C.prompts, C.texts
    lab = list(C.LABELS)
    designs = {k: v if isinstance(v, tuple) else (v, v) for k, v in designs.items()}
    print("designs:", {k: v[1].shape for k, v in designs.items()}, flush=True)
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
    trio = np.isin(y, [lab.index(l) for l in TRIO])
    gpair = np.isin(y, C.G)
    run = lambda z, L, ev, fl: C.pipeline(z, Q.update(z, L, B.m3_from_ll18(L), 0.50, True, h0, 0.40), ev, fl, "broad", True)
    acc, keep0 = {}, {}
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        Ls = {tag: K.ll18(folds, Mf, Ms, every) for tag, (Mf, Ms) in designs.items()}
        ent = {tag: float(-(np.exp(L) * L).sum(1).mean()) for tag, L in Ls.items()}
        print(f"folds {seed}: head mean entropy " + " ".join(f"{t} {h:.3f}" for t, h in ent.items()), flush=True)
        if temper:
            Ls = {tag: L if tag == REF else match_entropy(L, ent[REF]) for tag, L in Ls.items()}
        preds = {tag: run(zl, L, ev, flags) for tag, L in Ls.items()}
        ref = score(preds[REF])
        parts = []
        for tag, L in Ls.items():
            head = L.argmax(1)
            mass = np.exp(L[:, C.G]).sum(1)
            t3 = [lab.index(l) for l in TRIO]
            block = np.asarray(t3)[L[trio][:, t3].argmax(1)]
            acc.setdefault(tag, []).append(score(preds[tag]) - ref)
            parts.append(f"{tag}: head {score(head):.4f} trio {balanced_accuracy_score(y[trio], block):.3f} "
                         f"pairAUC {roc_auc_score(gpair, mass):.4f} replay {score(preds[tag]):.4f} "
                         f"({score(preds[tag]) - ref:+.4f})")
        print(f"folds {seed}: " + " | ".join(parts), flush=True)
        if seed is None:
            keep0 = (Ls, ev)
    print("\nreplay vs B, 4 splits: " + " | ".join(
        f"{tag} {np.mean(v):+.4f} ({sum(d > 0 for d in v)}/4)" for tag, v in acc.items() if tag != REF), flush=True)
    Ls, ev0 = keep0
    for how in ("k2", "mix"):
        rng = np.random.default_rng(0)
        res = {}
        for _ in range(200):
            idx = draw(rng, prompts, y, how)
            z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
            yy = np.asarray(C.LABELS)[y[idx]]
            fl = tuple(f[idx] for f in flags)
            r0 = score(run(z, Ls[REF][idx], ev0[idx], fl), yy)
            for tag, L in Ls.items():
                if tag != REF:
                    res.setdefault(tag, []).append(score(run(z, L[idx], ev0[idx], fl), yy) - r0)
        print(f"{how} draws vs B: " + "  ".join(
            f"{tag} {np.mean(v):+.4f} (>0 {np.mean(np.array(v) > 0):.0%}, <0 {np.mean(np.array(v) < 0):.0%})"
            for tag, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
