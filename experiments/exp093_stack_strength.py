"""exp093: the replay's stack is too weak, so stage levers read too large. In the replay the GLM stage lifts the
pipeline 0.646 -> 0.688 (+0.043) because the 4-member OOF stack confuses GLM with Fable (the top 20% of its GLM queue
is 49% GLM, 23% Fable); on the board the stage is worth ~+0.007 (the 0.727 line sits ~0.720 without it). A stronger
stand-in stack: z + beta * onehot(y) (every row pulled toward its label by the same log-odds, so only the hardest
rows stay wrong), then the queue, the stage and the post-processing as before. For each beta: stack BA, the stage's
gain (pipeline with vs without the stage), and the levers that lost on the board measured against B in that regime:
  RR        #143's B+RR on the top 20% (fitted on lumibee's B + our first R runs, scored on our B + the shuffled R runs)
  c0.50     #141's cover 0.50 instead of 0.40
Cross-run as exp090x ("reverse" swaps the sides), cover 0.40, heads entropy-matched to B. If the levers fade or flip
where the stage's gain matches the board, the replay's sign was an artefact of the weak stack.

    python experiments/exp093_stack_strength.py [reverse]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp079_lv724_clean as C  # noqa: E402
import exp081_lv727_knobs as K  # noqa: E402
import exp083_queue_ramp_cover as Q  # noqa: E402
import exp087_prefix_r as R87  # noqa: E402
import numpy as np  # noqa: E402
from exp088g_rr_partial import mix  # noqa: E402
from scipy.special import log_softmax  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

X, B, E = C.X, C.B, C.E
GR = C.R / "outputs" / "glm_runs"
LUMI = C.R / "outputs" / "pb115_lumibee"
BETAS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)


def main():
    M_l, _ = C.lumi_design(LUMI)
    M_o, _ = C.run_design(GR / "dl_glmllp_flash/out", GR / "dl_glmllp_glm53/out")
    R_a, _ = C.run_design(GR / "dl_glmllpr_flash/out", GR / "dl_glmllpr_glm53/out")
    R_s, _ = C.run_design(GR / "dl_ntl_glmllpr160s1_flash/out", GR / "dl_ntl_glmllpr160s1_glm53/out")
    fB, sB, fR, sR = M_l, M_o, np.hstack([M_l, R_a]), np.hstack([M_o, R_s])
    if "reverse" in sys.argv[1:]:
        fB, sB, fR, sR = sB, fB, sR, fR
    y, prompts, texts = C.y, C.prompts, C.texts
    S = E.style(texts)
    flags = (np.array([" — " in t for t in texts]), np.array(["’" in t for t in texts]), np.array(["—" in t for t in texts]))
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    pb = X.E.blend(members, X.E.CORE)
    z0 = np.log(np.clip(X.E.sinkhorn(pb), 1e-12, None))
    onehot = np.eye(18)[y]
    h0 = X.HIS["entropy_ref"]
    lab = np.asarray(C.LABELS)
    score = lambda p: balanced_accuracy(C.train.model, lab[p])
    every = np.ones(len(y), bool)
    g = [C.LABELS.index("glm-5.3"), C.LABELS.index("glm-5.3-flash")]
    stage = lambda z, L, c=0.40: Q.update(z, L, B.m3_from_ll18(L), 0.50, True, h0, c)
    acc = {}
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = E.evidence_oof(S, y, folds)
        LB = K.ll18(folds, fB, sB, every)
        LR = R87.match_entropy(K.ll18(folds, fR, sR, every), float(-(np.exp(LB) * LB).sum(1).mean()))
        for beta in BETAS:
            z = log_softmax(z0 + beta * onehot, 1)
            top = np.argsort(-np.exp(z[:, g]).sum(1), kind="stable")[:int(0.2 * len(y))]
            off = score(C.pipeline(z, np.zeros_like(z), ev, flags, "broad", True))
            ref = score(C.pipeline(z, stage(z, LB), ev, flags, "broad", True))
            row = {"stack": score(z.argmax(1)), "no stage": off, "stage gain": ref - off,
                   "top20 GLM": np.isin(y[top], g).mean(), "top20 Fable": (y[top] == C.LABELS.index("claude-fable-5")).mean(),
                   "RR": score(C.pipeline(z, stage(z, mix(z, LB, LR, 0.20)), ev, flags, "broad", True)) - ref,
                   "c0.50": score(C.pipeline(z, stage(z, LB, 0.50), ev, flags, "broad", True)) - ref}
            for k, v in row.items():
                acc.setdefault(beta, {}).setdefault(k, []).append(v)
            print(f"folds {seed} beta {beta:.1f}: " + " | ".join(f"{k} {v:+.4f}" if k in ("RR", "c0.50", "stage gain")
                                                                   else f"{k} {v:.4f}" for k, v in row.items()), flush=True)
    print("\n4-split means:")
    for beta, row in acc.items():
        print(f"beta {beta:.1f}: " + " | ".join(
            f"{k} {np.mean(v):+.4f} ({sum(d > 0 for d in v)}/4)" if k in ("RR", "c0.50", "stage gain")
            else f"{k} {np.mean(v):.4f}" for k, v in row.items()), flush=True)


if __name__ == "__main__":
    main()
