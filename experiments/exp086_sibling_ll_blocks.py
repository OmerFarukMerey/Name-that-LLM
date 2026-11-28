"""exp086: does any likelihood we hold separate the siblings the pipeline still confuses? After the queue-ramp replay
the errors sit in four blocks (scratchpad p89/errors.py): the Gemini flash trio (3.7 <-> 3.8 47 each way, 3.7 -> 3.6
27), the GPT-5.5 / 5.6 block (~150), claude-fable-5 <-> the GLM pair (~65) and kimi-k3 -> gpt-5.5 (22).

Oracle-family test: on the rows whose true label is in a block, prompt-grouped folds, a within-block LR on the stack's
own block log-probs (the baseline) against the same LR with one likelihood source's per-text features added (160-token
features, the GLM stage's columns, plus lp_mean / entropy contrasts against Qwen3-4B-Base). Sources: GLM-5.3 + Flash
under the user-turn prefix (our run, PB-115 115 columns), Flash old prefix, Qwen3-4B-Base, Qwen3.8-27B, Kimi-Linear
(2,562 rows), gpt-oss-20b (1,676 rows), Kimi-K3 (1,934 rows, exp076's design). A source that carries sibling signal
should lift the block's balanced accuracy over the stack; one that does not stays at 0 or below.

    python -I experiments/exp086_sibling_ll_blocks.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT / "experiments"), str(_ROOT / "kaggle" / "glmll")]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import exp051_glm_cut160 as Y  # noqa: E402
import exp052_qwen_sibling_ll as Q52  # noqa: E402
import exp054_kimi_sibling_ll as K54  # noqa: E402
import exp079_lv724_clean as C  # noqa: E402

X = Y.X
BLOCKS = {
    "gemini flash 3.6/3.7/3.8": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "gemini 3.7 vs 3.8": ["gemini-3.7-flash", "gemini-3.8-flash"],
    "gpt 5.5/luna/sol/terra": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "gpt-5.6 trio": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "claude 5": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "fable vs glm pair": ["claude-fable-5", "glm-5.3", "glm-5.3-flash"],
    "kimi vs gpt-5.5": ["kimi-k3", "gpt-5.5"],
}
CS = (0.05, 0.3)
N_BOOT = 400


def oof_block(A, yb, folds, c):
    p = np.zeros(len(yb), int)
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        s = StandardScaler().fit(A[tr])
        m = LogisticRegression(C=c, max_iter=2000).fit(s.transform(A[tr]), yb[tr])
        p[va] = m.predict(s.transform(A[va]))
    return p


def boot(yb, p0, p1, folds, rng):
    """Prompt-fold-free paired bootstrap over rows (rows of one prompt are in one block row set at most a few)."""
    d = []
    n = len(yb)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        d.append(balanced_accuracy_score(yb[i], p1[i]) - balanced_accuracy_score(yb[i], p0[i]))
    return np.percentile(d, [5, 95])


def main():
    lab = list(X.LABELS)
    assert lab == list(C.LABELS)
    ids = C.train.id.astype(str).tolist()
    texts, y, prompts = C.texts, C.y, C.prompts
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    feat = lambda sc, tx=texts: pd.DataFrame(X.features(sc, tx, 160))[names]
    # stack OOF log-probs (the replay's input)
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    zl = np.log(np.clip(X.E.sinkhorn(X.E.blend(members, X.E.CORE)), 1e-12, None))
    gr = C.R / "outputs" / "glm_runs"
    M_o, _ = C.run_design(gr / "dl_glmllp_flash/out", gr / "dl_glmllp_glm53/out")
    R = feat(X.load_ref("q4b", ids))
    srcs = {"glm pair (user prefix, PB-115 cols)": (np.ones(len(y), bool), M_o)}
    fl_old = feat(Y.load(Y.D512, "flash", ids))
    srcs["flash old prefix"] = (np.ones(len(y), bool), fl_old.to_numpy(np.float64))
    srcs["qwen3-4b-base"] = (np.ones(len(y), bool), R.to_numpy(np.float64))
    q38 = feat(Q52.load_q38(ids))
    dd = lambda F: np.hstack([F.to_numpy(np.float64), (F[Q52.DIFF] - R[Q52.DIFF]).to_numpy(np.float64)])
    srcs["qwen3.8-27b + d(q4b)"] = (np.ones(len(y), bool), dd(q38))
    for tag, path in (("kimi-linear + d(q4b)", _ROOT / "outputs/exp054_kimi_sibling_ll/kimi_scores.npz"),
                      ("gpt-oss-20b + d(q4b)", _ROOT / "outputs/exp055_goss_ll/goss_scores.npz")):
        sc = K54.load_scores(path)
        keep = np.array([i in sc for i in ids])
        F = feat([sc[i] for i, k in zip(ids, keep) if k], [t for t, k in zip(texts, keep) if k])
        Rk = R[keep].reset_index(drop=True)
        A = np.hstack([F.to_numpy(np.float64), (F[Q52.DIFF] - Rk[Q52.DIFF]).to_numpy(np.float64)])
        full = np.zeros((len(y), A.shape[1]))
        full[keep] = A
        srcs[tag] = (keep, full)
    k3 = np.load(_ROOT / "outputs/exp076/k3_head_train.npz", allow_pickle=False)
    pos = {i: j for j, i in enumerate(ids)}
    keep = np.zeros(len(y), bool)
    full = np.zeros((len(y), k3["x_q38"].shape[1]))
    for r, i in enumerate(k3["ids"].tolist()):
        keep[pos[i]] = True
        full[pos[i]] = k3["x_q38"][r]
    assert (k3["y"] == y[[pos[i] for i in k3["ids"].tolist()]]).all()
    srcs["kimi-k3 (exp076 design)"] = (keep, full)
    folds = X.prompt_folds(prompts)
    rng = np.random.default_rng(86)
    for bname, labs in BLOCKS.items():
        cls = [lab.index(l) for l in labs]
        inb = np.isin(y, cls)
        print(f"\n== {bname}: {inb.sum()} rows", flush=True)
        for sname, (keep, F) in srcs.items():
            r = inb & keep
            yb, fb = y[r], folds[r]
            zb = zl[r][:, cls]
            own = balanced_accuracy_score(yb, np.asarray(cls)[zb.argmax(1)])
            out = [f"{sname:38s} n {r.sum():4d} stack argmax {own:.3f}"]
            for c in CS:
                p0 = oof_block(zb, yb, fb, c)
                p1 = oof_block(np.hstack([zb, F[r]]), yb, fb, c)
                pf = oof_block(F[r], yb, fb, c)
                b0, b1 = balanced_accuracy_score(yb, p0), balanced_accuracy_score(yb, p1)
                lo, hi = boot(yb, p0, p1, fb, rng)
                out.append(f"C {c}: stack LR {b0:.3f} +src {b1:.3f} ({b1 - b0:+.3f} [{lo:+.3f},{hi:+.3f}]) src alone "
                           f"{balanced_accuracy_score(yb, pf):.3f}")
            print(" | ".join(out), flush=True)


if __name__ == "__main__":
    main()
