"""exp074: ranjeet258's "Name That LLM | Sibling Odds" (team 0.720, 22:22 UTC 11-22) out of fold. It is the 0.716 with
his member unchanged, the stage's blended log-probs saved (post = zl + W/T' ll on the selected texts), dennis6886's
guarded Fable return, and one new step in lumibee's post-processing: within claude / gpt / gemini, the residual's
log-probs get 0.55 x the stage's change in log-odds (centred within the family, clipped to +-3), and where the
residual's top two are within 0.8 nats and the adjusted winner is in the same family, the adjusted winner is taken.
Only selected texts have a change (post = zl elsewhere), and only texts the post-processing hands to the residual
(not GLM, not a kept Fable return) can move.

The whole post-processing is replayed here: lumibee's sibling residual (pngy_residual.py, transcribed below, fitted
on the other folds), the GLM / Fable-return mask, and the three typography invariants re-picked from the residual's
softmax. Stand-in stack, mass order, 30% cover, 1.5x, 4 fold splits; then the test-like draws of exp072.
  136      our clean 320 head (exp073, train K 4) + skip K 6 + unguarded return (#136)
  his      the 160 head at his run's corruption level (exp073's his-level) + dennis6886's guard (the 0.719)
  +so      + Sibling Odds (strength 0.55, margin 0.8); a small grid of both on 136

    python -I experiments/exp074_sibling_odds.py <ntl-glmllp-flash out> <ntl-glmllp-glm53 out>
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp050_glm_ll_head as X  # noqa: E402
import exp065_user_prefix as P  # noqa: E402
import numpy as np  # noqa: E402
from exp072_test_mix import draw  # noqa: E402
from exp073_slot0_clean import HIS_SD, head  # noqa: E402
from scipy.special import logsumexp, softmax  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402
from ntl.oofbank import paired_bootstrap  # noqa: E402

LABELS = X.LABELS
G, F = list(X.GLM), P.FABLE
FAMILY = np.asarray([lab.split("-")[0] for lab in LABELS])

# lumibee's pngy_residual.py (the 0.716's section 3), transcribed; the empty marker is theirs
MARKERS = (",", ".", ";", ":", "!", "?", "—", "–", "’", "“", "”",
           "'", '"', "(", ")", "[", "]", "*", "", "**", " - ", "  ")
FUNCTIONS = ("the", "and", "but", "which", "however", "therefore", "moreover", "because", "perhaps",
             "might", "would", "could", "should", "also", "although", "overall", "finally", "we", "you", "i")
WORDS = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
FAMILIES = [np.array([i for i, lab in enumerate(LABELS) if lab.startswith(f + "-")])
            for f in ("claude", "gpt", "gemini", "glm")]


def style(texts):
    rows = []
    for value in texts:
        counts = np.array([value.count(m) for m in MARKERS], dtype=np.float64)
        tokens = WORDS.findall(value)
        n, chars = max(1, len(tokens)), max(1, len(value))
        lengths = np.array([len(t) for t in tokens] or [0], dtype=float)
        lower = [t.lower() for t in tokens]
        shape = [np.log1p(len(tokens)), np.log1p(len(value)), chars / n,
                 len(set(lower)) / n, lengths.mean(), lengths.std(),
                 sum(c.isupper() for c in value) / chars, sum(c.isdigit() for c in value) / chars,
                 sum(ord(c) > 127 for c in value) / chars, sum(c.isspace() for c in value) / chars]
        rows.append(np.r_[shape, counts / n, [lower.count(w) / n for w in FUNCTIONS]])
    return np.asarray(rows, dtype=np.float64)


def refine(z, evidence, strength=0.10):
    result = z.copy()
    for cols in FAMILIES:
        p = softmax(z[:, cols], axis=1)
        q = np.maximum(evidence[:, cols], 1e-15)
        q /= q.sum(1, keepdims=True)
        top = np.partition(p, -2, axis=1)[:, -2:]
        gate = np.clip((0.65 - (top[:, 1] - top[:, 0])) / 0.65, 0, 1) * strength
        mixed = (1 - gate[:, None]) * p + gate[:, None] * q
        result[:, cols] = logsumexp(z[:, cols], axis=1, keepdims=True) + np.log(mixed)
    return result


def evidence_oof(S, y, folds):
    """The residual's per-family style probabilities, each fold from a fit on the other folds."""
    ev = np.ones((len(y), 18))
    for k in np.unique(folds):
        tr, va = folds != k, folds == k
        for cols in FAMILIES:
            fam = tr & np.isin(y, cols)
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.03, max_iter=500, class_weight="balanced",
                                                                   random_state=166)).fit(S[fam], y[fam])
            ev[np.ix_(va, m.classes_)] = m.predict_proba(S[va])
    return ev


SPACED_BAD = np.array([lab not in {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"} for lab in LABELS])
CURLY_BAD = np.isin(FAMILY, ["claude", "glm"])
GEMINI = FAMILY == "gemini"


def typography(cur, refined, flags):
    """apex_postprocess's three invariants, in its order, re-picked from softmax(refined)."""
    cur = cur.copy()
    spaced, curly, dash = flags
    for i in np.flatnonzero(spaced | curly | dash):
        p = softmax(refined[i])
        for on, bad in ((spaced[i], SPACED_BAD), (curly[i], CURLY_BAD), (dash[i], GEMINI)):
            if not (on and bad[cur[i]]):
                continue
            p[bad] = 0.0
            if p.sum() > 0:
                p /= p.sum()
                cur[i] = p.argmax()
    return cur


def pipeline(zl, ll, h0, ev, flags, protect, so=None, skip=None, cover=0.30, mult=1.5):
    mass = np.exp(zl[:, G]).sum(1)
    sel = np.argsort(-mass, kind="stable")[:int(cover * len(zl))]
    if skip is not None:
        sel = sel[~skip[sel]]          # skipped texts keep the S10 call: no change in post
    post = zl.copy()
    post[sel] = zl[sel] + mult / X.match_temperature(zl, h0) * ll[sel]
    cur, base = post.argmax(1), zl.argmax(1)
    keep = np.isin(cur, G)
    fable = np.isin(base, G) & (cur == F)
    if protect == "guard":
        before, after = zl[:, F] - zl[:, G].max(1), post[:, F] - post[:, G].max(1)
        fable &= (after - before >= 0.30) & (after >= 0.25)
    keep |= fable
    refined = refine(zl, ev)
    rp = refined.argmax(1)
    if so is not None:
        s, margin = so
        delta, adj = post - zl, refined.copy()
        for cols in FAMILIES[:3]:
            w = delta[:, cols]
            adj[:, cols] += s * np.clip(w - w.mean(1, keepdims=True), -3.0, 3.0)
        other, top = adj.argmax(1), np.sort(refined, axis=1)
        move = (FAMILY[rp] == FAMILY[other]) & (top[:, -1] - top[:, -2] < margin)
        rp = np.where(move, other, rp)
    return typography(np.where(keep, cur, rp), refined, flags)


def main():
    dflash, dglm = sys.argv[1], sys.argv[2]
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({lab: i for i, lab in enumerate(LABELS)}).to_numpy()
    prompts = train.prompt_id.to_numpy()
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    nf, ng = P.load_prefix(dflash, "flash", ids), P.load_prefix(dglm, "glm53", ids)
    D, d, const = {}, {}, {}
    for cut in (160, 320):
        D[cut], cols = X.design(X.features(nf, texts, cut), X.features(ng, texts, cut), names, X.HIS["diff_features"])
        d[cut] = D[cut][:, cols.index("d:lp_mean")]
        med = np.median(d[cut])
        const[cut] = (med, np.median(np.abs(d[cut] - med)) * 1.4826)
    flag = lambda cut, K: d[cut] > const[cut][0] + K * const[cut][1]
    bad6 = flag(160, 6)
    keep_his = ~bad6
    for i in np.flatnonzero(bad6)[np.argsort(d[160][bad6])]:
        trial = keep_his.copy()
        trial[i] = True
        if d[160][trial].std() > HIS_SD:
            break
        keep_his = trial
    skip = flag(320, 6)
    S = style(texts)
    flags = (np.array([" — " in t for t in texts]), np.array(["’" in t for t in texts]),
             np.array(["—" in t for t in texts]))
    print(f"typography flags: spaced em dash {flags[0].sum()}, curly apostrophe {flags[1].sum()}, em dash "
          f"{flags[2].sum()}", flush=True)

    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    pb = X.E.blend(members, X.E.CORE)
    zl = np.log(np.clip(X.E.sinkhorn(pb), 1e-12, None))
    h0 = X.HIS["entropy_ref"]
    score = lambda p, yy=train.model: balanced_accuracy(yy, np.asarray(LABELS)[p])

    GRID = [(s, m) for s in (0.3, 0.55, 1.0) for m in (0.4, 0.8, 1.5)]
    for seed in (None, 1, 2, 3):
        folds = prompt_folds(prompts) if seed is None else prompt_folds(prompts, seed=seed)
        ev = evidence_oof(S, y, folds)
        H = {"clean": head(D[320], y, folds, ~flag(320, 4)), "his": head(D[160], y, folds, keep_his)}
        run = lambda h, prot, so=None, sk=None: pipeline(zl, H[h], h0, ev, flags, prot, so, sk)
        out = {"136": run("clean", "return", None, skip), "136 guard": run("clean", "guard", None, skip),
               "his guard (0.719)": run("his", "guard"), "his guard +so (0.720)": run("his", "guard", (0.55, 0.8)),
               "136 guard +so": run("clean", "guard", (0.55, 0.8), skip)}
        for s, m in GRID:
            out[f"136 +so {s:g}/{m:g}"] = run("clean", "return", (s, m), skip)
        ref = score(out["136"])
        print(f"\nfolds {seed}: 136 {ref:.4f}; residual alone (stack + residual) "
              f"{score(refine(zl, ev).argmax(1)) - score(zl.argmax(1)):+.4f} vs the stack", flush=True)
        for k, p in out.items():
            if k != "136":
                print(f"  {k:<24} {score(p) - ref:+.4f}  (moves vs 136: {int((p != out['136']).sum())})", flush=True)
        print(f"  so on his line: {score(out['his guard +so (0.720)']) - score(out['his guard (0.719)']):+.4f}",
              flush=True)
        if seed is None:
            for a, b in (("136 +so 0.55/0.8", "136"), ("his guard +so (0.720)", "his guard (0.719)"),
                         ("136", "his guard (0.719)")):
                g = paired_bootstrap(y, out[a], out[b], prompts, n=1000)
                print(f"    {a} vs {b}: {g[0]:+.4f} [{g[1]:+.4f},{g[2]:+.4f}]", flush=True)
            H0, ev0 = H, ev

    folds = prompt_folds(prompts)
    cands = {"136 +so": ("clean", "return", (0.55, 0.8), skip), "his guard": ("his", "guard", None, None),
             "his guard +so": ("his", "guard", (0.55, 0.8), None)}
    for how in ("k2", "mix"):
        rng = np.random.default_rng(0)
        res = {k: [] for k in cands}
        for _ in range(400):
            idx = draw(rng, prompts, y, how)
            z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
            yy = np.asarray(LABELS)[y[idx]]
            fl = tuple(f[idx] for f in flags)
            r0 = score(pipeline(z, H0["clean"][idx], h0, ev0[idx], fl, "return", None, skip[idx]), yy)
            for k, (h, prot, so, sk) in cands.items():
                p = pipeline(z, H0[h][idx], h0, ev0[idx], fl, prot, so, None if sk is None else sk[idx])
                res[k].append(score(p, yy) - r0)
        print(f"\n{how} draws vs 136:", flush=True)
        for k, v in res.items():
            v = np.array(v)
            print(f"  {k:<16} {v.mean():+.4f} (se {v.std(ddof=1) / np.sqrt(len(v)):.4f}, > 0 in {np.mean(v > 0):.0%}, "
                  f"< 0 in {np.mean(v < 0):.0%})", flush=True)


if __name__ == "__main__":
    main()
