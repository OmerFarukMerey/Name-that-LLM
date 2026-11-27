"""exp075: one label per prompt. Train is a full 150 x 18 board (every prompt answered once by each model) and the hidden
test keeps 1-3 answers per prompt, so two answers to one prompt should carry two labels. After the whole pipeline
(stage, return / guard, lumibee's residual and typography: exp074), texts are linked when the TF-IDF cosine of their
words (1-2 grams, English stop words, sublinear, min_df 2, fitted on all texts) exceeds tau; inside a linked component
of 2-6 texts, texts that share a label are re-assigned jointly over their top-4 labels by the stage's post log-probs
(other texts of the component fixed, labels distinct), when the best distinct assignment costs less than delta in
T' x post units (T' = the stage's temperature to entropy_ref: the stand-in is much softer than the stage's reference,
T' ~ 2.7-3.5, so the gate is set on the scale the hidden run will use).

Group quality: on all 2,699 train texts (3.6M pairs from different prompts), cosine > 0.20 links 43.6% of same-prompt
pairs at precision 0.9974 (26 false links), > 0.25 23.6% at 0.9993. A ~4,000-text test with 1-3 answers per prompt has
~4,000 other-prompt pairs per same-prompt pair (train: 158), so false links are injected at random for a share of texts.

Test-like draws (exp072: k2 / mix, true answers distinct per prompt), 300 each, on two bases:
  136     our clean 320 head + skip + unguarded return
  0.720   his-level 160 head + dennis6886's guard + ranjeet258's sibling odds (the public 0.720's recipe)

    python -I experiments/exp075_prompt_distinct.py <ntl-glmllp-flash out> <ntl-glmllp-glm53 out>
"""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp050_glm_ll_head as X  # noqa: E402
import exp065_user_prefix as P  # noqa: E402
import exp074_sibling_odds as SO  # noqa: E402
import numpy as np  # noqa: E402
from exp072_test_mix import draw  # noqa: E402
from exp073_slot0_clean import HIS_SD, head  # noqa: E402
from scipy.sparse.csgraph import connected_components  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402

from ntl.cv import prompt_folds  # noqa: E402
from ntl.data import load_train  # noqa: E402
from ntl.metrics import balanced_accuracy  # noqa: E402

G = SO.G


def post_scores(z, ll, h0, skip, cover=0.30, mult=1.5):
    """The stage's post log-probs in T' units (T' x post = T' zl + W ll on the selected texts)."""
    tp = X.match_temperature(z, h0)
    mass = np.exp(z[:, G]).sum(1)
    sel = np.argsort(-mass, kind="stable")[:int(cover * len(z))]
    sel = sel[~skip[sel]]
    post = z.copy()
    post[sel] = z[sel] + mult / tp * ll[sel]
    return tp * post


def distinct(p, S, adj, delta, top=4, max_size=6):
    p = p.copy()
    n, comp = connected_components(adj, directed=False)
    for c in range(n):
        g = np.flatnonzero(comp == c)
        if not 2 <= len(g) <= max_size:
            continue
        dup = [i for i in g if (p[g] == p[i]).sum() > 1]
        if not dup:
            continue
        fixed = {int(p[i]) for i in g if i not in dup}
        best, arg = -np.inf, None
        for combo in itertools.product(*[np.argsort(-S[i])[:top] for i in dup]):
            if len(set(combo)) == len(combo) and not fixed & set(combo):
                s = sum(S[i, k] for i, k in zip(dup, combo))
                if s > best:
                    best, arg = s, combo
        if arg is not None and sum(S[i, p[i]] for i in dup) - best < delta:
            p[dup] = arg
    return p


def main():
    train = load_train()
    ids, texts = train.id.astype(str).tolist(), train.text.fillna("").astype(str).tolist()
    y = train.model.map({lab: i for i, lab in enumerate(SO.LABELS)}).to_numpy()
    prompts = train.prompt_id.to_numpy()
    names = [c.split(":", 1)[1] for c in X.HIS["features"] if c.startswith("flash:")]
    nf, ng = P.load_prefix(sys.argv[1], "flash", ids), P.load_prefix(sys.argv[2], "glm53", ids)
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
    folds = prompt_folds(prompts)
    skip = flag(320, 6)
    heads = {"136": head(D[320], y, folds, ~flag(320, 4)), "0.720": head(D[160], y, folds, keep_his)}
    setup = {"136": ("return", None, skip), "0.720": ("guard", (0.55, 0.8), np.zeros(len(y), bool))}
    ev = SO.evidence_oof(SO.style(texts), y, folds)
    flags = (np.array([" — " in t for t in texts]), np.array(["’" in t for t in texts]),
             np.array(["—" in t for t in texts]))
    nlm = np.load(X.E.NLM_OOF)
    members = {k: nlm[f"oof_{k}"].astype(np.float64) for k in ("q14v5", "q8v5", "ll8v5")}
    members["svc4"] = np.load(X.E.OUT / "svc4_oof.npy").astype(np.float64)
    pb = X.E.blend(members, X.E.CORE)
    h0 = X.HIS["entropy_ref"]
    M = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words="english").fit_transform(texts)
    SIM = (M @ M.T).toarray()

    CFG = ([("true", 0.0, np.inf)] + [(tau, fl, dl) for tau in (0.15, 0.20, 0.25) for fl in (0.0, 0.03, 0.10)
                                       for dl in (1.5, 3.0, 4.5, np.inf)])
    for how in ("k2", "mix"):
        rng = np.random.default_rng(0)
        res = {(b, c): [] for b in heads for c in CFG}
        changed = {(b, c): [] for b in heads for c in CFG}
        moves = {}
        for _ in range(300):
            idx = draw(rng, prompts, y, how)
            z = np.log(np.clip(X.E.sinkhorn(pb[idx]), 1e-12, None))
            yy = np.asarray(SO.LABELS)[y[idx]]
            fl = tuple(f[idx] for f in flags)
            pr = prompts[idx]
            adjs = {}
            for tau, share, _ in CFG:
                if (tau, share) in adjs:
                    continue
                a = (pr[:, None] == pr[None, :]) if tau == "true" else SIM[np.ix_(idx, idx)] > tau
                for i in np.flatnonzero(rng.random(len(idx)) < share):
                    j = rng.choice(np.flatnonzero(pr != pr[i]))
                    a[i, j] = a[j, i] = True
                np.fill_diagonal(a, False)
                adjs[tau, share] = a
            for b, ll in heads.items():
                prot, so, sk = setup[b]
                p = SO.pipeline(z, ll[idx], h0, ev[idx], fl, prot, so, sk[idx])
                r0 = balanced_accuracy(yy, np.asarray(SO.LABELS)[p])
                S = post_scores(z, ll[idx], h0, sk[idx])
                for c in CFG:
                    q = distinct(p, S, adjs[c[:2]], c[2])
                    res[b, c].append(balanced_accuracy(yy, np.asarray(SO.LABELS)[q]) - r0)
                    changed[b, c].append(int((q != p).sum()))
                    if b == "136" and c == (0.20, 0.03, 3.0):
                        for i in np.flatnonzero(q != p):
                            key = (SO.FAMILY[y[idx][i]], "fixed" if q[i] == y[idx][i] else
                                   "broken" if p[i] == y[idx][i] else "wrong->wrong")
                            moves[key] = moves.get(key, 0) + 1
        print(f"\n{how} draws ({len(idx)} texts):", flush=True)
        for b in heads:
            for c in CFG:
                v = np.array(res[b, c])
                print(f"  {b:<5} tau {c[0]!s:<5} false {c[1]:.2f} delta {c[2]:<4}: {v.mean():+.4f} (se "
                      f"{v.std(ddof=1) / np.sqrt(len(v)):.4f}, > 0 in {np.mean(v > 0):.0%}, < 0 in {np.mean(v < 0):.0%}); "
                      f"changed {np.mean(changed[b, c]):.1f}", flush=True)
        print("  136, tau 0.20 / false 0.03 / delta 3: changes by true family: "
              + ", ".join(f"{f} {k} {n}" for (f, k), n in sorted(moves.items())), flush=True)


if __name__ == "__main__":
    main()
