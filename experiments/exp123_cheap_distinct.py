"""exp123: romantamrazov's "constrained sibling assignment" (public, 0.769 -> 0.773) under both views of the hidden test.

His last step: inside a prompt group, passages with the same label (one family at a time) get different labels of that family
when the whole change costs at most 0.55 in log-probability (at most 0.85 per passage) and the passages share wording
(TF-IDF cosine >= 0.16). Is a gain of 0.004 possible if authors repeat at chance (exp113)?

(1) fresh rows (distinct authors): the mix of the lean base and three or four readers, the pipeline's groups.
(2) exp114's pairs, read together by the Phi-4 reader: same-prompt pairs of two authors against same-author pairs.

    PYTHONPATH=src:experiments python experiments/exp123_cheap_distinct.py <scratchpad>
"""
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer

import exp095_fresh_blend as F

S = sys.argv[1]
LEAN = ("ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean")


def step(z, y, groups, fam, texts=None, cap=0.85, total=0.55, wording=0.16, budget=0.025):
    """His cell: returns the new labels."""
    sim_of = None
    if texts is not None:
        X = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit_transform(texts)
        sim_of = lambda ix: (X[ix] @ X[ix].T).toarray()
    prop = []
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)
        if not 2 <= len(ix) <= 18:
            continue
        sim = sim_of(ix) if sim_of else None
        for f in ("gpt", "claude", "gemini", "glm"):
            j, cols = np.flatnonzero(fam[y[ix]] == f), np.flatnonzero(fam == f)
            if not 2 <= len(j) <= len(cols):
                continue
            rows = ix[j]
            if len(np.unique(y[rows])) == len(rows):
                continue
            if sim is not None:
                s = sim[np.ix_(j, j)].copy()
                np.fill_diagonal(s, 0.0)
                if np.min(s.max(1)) < wording:
                    continue
            cost = z[np.ix_(rows, cols)]
            ok = z[rows, y[rows]][:, None] - cost <= cap
            r, c = linear_sum_assignment(np.where(ok, -cost, 1e6))
            if not ok[r, c].all():
                continue
            new = cols[c]
            ch = new != y[rows]
            loss = (z[rows, y[rows]] - z[rows, new]).sum()
            if ch.any() and loss <= total:
                prop.append((loss, rows[ch], new[ch]))
    out, left = y.copy(), max(1, int(budget * len(y)))
    for _, rows, new in sorted(prop, key=lambda x: x[0]):
        if len(rows) <= left:
            out[rows] = new
            left -= len(rows)
    return out


r = F.Run(S + "/fe_s3")
for k, p in (("bicl_mistral", S + "/re_mistral/bicl_mistral.npz"), ("bicl_qwen32", S + "/qwen32_nf4/bicl_qwen32.npz")):
    z = np.load(p)
    r.bicl[k] = (z["plain"].astype(float), z["cent"].astype(float), z["multi"])
labels = np.array(r.labels)
fam = np.array([l.split("-")[0] for l in labels])
test = pd.read_csv(S + "/borrow/fresh_test.csv", dtype={"id": str}) if False else None
base = np.log(np.maximum(r.blend(drop=LEAN), 1e-15))
W = {"bicl_phi4": 0.1184, "bicl_q14": 0.154, "bicl_mistral": 0.2987, "bicl_qwen32": 0.30}
print("(1) fresh rows, distinct authors, no wording condition")
for name, use in (("three readers", list(W)[:3]), ("four readers", list(W))):
    z = F.lsm(0.3 * base + 0.7 * r.bicl_lp(use, weights=W))
    y0 = z.argmax(1)
    dup = sum(len(ix) - len(np.unique(y0[ix])) for g in np.unique(r.groups) for ix in [np.flatnonzero(r.groups == g)])
    y1 = step(z, y0, np.asarray(r.groups), fam)
    ba = lambda p: np.mean([(p[r.y == c] == c).mean() for c in r.cls])
    print(f"  {name}: repeated labels {dup}, changed {(y1 != y0).sum()}, fixed {((y1 == r.y) & (y0 != r.y)).sum()}, broken {((y1 != r.y) & (y0 == r.y)).sum()}, balanced accuracy {ba(y0):.4f} -> {ba(y1):.4f}")

f = pd.read_csv(S + "/pairs/pairs_rows.csv", dtype={"id": str})
q = np.load(S + "/pairs/pairs_phi4.npz")
Z = F.lsm(q["plain"].astype(float) + 0.15 * np.where(q["multi"][:, None], q["cent"].astype(float), 0.0))
t = f.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
print("\n(2) pairs read together by Phi-4: the step on every pair with equal labels, by kind of pair")
res = {}
for s in ("own", "other", "same"):
    i = np.flatnonzero((f.setting == s).to_numpy() & (f.source != "kiffaz210").to_numpy())
    z, y0, g, tt = Z[i], Z[i].argmax(1), f.group.to_numpy()[i], t[i]
    y1 = step(z, y0, g, fam, budget=1.0)
    n = len(i) // 2
    eq = sum(y0[g == k][0] == y0[g == k][1] for k in np.unique(g))
    res[s] = (((y1 == tt).sum() - (y0 == tt).sum()) / len(i))
    print(f"  {s:6s} {n} pairs, equal labels {eq}, changed {(y1 != y0).sum()}, fixed {((y1 == tt) & (y0 != tt)).sum()}, broken {((y1 != tt) & (y0 == tt)).sum()}  -> {res[s]:+.4f} per passage")
for rr, what in ((0, "distinct authors"), (1 / 18, "authors at chance"), (1 / 9, "twice chance")):
    print(f"  {what}: {(1 - rr) * res['own'] + rr * res['same']:+.4f} per passage in a pair")
