"""exp133c: official punctuation and length per author as sampling weights, beside the style that is common to all authors.

exp133's domain classifier does not know the author: it takes an em dash for a sign of official passages (Claude and GLM use it in 80%
of theirs), yet official Gemini passages have none while 8-29% of the pool's do. Here
  typo    ratio of the official rate to the pool's rate for the author, over dash type, quote type, semicolon, colon and length class
  plain   the domain classifier without dashes, quotes and semicolons
and their product. Same protocol as exp133 (official halves, linear classifier on pool passages only).

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp133c_typography.py <scratch dir> <seed>
"""
import re
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

import exp133_official_style as X
from ntl.metrics import balanced_accuracy

say = X.say


def kinds(texts):
    """Per passage: dash (none, plain, spaced), quote marks (none, straight, curly), semicolon, colon, length class."""
    t = pd.Series(list(texts)).astype(str)
    dash = np.where(t.str.contains(" — ", regex=False), 2, np.where(t.str.contains("—", regex=False), 1, 0))
    quote = np.where(t.str.contains("[’‘“”]"), 2, np.where(t.str.contains("['\"]"), 1, 0))
    n = t.str.split().str.len().to_numpy()
    return np.stack([dash, quote, t.str.contains(";", regex=False).to_numpy().astype(int), t.str.contains(":", regex=False).to_numpy().astype(int), np.digitize(n, [55, 75, 95, 120, 160])], 1)


def ratio(K, y, KO, yo, strength=6.0):
    """Per pool passage the product over the kinds of P(kind | author, official) / P(kind | author, pool); the official rates of an
    author lean on its family's."""
    fam = np.array([l.split("-")[0] for l in y.astype(str)]), np.array([l.split("-")[0] for l in yo.astype(str)])
    out = np.zeros(len(K))
    for j in range(K.shape[1]):
        m = int(max(K[:, j].max(), KO[:, j].max())) + 1
        for l in np.unique(y):
            a, b = y == l, yo == l
            f = fam[1] == l.split("-")[0]
            prior = (np.bincount(KO[f, j], minlength=m) + 0.3) / (f.sum() + 0.3 * m)
            off = (np.bincount(KO[b, j], minlength=m) + strength * prior) / (b.sum() + strength)
            pool = (np.bincount(K[a, j], minlength=m) + 1.0) / (a.sum() + m)
            out[a] += np.log(off / pool)[K[a, j]]
    return out


def plain(t):
    t = re.sub(r"\s*[—–]\s*", ", ", str(t))
    return re.sub(r"[’‘]", "'", re.sub(r"[“”]", '"', t)).replace(";", ",")


def main():
    S, seed = sys.argv[1], int(sys.argv[2])
    norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
    tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
    exam = pd.read_parquet(S + "/dl/vault/validation_vault_2700.parquet")
    stack = pd.read_parquet(S + "/extraout/stack_rows.parquet")
    pool = pd.read_parquet(S + "/dl/oporstone/clean_pool_v1.parquet", columns=["text", "model", "source_dataset"])
    held = set(map(norm, tr.text)) | set(map(norm, exam.text)) | set(map(norm, stack.text)) | set(map(norm, stack.text_raw))
    pool = pool[~pool.source_dataset.str.startswith(("kirderf/", "coltondowning/")) & pool.text.str.split().str.len().between(36, 280)]
    pool = pool[~pool.text.map(norm).isin(held)].reset_index(drop=True)
    pool = pool.iloc[np.sort(np.random.default_rng(5).permutation(len(pool))[:260000])].reset_index(drop=True)      # enough for draws of 3,000 per author
    a, b = X.prepare(pool), X.prepare(pool.assign(text=pool.text.map(plain)))
    A, B = X.prepare(tr), X.prepare(tr.assign(text=tr.text.map(plain)))
    prompts = np.array(sorted(tr.prompt_id.unique()))
    side = tr.prompt_id.map(dict(zip(prompts, np.random.default_rng(3).permutation(len(prompts)) % 2))).to_numpy()
    label = pool.model.to_numpy()
    K, KO = kinds(pool.text), kinds(tr.text)
    by = lambda v: v - pd.Series(v).groupby(label).transform("mean").to_numpy()
    d1, d2, ty = {}, {}, {}
    for h in (0, 1):
        i = np.flatnonzero(side == h)
        d1[h] = by(X.Domain().fit(A.iloc[i].reset_index(drop=True), a, h)(a))
        d2[h] = by(X.Domain().fit(B.iloc[i].reset_index(drop=True), b, h)(b))
        ty[h] = by(ratio(K, label, KO[i], tr.model.to_numpy()[i]))
    say("correlation of the weights: style / plain style", np.corrcoef(d1[0], d2[0])[0, 1].round(2), "style / typo", np.corrcoef(d1[0], ty[0])[0, 1].round(2), "halves of typo", np.corrcoef(ty[0], ty[1])[0, 1].round(2))
    g = np.char.startswith(label.astype(str), "gemini")
    say("Gemini passages with a dash: mean style", d1[0][g & (K[:, 0] > 0)].mean().round(2), "mean typo", ty[0][g & (K[:, 0] > 0)].mean().round(2))

    def w(v, lo=0.2, hi=5):
        e = pd.Series(np.exp(np.clip(v, -8, 8)))
        return np.clip((e / e.groupby(label).transform("mean")).to_numpy(), lo, hi)

    schemes = {"uniform": lambda h: np.ones(len(pool)), "style (now)": lambda h: w(d1[h], .25, 4), "typo": lambda h: w(ty[h]), "typo^0.7": lambda h: w(.7 * ty[h]), "plain style": lambda h: w(d2[h]),
               "plain style x typo": lambda h: w(d2[h] + ty[h], .1, 6), "plain style^0.7 x typo^0.7": lambda h: w(.7 * (d2[h] + ty[h]), .1, 6), "style x typo^0.5": lambda h: w(d1[h] + .5 * ty[h], .1, 6)}
    for name, f in schemes.items():
        hit, ex, st = np.zeros(len(tr), bool), [], []
        for h in (0, 1):
            rng, p = np.random.default_rng(100 * seed + h), f(h)
            pick = np.concatenate([rng.choice(i, 3000, replace=False, p=p[i] / p[i].sum()) for i in (np.flatnonzero(label == l) for l in sorted(set(label)))])
            V = [TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=4, max_features=250000, sublinear_tf=True, dtype=np.float32),
                 TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=120000, sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b\w+\b|[^\w\s]")]
            clf = LinearSVC(C=0.3, tol=1e-3, max_iter=1500).fit(sparse.hstack([q.fit_transform(pool.text.iloc[pick]) for q in V], format="csr"), label[pick])
            read = lambda t: clf.predict(sparse.hstack([q.transform(t) for q in V], format="csr"))
            t = np.flatnonzero(side != h)
            hit[t] = read(tr.text.iloc[t]) == tr.model.to_numpy()[t]
            ex.append(balanced_accuracy(exam.model.to_numpy(), read(exam.text)))
            st.append(balanced_accuracy(stack.model.to_numpy(), read(stack.text)))
        rec = pd.Series(hit).groupby(tr.model.to_numpy()).mean()
        fam = rec.groupby([l.split("-")[0] for l in rec.index]).mean().round(3).to_dict()
        say(f"{name:28s} official {rec.mean():.4f} | exam {np.mean(ex):.4f} stack {np.mean(st):.4f} | by family {fam}")


if __name__ == "__main__":
    main()
