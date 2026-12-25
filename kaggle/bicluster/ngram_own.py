"""The own n-gram model (exp150): logistic regression on hashed character n-grams, words and word shapes, fitted on 465,000 public
passages and the official ones. Features and prediction; the fit is experiments/exp150d_ngram_export.py.

    python ngram_own.py --query query.csv --model <folder with ngram_own.npz> --out ngram.npz
query.csv: id, text. Writes ids, labels and lp (log-probabilities, [passages, 18]). CPU only, about a minute.
"""
import argparse
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, HashingVectorizer

TOKEN = r"(?u)\b\w+(?:['’]\w+)?\b|[^\w\s]|\n"
FUNCTION = set(ENGLISH_STOP_WORDS) | set("isn't aren't wasn't don't doesn't didn't can't won't it's that's there's let's i'm you're we're they're i've you've we've they've isn’t aren’t wasn’t don’t doesn’t didn’t can’t won’t it’s that’s there’s let’s i’m you’re we’re they’re".split())
WORD = re.compile(r"\w+(?:['’]\w+)?")
SENT = re.compile(r"(?<=[.!?:])[\"”’)\]]*\s+|\n+")


def opening(text):
    """The first four words of every sentence, marked with the sentence's place (first, last, other), its length class and its end mark."""
    s = [x for x in SENT.split(str(text)) if x and x.strip()]
    out = []
    for i, x in enumerate(s):
        w = re.findall(r"\w+(?:['’]\w+)?|[^\w\s]", x)
        if not w:
            continue
        place = "F" if i == 0 else "L" if i == len(s) - 1 else "M"
        n = str(min(7, int(np.log2(1 + len(w)))))
        head = [v.lower() for v in w[:4]]
        out += [f"o1{head[0]}", f"p{place}{head[0]}", f"n{n}{head[0]}", "o2" + "_".join(head[:2]), "o3" + "_".join(head[:3]), "o4" + "_".join(head[:4]), f"q{place}" + "_".join(head[:2]), f"s{place}{n}", "e" + w[-1] + place,
                "t" + "_".join(v.lower() for v in w[-3:])]
    k = [str(min(7, int(np.log2(1 + len(x.split()))))) for x in s]
    out += ["r" + "".join(k[i:i + 3]) for i in range(max(1, len(k) - 2))] + [f"c{min(len(s), 20)}"]
    return " ".join(out)


VIEWS = dict(char=dict(analyzer="char_wb", ngram_range=(2, 5), lowercase=False), word=dict(ngram_range=(1, 2), token_pattern=TOKEN),
             shape=dict(ngram_range=(1, 5), token_pattern=TOKEN, lowercase=False), open=dict(ngram_range=(1, 1), token_pattern=r"\S+", lowercase=False),
             word3=dict(ngram_range=(1, 3), token_pattern=TOKEN))


def shape(text):
    """Function words and marks as they are, any other word as its case and ending: no topic."""
    def one(m):
        w = m[0]
        low = w.lower()
        if low in FUNCTION:
            return w                                                    # with its case: "However" opens a sentence
        if w[0].isdigit():
            return "N"
        end = re.search(r"(ing|tion|ness|able|ment|ic|ly|ed|al|es|er|ous|ive|ity|s)$", low)
        return ("C" if w[0].isupper() else "w") + (end[1] if end else str(min(4, len(low) // 3)))

    return WORD.sub(one, text)


def hashed(view, texts, bits, views=VIEWS):
    """1 + log tf per hashed column."""
    v = HashingVectorizer(n_features=2 ** bits, alternate_sign=False, norm=None, dtype=np.float32, **views[view])
    X = v.transform([shape(t) for t in texts] if view == "shape" else [opening(t) for t in texts] if view == "open" else texts)
    X.data = 1 + np.log(X.data)
    X.sort_indices()
    return X


class Model:
    """ngram_own.npz: labels, bits, views, b, and per view cols (kept hashed columns, ascending), idf, W (columns x 18). `weak` columns were
    dropped from W but count for the unit length of a passage: norm (idf of every column that the fit used)."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.labels, self.bits, self.views, self.b = z["labels"].astype(str).tolist(), int(z["bits"]), z["views"].astype(str).tolist(), z["b"].astype(np.float64)
            self.part = {v: (z["cols_" + v], z["W_" + v].astype(np.float32), z["idf_" + v].astype(np.float32)) for v in self.views}

    def __call__(self, texts):
        texts = [str(t) for t in texts]
        Z = np.tile(self.b, (len(texts), 1))
        for v in self.views:
            cols, W, idf = self.part[v]                                  # idf: of every hashed column, 0 where the fit had none
            X = hashed(v, texts, self.bits)
            X.data = X.data * idf[X.indices]
            row = np.repeat(np.arange(len(texts)), np.diff(X.indptr))
            X.data = X.data / np.sqrt(np.maximum(np.bincount(row, X.data ** 2, len(texts)), 1e-12))[row].astype(np.float32)
            at = np.minimum(np.searchsorted(cols, X.indices), len(cols) - 1)
            ok = cols[at] == X.indices
            r, a, d = row[ok], at[ok], X.data[ok]
            for i in range(0, len(r), 2_000_000):
                s = slice(i, i + 2_000_000)
                np.add.at(Z, r[s], W[a[s]] * d[s][:, None])
        Z = Z - Z.max(1, keepdims=True)
        return Z - np.log(np.exp(Z).sum(1, keepdims=True))


if __name__ == "__main__":
    import time

    import pandas as pd

    p = argparse.ArgumentParser()
    p.add_argument("--query", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    t = time.time()
    q = pd.read_csv(a.query, dtype={"id": str})
    m = Model(a.model + "/ngram_own.npz")
    lp = m(q.text.fillna("").astype(str))
    assert lp.shape == (len(q), 18) and np.isfinite(lp).all()
    np.savez(a.out, ids=q.id.to_numpy(dtype="U"), labels=np.array(m.labels), lp=lp.astype(np.float32))
    print(f"own n-gram model: {len(q)} passages in {time.time() - t:.0f} s", flush=True)
