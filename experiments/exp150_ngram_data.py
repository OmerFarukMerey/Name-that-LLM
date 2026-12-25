"""exp150: an n-gram model of our own on the whole public pool, to take the place of the public n-gram core (svc4, tfidf, distort: 22%
of the mix, fitted on an old and small pool). This script prepares the passages and the hashed features once.

Passages: the open pool, the extra sets of the TPU trainer (exp129, kirderf's rows on other prompts), with prompt keys and the trainer's
style worth (exp133c); without the texts of the judged sets. Judged: official (train.csv), stack, exam, fresh (kirderf; its route is in
the pool, so it flatters).

The features are computed by whoever needs them (Space; two minutes for the pool). Views (hashed to 2^21 columns each): char    character 2-5-grams inside words, case kept
                                     word    words and punctuation marks, 1-2-grams, lower case
                                     phrase  words and punctuation marks, 3-4-grams, lower case
                                     shape   function words, punctuation, word shapes and line breaks, 1-5-grams (no topic)

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp150_ngram_data.py <scratch dir>
"""
import hashlib
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, HashingVectorizer

import exp134_topic_twins as G

BITS = int(os.environ.get("NGRAM_BITS", 21))
TOKEN = r"(?u)\b\w+(?:['’]\w+)?\b|[^\w\s]|\n"
FUNCTION = set(ENGLISH_STOP_WORDS) | set("isn't aren't wasn't don't doesn't didn't can't won't it's that's there's let's i'm you're we're they're i've you've we've they've isn’t aren’t wasn’t don’t doesn’t didn’t can’t won’t it’s that’s there’s let’s i’m you’re we’re they’re".split())
WORD = re.compile(r"\w+(?:['’]\w+)?")


def shape(text):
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


VIEWS = dict(char=dict(analyzer="char_wb", ngram_range=(2, 5), lowercase=False), word=dict(ngram_range=(1, 2), token_pattern=TOKEN), phrase=dict(ngram_range=(3, 4), token_pattern=TOKEN),
             shape=dict(ngram_range=(1, 5), token_pattern=r"(?u)\b\w+(?:['’]\w+)?\b|[^\w\s]|\n", lowercase=False), mark=dict(ngram_range=(1, 6), token_pattern=r"[^\w\s]|\n|\d+|[A-Z]?w+", lowercase=False),
             char7=dict(analyzer="char_wb", ngram_range=(6, 7), lowercase=False))


def marks(text):
    """Only the marks and how many words stand between them: the rhythm of the sentences."""
    return re.sub(r"\w+(?:['’]\w+)?(?:[^\S\n]+\w+(?:['’]\w+)?)*", lambda m: "w" * min(6, 1 + int(np.log2(1 + m[0].count(" ")))), text)


def hashed(view, texts):
    v = HashingVectorizer(n_features=2 ** BITS, alternate_sign=False, norm=None, dtype=np.float32, **VIEWS[view])
    X = v.transform([shape(t) for t in texts] if view == "shape" else [marks(t) for t in texts] if view == "mark" else texts)
    X.data = 1 + np.log(X.data)
    X.sort_indices()
    return X


def features(view, texts, jobs=10):
    texts = [str(t) for t in texts]
    step = max(1, len(texts) // (jobs * 6) + 1)
    return sparse.vstack(Parallel(jobs)(delayed(hashed)(view, texts[i:i + step]) for i in range(0, len(texts), step)), format="csr")


def _count(views, texts):
    """Passages per column and nonzeros per view of a chunk."""
    out = []
    for v in views:
        X = hashed(v, texts)
        out.append((np.bincount(X.indices, minlength=X.shape[1]).astype(np.int32), X.nnz))
    return out


def _compact(views, texts, maps):
    """The views of a chunk side by side: kept columns renumbered, tf-idf, unit length per view. (nonzeros per passage, columns, values)"""
    idx, val, count = [], [], []
    for v, (new, idf) in zip(views, maps):
        X = hashed(v, texts)
        j = new[X.indices]
        ok = j >= 0
        n = np.diff(np.concatenate([[0], np.cumsum(ok)])[X.indptr])
        j, d = j[ok], X.data[ok]
        row = np.repeat(np.arange(len(n)), n)
        d = d * idf[X.indices[ok]]
        d /= np.sqrt(np.bincount(row, d * d, len(n)))[row]
        idx.append(j), val.append(d.astype(np.float32)), count.append((row, n))
    row = np.concatenate([r for r, _ in count])
    o = np.argsort(row, kind="stable")
    return sum(n for _, n in count), np.concatenate(idx)[o].astype(np.int32), np.concatenate(val)[o]


class Space:
    """The columns of the views, fixed on a set of passages: maps[view] = (new number per hashed column or -1, idf)."""

    def __init__(self, views, texts, least, jobs=10, chunk=4000, log=print):
        self.views, self.chunk, self.jobs = views, chunk, jobs
        parts = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
        df, nnz = [np.zeros(2 ** BITS, np.int64) for _ in views], 0
        for r in Parallel(jobs, return_as="generator")(delayed(_count)(views, t) for t in parts):
            for a, (d, n) in zip(df, r):
                a += d
                nnz += n
        self.maps, at = [], 0
        for v, d in zip(views, df):
            keep = d >= least.get(v, 5)
            new = np.full(2 ** BITS, -1, np.int32)
            new[keep] = at + np.arange(int(keep.sum()))
            at += int(keep.sum())
            self.maps.append((new, (np.log((1 + len(texts)) / (1 + d)) + 1).astype(np.float32)))
            log(v, "columns", int(keep.sum()), "of", int((d > 0).sum()))
        self.columns, self.most = at, nnz

    def __call__(self, texts, most=None):
        """(ptr, idx, val, columns); most: room for so many nonzeros."""
        parts = [texts[i:i + self.chunk] for i in range(0, len(texts), self.chunk)]
        room = most or 6000 * len(texts)
        ptr, idx, val, a, n = np.zeros(len(texts) + 1, np.int64), np.empty(room, np.int32), np.empty(room, np.float32), 0, 0
        for c, j, v in Parallel(self.jobs, return_as="generator")(delayed(_compact)(self.views, t, self.maps) for t in parts):
            ptr[n + 1: n + 1 + len(c)] = a + np.cumsum(c)
            idx[a:a + len(j)], val[a:a + len(j)] = j, v
            a, n = a + len(j), n + len(c)
        return ptr, idx[:a], val[:a], self.columns


if __name__ == "__main__":
    S = sys.argv[1]
    out = Path(S) / "ngram"
    T0 = time.time()
    say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
    norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
    tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
    exam = pd.read_parquet(S + "/dl/vault/validation_vault_2700.parquet").reset_index(drop=True)
    stack = pd.read_parquet(S + "/extraout/stack_rows.parquet").reset_index(drop=True)
    g = pd.read_csv(S + "/dl/kgen/ntl_kgen_all.csv", low_memory=False)
    truth = pd.read_csv(S + "/fe_s3/fresh_truth.csv", dtype={"id": str})
    fresh = truth.merge(g[g.passed_filter == True].drop_duplicates(["prompt_id", "model", "words"])[["prompt_id", "model", "words", "text"]], on=["prompt_id", "model", "words"], how="left")  # noqa: E712
    assert len(fresh) == len(truth) and fresh.text.notna().all()
    labels = sorted(tr.model.unique())
    held = set(map(norm, pd.concat([tr.text, exam.text, stack.text, stack.text_raw, fresh.text])))
    pool = pd.read_parquet(S + "/dl/oporstone/clean_pool_v1.parquet")
    pool = pool[pool.model.isin(labels) & pool.text.str.split().str.len().between(30, 300)].reset_index(drop=True)
    key, single = G.groups_of(pool, S)
    parts = [pd.DataFrame(dict(text=pool.text, model=pool.model, source=pool.source_dataset, key=key, single=single))]
    more = pd.read_parquet("kaggle/bicluster/ntl-tpu-code/more_rows.parquet")
    for m in (pd.read_parquet(S + "/extraout/extra_pool.parquet"), more):
        parts.append(pd.DataFrame(dict(text=m.text, model=m.model, source=m.source_dataset, key=m.prompt_key.astype(str), single=False)))
    p = pd.concat(parts, ignore_index=True)
    n = p.text.map(norm)
    p = p[p.model.isin(labels) & ~n.isin(held) & ~n.duplicated()].reset_index(drop=True)
    z = np.load("kaggle/bicluster/ntl-tpu-code/style.npz")
    h = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in p.text], np.uint64)
    at = np.minimum(np.searchsorted(z["h"], h), len(z["h"]) - 1)
    known = z["h"][at] == h
    p["style"] = np.where(known, z["s"][at].astype(np.float32), 0.0)
    say(len(p), "passages,", p.key.nunique(), "prompts,", p.source.nunique(), "sources; style known", round(float(known.mean()), 4))
    say(p.groupby("source").size().sort_values(ascending=False).head(25).to_dict())
    p.to_parquet(out / "pool.parquet", index=False)
    for name, d in (("official", tr), ("stack", stack), ("exam", exam), ("fresh", fresh)):
        pd.DataFrame(dict(text=d.text.astype(str), model=d.model, prompt=d["prompt_id"] if "prompt_id" in d else d["cluster"], id=d["id"].astype(str) if "id" in d else np.arange(len(d)).astype(str))).to_parquet(out / f"{name}.parquet", index=False)
    say("done")
