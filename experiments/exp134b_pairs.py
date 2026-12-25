"""exp134b: the similarities behind exp134's vote, for quick comparisons of its variants.

For every query passage (fresh, stack, exam, official, and pool passages against all prompts but their own) the pool prompts on its
subject and, for each of their answers, the similarity in several views. Output: <scratch>/exp134_pairs.npz.

    PYTHONPATH=src:experiments python experiments/exp134b_pairs.py <scratch dir> [pool queries]
"""
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer

import exp134_topic_twins as W
from exp133_official_style import mask

T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
TOP = 80
WORD = r"(?u)\b\w+\b|[^\w\s]"
head = lambda t: " ".join(str(t).split()[:12])
tail = lambda t: " ".join(str(t).split()[-12:])
VIEWS = {
    "words1": (lambda t: t, dict(ngram_range=(1, 1), min_df=3, max_features=400000, token_pattern=WORD)),
    "chars35": (lambda t: t, dict(analyzer="char_wb", ngram_range=(3, 5), min_df=10, max_features=400000)),
    "opening": (head, dict(ngram_range=(1, 3), min_df=2, max_features=600000, token_pattern=WORD)),
    "closing": (tail, dict(ngram_range=(1, 3), min_df=2, max_features=600000, token_pattern=WORD)),
    "style": (mask, dict(analyzer="char", ngram_range=(2, 4), min_df=20, max_features=100000)),
    "words13": (lambda t: t, dict(ngram_range=(1, 3), min_df=3, max_features=1500000, token_pattern=WORD)),
    "phrases23": (lambda t: t, dict(hashed=True, ngram_range=(2, 3), n_features=2**22, token_pattern=WORD)),
}


def load(S):
    """The index (passages of prompts with 3+ models, their prompt keys) and the sets that are judged."""
    norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
    pool = pd.read_parquet(S + "/dl/oporstone/clean_pool_v1.parquet")
    tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
    exam = pd.read_parquet(S + "/dl/vault/validation_vault_2700.parquet").reset_index(drop=True)
    stack = pd.read_parquet(S + "/extraout/stack_rows.parquet").reset_index(drop=True)
    g = pd.read_csv(S + "/dl/kgen/ntl_kgen_all.csv", low_memory=False)
    truth = pd.read_csv(S + "/fe_s3/fresh_truth.csv", dtype={"id": str})
    fresh = truth.merge(g[g.passed_filter == True].drop_duplicates(["prompt_id", "model", "words"])[["prompt_id", "model", "words", "text"]], on=["prompt_id", "model", "words"], how="left")  # noqa: E712
    assert len(fresh) == len(truth) and fresh.text.notna().all()
    pool = pool[~pool.source_dataset.str.startswith(("kirderf/", "coltondowning/")) & pool.text.str.split().str.len().between(36, 280)]
    held = set(map(norm, pd.concat([tr.text, exam.text, stack.text, stack.text_raw, fresh.text])))
    pool = pool[~pool.text.map(norm).isin(held)].reset_index(drop=True)
    key, single = W.groups_of(pool, S)
    more = pd.read_parquet(S + "/extraout/extra_pool.parquet")
    more = more[more.model.isin(set(tr.model)) & ~more.text.map(norm).isin(held | set(pool.text.map(norm)))]
    pool = pd.concat([pool[["text", "model", "source_dataset"]], more[["text", "model", "source_dataset"]]], ignore_index=True)
    key, single = np.concatenate([key, more.prompt_key.to_numpy().astype(str)]), np.concatenate([single, np.zeros(len(more), bool)])
    ok = ~single & (pd.Series(key).map(pool.groupby(key).model.nunique()).to_numpy() >= 3)
    pool, key = pool[ok].reset_index(drop=True), key[ok]
    return pool, key, dict(fresh=fresh, stack=stack, exam=exam, official=tr)


def index_texts(S):
    return load(S)[0]


def main():
    S = sys.argv[1]
    n_pool = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
    pool, key, sets = load(S)
    fresh, stack, exam, tr = (sets[k] for k in ("fresh", "stack", "exam", "official"))
    code, names = pd.factorize(key)
    labels = sorted(tr.model.unique())
    ix = {l: i for i, l in enumerate(labels)}
    y = pool.model.map(ix).to_numpy()
    say("index:", len(pool), "passages,", len(names), "prompts")
    rng = np.random.default_rng(0)
    own = rng.choice(len(pool), n_pool, replace=False)
    Q = pd.concat([pd.DataFrame(dict(text=d.text, model=d.model, set=s)) for s, d in (("fresh", fresh), ("stack", stack), ("exam", exam), ("official", tr), ("pool", pool.iloc[own]))], ignore_index=True)
    home = np.concatenate([np.full(len(Q) - n_pool, -1), code[own]])
    topic = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=3, max_df=0.03, max_features=250000, dtype=np.float32)
    A = topic.fit_transform(pool.text)
    P = sparse.csr_matrix((np.ones(len(pool), np.float32), (code, np.arange(len(pool)))), shape=(len(names), len(pool)))
    C = sparse.diags(1 / np.asarray(P.sum(1)).ravel()) @ P @ A
    CT = (sparse.diags(1 / np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel())) @ C).T.tocsr()
    X = topic.transform(Q.text)
    where = pd.Series(np.arange(len(pool))).groupby(code).indices
    qi, pi, gi, cs = [], [], [], []
    for a in range(0, len(Q), 500):
        sim = (X[a:a + 500] @ CT).tocsr()
        for i in range(sim.shape[0]):
            row = sim.getrow(i)
            keep = row.indices != home[a + i]
            d, c = row.data[keep], row.indices[keep]
            o = np.argsort(-d)[:TOP]
            o = o[d[o] >= 0.08]
            for r, j in enumerate(o):
                m = where[c[j]]
                qi.append(np.full(len(m), a + i)), pi.append(m), gi.append(np.full(len(m), r)), cs.append(np.full(len(m), d[j], np.float32))
    qi, pi, gi, cs = (np.concatenate(v) for v in (qi, pi, gi, cs))
    say("pairs", len(qi), "| per query", round(len(qi) / len(Q)))
    del A, C, CT, X
    out = dict(q=qi.astype(np.int32), g=gi.astype(np.int16), close=cs, label=y[pi].astype(np.int8), query_label=Q.model.map(ix).to_numpy().astype(np.int8), query_set=Q.set.to_numpy().astype("U"),
               ratio=np.log(pool.text.str.split().str.len().to_numpy()[pi] / Q.text.str.split().str.len().to_numpy()[qi]).astype(np.float16), labels=np.array(labels), row=pi.astype(np.int32),
               source=pd.factorize(pool.source_dataset)[0][pi].astype(np.int16), sources=pd.factorize(pool.source_dataset)[1].to_numpy().astype("U"))
    for name, (f, args) in VIEWS.items():
        if args.pop("hashed", False):                       # two- and three-word phrases: too many for a vocabulary
            v = HashingVectorizer(alternate_sign=False, norm=None, dtype=np.float32, **args)
            w = TfidfTransformer(sublinear_tf=True)
            F = w.fit_transform(v.transform(pool.text.map(f))).tocsr().astype(np.float32)
            G = w.transform(v.transform(Q.text.map(f))).tocsr().astype(np.float32)
        else:
            v = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, **args)
            F = v.fit_transform(pool.text.map(f)).tocsr()
            G = v.transform(Q.text.map(f)).tocsr()
        s = np.zeros(len(qi), np.float32)
        for a in range(0, len(qi), 200000):
            s[a:a + 200000] = np.asarray(F[pi[a:a + 200000]].multiply(G[qi[a:a + 200000]]).sum(1)).ravel()
        out["v_" + name] = s.astype(np.float16)
        say(name, F.shape, "mean similarity", round(float(s.mean()), 4))
        del F, G
        np.savez(S + "/exp134_pairs.npz", **out)
    say("saved")


if __name__ == "__main__":
    main()
