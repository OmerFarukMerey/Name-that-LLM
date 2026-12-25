"""exp134: do labelled answers on the same subject say who wrote a passage?

86% of the pool's prompts have a near twin (exp125), so for many test passages the pool holds answers of most models on the very
subject. A reader knows them at best from memory. Here they are looked up: for a passage x the pool prompts on its subject (content
words), and inside each of these prompts whose answer x resembles more than it resembles the other answers. Centred inside the
prompt, the score is free of the subject; averaged over prompts it is a vote per model.

    PYTHONPATH=src:experiments python experiments/exp134_topic_twins.py <scratch dir>

Tests: alone on official passages, exam, stack and kirderf's fresh rows; added to the submissions' mix on the fresh rows (12 classes).
"""
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from ntl.metrics import balanced_accuracy

T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
FAM = lambda l: l.split("-")[0]


def groups_of(pool, S):
    sys.path.insert(0, "kaggle/bicluster")
    from pool_keys import prompt_keys

    import glob
    regroup = {}
    for src, pat in (("adisak/name-that-llm-generated-passages-18-models", S + "/dl/adisak/**/*.parquet"), ("markbarney/ntl-matched-passages-five-models-1k", S + "/dl/barney/**/*.csv")):
        f = sorted(glob.glob(pat, recursive=True))
        if f:
            regroup[src] = f[0]
    return prompt_keys(pool, regroup, say)


def main():
    S = sys.argv[1]
    norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
    pool = pd.read_parquet(S + "/dl/oporstone/clean_pool_v1.parquet")
    tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
    exam = pd.read_parquet(S + "/dl/vault/validation_vault_2700.parquet").reset_index(drop=True)
    stack = pd.read_parquet(S + "/extraout/stack_rows.parquet").reset_index(drop=True)
    g = pd.read_csv(S + "/dl/kgen/ntl_kgen_all.csv", low_memory=False)
    import exp128_learned_stack as E

    r = E.load(S + "/fe_s3", S + "/re_mistral", S + "/qwen32_nf4")
    truth = pd.read_csv(S + "/fe_s3/fresh_truth.csv", dtype={"id": str})
    q = g[g.passed_filter == True].copy()  # noqa: E712
    fresh = truth.merge(q.drop_duplicates(["prompt_id", "model", "words"])[["prompt_id", "model", "words", "text"]], on=["prompt_id", "model", "words"], how="left")
    assert len(fresh) == len(truth) and fresh.text.notna().all() and (fresh.model.to_numpy() == np.array(r.labels)[r.y]).all()
    pool = pool[~pool.source_dataset.str.startswith(("kirderf/", "coltondowning/")) & pool.text.str.split().str.len().between(36, 280)]
    held = set(map(norm, pd.concat([tr.text, exam.text, stack.text, stack.text_raw, fresh.text])))
    pool = pool[~pool.text.map(norm).isin(held)].reset_index(drop=True)
    key, single = groups_of(pool, S)
    n_models = pool.groupby(key).model.nunique()
    ok = ~single & (pd.Series(key).map(n_models).to_numpy() >= 3)
    pool, key = pool[ok].reset_index(drop=True), key[ok]
    code, names = pd.factorize(key)
    labels = sorted(tr.model.unique())
    y = pool.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
    say("pool passages in prompts with 3+ models:", len(pool), "prompts:", len(names))
    topic = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=3, max_df=0.03, max_features=250000, dtype=np.float32)
    A = topic.fit_transform(pool.text)
    P = sparse.csr_matrix((np.ones(len(pool), np.float32), (code, np.arange(len(pool)))), shape=(len(names), len(pool)))
    size = np.asarray(P.sum(1)).ravel()
    C = sparse.diags(1 / size) @ P @ A                                                       # a prompt = the mean of its passages
    C = sparse.diags(1 / np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel())) @ C
    CT = C.T.tocsr()
    views = {"words": TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 3), min_df=3, max_features=1500000, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32),
             "chars": TfidfVectorizer(analyzer="char_wb", sublinear_tf=True, ngram_range=(3, 5), min_df=10, max_features=400000, dtype=np.float32)}
    F = {k: v.fit_transform(pool.text) for k, v in views.items()}
    say("vectors ready", {k: f.shape for k, f in F.items()})
    where = pd.Series(np.arange(len(pool))).groupby(code).indices

    def vote(texts, top=30, least=0.12):
        """[rows, 18] per view: similarity to a model's answers minus the prompt's mean, weighted by the prompt's closeness; and the coverage."""
        X = topic.transform(texts)
        Q = {k: v.transform(texts) for k, v in views.items()}
        out = {k: np.zeros((len(texts), 18)) for k in views}
        n = np.zeros((len(texts), 18))
        close = np.zeros(len(texts))
        for a in range(0, len(texts), 500):
            sim = (X[a:a + 500] @ CT).tocsr()
            for i in range(sim.shape[0]):
                row = sim.getrow(i)
                o = np.argsort(-row.data)[:top]
                o = o[row.data[o] >= least]
                if not len(o):
                    continue
                close[a + i] = row.data[o[0]]
                idx = [where[c] for c in row.indices[o]]
                flat = np.concatenate(idx)
                wt = np.repeat(row.data[o] ** 2, [len(z) for z in idx])
                gr = np.repeat(np.arange(len(o)), [len(z) for z in idx])
                for k in views:
                    s = np.asarray((F[k][flat] @ Q[k][a + i].T).todense()).ravel()
                    m = np.bincount(gr, s) / np.bincount(gr)
                    np.add.at(out[k][a + i], y[flat], wt * (s - m[gr]))
                np.add.at(n[a + i], y[flat], wt)
        return {k: v / np.maximum(n, 1e-9) for k, v in out.items()}, n, close

    sets = {"official": (tr.text, tr.model), "exam": (exam.text, exam.model), "stack": (stack.text, stack.model), "fresh": (fresh.text, fresh.model)}
    keep = {}
    for name, (t, m) in sets.items():
        V, n, close = vote(t.tolist())
        yy = m.map({l: i for i, l in enumerate(labels)}).to_numpy()
        present = sorted(set(yy))
        res = {}
        for k, v in V.items():
            z = v[:, present]
            res[k] = balanced_accuracy(np.array(labels)[yy], np.array(labels)[np.array(present)[z.argmax(1)]])
            inside = []
            for f in ("claude", "gemini", "gpt", "glm"):
                c = [i for i in present if labels[i].startswith(f)]
                w = np.isin(yy, c)
                if len(c) > 1:
                    inside.append((f, round(float((np.array(c)[v[np.ix_(w, c)].argmax(1)] == yy[w]).mean()), 3), round(1 / len(c), 3)))
            res[k + " inside families (accuracy, chance)"] = inside
        say(name, f"closest prompt {np.median(close):.2f} (median), prompts found {np.mean(close > 0):.3f};", res)
        keep[name] = (V, close, yy)
    np.savez_compressed(S + "/exp134_votes.npz", **{f"{s}__{k}": v for s, (V, _, _) in keep.items() for k, v in V.items()}, **{f"{s}__close": c for s, (_, c, _) in keep.items()})
    # added to the submissions' mix on the fresh rows
    import exp095_fresh_blend as B

    X_, names_, w0 = E.features(r)
    base = B.lsm(np.tensordot(w0, X_, 1))
    yy = r.y
    nll = lambda z: -B.lsm(z)[np.arange(len(yy)), yy].mean()
    present = sorted(set(yy))
    ba = lambda z: float(np.mean([(z[yy == c].argmax(1) == c).mean() for c in present]))
    V, _, close = keep["fresh"][0], None, keep["fresh"][1]
    assert r.labels == labels or list(r.labels) == labels
    say(f"mix alone: BA {ba(base):.4f}, NLL {nll(base):.4f}")
    for k, v in V.items():
        z = v / v.std()
        say(k, {b: (round(ba(base + b * z), 4), round(nll(base + b * z), 4)) for b in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8)})


if __name__ == "__main__":
    main()
