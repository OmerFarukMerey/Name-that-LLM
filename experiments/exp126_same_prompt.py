"""exp126: do two passages answer the same prompt, or two prompts on the same subject?

The hidden test has 1-3 passages per prompt and its prompts are likely to contain near twins (exp124, exp125), which the
pipeline's similarity cut merges. Pairs from the public pool: two models' answers to one prompt against answers of two models
to near-twin prompts (similarity 0.3 or more, build_near.py). Text features, LightGBM by prompt; then the official passages:
the answers of one prompt against those of the most similar other prompt.

    python experiments/exp126_same_prompt.py <scratchpad>
"""
import re
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "kaggle/bicluster")
S = sys.argv[1]
z = np.load(f"{S}/near_prompts.npz", allow_pickle=False)
names, idx, sim = z["keys"].astype(str), z["neighbours"], z["sim"]
p = pd.read_parquet(f"{S}/dl/oporstone/clean_pool_v1.parquet")
p = p[~p.source_dataset.str.startswith(("kirderf/", "coltondowning/")) & p.text.str.split().str.len().between(36, 280)].reset_index(drop=True)
from pool_keys import prompt_keys  # noqa: E402

key, _ = prompt_keys(p, {"adisak/name-that-llm-generated-passages-18-models": f"{S}/dl/adisak/name_that_llm_generated_passages.parquet",
                         "markbarney/ntl-matched-passages-five-models-1k": f"{S}/dl/adisak/passages.csv"}, lambda *a: None)
rows = pd.Series(np.arange(len(p))).groupby(key).indices
model = p.model.to_numpy()
rng = np.random.default_rng(0)
A, B, Y, G = [], [], [], []
for i in rng.permutation(len(names))[:26000]:
    r = rows.get(names[i])
    if r is None or len(set(model[r])) < 2:
        continue
    a = int(rng.choice(r))
    b = int(rng.choice([x for x in r if model[x] != model[a]]))
    near = [names[j] for j, s in zip(idx[i], sim[i]) if j >= 0 and s >= 0.3 and names[j] in rows]
    A.append(a), B.append(b), Y.append(1), G.append(i)
    if near:
        c = [x for x in rows[near[int(rng.integers(len(near)))]] if model[x] != model[a]]
        if c:
            A.append(a), B.append(int(rng.choice(c))), Y.append(0), G.append(i)
A, B, Y, G = map(np.array, (A, B, Y, G))
print(f"pool: {int(Y.sum())} same-prompt pairs, {int((1 - Y).sum())} near-twin pairs")
tr = pd.read_csv("data/raw/train.csv")
VEC = {"word": TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=3, max_df=0.05), "word12": TfidfVectorizer(sublinear_tf=True, stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.05),
       "char5": TfidfVectorizer(sublinear_tf=True, analyzer="char_wb", ngram_range=(5, 5), min_df=5, max_df=0.05, max_features=400000)}
fit_on = p.text.iloc[rng.choice(len(p), 120000, replace=False)]
for v in VEC.values():
    v.fit(fit_on)
FIRST = re.compile(r"\b(i|me|my|we|our|you|your)\b")


def style(t):
    w = re.findall(r"[A-Za-z']+", t)
    s = [x for x in re.split(r"[.!?]+", t) if x.strip()]
    low = t.lower()
    return [np.log(len(w)), np.log(len(w) / max(len(s), 1)), np.mean([len(x) for x in w]), len(re.findall(r"\d", t)) / len(w), t.count(",") / len(w), len(FIRST.findall(low)) / len(w),
            sum(low.count(x) for x in (" like a ", " as if ", "whisper", "ancient", "silent", "quiet", "beneath", "shimmer")) / len(w), t.count("?") / len(w), t.count("\n") > 0, t.count('"') / len(w)]


def features(ta, tb):
    out = {}
    for n, v in VEC.items():
        X, Z = v.transform(ta), v.transform(tb)
        out[n] = np.asarray(X.multiply(Z).sum(1)).ravel()
    caps = [[set(re.findall(r"(?<![.!?] )(?<!^)\b[A-Z][a-z]{2,}\b|\b\d{2,}\b", t)) for t in s] for s in (ta, tb)]
    out["names_shared"] = np.array([len(a & b) for a, b in zip(*caps)])
    out["names_jaccard"] = np.array([len(a & b) / max(len(a | b), 1) for a, b in zip(*caps)])
    sa, sb = np.array([style(t) for t in ta], float), np.array([style(t) for t in tb], float)
    for k in range(sa.shape[1]):
        out[f"s{k}"], out[f"m{k}"] = np.abs(sa[:, k] - sb[:, k]), (sa[:, k] + sb[:, k]) / 2
    return pd.DataFrame(out)


F = features(p.text.iloc[A].tolist(), p.text.iloc[B].tolist())
fold = G % 5
s = np.zeros(len(Y))
par = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)
for f in range(5):
    m = lgb.LGBMClassifier(**par).fit(F[fold != f], Y[fold != f])
    s[fold == f] = m.predict_proba(F[fold == f])[:, 1]
print("AUC same prompt against near twin:", {c: round(roc_auc_score(Y, F[c]), 3) for c in ("word", "word12", "char5", "names_jaccard")}, "| all features", round(roc_auc_score(Y, s), 3))
for t in (0.3, 0.5, 0.7, 0.85):
    print(f"  p > {t}: keeps {np.mean(s[Y == 1] > t):.3f} of the same-prompt pairs and {np.mean(s[Y == 0] > t):.3f} of the near twins")
b = F.word.to_numpy()
for t in (0.10, 0.16, 0.22, 0.30):
    print(f"  word similarity > {t}: {np.mean(b[Y == 1] > t):.3f} / {np.mean(b[Y == 0] > t):.3f}")
m = lgb.LGBMClassifier(**par).fit(F, Y)
print("importance:", dict(pd.Series(m.feature_importances_, F.columns).sort_values(ascending=False).head(8)))
# official passages
X = VEC["word"].transform(tr.text)
g = pd.factorize(tr.prompt_id)[0]
W = np.asarray((X @ X.T).todense())
M = np.array([[W[np.ix_(g == i, g == j)].mean() for j in range(150)] for i in range(150)])
np.fill_diagonal(M, 0)
ia, ib = [], []
for i in range(len(tr)):
    c = np.flatnonzero((g == g[i]) & (tr.model != tr.model[i]))
    ia.append(i), ib.append(int(rng.choice(c)))
ps = m.predict_proba(features(tr.text.iloc[ia].tolist(), tr.text.iloc[ib].tolist()))[:, 1]
print(f"\nofficial: same-prompt pairs scored above 0.3 / 0.5 / 0.7: {[round(float((ps > t).mean()), 3) for t in (0.3, 0.5, 0.7)]}")
o = np.dstack(np.unravel_index(np.argsort(-M, axis=None), M.shape))[0][::2][:6]
for i, j in o:
    a, c = np.flatnonzero(g == i), np.flatnonzero(g == j)
    P = [(x, y) for x in a for y in c]
    q = m.predict_proba(features(tr.text.iloc[[x for x, _ in P]].tolist(), tr.text.iloc[[y for _, y in P]].tolist()))[:, 1]
    print(f"  close prompts ({M[i, j]:.3f}) {tr.text[a[0]][:60]!r} / {tr.text[c[0]][:60]!r}: scored above 0.3 / 0.5 / 0.7: {[round(float((q > t).mean()), 3) for t in (0.3, 0.5, 0.7)]}")
