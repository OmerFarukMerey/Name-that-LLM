"""exp119: can the wording of two answers to one prompt tell whether one model wrote both?

Pairs of passages with the same canonical prompt from oporstone/ntl-clean-pool-v1: two answers of one model (from different
sources or runs) against answers of two models. Features: overlap of words, word pairs and characters, the openings, lengths,
punctuation. Logistic regression / LightGBM by prompt fold; the prior of the hidden test is 1/18 (exp113).

    python experiments/exp119_pair_overlap.py <scratchpad/dl>
"""
import re
import sys
from collections import Counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score

p = pd.read_parquet(f"{sys.argv[1]}/oporstone/clean_pool_v1.parquet")
p = p[(p.prompt_canon.fillna("") != "") & p.text.str.split().str.len().between(36, 280)].reset_index(drop=True)
norm = p.text.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
p = p[~norm.duplicated()].reset_index(drop=True)
rng = np.random.default_rng(0)
same, diff = [], []
model = p.model.to_numpy()
src = p.source_dataset.to_numpy()
for _, idx in p.groupby("prompt_canon").indices.items():
    cells = {}
    for i in rng.permutation(idx):
        cells.setdefault(model[i], []).append(int(i))
    two = [m for m, v in cells.items() if len(v) >= 2]
    if not two or len(cells) < 3:
        continue
    for m in two[:6]:
        a, b = cells[m][:2]
        same.append((a, b))
        o = str(rng.choice([k for k in cells if k != m]))
        diff.append((a, int(rng.choice(cells[o]))))
        o = str(rng.choice([k for k in cells if k != m]))
        diff.append((b, int(rng.choice(cells[o]))))
print(f"{len(same)} pairs of one model, {len(diff)} of two models, {len(set(p.prompt_canon.iloc[[a for a, _ in same]]))} prompts; "
      f"same-model pairs from one source {np.mean([src[a] == src[b] for a, b in same]):.2f}, two-model pairs from one source {np.mean([src[a] == src[b] for a, b in diff]):.2f}")
P = np.array(same + diff)
y = np.r_[np.ones(len(same)), np.zeros(len(diff))]
used, inv = np.unique(P, return_inverse=True)
Q = inv.reshape(P.shape)
T = p.text.iloc[used].tolist()
words = [re.findall(r"[a-z']+", t.lower()) for t in T]
F = {}
for name, kw in {"word": dict(sublinear_tf=True, stop_words="english"), "word12": dict(ngram_range=(1, 2), sublinear_tf=True), "word3": dict(ngram_range=(3, 3), binary=True, use_idf=False),
                 "char4": dict(analyzer="char_wb", ngram_range=(4, 4), sublinear_tf=True), "function": dict(vocabulary=sorted(set("the of and to a in is it that as for with not but by from its into this at on or an be are which where when than their they we you more only what if so yet".split())), use_idf=False)}.items():
    X = TfidfVectorizer(**kw).fit_transform(T)
    F[name] = np.asarray(X[Q[:, 0]].multiply(X[Q[:, 1]]).sum(1)).ravel()
n = np.array([len(w) for w in words])
F["len_ratio"] = np.abs(np.log(n[Q[:, 0]] / n[Q[:, 1]]))
open_ = lambda k: np.array([sum(a == b for a, b in zip(words[i][:k], words[j][:k])) for i, j in Q])
F["open3"], F["open8"] = open_(3), open_(8)
F["first_shared"] = np.array([len(set(words[i][:12]) & set(words[j][:12])) for i, j in Q])
punct = np.array([[t.count(c) / max(len(t), 1) * 100 for c in (",", ";", ":", "—", "-", "(", '"', "’", "?", ".")] for t in T])
F["punct"] = np.abs(punct[Q[:, 0]] - punct[Q[:, 1]]).sum(1)
sent = np.array([np.mean([len(s.split()) for s in re.split(r"[.!?]+", t) if s.strip()]) for t in T])
F["sentence"] = np.abs(np.log(sent[Q[:, 0]] / sent[Q[:, 1]]))
F = pd.DataFrame(F)
F["prompt"] = p.prompt_canon.iloc[P[:, 0]].to_numpy()
print("\nAUC of each feature alone:", {c: round(max(roc_auc_score(y, F[c]), 1 - roc_auc_score(y, F[c])), 3) for c in F.columns if c != "prompt"})
u = F.prompt.unique()
fold = F.prompt.map(dict(zip(np.random.default_rng(1).permutation(u), np.arange(len(u)) % 5))).to_numpy()
X = F.drop(columns="prompt")
s = np.zeros(len(y))
for f in range(5):
    a, b = fold != f, fold == f
    s[b] = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0,
                              verbose=-1).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
print(f"all features: AUC {roc_auc_score(y, s):.3f}")
lr = np.log(s / (1 - s)) - np.log(y.mean() / (1 - y.mean()))
post = 1 / (1 + 17 * np.exp(-lr))
w = np.where(y == 1, 1 / 18 / max((y == 1).sum(), 1), 17 / 18 / max((y == 0).sum(), 1))
print("at the prior of 1/18: average precision", round(average_precision_score(y, s, sample_weight=w), 3), "| recall and precision at thresholds of the posterior:",
      {t: (round(float(np.mean(post[y == 1] > t)), 3), round(float(w[(post > t) & (y == 1)].sum() / max(w[post > t].sum(), 1e-12)), 3)) for t in (0.1, 0.2, 0.35, 0.5, 0.7)})
fam = lambda m: m.split("-")[0]
sib = np.array([fam(model[a]) == fam(model[b]) for a, b in P])
print("AUC against siblings only", round(roc_auc_score(y[(y == 1) | sib], s[(y == 1) | sib]), 3), "against other families", round(roc_auc_score(y[(y == 1) | ~sib], s[(y == 1) | ~sib]), 3))
one = np.array([src[a] == src[b] for a, b in P])
print("same-model pairs of one source against two-model pairs of one source: n", int(((y == 1) & one).sum()), int(((y == 0) & one).sum()), "AUC", round(roc_auc_score(y[one], s[one]), 3) if len(set(y[one])) == 2 else "-")
m1 = model[P[:, 0]]
print("AUC by model:", {m: round(roc_auc_score(y[m1 == m], s[m1 == m]), 2) for m in sorted(set(m1)) if len(set(y[m1 == m])) == 2 and (y[m1 == m] == 1).sum() > 50})
