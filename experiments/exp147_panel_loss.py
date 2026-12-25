"""exp147: should a passage be compared only with the models that answered its prompt too?

Most prompts of the public pool were answered by some of the 18 models (GPT-only sources, Claude-only sources, ...), so a softmax over
all 18 also learns which subjects belong to which models; hidden prompts have no such ties. Panel loss: the softmax of a passage runs
over the models with an answer to its prompt (a conditional logit; the subject cancels out). Mixed: a share of each.

Multinomial logistic regression on word and character n-grams, whole prompts drawn from the pool (without the judged sets' authors),
judged on the official, stack and exam passages.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp147_panel_loss.py <scratch dir> <prompts> <seed> [penalties] [panel shares]
"""
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer

import exp134_topic_twins as G
from ntl.metrics import balanced_accuracy

S, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
exam = pd.read_parquet(S + "/dl/vault/validation_vault_2700.parquet")
stack = pd.read_parquet(S + "/extraout/stack_rows.parquet")
labels = sorted(tr.model.unique())
ix = {l: i for i, l in enumerate(labels)}
pool = pd.read_parquet(S + "/dl/oporstone/clean_pool_v1.parquet")
pool = pool[~pool.source_dataset.str.startswith(("kirderf/", "coltondowning/")) & pool.model.isin(labels) & pool.text.str.split().str.len().between(36, 280)].reset_index(drop=True)
key, single = G.groups_of(pool, S)
more = pd.read_parquet(S + "/extraout/extra_pool.parquet")
more = more[more.model.isin(labels)]
pool = pd.concat([pool[["text", "model", "source_dataset"]], more[["text", "model", "source_dataset"]]], ignore_index=True)
key, single = np.concatenate([key, more.prompt_key.to_numpy().astype(str)]), np.concatenate([single, np.zeros(len(more), bool)])
held = set(map(norm, pd.concat([tr.text, exam.text, stack.text, stack.text_raw])))
ok = ~single & ~pool.text.map(norm).isin(held).to_numpy()
pool, key = pool[ok].reset_index(drop=True), key[ok]
code, names = pd.factorize(key)
y_all = pool.model.map(ix).to_numpy()
panel = np.zeros((len(names), 18), bool)
panel[code, y_all] = True
k = panel.sum(1)
fam = np.array([l.split("-")[0] for l in labels])
vendors = np.stack([panel[:, fam == f].any(1) for f in sorted(set(fam))], 1).sum(1)
say(len(pool), "passages,", len(names), "prompts; models per prompt", np.quantile(k, [.1, .25, .5, .75, .9]).tolist(), "| passages in prompts of one vendor", round(float((vendors[code] == 1).mean()), 3), "of one model", round(float((k[code] == 1).mean()), 3),
    "| of all 18", round(float((k[code] == 18).mean()), 3))
rng = np.random.default_rng(seed)
pick = np.flatnonzero(np.isin(code, rng.permutation(len(names))[:N]))
d, c, y = pool.iloc[pick], code[pick], y_all[pick]
V = [TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5, max_features=200000, sublinear_tf=True, dtype=np.float32),
     TfidfVectorizer(ngram_range=(1, 2), min_df=4, max_features=100000, sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b\w+\b|[^\w\s]")]
X = sparse.hstack([v.fit_transform(d.text) for v in V], format="csr").astype(np.float64)
XT = X.T.tocsr()
sets = {n: (sparse.hstack([v.transform(t.text) for v in V], format="csr").astype(np.float64), t.model.map(ix).to_numpy()) for n, t in (("official", tr), ("stack", stack), ("exam", exam))}
u = (len(y) / 18 / np.maximum(np.bincount(y, minlength=18), 1))[y]
off = np.where(panel[c], 0.0, -1e9)
F, n = X.shape[1], np.arange(len(y))
say(X.shape, "nnz", X.nnz, "| per class", np.bincount(y, minlength=18).min(), np.bincount(y, minlength=18).max())


def lsm(z):
    return z - np.logaddexp.reduce(z, 1, keepdims=True)


def train(share, C, rounds=80):
    """share of the panel loss; C: inverse penalty per passage."""
    def f(t):
        W, b = t[: F * 18].reshape(F, 18), t[F * 18:]
        Z = X @ W + b
        D, L = np.zeros_like(Z), 0.0
        for w, o in ((1 - share, 0.0), (share, off)):
            if w > 0:
                lp = lsm(Z + o)
                P = np.exp(lp)
                P[n, y] -= 1
                D += w * P
                L -= w * (u * lp[n, y]).sum()
        D *= u[:, None]
        return L / len(y) + (W ** 2).sum() / (2 * C * len(y)), np.r_[((XT @ D) / len(y) + W / (C * len(y))).ravel(), D.sum(0) / len(y)]

    return minimize(f, np.zeros(F * 18 + 18), jac=True, method="L-BFGS-B", options=dict(maxiter=rounds, maxcor=8)).x


for C in [float(v) for v in (sys.argv[4] if len(sys.argv) > 4 else "3,10").split(",")]:
    for share in [float(v) for v in (sys.argv[5] if len(sys.argv) > 5 else "0,0.5,1").split(",")]:
        t = train(share, C)
        W, b = t[: F * 18].reshape(F, 18), t[F * 18:]
        out = []
        for s, (Q, q) in sets.items():
            Z = Q @ W + b
            p = Z.argmax(1)
            inner = np.where(fam[q][:, None] == fam[None, :], 0.0, -1e9)
            sib = np.isin(fam[q], ["claude", "gemini", "gpt", "glm"])
            a = pd.Series((Z + inner).argmax(1) == q)[sib].groupby(q[sib]).mean().mean()
            out.append(f"{s} {balanced_accuracy(q, p):.4f} (vendor {np.mean(fam[p] == fam[q]):.3f}, inside {a:.4f})")
        say(f"C {C:g} panel share {share:.1f}: " + " | ".join(out))
