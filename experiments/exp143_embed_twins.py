"""exp143: a passage's twins found by a sentence-embedding model (kaggle/bicluster/build_embed.py) instead of shared content words.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp143_embed_twins.py <scratch dir> <folder of ntl-embed-pool's output> [passages]
Pool passages, their own prompt and source left out; for every way to find the closest prompts the choice inside the true author's family
by exp140's per-passage classifiers (nothing is fitted, so the comparison is about the prompts found). Then the same votes for the judged
sets on top of the ensemble.
"""
import hashlib
import sys

import numpy as np
import pandas as pd

import exp140_local_ridge as R
import twins
import twins_fit as T

S, folder = sys.argv[1:3]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
x = twins.Index.load(S + "/localindex")
p = pd.read_parquet(S + "/localindex/passages.parquet")
fam = twins.families(x.labels)
h = np.load(folder + "/hash_index.npy")
order = np.argsort(h)
mine = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in p.text], np.uint64)
at = order[np.minimum(np.searchsorted(h[order], mine), len(h) - 1)]
known = h[at] == mine
E = np.load(folder + "/emb_index.npy", mmap_mode="r")[at].astype(np.float32)
E[~known] = 0
R.say(f"embeddings for {known.mean():.4f} of the local index's passages")
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
C = np.zeros((len(x.members), E.shape[1]), np.float32)
np.add.at(C, x.group, E)
mean = C.sum(0) / known.sum()
C, Q0 = unit(C), unit(C / np.maximum(np.bincount(x.group), 1)[:, None] - mean)             # as they are, and with the average passage taken out
three = np.isin(x.group, np.flatnonzero(pd.Series(x.label).groupby(x.group).nunique() >= 3)) & known
own = np.random.default_rng(7).choice(np.flatnonzero(three), n, replace=False)
y, texts = x.label[own].astype(int), p.text.iloc[own]
off, w = T.shut(fam)[y], T.balance(y)
WORDS = x.centres.T.tocsr()


def finder(kind, vec, text, best=400):
    """near(a, b) for twins.Index.pairs: the closest prompts by `kind`; closeness between 0 and 1."""
    X = x.topic.transform(pd.Series(list(text)).astype(str)) if kind in ("words", "both") else None

    def near(a, b):
        s = None
        if kind != "words":
            s = (vec[a:b] @ C.T) if kind == "meaning" else (unit(vec[a:b] - mean) @ Q0.T)
        if X is not None:
            t = np.asarray((X[a:b] @ WORDS).todense(), np.float32)
            s = t if s is None else (np.maximum(s, 0) + t) / 2
        out = []
        for r in s:
            i = np.argpartition(-r, best)[:best]
            d = r[i]
            if kind == "meaning":                                   # raw similarities crowd between 0.3 and 0.8
                d = np.clip((d - 0.3) / 0.7, 0, 1)
            out.append((i, d))
        return out

    return near


def judge(name, Z):
    z = sum(Z[:, v, 0] / Z[:, v, 0].std() for v in range(Z.shape[1]))
    ts = np.geomspace(0.05, 60, 60) / (T.inside(z, fam).std() + 1e-12)
    print(f"   {name:58s} NLL {min(T.nll(z * t, y, fam) for t in ts):.4f}  accuracy {np.average((T.inside(z, fam) + off).argmax(1) == y, weights=w):.4f}", flush=True)


keep = x.mat
print("chance inside the family: NLL", round(T.nll(np.zeros((n, 18)), y, fam), 4))
found = {}
for kind in ("words", "meaning", "meaning, centred", "both"):
    x.mat = {}
    P = x.pairs(texts, top=120, least=0.03, home=x.group[own], source=x.source[own], near=finder(kind, E[own], texts))
    x.mat = keep
    found[kind] = P
    first = pd.DataFrame(dict(q=P["q"], rank=P["rank"], g=x.group[P["row"]])).drop_duplicates(["q", "rank"])
    R.say(kind, "| closeness of the first prompt, median", round(float(np.median(P["close"][P["rank"] == 0])), 3), "| answers per passage", len(P["q"]) // n)
    for top, power in ((20, 1.0), (60, 1.0), (60, 3.0), (120, 1.0), (120, 3.0)):
        judge(f"{kind}: {top} prompts, closeness^{power:g}", R.scores(x, texts, P, top, power, (0.03,)))
a, b = ({(q, g) for q, g in zip(P["q"][P["rank"] < 10], x.group[P["row"][P["rank"] < 10]])} for P in (found["words"], found["meaning, centred"]))
print(f"of the ten closest prompts by words and by meaning {len(a & b) / len(a):.2f} are the same")
ids = np.random.default_rng(1).choice(n, 6, replace=False)
for i in ids:                                                        # what the first hits look like
    print("\npassage:", " ".join(texts.iloc[i].split()[:28]))
    for kind in ("words", "meaning, centred"):
        P = found[kind]
        j = np.flatnonzero((P["q"] == i) & (P["rank"] == 0))
        if len(j):
            print(f"   {kind:18s} {P['close'][j[0]]:.2f}", " ".join(p.text.iloc[P["row"][j[0]]].split()[:24]))
