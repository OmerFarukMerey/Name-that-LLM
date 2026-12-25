"""Topic twins (exp134): labelled answers of the public pool to prompts on a passage's subject, as a vote for its author.

For a passage the closest pool prompts are found by content words. Inside each of them every answer gets a similarity to the passage in
several views (words, phrases, characters, opening, closing, masked style, shape, length) minus the prompt's mean, so that the subject
drops out; per model these are averaged with the prompts' closeness as weight. A small model fitted on pool passages (their own prompt
and their own source left out) turns the votes into one log-odds per model, which is added to the ensemble's log-probabilities.

    index = Index.build(pool)  /  index.save(folder)  /  Index.load(folder)
    P = index.pairs(texts)                       similarities of passages to the answers of their closest prompts
    F, names = features(P, len(texts), index.labels)      [passages, 18, features]
"""
import json
import os
import re

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer

FUNCTION = set("the a an and or but if as of in on to for by with from is are was were be been being it its this that these those which who whom whose what how why when where "
               "not no nor can could would should may might must will shall do does did have has had having we you they i he she me him them us their our your my his her than then so yet "
               "however therefore thus also rather more most very such only even while although because though since until before after during through between among into onto over under "
               "above below about against within without across along around behind beyond near toward towards upon off out up down again once here there all any both each few many much "
               "other another some same own too just still already never always often sometimes every either neither one two first last".split())
WORD = r"(?u)\b\w+\b|[^\w\s]"
CLASSES = 18


def mask(t):
    """Function words and punctuation stay, any other word becomes its length and capital."""
    def f(m):
        w = m.group()
        l = w.lower()
        return l if l in FUNCTION else ("X" if w[0].isupper() else "x") * min(len(w), 9)
    return re.sub(r"[A-Za-z]+", f, str(t))


def shape(texts):
    """Twenty numbers on length, sentences, punctuation and person."""
    out = []
    for t in texts:
        t = str(t)
        w = t.split()
        s = [x for x in re.split(r"(?<=[.!?])\s+", t) if x]
        n = max(len(w), 1)
        out.append([np.log(n), len(s), n / max(len(s), 1), np.std([len(x.split()) for x in s]) if len(s) > 1 else 0.0, t.count(",") / n, t.count("—") / n, t.count("–") / n,
                    t.count(";") / n, t.count(":") / n, t.count("(") / n, (t.count('"') + t.count("“")) / n, t.count("\n"), sum(c.isdigit() for c in t) / n,
                    t.count("?") / n, t.count("!") / n, len(re.findall(r"\b(?:I|my|me)\b", t)) / n, len(re.findall(r"\b(?:you|your)\b", t, re.I)) / n,
                    len(re.findall(r"\b(?:we|our)\b", t, re.I)) / n, np.mean([len(x) for x in w]) if w else 0.0, t.count("-") / n])
    return np.array(out, np.float32)


same = lambda t: str(t)
head = lambda t: " ".join(str(t).split()[:12])
tail = lambda t: " ".join(str(t).split()[-12:])
VIEWS = {
    "words1": (same, dict(ngram_range=(1, 1), min_df=3, max_features=400000, token_pattern=WORD)),
    "words13": (same, dict(ngram_range=(1, 3), min_df=3, max_features=1500000, token_pattern=WORD)),
    "phrases23": (same, dict(hashed=True, ngram_range=(2, 3), n_features=2**22, token_pattern=WORD)),
    "chars35": (same, dict(analyzer="char_wb", ngram_range=(3, 5), min_df=10, max_features=400000)),
    "opening": (head, dict(ngram_range=(1, 3), min_df=2, max_features=600000, token_pattern=WORD)),
    "closing": (tail, dict(ngram_range=(1, 3), min_df=2, max_features=600000, token_pattern=WORD)),
    "style": (mask, dict(analyzer="char", ngram_range=(2, 4), min_df=20, max_features=100000)),
    "syntax": (mask, dict(ngram_range=(1, 3), min_df=20, max_features=300000, token_pattern=r"\S+")),
}


class Hashed:
    """TF-IDF over hashed phrases (a vocabulary of all two- and three-word phrases would not fit)."""

    def __init__(self, **args):
        self.v, self.w = HashingVectorizer(alternate_sign=False, norm=None, dtype=np.float32, **args), TfidfTransformer(sublinear_tf=True)

    def fit_transform(self, t):
        return self.w.fit_transform(self.v.transform(t)).tocsr().astype(np.float32)

    def transform(self, t):
        return self.w.transform(self.v.transform(t)).tocsr().astype(np.float32)


def vectorizer(args):
    args = dict(args)
    return Hashed(**args) if args.pop("hashed", False) else TfidfVectorizer(sublinear_tf=True, dtype=np.float32, **args)


class Index:
    @classmethod
    def build(cls, pool, labels, views=tuple(VIEWS), log=print):
        """pool: text, model, source, key (the prompt); only prompts answered by three or more models belong in it."""
        x = cls()
        x.labels = list(labels)
        ix = {l: i for i, l in enumerate(x.labels)}
        x.label = pool.model.map(ix).to_numpy().astype(np.int16)
        x.source, x.sources = pd.factorize(pool.source)
        x.group, x.names = pd.factorize(pool.key)
        x.words = pool.text.str.split().str.len().to_numpy().astype(np.float32)
        x.topic = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=3, max_df=0.03, max_features=250000, dtype=np.float32)
        A = x.topic.fit_transform(pool.text)
        n = len(pool)
        M = sparse.csr_matrix((np.ones(n, np.float32), (x.group, np.arange(n))), shape=(len(x.names), n))
        C = sparse.diags(1 / np.asarray(M.sum(1)).ravel().astype(np.float32)) @ M @ A
        x.centres = (sparse.diags(1 / np.maximum(np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()), 1e-9).astype(np.float32)) @ C).tocsr().astype(np.float32)
        z = shape(pool.text)
        x.mu, x.sd = z.mean(0), z.std(0) + 1e-6
        x.shape = np.clip((z - x.mu) / x.sd, -4, 4).astype(np.float32)
        log("topics ready:", n, "passages,", len(x.names), "prompts")
        x.vec, x.mat = {}, {}
        for v in views:
            f, args = VIEWS[v]
            x.vec[v] = vectorizer(args)
            x.mat[v] = x.vec[v].fit_transform(pool.text.map(f)).tocsr()
            log(v, x.mat[v].shape, x.mat[v].nnz)
        x._where()
        return x

    def _where(self):
        self.members = pd.Series(np.arange(len(self.group))).groupby(self.group).indices

    def save(self, folder):
        import joblib

        os.makedirs(folder, exist_ok=True)
        np.savez(folder + "/meta.npz", label=self.label, source=self.source, sources=np.array(self.sources, dtype="U"), group=self.group, words=self.words, mu=self.mu, sd=self.sd, shape=self.shape)
        json.dump(dict(labels=self.labels, views=list(self.mat)), open(folder + "/index.json", "w"))
        joblib.dump(dict(topic=self.topic, vec=self.vec), folder + "/vectorizers.joblib")
        sparse.save_npz(folder + "/centres.npz", self.centres, compressed=False)
        for v, m in self.mat.items():
            sparse.save_npz(f"{folder}/view_{v}.npz", m, compressed=False)

    @classmethod
    def load(cls, folder, views=None):
        """views: only these similarity views ((): the topics alone, enough to look prompts up)."""
        import joblib

        x = cls()
        z = np.load(folder + "/meta.npz", allow_pickle=False)
        x.label, x.source, x.sources, x.group, x.words, x.mu, x.sd, x.shape = (z[k] for k in ("label", "source", "sources", "group", "words", "mu", "sd", "shape"))
        j = json.load(open(folder + "/index.json"))
        d = joblib.load(folder + "/vectorizers.joblib")              # written by our own kernel
        x.labels, x.topic, x.vec = j["labels"], d["topic"], d["vec"]
        x.centres = sparse.load_npz(folder + "/centres.npz").tocsr()
        x.mat = {v: sparse.load_npz(f"{folder}/view_{v}.npz").tocsr() for v in j["views"] if views is None or v in views}
        x._where()
        return x

    def pairs(self, texts, top=60, least=0.08, home=None, source=None, log=lambda *a: None, near=None):
        """home / source: per passage the pool prompt and the source it may not look at (for passages of the pool itself).
        near: a function (first passage, last) -> per passage (prompts, closeness), in place of the shared content words (exp143)."""
        texts = pd.Series(list(texts)).astype(str)
        X = self.topic.transform(texts) if near is None else None
        T = self.centres.T.tocsr() if near is None else None
        q, row, rank, close = [], [], [], []
        for a in range(0, len(texts), 500):
            sim = (X[a:a + 500] @ T).tocsr() if near is None else near(a, min(a + 500, len(texts)))
            for i in range(sim.shape[0] if near is None else len(sim)):
                if near is None:
                    r = sim.getrow(i)
                    c, d = r.indices, r.data
                else:
                    c, d = sim[i]
                if home is not None:
                    keep = c != home[a + i]
                    c, d = c[keep], d[keep]
                o = np.argsort(-d, kind="stable")[: top + (20 if source is not None else 0)]
                n = 0
                for j in o:
                    if d[j] < least or n >= top:
                        break
                    m = self.members[c[j]]
                    if source is not None:
                        m = m[self.source[m] != source[a + i]]
                    if len(np.unique(self.label[m])) < 2:
                        continue
                    q.append(np.full(len(m), a + i)), row.append(m), rank.append(np.full(len(m), n)), close.append(np.full(len(m), d[j], np.float32))
                    n += 1
        if not q:
            raise ValueError("no passage found a prompt")
        P = dict(q=np.concatenate(q), row=np.concatenate(row), rank=np.concatenate(rank), close=np.concatenate(close).astype(np.float32))
        P["label"] = self.label[P["row"]].astype(np.int64)
        log("pairs", len(P["q"]))
        S = {}
        for v, F in self.mat.items():
            G = self.vec[v].transform(texts.map(VIEWS[v][0])).tocsr()
            s = np.zeros(len(P["q"]), np.float32)
            for a in range(0, len(s), 200000):
                b = slice(a, a + 200000)
                s[b] = np.asarray(F[P["row"][b]].multiply(G[P["q"][b]]).sum(1)).ravel()
            S[v] = s
            log(v)
        z = np.clip((shape(texts) - self.mu) / self.sd, -4, 4).astype(np.float32)
        s = np.zeros(len(P["q"]), np.float32)
        for a in range(0, len(s), 500000):
            b = slice(a, a + 500000)
            s[b] = -((self.shape[P["row"][b]] - z[P["q"][b]]) ** 2).mean(1)
        S["shape"] = s
        S["length"] = -np.abs(np.log(self.words[P["row"]]) - np.log(texts.str.split().str.len().to_numpy().astype(np.float32)[P["q"]]))
        P["views"] = S
        return P


# votes: (prompts used, power of the closeness, shrinkage, in units of the prompt's spread, compared with whom)
SETTINGS = {"all": (60, 3.0, 0.1, False, "prompt"), "near": (10, 1.0, 0.3, True, "prompt"), "mid": (25, 2.0, 0.2, False, "prompt"),
            "all_family": (60, 3.0, 0.1, False, "family"), "near_family": (10, 1.0, 0.3, True, "family"), "three": (3, 1.0, 0.2, False, "prompt")}


def families(labels):
    """The family of every label; Kimi and Qwen, alone in theirs, join GLM, their usual confusion."""
    f = [l.split("-")[0] for l in labels]
    f = ["glm" if x in ("kimi", "qwen3.8") else x for x in f]
    u = sorted(set(f))
    return np.array([u.index(x) for x in f])


def features(P, n, labels, settings=SETTINGS):
    """[n, 18, features]: one vote per view and setting; "family": the similarity against the mean of the author's siblings in that prompt."""
    fam = families(labels)
    top, k_f = int(P["rank"].max()) + 1, int(fam.max()) + 1
    prompt, cell = P["q"].astype(np.int64) * top + P["rank"], P["q"].astype(np.int64) * CLASSES + P["label"]
    sib = prompt * k_f + fam[P["label"]]
    out, names = [], []
    for name, (t, power, shrink, scaled, against) in settings.items():
        on = np.flatnonzero(P["rank"] < t)
        k, m = (sib[on], n * top * k_f) if against == "family" else (prompt[on], n * top)
        c, w = cell[on], P["close"][on].astype(np.float64) ** power
        size = np.maximum(np.bincount(k, minlength=m), 1)
        if against == "family":                              # an only child says nothing about its siblings
            w = w * (size[k] > 1)
        found = np.bincount(c, w, minlength=n * CLASSES).reshape(n, CLASSES)
        for v, s in P["views"].items():
            s = s[on].astype(np.float64)
            d = s - (np.bincount(k, s, minlength=m) / size)[k]
            if scaled:
                sd = np.sqrt(np.bincount(k, d * d, minlength=m) / size)
                d = d / np.maximum(sd[k], 1e-3)
            out.append(np.bincount(c, w * d, minlength=n * CLASSES).reshape(n, CLASSES) / (found + shrink)), names.append(f"{v}/{name}")
        out.append(np.log1p(10 * found)), names.append(f"found/{name}")
    best = np.zeros(n)
    np.maximum.at(best, P["q"], P["close"])
    out.append(np.repeat(best[:, None], CLASSES, 1)), names.append("closest")
    return np.stack(out, 2), names


def centred(z):
    return z - z.mean(1, keepdims=True)


def combine(linear, trees, family, labels):
    """exp134i: the choice inside a family mostly from the trees that were fitted on it, the choice between vendors from the 18-way models."""
    fam = families(labels)
    out = np.zeros_like(trees)
    a, b, c = centred((centred(linear) + centred(trees)) / 2), centred(trees), centred(family)
    for k in np.unique(fam):
        i = fam == k
        out[:, i] = a[:, i].mean(1, keepdims=True) + (2 * (c[:, i] - c[:, i].mean(1, keepdims=True)) + b[:, i] - b[:, i].mean(1, keepdims=True)) / 3
    return out
