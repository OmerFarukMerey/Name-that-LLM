"""exp133: which pool passages teach the most about official ones? (for the TPU trainer's sampling weights)

The trainer (exp106) weights a pool passage by its class and by its source's fidelity for that label. Shilbii's 27B reader gained
0.024 on an official fold from one more stage on the most official-looking passages, and matched draws helped our n-gram members
(exp046, exp049). Here a domain classifier (official against pool, topic words masked, labels in the same proportions) gives every
pool passage a log-odds of being official; draws that favour high values are compared with uniform and fidelity draws by a linear
authorship classifier trained on pool passages only.

Honest official test: the official prompts are split in two halves, the domain classifier sees one half, the test is on the other;
pool passages on the topic of any official passage are left out of every draw. Other tests: exam (jamesweatherhead, evaluation only),
fresh (kirderf, 12 classes), stack (jessieyang22, 18 classes).

    PYTHONPATH=src:kaggle/bicluster python experiments/exp133_official_style.py <scratch dir> [seeds]
"""
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC

from ntl.metrics import balanced_accuracy

T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
FUNCTION = set("the a an and or but if as of in on to for by with from is are was were be been being it its this that these those which who whom whose what how why when where "
               "not no nor can could would should may might must will shall do does did have has had having we you they i he she me him them us their our your my his her than then so yet "
               "however therefore thus also rather more most very such only even while although because though since until before after during through between among into onto over under "
               "above below about against within without across along around behind beyond near toward towards upon off out up down again once here there all any both each few many much "
               "other another some same own too just still already never always often sometimes every either neither one two first last".split())


def mask(t):
    """Function words and punctuation stay, any other word becomes its length and capital."""
    def f(m):
        w = m.group()
        l = w.lower()
        return l if l in FUNCTION else ("X" if w[0].isupper() else "x") * min(len(w), 9)
    return re.sub(r"[A-Za-z]+", f, str(t))


def numbers(texts):
    out = []
    for t in texts:
        w = t.split()
        s = [x for x in re.split(r"(?<=[.!?])\s+", t) if x]
        n = max(len(w), 1)
        out.append([np.log(n), np.log(n) ** 2, len(s), n / max(len(s), 1), np.std([len(x.split()) for x in s]) if len(s) > 1 else 0.0, t.count(",") / n, t.count("—") / n,
                    t.count(";") / n, t.count(":") / n, t.count("(") / n, t.count('"') / n + t.count("“") / n, t.count("\n"), sum(c.isdigit() for c in t) / n,
                    t.count("?") / n, t.count("!") / n, len(re.findall(r"\b(?:I|my|me)\b", t)) / n, len(re.findall(r"\b(?:you|your)\b", t, re.I)) / n, len(re.findall(r"\b(?:we|our)\b", t, re.I)) / n,
                    np.mean([len(x) for x in w]) if w else 0.0, float(t.rstrip()[-1:] in ".!?\"”’)")])
    return np.array(out)


class Domain:
    """log P(official) / P(pool) from masked text; label proportions of the two sides are the same in the fit."""

    def fit(self, off, pool, seed):
        rng = np.random.default_rng(seed)
        # the pool side: 20 passages per official one, label by label
        take = np.concatenate([rng.choice(np.flatnonzero(pool.model.to_numpy() == l), 20 * n, replace=False) for l, n in off.model.value_counts().items()])
        p = pool.iloc[take]
        self.v = [TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=20, max_features=60000, sublinear_tf=True, dtype=np.float32),
                  TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3), min_df=20, max_features=60000, sublinear_tf=True, dtype=np.float32)]
        texts = pd.concat([off.masked, p.masked])
        A = [v.fit_transform(texts) for v in self.v]
        Z = np.concatenate([off.num.to_list(), p.num.to_list()]).reshape(len(texts), -1)
        self.m, self.s = Z.mean(0), Z.std(0) + 1e-6
        X = sparse.hstack(A + [sparse.csr_matrix(np.clip((Z - self.m) / self.s, -4, 4) * 0.3)], format="csr")
        y = np.r_[np.ones(len(off)), np.zeros(len(p))]
        self.c = LogisticRegression(C=0.5, max_iter=300, class_weight="balanced").fit(X, y)
        return self

    def __call__(self, d):
        out = []
        for i in range(0, len(d), 50000):
            q = d.iloc[i:i + 50000]
            Z = np.stack(q.num.to_list())
            X = sparse.hstack([v.transform(q.masked) for v in self.v] + [sparse.csr_matrix(np.clip((Z - self.m) / self.s, -4, 4) * 0.3)], format="csr")
            out.append(self.c.decision_function(X))
        return np.concatenate(out)


def prepare(d):
    d = d.reset_index(drop=True).copy()
    d["masked"] = [mask(t) for t in d.text]
    d["num"] = list(numbers(d.text.tolist()))
    return d


def main():
    S = sys.argv[1]
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
    tr = pd.read_csv("data/raw/train.csv", dtype={"id": str})
    exam = pd.read_parquet(S + "/dl/vault/validation_vault_2700.parquet")
    fresh = pd.read_csv(S + "/fe_s3/fresh_truth.csv", dtype={"id": str})
    if "text" not in fresh:
        g = pd.read_csv(S + "/dl/kgen/ntl_kgen_all.csv", low_memory=False)
        fresh = fresh.merge(g[g.passed_filter].drop_duplicates(["prompt_id", "model"])[["prompt_id", "model", "text"]], on=["prompt_id", "model"], how="inner")
    stack = pd.read_parquet(S + "/extraout/stack_rows.parquet")
    tests = {"exam": exam, "fresh": fresh, "stack": stack}
    pool = pd.read_parquet(S + "/dl/oporstone/clean_pool_v1.parquet", columns=["text", "model", "source_dataset"])
    held = set(map(norm, tr.text)) | set(map(norm, exam.text)) | set(map(norm, fresh.text)) | set(map(norm, stack.text)) | set(map(norm, stack.text_raw))
    pool = pool[~pool.source_dataset.str.startswith(("kirderf/", "coltondowning/")) & pool.text.str.split().str.len().between(36, 280)]
    pool = pool[~pool.text.map(norm).isin(held)].reset_index(drop=True)
    # topics of official passages leave the pool
    v = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=3, max_df=0.05, max_features=200000, dtype=np.float32).fit(pd.concat([tr.text, pool.text.sample(100000, random_state=0)]))
    O = v.transform(tr.text).T.tocsr()
    near = np.concatenate([np.asarray((v.transform(pool.text.iloc[i:i + 20000]) @ O).max(1).todense()).ravel() for i in range(0, len(pool), 20000)])
    say("pool", len(pool), "| similarity to the closest official passage: quantiles", np.quantile(near, [.5, .75, .9, .95, .99]).round(2).tolist(), "| above 0.30:", int((near > .30).sum()))
    pool = pool[near <= 0.30].reset_index(drop=True)
    pool = prepare(pool)
    tr = prepare(tr)
    say("pool without official topics", len(pool))
    chk = pd.read_csv(S + "/dl/oporstone/clean_pool_label_check.csv")
    fid = {(s, m): (a + 0.02) / (b + 0.02) for s, m, a, b in zip(chk.source_dataset, chk.model, chk["mean"], chk["usual"])}
    f = np.array([fid.get(k, 1.0) for k in zip(pool.source_dataset, pool.model)])
    prompts = np.array(sorted(tr.prompt_id.unique()))
    half = dict(zip(prompts, np.random.default_rng(3).permutation(len(prompts)) % 2))
    side = tr.prompt_id.map(half).to_numpy()
    dom = {}
    for h in (0, 1):
        m = Domain().fit(tr[side == h].reset_index(drop=True), pool, h)
        dom[h] = m(pool)
        other = tr[side != h]
        s = m(other)
        rng = np.random.default_rng(9)
        same = np.concatenate([rng.choice(np.flatnonzero(pool.model.to_numpy() == l), 5 * n, replace=False) for l, n in other.model.value_counts().items()])
        say(f"domain classifier from half {h}: AUC of the other half against the pool {roc_auc_score(np.r_[np.ones(len(s)), np.zeros(len(same))], np.r_[s, dom[h][same]]):.3f}")
    say("agreement of the two halves' scores", np.corrcoef(dom[0], dom[1])[0, 1].round(3))
    src = pool.assign(d=(dom[0] + dom[1]) / 2, f=f).groupby("source_dataset").agg(n=("d", "size"), d=("d", "mean"), f=("f", "mean")).sort_values("d", ascending=False)
    print(src.round(2).to_string())
    np.savez_compressed(S + "/exp133_domain.npz", d0=dom[0].astype(np.float32), d1=dom[1].astype(np.float32))
    label = pool.model.to_numpy()

    def within(w):                                   # mean 1 per label
        s = pd.Series(w)
        return (s / s.groupby(label).transform("mean")).to_numpy()

    z = lambda h: dom[h] - pd.Series(dom[h]).groupby(label).transform("mean").to_numpy()
    schemes = {
        "uniform": lambda h: np.ones(len(pool)),
        "fidelity, clip 0.7-1.3 (now)": lambda h: np.clip(f, 0.7, 1.3),
        "fidelity^2, clip 0.2-4": lambda h: np.clip(f ** 2, 0.2, 4),
        "style^0.5, clip 4": lambda h: np.clip(within(np.exp(0.5 * z(h))), 0.25, 4),
        "style^1, clip 4": lambda h: np.clip(within(np.exp(z(h))), 0.25, 4),
        "style^1, clip 10": lambda h: np.clip(within(np.exp(z(h))), 0.05, 10),
        "style^1 x fidelity, clip 6": lambda h: np.clip(within(np.exp(z(h)) * f), 0.1, 6),
        "style^1 x fidelity^2, clip 6": lambda h: np.clip(within(np.exp(z(h)) * f ** 2), 0.1, 6),
        "best 25% by style": lambda h: (pd.Series(dom[h]).groupby(label).rank(pct=True).to_numpy() > 0.75) * 1.0 + 1e-9,
    }
    N = 3000
    rows = []
    for seed in range(seeds):
        for name, w in schemes.items():
            hit, extra = np.zeros(len(tr), bool), {k: [] for k in tests}
            for h in (0, 1):
                rng = np.random.default_rng(100 * seed + h)
                p = w(h)
                pick = np.concatenate([rng.choice(i, N, replace=False, p=p[i] / p[i].sum()) for i in (np.flatnonzero(label == l) for l in sorted(set(label)))])
                V = [TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=4, max_features=250000, sublinear_tf=True, dtype=np.float32),
                     TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=120000, sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b\w+\b|[^\w\s]")]
                X = sparse.hstack([q.fit_transform(pool.text.iloc[pick]) for q in V], format="csr")
                clf = LinearSVC(C=0.3, dual=True, max_iter=1500).fit(X, label[pick])
                read = lambda t: clf.predict(sparse.hstack([q.transform(t) for q in V], format="csr"))
                t = np.flatnonzero(side != h)
                hit[t] = read(tr.text.iloc[t]) == tr.model.to_numpy()[t]
                for k, d in tests.items():
                    extra[k].append(balanced_accuracy(d.model.to_numpy(), read(d.text)))
            r = dict(seed=seed, scheme=name, official=pd.Series(hit).groupby(tr.model.to_numpy()).mean().mean(), **{k: np.mean(v) for k, v in extra.items()})
            rows.append(r)
            say(name, {k: round(v, 4) for k, v in r.items() if k not in ("scheme", "seed")})
    out = pd.DataFrame(rows)
    print(out.groupby("scheme", sort=False)[["official", "exam", "fresh", "stack"]].agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
