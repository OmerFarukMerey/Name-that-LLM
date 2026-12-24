"""exp108: the n-gram core refitted on the newest public pool (oporstone/ntl-clean-pool-v1, 424k passages without the
sources of the evaluation sets) and the official passages.

Same four views as the pipeline's pre-fitted `svc4` (char 3-5, word 1-3, letter shapes, function words), larger
vocabularies, averaged SGD per class. Evaluation on passages neither the pool nor any member has: kirderf's rows (s3, 12
classes), coltondowning's (c1, 12), and jamesweatherhead's exam (18 classes).

    PYTHONPATH=src python experiments/exp108_ngram_core.py <scratchpad> <rows per class> <out dir>
"""
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

S, PER, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
ALPHAS = [float(a) for a in (sys.argv[4].split(",") if len(sys.argv) > 4 else ["1e-6"])]
D = S + "/dl/"
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
FUNCTION_WORDS = frozenset(
    "a an the and or but if while although because as so than that which who whom whose this these those it its they them their theirs he him his she her hers we us our ours you your yours i me my mine in on at to from with without for of by over under between through into about is are was were be been being have has had do does did can could will would shall should may might must not no nor all any some each every both either neither other another such only also just very too more most less least here there when where why how what whether then now still yet even much many few little".split())
shape = lambda t: re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", t)
function = lambda t: " ".join(w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else "CONTENT" for w in re.findall(r"\w+|[^\w\s]", t))
VIEWS = {"char": (lambda t: t, dict(analyzer="char", ngram_range=(3, 5), max_features=500000, min_df=8, lowercase=False), 1.0),
         "word": (lambda t: t, dict(analyzer="word", ngram_range=(1, 3), max_features=350000, min_df=6, token_pattern=r"(?u)\b\w+\b|[^\w\s]"), 0.7),
         "shape": (shape, dict(analyzer="char", ngram_range=(2, 6), max_features=80000, min_df=8, lowercase=False), 0.5),
         "function": (function, dict(analyzer="word", ngram_range=(1, 4), max_features=120000, min_df=8, lowercase=False, token_pattern=r"(?u)\S+"), 0.5)}

tr = pd.read_csv("data/raw/train.csv")
labels = sorted(tr.model.unique())
ix = {l: i for i, l in enumerate(labels)}
pool = pd.read_parquet(D + "oporstone/clean_pool_v1.parquet", columns=["text", "model", "source_dataset"])
pool = pool[~pool.source_dataset.str.startswith(("kirderf/", "coltondowning/")) & pool.text.str.split().str.len().between(30, 300)]
chk = pd.read_csv(D + "oporstone/clean_pool_label_check.csv")
fid = {(s, m): (a + 0.02) / (b + 0.02) for s, m, a, b in zip(chk.source_dataset, chk.model, chk["mean"], chk["usual"])}
pool["f"] = np.clip([fid.get(k, 1.0) for k in zip(pool.source_dataset, pool.model)], 0.5, 1.5)
pool = pool.groupby("model", group_keys=False)[["text", "model", "f"]].apply(lambda d: d.sample(min(len(d), PER), random_state=0))
log("pool rows", len(pool), pool.model.value_counts().to_dict())
s3 = pd.read_csv(S + "/fe_s3/fresh_truth.csv")
kg = pd.read_csv(D + "kgen/ntl_kgen_all.csv", low_memory=False)


def fresh_rows():
    """The s3 rows with their text (build_fresheval.py's draw, checked against the saved truth)."""
    g = kg.copy()
    g["day"] = g.day.astype(object).map(lambda v: "nan" if pd.isna(v) else str(v).replace(".0", "").replace("-", ""))
    ok = g[g.day.isin(["20261212", "20261217", "20261219", "20261220", "20261221"]) & g.passed_filter & (g.finish == "stop") & g.error.isna() & g.words.between(36, 280)].reset_index(drop=True)
    rng, rows = np.random.default_rng(3), []
    for _, idx in sorted(ok.groupby("prompt_id").indices.items()):
        seen, pick = set(), []
        for i in rng.permutation(idx):
            if ok.model.iloc[i] not in seen:
                seen.add(ok.model.iloc[i])
                pick.append(int(i))
        rows += pick[: int(rng.choice([1, 2, 3, 4], p=[0.20, 0.35, 0.30, 0.15]))]
    f = ok.iloc[rng.permutation(rows)].reset_index(drop=True)
    assert f.model.tolist() == s3.model.tolist() and f.prompt_id.astype(str).tolist() == s3.prompt_id.astype(str).tolist()
    return f


c1 = pd.read_csv(S + "/fe_c1/fresh_truth.csv", dtype={"src_id": str})
col = pd.concat([pd.read_csv(p, dtype={"id": str}) for p in [D + "colton/passages.csv"]])
exam = pd.read_parquet(D + "vault/validation_vault_2700.parquet")
sets = {"s3": (fresh_rows().text.astype(str), s3.model), "c1": (col.set_index("id").text.loc[c1.src_id].astype(str), c1.model), "exam": (exam.text, exam.model)}
text = pd.concat([pool.text, tr.text]).astype(str).tolist()
y = np.concatenate([pool.model.map(ix), tr.model.map(ix)])
n_c = np.bincount(y[: len(pool)], minlength=18)
w = np.concatenate([np.clip(n_c.mean() / n_c, 0.5, 3.0)[y[: len(pool)]] * pool.f.to_numpy(), np.full(len(tr), 8.0)])
X, T = [], {k: [] for k in sets}
for v, (prep, kw, weight) in VIEWS.items():
    vec = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, strip_accents=None, **kw)
    X.append(vec.fit_transform(map(prep, text)) * weight)
    for k, (tx, _) in sets.items():
        T[k].append(vec.transform(map(prep, tx)) * weight)
    log(v, X[-1].shape, f"{X[-1].nnz / 1e6:.0f}M values")
    del vec
X = hstack(X, format="csr", dtype=np.float32)
T = {k: hstack(v, format="csr", dtype=np.float32) for k, v in T.items()}
log("matrix", X.shape, f"{X.nnz / 1e6:.0f}M values")
if len(sys.argv) > 5:       # keep the matrices for further fits
    import scipy.sparse as sp
    sp.save_npz(f"{sys.argv[5]}/X_{PER}.npz", X, compressed=False)
    for k, v in T.items():
        sp.save_npz(f"{sys.argv[5]}/T_{PER}_{k}.npz", v, compressed=False)
    np.savez(f"{sys.argv[5]}/y_{PER}.npz", y=y, w=w, **{f"y_{k}": lab.map(ix).to_numpy() for k, (_, lab) in sets.items()})
lsm = lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True)
order = np.random.default_rng(0).permutation(len(y))
X, y, w = X[order], y[order], w[order]
for loss in ("hinge", "log_loss"):
    for alpha in ALPHAS:
        clf = SGDClassifier(loss=loss, alpha=alpha, average=True, max_iter=6, tol=None, n_jobs=6, random_state=0).fit(X, y, sample_weight=w / w.mean())
        out = {}
        for k, (_, lab) in sets.items():
            z, yy = clf.decision_function(T[k]), lab.map(ix).to_numpy()
            cls = sorted(set(yy.tolist()))
            ts = {s: float(-lsm(s * z)[np.arange(len(yy)), yy].mean()) for s in (1, 2, 3, 4, 6, 8, 12)}
            best = min(ts, key=ts.get)
            out[k] = z.astype(np.float32)
            log(f"{loss} alpha {alpha:g} {k}: BA {np.mean([(z[yy == c].argmax(1) == c).mean() for c in cls]):.4f}, NLL {ts[best]:.3f} at scale {best}")
        np.savez(f"{OUT}/{loss}_{alpha:g}_{PER}.npz", labels=np.array(labels), **out)
