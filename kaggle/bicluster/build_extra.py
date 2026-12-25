"""exp129: two tables from public datasets nobody in this repo used before (private CPU kernel ntl-extra-prep).

stack_rows.parquet   jessieyang22/name-that-llm-generated-passages (CC0, published 2026-12-18, after the readers were trained):
                     370 prompts x 18 models through OpenRouter, one paragraph each; the version cut to about 100 words, without
                     the 105 prompts that are near twins of official ones. Arranged like the hidden test: groups of 1-6
                     answers to one prompt, an author repeats with the chance of independent draws (swapped in from the most
                     similar other prompt). The set the ensemble's weights are fitted on; never trained on by a reader.
extra_pool.parquet   passages the trainer's pool (oporstone/ntl-clean-pool-v1) lacks, from sets with prompt ids: columns text,
                     model, prompt_key, source_dataset, fidelity. The fidelity of a (source, label) cell is the pool author's check:
                     how often a TF-IDF classifier fitted on the official passages alone names the label, against the pool's rate.

    python kaggle/bicluster/build_extra.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "ntl-extra-prep"
JESSIE = "jessieyang22/name-that-llm-generated-passages"
EXTRA = ["alisheryusufov/name-that-llm-13k-api-responses-with-provenance", "dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks",
         "ghazarosbarseghyan91/ntl-host-gpt56-siblings", "c0nn1e/ntl-qwen38-max-thinking-passages", "leotang09/name-that-llm-fleet-corpus",
         "enaimaan/ntl-openai-generated-responses"]
KNOWN = ["oporstone/ntl-clean-pool-v1", "jamesweatherhead/name-that-llm-18-model-verified-corpus", "kirderf/ntl-proxy-gens"]

GROUPS = r'''
def test_like(v, seed, sizes=(0.20, 0.30, 0.22, 0.14, 0.08, 0.06)):
    """v: cluster (prompt id), model, prompt, one row per answer. Returns the rows shuffled, with a `group` column."""
    rng = np.random.default_rng(seed)
    v = v.reset_index(drop=True)
    group, k = np.zeros(len(v), np.int64), 0
    for _, idx in sorted(v.groupby("cluster").indices.items()):
        idx = rng.permutation(idx)
        while len(idx):
            n = int(rng.choice(np.arange(1, len(sizes) + 1), p=sizes))
            group[idx[:n]] = k
            idx, k = idx[n:], k + 1
    pr = v.drop_duplicates("cluster")
    X = TfidfVectorizer(stop_words="english").fit_transform(pr.prompt)
    S = (X @ X.T).toarray()
    ids, at = pr.cluster.tolist(), {(c, m): i for i, (c, m) in enumerate(zip(v.cluster, v.model))}
    pos, moved = {p: i for i, p in enumerate(ids)}, set()
    for g in rng.permutation(k):
        mem = np.flatnonzero(group == g)
        for n, j in enumerate(mem):
            seen = [i for i in mem[:n] if i not in moved]
            if j in moved or not seen or rng.random() >= len(seen) / 18:
                continue
            i = int(rng.choice(seen))
            for q in np.argsort(-S[pos[v.cluster[i]]], kind="stable"):
                o = at.get((ids[q], v.model[i]))
                if ids[q] != v.cluster[i] and o is not None and o not in moved and group[o] != g:
                    group[j], group[o] = group[o], g
                    moved |= {i, j, o}
                    break
    order = rng.permutation(len(v))
    f = v.iloc[order].reset_index(drop=True)
    f["group"] = np.unique(group[order], return_inverse=True)[1]
    pairs = [(a, b) for w in f.groupby("group").indices.values() for x, a in enumerate(w) for b in w[x + 1:]]
    print("rows", len(f), "groups", f.group.nunique(), "sizes", np.bincount(np.bincount(f.group)).tolist(), "| pairs", len(pairs), "of one author",
          sum(f.model[a] == f.model[b] for a, b in pairs), "of one prompt", sum(f.cluster[a] == f.cluster[b] for a, b in pairs))
    return f
'''

RUN = r'''import glob, json, os, re, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
files = [p for p in glob.glob("/kaggle/input/**/*", recursive=True) if os.path.isfile(p)]
at = lambda ref, end: next(p for p in files if "/" + ref.split("/")[1] + "/" in p and p.endswith(end))
''' + GROUPS + r'''
tr = pd.read_csv(next(p for p in files if p.endswith("name-that-llm/train.csv")), dtype={"id": str})
LAB = sorted(tr.model.unique())
wc = lambda s: s.astype(str).str.split().str.len()
JESSIE, EXTRA, KNOWN = "__JESSIE__", __EXTRA__, __KNOWN__

# ---- the pool author's check, refitted: char 3-5 TF-IDF + logistic regression on the official passages
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=300000)
clf = LogisticRegression(C=8.0, max_iter=400).fit(vec.fit_transform(tr.text), tr.model)
hit = lambda d: (clf.predict(vec.transform(d.text.astype(str))) == d.model.to_numpy()).astype(float)
pool = pd.read_parquet(at(KNOWN[0], "clean_pool_v1.parquet"))
pool = pool[wc(pool.text).between(36, 275)].reset_index(drop=True)
some = pool.groupby("model", group_keys=False).sample(1500, random_state=0, replace=False)
usual = some.assign(hit=hit(some)).groupby("model").hit.mean()
say("usual rate of the pool per label", usual.round(3).to_dict())

# ---- jessieyang22: rows for the ensemble's weights
g = pd.read_json(at(JESSIE, "generated.jsonl"), lines=True)
cut = pd.read_json(at(JESSIE, "generated_fixed100.jsonl"), lines=True)
prompts = {p["prompt_id"]: p for p in json.load(open(at(JESSIE, "prompts.json")))}
g["prompt"], g["form"], g["topic"] = (g.prompt_id.map(lambda i: prompts[i].get(k, "")) for k in ("prompt", "form", "topic"))
g = g.merge(cut[["prompt_id", "model", "text"]].rename(columns={"text": "text_cut"}).drop_duplicates(["prompt_id", "model"]), on=["prompt_id", "model"], how="left")
g["words"], g["words_cut"] = wc(g.text), wc(g.text_cut)
say("jessieyang22", g.shape, "reasoning tokens per label", g.groupby("model").reasoning_tokens.median().to_dict())
print(pd.DataFrame({"official": tr.assign(w=wc(tr.text)).groupby("model").w.median(), "raw": g.groupby("model").words.median(), "cut": g.groupby("model").words_cut.median(),
                    "raw 10%": g.groupby("model").words.quantile(0.1), "raw 90%": g.groupby("model").words.quantile(0.9),
                    "official 90%": tr.assign(w=wc(tr.text)).groupby("model").w.quantile(0.9), "rows": g.groupby("model").size()}).round(0).to_string())
ok = g.model.isin(LAB) & g.words.between(36, 275) & ~g.text.map(norm).duplicated()
g = g[ok].reset_index(drop=True)
fid = pd.DataFrame({"raw": g.assign(hit=hit(g)).groupby("model").hit.mean(), "cut": g.assign(text=g.text_cut, hit=0).pipe(lambda d: d.assign(hit=hit(d))).groupby("model").hit.mean(), "pool": usual})
print("official-only classifier names the label (balanced:", fid.mean().round(3).to_dict(), ")"); print(fid.round(3).to_string())
# prompts close to an official one: the readers know the official answers to those
W = TfidfVectorizer(stop_words="english", sublinear_tf=True, max_df=0.05)
A = W.fit_transform(pd.concat([tr.groupby("prompt_id").text.apply(" ".join), g.groupby("prompt_id").text.apply(" ".join)]))
n = tr.prompt_id.nunique()
near = np.asarray((A[n:] @ A[:n].T).max(1).todense()).ravel()
near = dict(zip(sorted(g.prompt_id.unique()), near))
g["near_official"] = g.prompt_id.map(near)
P = TfidfVectorizer(stop_words="english", sublinear_tf=True, max_df=0.02, min_df=2)
B = P.fit_transform(pool.text)
one = g.groupby("prompt_id").text.apply(" ".join)
C = P.transform(one)
top = np.asarray((C @ B.T).max(1).todense()).ravel()
g["near_pool"] = g.prompt_id.map(dict(zip(one.index, top)))
q = g.drop_duplicates("prompt_id")
say("similarity of a prompt's answers to the closest official prompt, quantiles 10/50/90%", q.near_official.quantile([0.1, 0.5, 0.9]).round(3).tolist(),
    "| above 0.4:", int((q.near_official > 0.4).sum()), "| to the closest pool passage", q.near_pool.quantile([0.1, 0.5, 0.9]).round(3).tolist())
print(q.sort_values("near_official", ascending=False)[["prompt_id", "near_official", "prompt"]].head(12).to_string())
# the version cut to about 100 words (raw lengths give the author away), without near twins of official prompts
use = g[(g.near_official <= 0.4) & g.text_cut.notna() & g.words_cut.between(36, 275)]
f = test_like(use.rename(columns={"prompt_id": "cluster", "text": "text_raw", "text_cut": "text", "words": "words_raw", "words_cut": "words"}), 17)
f["id"] = ["j%05d" % i for i in range(len(f))]
print(f.groupby("model").words.describe()[["count", "min", "50%", "max"]].round(0).to_string())
f[["id", "cluster", "model", "group", "text", "text_raw", "prompt", "form", "topic", "words", "words_raw", "near_official", "near_pool", "reasoning_tokens"]].to_parquet("/kaggle/working/stack_rows.parquet", index=False)
say("stack rows", len(f), f.model.value_counts().to_dict())

# ---- more passages for the trainer
held = {norm(t) for t in tr.text} | {norm(t) for t in g.text} | {norm(t) for t in g.text_cut.dropna()} | {norm(t) for t in pool.text}
for ref in KNOWN[1:]:
    for p in files:
        if "/" + ref.split("/")[1] + "/" in p and p.endswith((".parquet", ".csv")):
            d = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p, low_memory=False)
            held |= {norm(t) for c in d.columns if d[c].dtype == object and wc(d[c]).median() > 35 for t in d[c]}
parts = []
def add(ref, d, key, **more):
    d = d.assign(prompt_key=key, source_dataset=ref, **more)[["text", "model", "prompt_key", "source_dataset"] + list(more)]
    d = d[d.model.isin(LAB) & wc(d.text).between(36, 275)]
    t = d.text.map(norm)
    d = d[~t.isin(held) & ~t.duplicated()]
    held.update(d.text.map(norm))
    parts.append(d)
    say(ref, len(d), "new;", d.prompt_key.nunique(), "prompts,", round(len(d) / max(1, d.prompt_key.nunique()), 1), "answers each")
a = pd.read_csv(at(EXTRA[0], "/train.csv"), low_memory=False)
print("  effort", a.requested_effort.fillna("none given").value_counts().to_dict(), "| evidence", a.evidence_tier.value_counts().to_dict(), "| split", a.generation_split.value_counts().to_dict())
add(EXTRA[0], a, "A:" + a.ancestry_group_id.astype(str) + ":" + a.prompt_id.astype(str), effort=a.requested_effort.fillna("none given").astype(str))
b = pd.read_csv(at(EXTRA[1], "ntl_kbench_gaps.csv"))
add(EXTRA[1], b, "C:" + b.prompt_canon.astype(str))                # the open pool's own prompt ids: completes panels the pool has
c = pd.read_csv(at(EXTRA[2], "passages.csv")).rename(columns={"label": "model"})
add(EXTRA[2], c, "H:" + c.prompt_id.astype(str))
d = pd.read_csv(at(EXTRA[3], "generations.csv"))
d = d[d.clean.astype(bool)]
add(EXTRA[3], d, "Q:" + d.prompt_id.astype(str))
e = pd.read_csv(next(p for p in files if "/" + EXTRA[4].split("/")[1] + "/" in p and p.endswith(".csv")))
add(EXTRA[4], e, "L:" + e.prompt_id.astype(str))
h = pd.read_csv(at(EXTRA[5], "/train.csv"), low_memory=False)
add(EXTRA[5], h, "E:" + h.prompt_group.astype(str))
x = pd.concat(parts, ignore_index=True)
x["hit"] = hit(x)
cell = x.groupby(["source_dataset", "model"]).hit.agg(["mean", "size"]).reset_index()
cell["ratio"] = (cell["mean"] + 0.02) / (cell.model.map(usual) + 0.02)
print(cell.assign(source_dataset=cell.source_dataset.str.split("/").str[0]).pivot(index="model", columns="source_dataset", values="ratio").round(2).to_string())
print(cell.assign(source_dataset=cell.source_dataset.str.split("/").str[0]).pivot(index="model", columns="source_dataset", values="size").to_string())
print("by effort (alisheryusufov):"); print(x[x.source_dataset == EXTRA[0]].groupby(["model", "effort"]).hit.agg(["mean", "size"]).round(2).to_string())
x["fidelity"] = x.merge(cell, on=["source_dataset", "model"], how="left").ratio.to_numpy()
known = pool.prompt_canon.fillna("")
print("panel gaps joined to pool prompts:", int(x[x.source_dataset == EXTRA[1]].prompt_key.isin(set("C:" + known)).sum()), "of", int((x.source_dataset == EXTRA[1]).sum()))
x.drop(columns=["hit"]).to_parquet("/kaggle/working/extra_pool.parquet", index=False)
say("extra pool", x.shape, x.model.value_counts().to_dict())
say("DONE", {n: round(os.path.getsize("/kaggle/working/" + n) / 2**20, 1) for n in ("stack_rows.parquet", "extra_pool.parquet")})
'''


def main():
    run = RUN.replace("__JESSIE__", JESSIE).replace("__EXTRA__", repr(EXTRA)).replace("__KNOWN__", repr(KNOWN))
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": f"# {NAME}\n\nexp129: rows for the ensemble's weights and more passages for the trainer. Private."},
                    {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": run}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / NAME
    out.mkdir(exist_ok=True)
    (out / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{NAME}", "title": NAME, "code_file": f"{NAME}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": False, "keywords": [], "dataset_sources": [*KNOWN, JESSIE, *EXTRA],
            "competition_sources": ["name-that-llm"], "kernel_sources": [], "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", NAME)


if __name__ == "__main__":
    main()
