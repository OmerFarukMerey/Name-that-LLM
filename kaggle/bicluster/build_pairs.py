"""exp114: what a cluster reader does with two answers of the same author.

The readers were trained on prompt groups with one answer per model. Here the Phi-4 reader reads unseen passages x alone and
with one mate: an answer of the same author, an answer of another author to that same other prompt (the control), or another
author's answer to x's own prompt. Sources, all newer than the readers: kirderf's exact generations of 12-12..21 (12
classes, mate from the most similar prompt), kaanefekeles' Claude generations of 12-06 (mate from a prompt with the same
opening) and kiffaz210's GLM generations of 12-06 (real repeats: several answers of one model to one prompt).

    python kaggle/bicluster/build_pairs.py [items from kirderf, kaanefekeles, kiffaz210]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"

ITEMS = (190, 120, 70)       # from kirderf, kaanefekeles, kiffaz210

RUN = r'''import glob, json, os, subprocess, sys, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
NK, NC, NG = __N__
rng = np.random.default_rng(0)
find = lambda pat: next(iter(glob.glob("/kaggle/input/**/" + pat, recursive=True)))
rows, count = [], [0]


def put(source, item, setting, members, frame):
    for i in rng.permutation(len(members)):
        r = frame.iloc[members[i][1]]
        rows.append(dict(id=f"r{len(rows):05d}", source=source, item=item, setting=setting, group=count[0], role=members[i][0], model=r.model, text=r.text))
    count[0] += 1


def items(source, d, near, n):
    # x: the passage; same / other: answers to one other prompt by x's author and by another model; own: another model's answer to x's prompt
    where = d.groupby("pid").indices
    model = d.model.to_numpy()
    seen, k = dict.fromkeys(sorted(set(model)), 0), 0
    for i in rng.permutation(len(d)):
        a, p = model[i], d.pid.iloc[i]
        if k >= n or seen[a] > min(seen.values()):
            continue
        own = [j for j in where[p] if model[j] != a]
        q = next((q for q in near(p) if q != p and any(model[j] == a for j in where[q]) and any(model[j] != a for j in where[q])), None)
        if not own or q is None:
            continue
        same = int(rng.choice([j for j in where[q] if model[j] == a]))
        other = int(rng.choice([j for j in where[q] if model[j] != a]))
        own = int(rng.choice(own))
        put(source, k, "single", [("x", i)], d)
        put(source, k, "same", [("x", i), ("same", same)], d)
        put(source, k, "other", [("x", i), ("other", other)], d)
        put(source, k, "own", [("x", i), ("own", own)], d)
        seen[a] += 1
        k += 1
    print(source, k, "items", seen)


# 1. kirderf's exact generations of 12-12..21: 12 classes, the mate's prompt is the most similar one
g = pd.read_csv(find("ntl_kgen_all.csv"), low_memory=False)
g["day"] = g.day.astype(object).map(lambda v: "nan" if pd.isna(v) else str(v).replace(".0", "").replace("-", ""))
g = g[g.day.isin(["20261212", "20261217", "20261219", "20261220", "20261221"]) & g.passed_filter & (g.finish == "stop") & g.error.isna() & g.words.between(36, 230)].reset_index(drop=True)
g["pid"] = g.prompt_id
pr = g.drop_duplicates("pid")
X = TfidfVectorizer(stop_words="english").fit_transform(pr.prompt)
S = (X @ X.T).toarray()
ids = pr.pid.tolist()
pos = {p: i for i, p in enumerate(ids)}
items("kirderf", g, lambda p: (ids[j] for j in np.argsort(-S[pos[p]], kind="stable")), NK)
# 2. the five Claude models (published 12-06), the mate's prompt has the same opening words
pool = pd.read_parquet(find("clean_pool_v1.parquet"))
ok = pool.text.str.split().str.len().between(36, 230)
c = pool[ok & (pool.source_dataset == "kaanefekeles/ntl-claude-api-generations")].drop_duplicates("text").reset_index(drop=True)
c["pid"] = c.prompt_canon
kind = c.drop_duplicates("pid").set_index("pid").prompt_group
alike = {k: v.index.to_numpy() for k, v in kind.groupby(kind)}
items("kaanefekeles", c, lambda p: rng.permutation(alike[kind[p]]), NC)
# 3. GLM-5.3 and Flash (published 12-06): several answers of one model to one prompt
q = pool[ok & (pool.source_dataset == "kiffaz210/ntl-glm53-nebius-gens") & (pool.prompt_canon.fillna("") != "")].drop_duplicates("text").reset_index(drop=True)
k = 0
cells = [(p, m, v) for (p, m), v in sorted(q.groupby(["prompt_canon", "model"]).indices.items()) if len(v) >= 2]
have = {(p, m): v for (p, m), v in q.groupby(["prompt_canon", "model"]).indices.items()}
for j in rng.permutation(len(cells)):
    p, m, v = cells[j]
    o = have.get((p, "glm-5.3" if m == "glm-5.3-flash" else "glm-5.3-flash"))
    if o is None or k >= NG:
        continue
    x, s = (int(i) for i in rng.permutation(v)[:2])
    z = int(rng.choice(o))
    put("kiffaz210", k, "single", [("x", x)], q)
    put("kiffaz210", k, "same", [("x", x), ("same", s)], q)
    put("kiffaz210", k, "own", [("x", x), ("own", z)], q)
    k += 1
print("kiffaz210", k, "items of", len(cells), "cells with several answers", pd.Series([r["model"] for r in rows if r["source"] == "kiffaz210" and r["setting"] == "single"]).value_counts().to_dict())
f = pd.DataFrame(rows)
d = f
print(len(f), "rows,", count[0], "groups; words", int(f.text.str.split().str.len().sum()))
os.makedirs("/kaggle/temp/pairs", exist_ok=True)
f[["id", "text"]].to_csv("/kaggle/temp/pairs/query.csv", index=False)
np.save("/kaggle/temp/pairs/groups.npy", f.group.to_numpy())
f.drop(columns="text").to_csv("/kaggle/working/pairs_rows.csv", index=False)
comp = next(c for c in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(c + "/train.csv"))
labels = sorted(pd.read_csv(comp + "/train.csv", usecols=["model"]).model.unique())
base = os.path.dirname(sorted(q for q in glob.glob("/kaggle/input/**/config.json", recursive=True) if "nyxkrage-uploaded" in q)[0])
root = next(r for r in ("/kaggle/input/datasets/stupidxie/ntl-v24-assets", "/kaggle/input/ntl-v24-assets") if os.path.isdir(r))
ck = "cluster_phi4_soup3_v22_v18r12_final"
spec = dict(name="bicl_phi4", path=base, ckpt=f"{root}/{ck}/{ck}", quant_4bit=False, labels=labels, max_cluster_tokens=1280)
code = subprocess.run([sys.executable, "-u", "bicl_worker.py", "--query", "/kaggle/temp/pairs/query.csv", "--groups", "/kaggle/temp/pairs/groups.npy",
                       "--spec", json.dumps(spec), "--out", "/kaggle/working/pairs_phi4.npz"]).returncode
assert code == 0, code
r = np.load("/kaggle/working/pairs_phi4.npz")
y = f.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
ok = r["plain"].argmax(1) == y
print(f.assign(ok=ok)[lambda t: t.role == "x"].groupby(["source", "setting"]).ok.agg(["mean", "size"]).round(4).to_string())
print("DONE")
'''


def build(n=ITEMS):
    name = "ntl-bicl-pairs"
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    cells = [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp114: a cluster reader on repeated authors. Private experiment."},
             code("%%writefile bicl_reader.py\n" + (HERE / "bicl_reader.py").read_text(encoding="utf-8")),
             code("%%writefile bicl_worker.py\n" + (HERE / "bicl_worker.py").read_text(encoding="utf-8")),
             code(RUN.replace("__N__", repr(tuple(n))))]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": ["stupidxie/ntl-v24-assets", "oporstone/ntl-clean-pool-v1", "kirderf/ntl-proxy-gens", "lightningv08/ntl-olmo2-native24-final-inference-assets"],
            "competition_sources": ["name-that-llm"], "kernel_sources": [],
            "model_sources": ["jagatkiran/microsoft-phi-4/Transformers/nyxkrage-uploaded/1"], "docker_image": DOCKER, "machine_shape": "NvidiaTeslaT4", "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}, items per source {n}")


if __name__ == "__main__":
    build([int(v) for v in sys.argv[1:4]] or ITEMS)
