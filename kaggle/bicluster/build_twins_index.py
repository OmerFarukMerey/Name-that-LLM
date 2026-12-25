"""exp134f: the topic-twin index of the submissions (twins.py) and its fitted model, built in a private CPU kernel.

Index: every public passage with a prompt that two or more models answered: the clean pool, the extra sets of exp129, kirderf's
generations and the 18-class set of exp129 (it is a test set for everything else, but its answers may serve as twins for hidden
prompts), and the official training passages. Model: fitted on pool passages, their own prompt and their own source left out.

    PYTHONPATH=src:experiments:kaggle/bicluster python kaggle/bicluster/build_twins_index.py [--dry]     -> ntl-twins-index
Output: index/ (twins.Index.save), passages.parquet (its texts), model.npz (linear weights), trees.txt (LightGBM), report.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = "ntl-twins-index"
VIEWS = ("words1", "words13", "phrases23", "opening", "closing", "style", "syntax")
QUERIES = 48000
RUN = r'''import glob, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "/kaggle/working")
import twins
from exp134e_model import balance, boosted, logit, lsm
from pool_keys import prompt_keys
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
find = lambda pat, piece="": next(p for p in sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True)) if piece in p)
DRY, VIEWS, QUERIES = __DRY__, __VIEWS__, __QUERIES__
norm = lambda s: __import__("re").sub(r"\W+", " ", str(s).lower()).strip()
tr = pd.read_csv(find("train.csv", "name-that-llm"), dtype={"id": str})
labels = sorted(tr.model.unique())
assert len(labels) == 18 and len(tr) == 2699
pool = pd.read_parquet(find("clean_pool_v1.parquet"))
pool = pool[pool.model.isin(labels)].reset_index(drop=True)
if DRY:
    pool = pool.sample(40000, random_state=0).reset_index(drop=True)
key, single = prompt_keys(pool, {"adisak/name-that-llm-generated-passages-18-models": find("name_that_llm_generated_passages.parquet"), "markbarney/ntl-matched-passages-five-models-1k": find("passages.csv", "five-models")}, say)
a = pd.DataFrame(dict(text=pool.text, model=pool.model, source=pool.source_dataset, key=np.where(single, "", key)))
x = pd.read_parquet(find("extra_pool.parquet"))
b = pd.DataFrame(dict(text=x.text, model=x.model, source=x.source_dataset, key=x.prompt_key.astype(str)))
s = pd.read_parquet(find("stack_rows.parquet"))
c = pd.DataFrame(dict(text=s.text_raw, model=s.model, source="jessieyang22/name-that-llm-generated-passages", key="J:" + s.cluster.astype(str)))
g = pd.read_csv(find("ntl_kgen_all.csv"), low_memory=False)
g = g[(g.passed_filter == True) & (g.finish.fillna("stop") == "stop") & g.text.notna()]
d = pd.DataFrame(dict(text=g.text, model=g.model, source="kirderf/ntl-proxy-gens", key="K:" + g.prompt_id.astype(str)))
e2 = pd.read_parquet(find("extra2.parquet"))                       # exp136
e = pd.DataFrame(dict(text=e2.text, model=e2.model, source=e2.source_dataset, key=e2.prompt_key.astype(str)))
# the official passages: a hidden prompt has a near twin among the 150 in about one case of forty, and no reference is better
o = pd.DataFrame(dict(text=tr.text, model=tr.model, source="official", key="T:" + tr.prompt_id.astype(str)))
p = pd.concat([o, d, a, b, c, e], ignore_index=True)                # kirderf's own prompt ids win over the pool's for his passages
p["n"] = p.text.map(norm)
n = p.text.str.split().str.len()
p = p[(p.key != "") & p.model.isin(labels) & n.between(36, 280)].drop_duplicates("n")
size = p.groupby("key").model.transform("nunique")
p = p[size >= 2].drop(columns="n").reset_index(drop=True)
say("index:", len(p), "passages,", p.key.nunique(), "prompts;", p.source.value_counts().head(8).to_dict())
ix = twins.Index.build(p, labels, VIEWS, log=say)
ix.save("/kaggle/working/index")
p.to_parquet("/kaggle/working/passages.parquet", index=False)       # the texts in the index's order: references for the 27B reader (exp135)
say("saved", {f: round(os.path.getsize("/kaggle/working/index/" + f) / 2**20) for f in sorted(os.listdir("/kaggle/working/index"))})
# the model: pool passages against the other sources' answers to other prompts
three = np.isin(ix.group, np.flatnonzero(pd.Series(ix.label).groupby(ix.group).nunique() >= 3))
own = np.random.default_rng(1).choice(np.flatnonzero(three), min(QUERIES, int(three.sum())) if not DRY else 2000, replace=False)
F = []
for i in range(0, len(own), 6000):
    j = own[i:i + 6000]
    f, names = twins.features(ix.pairs(p.text.iloc[j], home=ix.group[j], source=ix.source[j]), len(j), labels)
    F.append(f.astype(np.float32))
    say("pool passages", i + len(j))
F, y, group = np.concatenate(F), ix.label[own].astype(int), ix.group[own]
u = np.unique(group)
valid = np.isin(group, np.random.default_rng(0).permutation(u)[: len(u) // 6])
sd = F.std((0, 1)) + 1e-9
cols = [i for i, m in enumerate(names) if m != "closest"]
w, off = logit(F[~valid][:, :, cols] / sd[cols], y[~valid])
v = np.arange(valid.sum())
linear = F[valid][:, :, cols] / sd[cols] @ w
m, read, best = boosted(F, y, valid)
trees = read(F[valid])
u_ = balance(y[valid])
nll = lambda z: float(-(u_ * lsm(z)[v, y[valid]]).sum() / u_.sum())
rep = dict(queries=len(own), features=len(names), linear=nll(linear + off), linear_without_offsets=nll(linear), trees=nll(trees), both=nll((twins.centred(linear) + twins.centred(trees)) / 2),
           accuracy=dict(linear=float((linear.argmax(1) == y[valid]).mean()), trees=float((trees.argmax(1) == y[valid]).mean())), rounds=m.best_iteration, seconds=round(time.time() - T0))
np.savez("/kaggle/working/model.npz", w=w, offset=off, sd=sd, cols=np.array(cols), names=np.array(names))
m.save_model("/kaggle/working/trees.txt", num_iteration=m.best_iteration)
json.dump(rep, open("/kaggle/working/report.json", "w"), indent=1)
say("REPORT", json.dumps(rep))
# the saved index gives the same votes as the one in memory
back = twins.Index.load("/kaggle/working/index")
t, h = tr.text.iloc[:40], ix.group[np.arange(40)]                   # the official passages come first in the index
assert p.source.iloc[:40].eq("official").all() and p.text.iloc[:40].tolist() == t.tolist()
f1, f2 = (twins.features(i.pairs(t, home=h), len(t), i.labels)[0] for i in (ix, back))
assert np.allclose(f1, f2, atol=1e-5)
say("reload ok")
'''


def main(dry):
    name = NAME + ("-dry" if dry else "")
    model = (ROOT / "experiments/exp134e_model.py").read_text(encoding="utf-8")
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    run = RUN.replace("__DRY__", str(dry)).replace("__VIEWS__", repr(VIEWS)).replace("__QUERIES__", str(QUERIES))
    compile(run, name, "exec")
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp134f: index and model of the topic-twin votes. Private."},
                    code("%%writefile twins.py\n" + (HERE / "twins.py").read_text(encoding="utf-8")), code("%%writefile pool_keys.py\n" + (HERE / "pool_keys.py").read_text(encoding="utf-8")),
                    code("%%writefile exp134e_model.py\n" + model), code(run)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    sys.path.insert(0, str(HERE.parent / "nlm"))
    from build_readereval import DOCKER

    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "keywords": [], "docker_image": DOCKER,
            "dataset_sources": ["oporstone/ntl-clean-pool-v1", "adisak/name-that-llm-generated-passages-18-models", "markbarney/ntl-matched-passages-five-models-1k", "kirderf/ntl-proxy-gens"],
            "kernel_sources": ["omerfarukmerey/ntl-extra-prep", "omerfarukmerey/ntl-extra2-prep"], "competition_sources": ["name-that-llm"], "model_sources": []}
    (HERE / name).mkdir(exist_ok=True)
    (HERE / name / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / name / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", name)


if __name__ == "__main__":
    main("--dry" in sys.argv)
