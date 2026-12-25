"""exp134j: the vote model of the topic twins, fitted in a private CPU kernel of its own on the finished index (ntl-twins-index).

Four times the passages of the index's own model (the learning curve still falls at 40,000: exp134i), and next to the 18-way models a
second set of trees whose softmax runs inside the author's family only. Votes for the judged sets (official, stack, clean fresh rows,
exam) come from the full index with the set's own source left out.

    PYTHONPATH=src:kaggle/nlm python kaggle/bicluster/build_twins_model.py [--dry]     -> ntl-twins-model
Output: model.npz (linear weights), trees.txt (18-way), trees_family.txt, report.json, votes.npz ({set}__{part}: linear, trees, family)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "ntl-twins-model"
QUERIES = 192000
RUN = r'''import gc, glob, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "/kaggle/working")
import twins, twins_fit as T
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
find = lambda pat, piece="": next(p for p in sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True)) if piece in p)
DRY, QUERIES = __DRY__, __QUERIES__
folder = os.path.dirname(os.path.dirname(find("index/index.json", "ntl-twins-index")))
x = twins.Index.load(folder + "/index")
p = pd.read_parquet(folder + "/passages.parquet")
labels, fam = x.labels, twins.families(x.labels)
assert len(p) == len(x.label) and (p.model.to_numpy() == np.array(labels)[x.label]).all()
sources = {str(s): i for i, s in enumerate(x.sources)}
say("index", len(p), "passages, views", list(x.mat))
# the judged sets, their own source left out (and their own prompt with it: no other source holds it, but for the known fresh rows)
tr = pd.read_csv(find("train.csv", "name-that-llm"), dtype={"id": str})
st = pd.read_parquet(find("stack_rows.parquet"))
ex = pd.read_parquet(find("validation_vault_2700.parquet"))
g = pd.read_csv(find("ntl_kgen_all.csv"), low_memory=False)
judged = {"official": (tr.id, tr.text, tr.model, "official"), "stack": (st.id, st.text, st.model, "jessieyang22/name-that-llm-generated-passages"), "exam": (ex.id, ex.text, ex.model, "")}
g = g[(g.passed_filter == True) & (g.finish.fillna("stop") == "stop") & g.text.notna()]
judged["kirderf"] = (g.prompt_id.astype(str) + "|" + g.model + "|" + g.words.astype(str), g.text, g.model, "kirderf/ntl-proxy-gens")
if DRY:
    judged = {k: tuple(v.iloc[:200] if hasattr(v, "iloc") else v for v in t) for k, t in judged.items()}
elif len(g) > 20000:
    judged["kirderf"] = tuple(v.iloc[:20000] if hasattr(v, "iloc") else v for v in judged["kirderf"])
H, votes = {}, {}
for k, (ids, text, model, source) in judged.items():
    parts = []
    for i in range(0, len(text), 6000):
        t = text.iloc[i:i + 6000].astype(str)
        P = x.pairs(t, source=np.full(len(t), sources.get(source, -2)), home=np.full(len(t), -1))
        f, names = twins.features(P, len(t), labels)
        parts.append(f.astype(np.float32))
    H[k] = np.concatenate(parts)
    votes[k + "__ids"], votes[k + "__y"], votes[k + "__closest"] = ids.to_numpy().astype("U"), model.map({l: i for i, l in enumerate(labels)}).to_numpy(), H[k][:, 0, -1]
    say(k, H[k].shape, "closest prompt, median", round(float(np.median(votes[k + "__closest"])), 3), "source known" if source in sources else "no source to leave out")
    np.savez("/kaggle/working/votes.npz", labels=np.array(labels), **votes)
# the training passages: answers of prompts with three models or more, against the other sources' answers to other prompts
three = np.isin(x.group, np.flatnonzero(pd.Series(x.label).groupby(x.group).nunique() >= 3)) & (x.source != sources.get("official", -9))
own = np.random.default_rng(2).choice(np.flatnonzero(three), min(QUERIES, int(three.sum())) if not DRY else 3000, replace=False)
F = np.zeros((len(own), 18, len(names)), np.float32)
for i in range(0, len(own), 6000):
    j = own[i:i + 6000]
    F[i:i + 6000] = twins.features(x.pairs(p.text.iloc[j], home=x.group[j], source=x.source[j]), len(j), labels)[0]
    if i % 24000 == 0:
        say("pool passages", i + len(j), "of", len(own))
y, group = x.label[own].astype(int), x.group[own]
del x
gc.collect()
u = np.unique(group)
valid = np.isin(group, np.random.default_rng(0).permutation(u)[: len(u) // 8])
sd, cols = F.std((0, 1)) + 1e-9, np.array([i for i, m in enumerate(names) if m != "closest"])
rep = dict(queries=len(own), valid=int(valid.sum()), chance_family=T.nll(np.zeros((int(valid.sum()), 18)), y[valid], fam))
def done(name, z):
    acc = lambda s: float(np.average(s.argmax(1) == y[valid], weights=T.balance(y[valid])))
    rep[name] = dict(nll=T.nll(z, y[valid]), nll_family=T.nll(z, y[valid], fam), accuracy=acc(z), accuracy_family=acc(z + T.shut(fam)[y[valid]]))
    say(name, json.dumps(rep[name]))
    json.dump(rep, open("/kaggle/working/report.json", "w"), indent=1)
some = np.random.default_rng(3).permutation(np.flatnonzero(~valid))[:60000]                       # the linear part has 61 weights
w, off = T.logit(F[some][:, :, cols] / sd[cols], y[some])
np.savez("/kaggle/working/model.npz", w=w, offset=off, sd=sd, cols=cols, names=np.array(names))
lin = lambda G: G[:, :, cols] / sd[cols] @ w
done("linear", lin(F[valid]))
over = dict(learning_rate=0.05 if DRY else 0.04, num_leaves=63, min_data_in_leaf=800, num_threads=os.cpu_count())
m, read = {}, {}
for name, f in (("trees_family", fam), ("trees", None)):
    m[name], read[name] = T.boosted(F, y, valid, fam=f, rounds=60 if DRY else 2500, log=say, **over)
    m[name].save_model(f"/kaggle/working/{name}.txt", num_iteration=m[name].best_iteration)
    rep[name + "_rounds"] = m[name].best_iteration
    done(name, read[name](F[valid]))
    for k in H:
        votes[f"{k}__{name}"] = read[name](H[k]).astype(np.float32)
for k in H:
    votes[k + "__linear"] = lin(H[k]).astype(np.float32)
np.savez("/kaggle/working/votes.npz", labels=np.array(labels), **votes)
z = twins.combine(lin(F[valid]), read["trees"](F[valid]), read["trees_family"](F[valid]), labels)
done("family", z)
say("DONE", json.dumps(rep))
'''


def main(dry):
    name = NAME + ("-dry" if dry else "")
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    run = RUN.replace("__DRY__", str(dry)).replace("__QUERIES__", str(QUERIES))
    compile(run, name, "exec")
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp134j: the vote model of the topic twins. Private."}]
          + [code(f"%%writefile {f}\n" + (HERE / f).read_text(encoding="utf-8")) for f in ("twins.py", "twins_fit.py")] + [code(run)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    sys.path.insert(0, str(HERE.parent / "nlm"))
    from build_readereval import DOCKER

    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "keywords": [], "docker_image": DOCKER, "dataset_sources": ["kirderf/ntl-proxy-gens", "jamesweatherhead/name-that-llm-18-model-verified-corpus"],
            "kernel_sources": ["omerfarukmerey/ntl-twins-index", "omerfarukmerey/ntl-extra-prep"], "competition_sources": ["name-that-llm"], "model_sources": []}
    (HERE / name).mkdir(exist_ok=True)
    (HERE / name / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / name / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", name)


if __name__ == "__main__":
    main("--dry" in sys.argv)
