"""exp122: borrowed mates for passages that are alone in their prompt group.

A mate from the passage's own prompt by another model gives a cluster reader +0.047 (exp114); a passage without one could
borrow answers of the public pool to the most similar prompt. Their authors are known, so models that the base blend holds
possible for the passage are avoided (a mate by the passage's own author costs 0.19). `near`: the most similar pool prompt;
`far`: the most similar one below 0.25, the similarity official passages find (median 0.19, kirderf's 0.37).

    python kaggle/bicluster/build_borrow.py      -> ntl-borrow-prep (CPU: rows.csv) and ntl-bicl-borrow (GPU: the Phi-4 reader)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
from build_fresheval import FRESH  # noqa: E402
from build_pairs import DOCKER, READERS  # noqa: E402
from build_readereval import SEED, SOURCE  # noqa: E402

HERE = Path(__file__).resolve().parent
ROWS = 600

PREP = r'''import glob, os, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
T0 = time.time()
find = lambda pat, piece="": next(p for p in sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True)) if piece in p)
f = pd.read_csv("/kaggle/temp/freshdata/test.csv", dtype={"id": str}).merge(pd.read_csv("/kaggle/working/fresh_truth.csv", dtype={"id": str}), on="id")
z = np.load(find("terms.npz", "fresheval"), allow_pickle=False)
assert z["ids"].astype(str).tolist() == f.id.tolist()
LEAN = ("ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean")
lp = [z[k].astype(float) for k in z.files if k.startswith("lp__") and not any(k[4:] == d or k[4:].startswith(d + "_") for d in LEAN)]
s = sum(lp) / max(1, sum(np.abs(v).max() > 0 for v in lp)) / 1.6                    # the lean base blend at its best temperature
P = np.exp(s - s.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
labels = z["labels"].astype(str).tolist()
p = pd.read_parquet(find("clean_pool_v1.parquet"))
p = p[~p.source_dataset.str.startswith(("kirderf/", "coltondowning/")) & p.text.str.split().str.len().between(36, 260)].reset_index(drop=True)
key = np.where(p.prompt_canon.fillna("") != "", "C:" + p.prompt_canon.fillna(""), "G:" + p.prompt_group.fillna("").astype(str)).astype(object).astype(str)
size = pd.Series(key).map(pd.Series(key).value_counts()).to_numpy()
many = pd.Series(key).map(p.groupby(key).model.nunique()).to_numpy()
ok = (size <= 300) & (key != "G:") & (many >= 4)
p, key = p[ok].reset_index(drop=True), key[ok]
code, _ = pd.factorize(key)
members = {c: v for c, v in pd.Series(np.arange(len(p))).groupby(code).indices.items()}
print("pool passages in prompts with 4+ authors", len(p), "prompts", len(members), flush=True)
v = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_df=0.05, max_features=300000)
X = v.fit_transform(p.text)
rng = np.random.default_rng(5)
pick = np.sort(rng.choice(len(f), __ROWS__, replace=False))
S = (v.transform(f.text.iloc[pick]) @ X.T).tocsr()
words, model = p.text.str.split().str.len().to_numpy(), p.model.to_numpy()
rows, group, sims = [], 0, []
def put(item, setting, texts):
    global group
    order = rng.permutation(len(texts))
    for i in order:
        rows.append(dict(id=f"b{len(rows):06d}", item=int(item), setting=setting, group=group, role="x" if i == 0 else "mate", model=texts[i][1], text=texts[i][0]))
    group += 1
for n, i in enumerate(pick):
    r = S.getrow(n)
    g = pd.Series(r.data).groupby(code[r.indices]).agg(lambda a: np.sort(a)[-3:].mean()).sort_values(ascending=False)
    x = (f.text[i], f.model[i])
    put(i, "alone", [x])
    for name, best in (("near", g.index[0]), ("far", next((c for c in g.index if g[c] <= 0.25), g.index[-1]))):
        idx = members[best]
        mates = []
        for m in sorted(set(model[idx]), key=lambda m: P[i, labels.index(m)]):          # the least likely authors first
            c = idx[model[idx] == m]
            j = c[np.argmin(np.abs(np.log(words[c] / f.words[i])))]
            mates.append((p.text[j], m))
            if len(mates) == 3:
                break
        put(i, name + "1", [x] + mates[:1])
        put(i, name + "3", [x] + mates)
        sims.append(dict(item=int(i), kind=name, sim=float(g[best]), hit=f.model[i] in [m for _, m in mates]))
out = pd.DataFrame(rows)
out.to_csv("/kaggle/working/borrow_rows.csv", index=False)
q = pd.DataFrame(sims)
q.to_csv("/kaggle/working/borrow_sims.csv", index=False)
print(len(out), "rows", group, "groups; words", int(out.text.str.split().str.len().sum()), "|", q.groupby("kind").sim.describe().round(3).to_dict("index"), "| a mate by the passage's own author:", q.groupby("kind").hit.mean().round(3).to_dict(), f"| {time.time() - T0:.0f} s")
'''

READ = r'''import glob, json, os, time
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np, pandas as pd
import bicl_reader as R
T0 = time.time()
log = lambda *x: print(f"[{time.time() - T0:6.0f}s]", *x, flush=True)
f = pd.read_csv(glob.glob("/kaggle/input/**/borrow_rows.csv", recursive=True)[0], dtype={"id": str})
comp = next(c for c in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(c + "/train.csv"))
labels = sorted(pd.read_csv(comp + "/train.csv", usecols=["model"]).model.unique())
base = os.path.dirname(sorted(q for q in glob.glob("/kaggle/input/**/config.json", recursive=True) if "__PIECE__" in q)[0])
root = next(r for r in ("/kaggle/input/datasets/stupidxie/ntl-v24-assets", "/kaggle/input/ntl-v24-assets") if os.path.isdir(r))
spec = dict(name="phi4", path=base, ckpt=f"{root}/__CKPT__/__CKPT__", quant_4bit=False, labels=labels, max_cluster_tokens=1280)
cfg = json.load(open(spec["ckpt"] + "/meta.json"))["cfg"]
model = R.load_model(base, log)
log("LoRA pairs", R.merge_lora(model, spec["ckpt"] + "/adapter/adapter_model.safetensors", cfg["alpha"] / cfg["r"]))
y = f.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
for name in ("alone", "far3", "near3", "far1", "near1"):
    i = np.flatnonzero((f.setting == name).to_numpy())
    r = R.predict(spec, f.text.iloc[i].tolist(), f.group.to_numpy()[i], log, model=model)
    np.savez(f"/kaggle/working/borrow_{name}.npz", ids=f.id.values[i].astype("U"), plain=r["plain"], cent=r["cent"], multi=r["multi"])
    x = (f.role == "x").to_numpy()[i]
    log("SETTING", name, "accuracy of the passages", round(float((r["plain"].argmax(1) == y[i])[x].mean()), 4), "rows", int(x.sum()))
print("DONE")
'''


def write(name, title, cells, **meta):
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\n{title}. Private experiment."}] + [code(c) for c in cells],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    m = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
         "enable_tpu": False, "enable_internet": False, "competition_sources": ["name-that-llm"], "docker_image": DOCKER, "keywords": [], **meta}
    (out / "kernel-metadata.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print("built", name)


if __name__ == "__main__":
    write("ntl-borrow-prep", "exp122: pool passages as mates for single passages, chosen on the CPU", [FRESH.replace("__SEED__", str(SEED)), PREP.replace("__ROWS__", str(ROWS))],
          enable_gpu=False, dataset_sources=["kirderf/ntl-proxy-gens", "oporstone/ntl-clean-pool-v1"], kernel_sources=[SOURCE], model_sources=[])
    ck, model, piece = READERS["phi4"]
    write("ntl-bicl-borrow", "exp122: the Phi-4 reader on single passages with borrowed mates",
          ["%%writefile bicl_reader.py\n" + (HERE / "bicl_reader.py").read_text(encoding="utf-8"), READ.replace("__CKPT__", ck).replace("__PIECE__", piece)],
          enable_gpu=True, machine_shape="NvidiaTeslaT4", dataset_sources=["stupidxie/ntl-v24-assets", "lightningv08/ntl-olmo2-native24-final-inference-assets"],
          kernel_sources=["omerfarukmerey/ntl-borrow-prep"], model_sources=[model])
