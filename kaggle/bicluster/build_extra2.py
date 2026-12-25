"""exp136: passages that appeared after exp129's survey (private CPU kernel ntl-extra2-prep), same columns as extra_pool.parquet.

r0cking/ntl-targeted-sibling-harvest-v1 (CC0, 2026-12-25): GLM-5.3, Flash, Kimi-K3 and Qwen3.8-max on prompts of arxitekton and
    willrice; its rows on jamesweatherhead's prompts are left out (they are the exam's).
jnliang/ntl-v116-pair-data (CC0, 2026-12-25), train_v116_pair_pool: what the pool lacks, without its official, jamesweatherhead and
    kirderf rows (evaluation) and without anything the evaluation sets hold.
A prompt that the pool knows gets the pool's key, so that the new answers complete its panels.

    python kaggle/bicluster/build_extra2.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "ntl-extra2-prep"
RUN = r'''import glob, os, re, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
wc = lambda s: s.astype(str).str.split().str.len()
files = [p for p in glob.glob("/kaggle/input/**/*", recursive=True) if os.path.isfile(p)]
find = lambda end, piece="": next(p for p in files if p.endswith(end) and piece in p)
tr = pd.read_csv(find("train.csv", "name-that-llm"), dtype={"id": str})
LAB = sorted(tr.model.unique())
pool = pd.read_parquet(find("clean_pool_v1.parquet"))
extra, stack = pd.read_parquet(find("extra_pool.parquet")), pd.read_parquet(find("stack_rows.parquet"))
held = set(tr.text.map(norm)) | set(pool.text.map(norm)) | set(extra.text.map(norm)) | set(stack.text.map(norm)) | set(stack.text_raw.map(norm))
judged = set(tr.text.map(norm)) | set(stack.text.map(norm)) | set(stack.text_raw.map(norm))
for piece in ("18-model-verified-corpus", "ntl-proxy-gens"):
    for p in files:
        if piece in p and p.endswith((".parquet", ".csv")):
            d = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p, low_memory=False)
            for c in d.columns:
                if d[c].dtype == object and wc(d[c]).median() > 35:
                    t = {norm(x) for x in d[c]}
                    held |= t; judged |= t
say("held texts", len(held))
# prompts of the pool by their wording (crtproduction's table: canonical id, text)
pr = pd.read_parquet(find("prompts.parquet"))
canon = dict(zip(pr.prompt_text.map(norm), pr.prompt_canon))
parts = []
a = pd.read_parquet(find("passages.parquet", "targeted-sibling"))
a = a[a.is_host_clean & ~a.prompt_source.str.startswith("james") & a.model.isin(LAB) & wc(a.text).between(36, 275)]
k = a.prompt.map(norm).map(canon)
say("r0cking", len(a), "rows; prompts known to the pool", round(float(k.notna().mean()), 3), a.model.value_counts().to_dict())
parts.append(pd.DataFrame(dict(text=a.text, model=a.model, prompt_key=np.where(k.notna(), "C:" + k.fillna(""), "R0:" + a.prompt_id.astype(str)), source_dataset="r0cking/ntl-targeted-sibling-harvest-v1")))
b = pd.read_parquet(find("train_v116_pair_pool.parquet"))
out = b.source_dataset.str.contains("official|jamesweatherhead|kirderf")
b = b[b.model.isin(LAB)].assign(n=b.text.map(norm))
# a prompt of theirs whose other answers the pool holds gets the pool's key
pk = np.where(pool.prompt_canon.fillna("") != "", "C:" + pool.prompt_canon.fillna(""), "")
of = dict(zip(pool.text.map(norm), pk))
b["pool_key"] = b.n.map(of).fillna("")
key = b[b.pool_key != ""].groupby("src_pkey").pool_key.agg(lambda v: v.value_counts().index[0])
same = b[b.pool_key != ""].groupby("src_pkey").pool_key.nunique()
key = key[same == 1]
c = b[~out.reindex(b.index) & ~b.n.isin(held) & wc(b.text).between(36, 275)]
k = c.src_pkey.map(key)
say("jnliang: new rows", len(c), "| prompts known to the pool", round(float(k.notna().mean()), 3), c.source_dataset.value_counts().head(12).to_dict())
one = c.src_pkey.str.split("|||", regex=False).str[-1].isin(["", "nan", "None"])
parts.append(pd.DataFrame(dict(text=c.text, model=c.model, prompt_key=np.where(k.notna(), k.fillna(""), "JN:" + c.src_pkey.astype(str)), source_dataset=c.source_dataset.to_numpy()))[~one.to_numpy()])
d = pd.concat(parts, ignore_index=True)
n = d.text.map(norm)
d = d[~n.isin(held) & ~n.duplicated()].reset_index(drop=True)
# a prompt group that holds a judged passage is a judged prompt: its other answers stay out
bad = set(b.src_pkey[b.n.isin(judged)])
d = d[~d.prompt_key.isin({"JN:" + x for x in bad} | {key[x] for x in bad if x in key.index})].reset_index(drop=True)
size = d.groupby("prompt_key").text.transform("size")
d = d[size <= 60].reset_index(drop=True)
# the pool author's check: how often a classifier fitted on the official passages names the label, against the pool's rate
vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=300000)
clf = LogisticRegression(C=8.0, max_iter=400).fit(vec.fit_transform(tr.text), tr.model)
hit = lambda x: (clf.predict(vec.transform(x.text.astype(str))) == x.model.to_numpy()).astype(float)
some = pool[wc(pool.text).between(36, 275)].groupby("model", group_keys=False).sample(1500, random_state=0)
usual = some.assign(hit=hit(some)).groupby("model").hit.mean()
d["hit"] = hit(d)
cell = d.groupby(["source_dataset", "model"]).hit.agg(["mean", "size"]).reset_index()
cell["usual"] = cell.model.map(usual)
cell["fidelity"] = (cell["mean"] * cell["size"] + 20 * cell.usual) / (cell["size"] + 20) / cell.usual.clip(lower=0.02)        # small cells lean on the usual rate
print(cell.round(3).to_string())
d = d.merge(cell[["source_dataset", "model", "fidelity"]], on=["source_dataset", "model"])[["text", "model", "prompt_key", "source_dataset", "fidelity"]]
d.to_parquet("/kaggle/working/extra2.parquet", index=False)
say("written", len(d), "passages of", d.prompt_key.nunique(), "prompts;", round(float(d.prompt_key.str.startswith("C:").mean()), 3), "on prompts of the pool;", d.model.value_counts().to_dict(), "| fidelity >= 0.6:", int((d.fidelity >= 0.6).sum()))
'''


def main():
    compile(RUN, NAME, "exec")
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": f"# {NAME}\n\nexp136: new public passages for the trainer. Private."},
                    {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": RUN}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    meta = {"id": f"omerfarukmerey/{NAME}", "title": NAME, "code_file": f"{NAME}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "keywords": [], "dataset_sources": ["r0cking/ntl-targeted-sibling-harvest-v1", "jnliang/ntl-v116-pair-data", "oporstone/ntl-clean-pool-v1", "crtproduction/name-that-llm-open-pool",
                                                                          "jamesweatherhead/name-that-llm-18-model-verified-corpus", "kirderf/ntl-proxy-gens"],
            "kernel_sources": ["omerfarukmerey/ntl-extra-prep"], "competition_sources": ["name-that-llm"], "model_sources": []}
    (HERE / NAME).mkdir(exist_ok=True)
    (HERE / NAME / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / NAME / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", NAME)


if __name__ == "__main__":
    main()
