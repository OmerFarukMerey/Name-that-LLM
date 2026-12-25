"""exp134d: topic twins for the official passages, with the twins that a hidden prompt would find.

Our pool was purged of official train topics, so official passages find no close twin in it; hidden prompts were never purged.
crtproduction's Open Pool v23 keeps such prompts and flags the ones regenerated from (reconstructed) train prompts. Index = Open Pool
without the regenerated ones and without sources that aim at train topics (their share of near-train prompts stands out).

    PYTHONPATH=src:experiments python kaggle/bicluster/build_twin_official.py      -> ntl-twin-official (private, CPU)
Output: pairs_official.npz (exp134b's table for the 2,699 official passages), near_by_source.csv
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = "ntl-twin-official"
RUN = r'''import glob, os, time
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
find = lambda pat, piece="": next(p for p in sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True)) if piece in p)
tr = pd.read_csv(find("train.csv", "name-that-llm"), dtype={"id": str})
assert len(tr) == 2699
P = pd.read_parquet(find("ntl_open_pool.parquet"))
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
official = set(map(norm, tr.text))
P = P[P.model.isin(set(tr.model)) & P.text.str.split().str.len().between(36, 280) & ~P.text.map(norm).isin(official)].reset_index(drop=True)
P["pk"] = np.where(P.prompt_canon.fillna("").astype(str) != "", "C:" + P.prompt_canon.fillna("").astype(str), "G:" + P.prompt_group.fillna("").astype(str))
size = P.groupby("pk").text.transform("size")
P = P[(size <= 300) & (P.pk != "G:")].reset_index(drop=True)
regen, near = P.flag_train_prompt_regen.fillna(False).astype(bool), P.flag_near_train_prompt.fillna(False).astype(bool)
say("open pool passages with a prompt", len(P), "| regenerated train prompts", int(regen.sum()), "| near a train prompt", int(near.sum()), "| both", int((regen & near).sum()))
one = P.assign(regen=regen, near=near).drop_duplicates(["source_dataset", "pk"])
src = one[~one.regen].groupby("source_dataset").agg(prompts=("pk", "size"), near=("near", "mean"), sim=("max_sim_train_prompt", "median"), high=("max_sim_train_prompt", lambda v: (v >= 0.5).mean())).sort_values("near", ascending=False)
src.round(4).to_csv("/kaggle/working/near_by_source.csv")
print(src[src.prompts >= 30].round(3).to_string())
total = one[~one.regen].drop_duplicates("pk")
print("prompts", len(total), "| near", round(total.near.mean(), 4), "=", int(total.near.sum()), "prompts for 150 train prompts; by similarity to a train prompt:",
      {t: int((total.max_sim_train_prompt >= t).sum()) for t in (0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8)})
usual = src[src.prompts >= 30].near.median()
aim = set(src.index[(src.near > max(3 * usual, 0.03)) & (src.prompts >= 10)])
say("usual share of near-train prompts in a source", round(float(usual), 4), "| left out as aiming at train topics:", sorted(aim))
keep = ~regen & ~P.source_dataset.isin(aim)
# a source of its own prompts may still share a prompt with a regenerating one: such prompts go too
bad = set(P.pk[regen])
keep &= ~P.pk.isin(bad)
pool = P[keep].reset_index(drop=True)
ok = pool.pk.map(pool.groupby("pk").model.nunique()) >= 3
pool = pool[ok].reset_index(drop=True)
code, names = pd.factorize(pool.pk)
labels = sorted(tr.model.unique())
ix = {l: i for i, l in enumerate(labels)}
y = pool.model.map(ix).to_numpy()
near = pool.flag_near_train_prompt.fillna(False).astype(bool).to_numpy()
say("index:", len(pool), "passages,", len(names), "prompts,", int(pd.Series(near).groupby(code).any().sum()), "of them near a train prompt")
Q = tr
TOP = 80
topic = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=3, max_df=0.03, max_features=250000, dtype=np.float32)
A = topic.fit_transform(pool.text)
M = sparse.csr_matrix((np.ones(len(pool), np.float32), (code, np.arange(len(pool)))), shape=(len(names), len(pool)))
C = sparse.diags(1 / np.asarray(M.sum(1)).ravel()) @ M @ A
CT = (sparse.diags(1 / np.maximum(np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()), 1e-9)) @ C).T.tocsr()
X = topic.transform(Q.text)
where = pd.Series(np.arange(len(pool))).groupby(code).indices
qi, pi, gi, cs = [], [], [], []
for a in range(0, len(Q), 500):
    sim = (X[a:a + 500] @ CT).tocsr()
    for i in range(sim.shape[0]):
        row = sim.getrow(i)
        o = np.argsort(-row.data)[:TOP]
        o = o[row.data[o] >= 0.08]
        for r, j in enumerate(o):
            m = where[row.indices[j]]
            qi.append(np.full(len(m), a + i)), pi.append(m), gi.append(np.full(len(m), r)), cs.append(np.full(len(m), row.data[j], np.float32))
qi, pi, gi, cs = (np.concatenate(v) for v in (qi, pi, gi, cs))
best = np.zeros(len(Q)); np.maximum.at(best, qi, cs)
say("pairs", len(qi), "| closest prompt: quantiles", np.quantile(best, [.1, .25, .5, .75, .9]).round(2).tolist(), "| above 0.35 / 0.45 / 0.55:", [(best > t).mean().round(3) for t in (.35, .45, .55)])
out = dict(q=qi.astype(np.int32), g=gi.astype(np.int16), close=cs, label=y[pi].astype(np.int8), query_label=Q.model.map(ix).to_numpy().astype(np.int8), query_set=np.full(len(Q), "official"), query_id=Q.id.to_numpy().astype("U"),
           near=near[pi], ratio=np.log(pool.text.str.split().str.len().to_numpy()[pi] / Q.text.str.split().str.len().to_numpy()[qi]).astype(np.float16), labels=np.array(labels), row=pi.astype(np.int32))
__VIEWS__
for name, (f, args) in VIEWS.items():
    args = dict(args)
    if args.pop("hashed", False):
        v = HashingVectorizer(alternate_sign=False, norm=None, dtype=np.float32, **args)
        w = TfidfTransformer(sublinear_tf=True)
        F = w.fit_transform(v.transform(pool.text.map(f))).tocsr().astype(np.float32)
        G = w.transform(v.transform(Q.text.map(f))).tocsr().astype(np.float32)
    else:
        v = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, **args)
        F = v.fit_transform(pool.text.map(f)).tocsr()
        G = v.transform(Q.text.map(f)).tocsr()
    s = np.zeros(len(qi), np.float32)
    for a in range(0, len(qi), 200000):
        s[a:a + 200000] = np.asarray(F[pi[a:a + 200000]].multiply(G[qi[a:a + 200000]]).sum(1)).ravel()
    out["v_" + name] = s.astype(np.float16)
    say(name, F.shape)
    del F, G
    np.savez("/kaggle/working/pairs_official.npz", **out)
'''


def main():
    b = (ROOT / "experiments/exp134b_pairs.py").read_text(encoding="utf-8")
    views = b[b.index('WORD = r"'):b.index("def load(S):")].rstrip()
    m = (ROOT / "experiments/exp133_official_style.py").read_text(encoding="utf-8")
    helper = "import re\n" + m[m.index('FUNCTION = set("'):m.index("def numbers(texts):")].rstrip() + "\n"
    run = helper + RUN.replace("__VIEWS__", views)
    compile(run, NAME, "exec")
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": f"# {NAME}\n\nexp134d: topic twins for the official passages. Private."}, code(run)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    meta = {"id": f"omerfarukmerey/{NAME}", "title": NAME, "code_file": f"{NAME}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "keywords": [], "dataset_sources": ["crtproduction/name-that-llm-open-pool"], "kernel_sources": [], "competition_sources": ["name-that-llm"], "model_sources": []}
    (HERE / NAME).mkdir(exist_ok=True)
    (HERE / NAME / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / NAME / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", NAME, len(run))


if __name__ == "__main__":
    main()
