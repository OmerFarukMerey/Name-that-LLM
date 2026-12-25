"""exp139: labelled topic twins as company for the published cluster readers, without any training.

The readers compare the answers in a cluster and assume that their authors differ (exp114: a mate from the passage's own prompt +0.047, a
mate by the same author -0.19); they have read the pool, so the author of a pool answer is no secret to them. Two uses of the pool's
answers to a near-twin prompt (exp134), on the fresh rows whose own prompt no source holds:

  own              the pipeline's prompt groups, as the submissions read them
  own2 / own4      the same groups with two / four answers to the closest prompt by models that the mix rules out for every member
  hyp              an open passage and its likely authors: once per candidate, next to the answers of the other candidates to one
                   twin prompt. Only for the true author are all authors of that cluster different.

    PYTHONPATH=src:experiments:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_company.py rows <scratch dir>      -> ntl-company-rows/ (private dataset)
    PYTHONPATH=src:experiments:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_company.py kernel                  -> ntl-company (GPU, the Phi-4 reader)
Analysis: experiments/exp139_company.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
from build_borrow import write  # noqa: E402
from build_pairs import READERS  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "ntl-company-rows"
LEAST, OUT, OPEN, WORDS = 0.15, 0.02, 0.95, 780          # closeness of a twin, "ruled out", "open", words in a cluster


def rows(S):
    import numpy as np
    import pandas as pd

    import exp128_learned_stack as E
    import exp134b_pairs as P

    r = E.load(S + "/fe_s3", S + "/re_mistral", S + "/qwen32_nf4")
    X, _, w0 = E.features(r)
    s = np.tensordot(w0, X, 1)
    prob = np.exp(s - np.logaddexp.reduce(s, 1, keepdims=True))
    labels = list(r.labels)
    with np.load(S + "/fe_s3/terms.npz", allow_pickle=False) as z:
        groups, ids = z["groups"], z["ids"].astype(str)
        assert z["labels"].astype(str).tolist() == labels
    pool, _, sets = P.load(S)
    f = sets["fresh"]
    assert f.id.astype(str).tolist() == ids.tolist()
    clean = ~np.load(S + "/fresh_known.npy")
    with np.load(S + "/exp134_pairs.npz", allow_pickle=False) as z:
        assert z["labels"].astype(str).tolist() == labels
        q = z["q"]
        n = int(np.searchsorted(q, len(f)))                             # the fresh rows come first
        assert (np.diff(q[: n + 1]) >= 0).all() and q[n] == len(f)
        d = pd.DataFrame(dict(q=q[:n], g=z["g"][:n], close=z["close"][:n], label=z["label"][:n], row=z["row"][:n]))
    # `g` numbers the prompts of one passage; the pool's own prompt number is needed to compare the members of a group
    _, key, _ = P.load(S)
    code, _ = pd.factorize(key)
    d["prompt"] = code[d.row]
    d = d[clean[d.q.to_numpy()] & (d.close >= LEAST)]
    words, pw = f.text.str.split().str.len().to_numpy(), pool.text.str.split().str.len().to_numpy()
    assert (pool.model.to_numpy()[d.row] == np.array(labels)[d.label]).all()
    by = {i: v for i, v in d.groupby("q")}
    rng = np.random.default_rng(11)
    out, info, count = [], [], [0]

    def put(setting, members, mates, **more):
        """members: numbers of fresh rows; mates: rows of the pool"""
        t = [("x", int(i)) for i in members] + [("mate", int(j)) for j in mates]
        for k in rng.permutation(len(t)):
            role, i = t[k]
            out.append(dict(id=f"c{len(out):06d}", setting=setting, group=count[0], role=role, item=i, model=f.model[i] if role == "x" else pool.model[i], text=f.text[i] if role == "x" else pool.text[i], **more))
        count[0] += 1

    def nearest(c, length):
        """One answer per author, the one nearest in length."""
        c = c.assign(off=np.abs(np.log(pw[c.row.to_numpy()] / length))).sort_values("off").drop_duplicates("label")
        return {int(a): int(b) for a, b in zip(c.label, c.row)}

    for g in np.unique(groups[clean]):
        m = np.flatnonzero((groups == g) & clean)
        put("own", m, [], hyp="")
        c = pd.concat([by[i] for i in m if i in by]) if any(i in by for i in m) else None
        got = []
        if c is not None:
            near = c.drop_duplicates(["q", "prompt"]).groupby("prompt").close.sum().sort_values(ascending=False) / len(m)
            top = prob[m].max(0)
            for t in near.index[:3]:
                a = nearest(c[c.prompt == t].drop_duplicates("row"), words[m].mean())
                for l in sorted(a, key=lambda l: top[l]):
                    if top[l] < OUT and l not in [x[0] for x in got] and len(got) < 4:
                        got.append((l, a[l], float(near[t])))
                if len(got) >= 4:
                    break
        for k in (2, 4):
            use = []
            for l, j, v in got[:k]:
                if words[m].sum() + sum(pw[b] for b in use) + pw[j] <= WORDS and len(m) + len(use) < 8:
                    use.append(j)
            put(f"own{k}", m, use, hyp="")
            info.append(dict(kind=f"own{k}", group=int(g), size=len(m), mates=len(use), close=got[0][2] if got else 0.0))
    for i in np.flatnonzero(clean & (prob.max(1) < OPEN)):
        cand = [int(l) for l in np.argsort(-prob[i])[:4] if prob[i, l] >= 0.01]
        if i not in by or len(cand) < 2:
            continue
        c, best = by[i], None
        for t, v in c[c.label.isin(cand)].groupby("prompt"):
            have = v.label.nunique()
            if have >= 2:
                score = v.close.iloc[0] * (1.0 if have == len(cand) else 0.85 if have == len(cand) - 1 else 0.7)
                if best is None or score > best[0]:
                    best = (score, t, float(v.close.iloc[0]))
        if best is None:
            continue
        a = nearest(c[(c.prompt == best[1]) & c.label.isin(cand)], words[i])
        for l in a:
            put("hyp", [i], [j for k, j in a.items() if k != l], hyp=labels[l])
        info.append(dict(kind="hyp", group=int(i), size=1, mates=len(a), close=best[2]))
    out, info = pd.DataFrame(out), pd.DataFrame(info)
    DATA.mkdir(exist_ok=True)
    out.to_parquet(DATA / "rows.parquet", index=False)
    info.to_csv(DATA / "info.csv", index=False)
    json.dump(dict(title="ntl-company-rows", id="omerfarukmerey/ntl-company-rows", licenses=[dict(name="other")]), open(DATA / "dataset-metadata.json", "w"))
    out["words"] = out.text.str.split().str.len()
    print(out.groupby("setting").agg(rows=("id", "size"), groups=("group", "nunique"), words=("words", "sum")).to_string())
    print(info.groupby("kind")[["mates", "close"]].describe().round(2).to_string())
    h = out[(out.setting == "hyp") & (out.role == "x")]
    print("open passages", h["item"].nunique(), "of", int((clean & (prob.max(1) < OPEN)).sum()), "| the true author among the candidates that have an answer:", round(float((h.hyp == h.model).groupby(h["item"]).any().mean()), 3))


READ = r'''import glob, json, os, time
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import numpy as np, pandas as pd
import bicl_reader as R
T0 = time.time()
log = lambda *x: print(f"[{time.time() - T0:6.0f}s]", *x, flush=True)
f = pd.read_parquet(glob.glob("/kaggle/input/**/ntl-company-rows/rows.parquet", recursive=True)[0])
comp = next(c for c in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(c + "/train.csv"))
labels = sorted(pd.read_csv(comp + "/train.csv", usecols=["model"]).model.unique())
base = os.path.dirname(sorted(q for q in glob.glob("/kaggle/input/**/config.json", recursive=True) if "__PIECE__" in q)[0])
root = next(r for r in ("/kaggle/input/datasets/stupidxie/ntl-v24-assets", "/kaggle/input/ntl-v24-assets") if os.path.isdir(r))
spec = dict(name="phi4", path=base, ckpt=f"{root}/__CKPT__/__CKPT__", quant_4bit=False, labels=labels, max_cluster_tokens=1280, max_k=8)
cfg = json.load(open(spec["ckpt"] + "/meta.json"))["cfg"]
model = R.load_model(base, log)
log("LoRA pairs", R.merge_lora(model, spec["ckpt"] + "/adapter/adapter_model.safetensors", cfg["alpha"] / cfg["r"]))
y = f.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
for name in ("own", "own2", "hyp", "own4"):                  # the most important ones first
    i = np.flatnonzero((f.setting == name).to_numpy())
    r = R.predict(spec, f.text.iloc[i].tolist(), f.group.to_numpy()[i], log, model=model)
    np.savez(f"/kaggle/working/company_{name}.npz", ids=f.id.values[i].astype("U"), plain=r["plain"], cent=r["cent"], multi=r["multi"], labels=np.array(labels))
    x = (f.role == "x").to_numpy()[i]
    log("SETTING", name, "accuracy of the fresh passages", round(float((r["plain"].argmax(1) == y[i])[x].mean()), 4), "of the pool answers", round(float((r["plain"].argmax(1) == y[i])[~x].mean()), 4) if (~x).any() else "-")
print("DONE")
'''


def kernel():
    ck, model, piece = READERS["phi4"]
    write("ntl-company", "exp139: topic twins as company for the Phi-4 reader",
          ["%%writefile bicl_reader.py\n" + (HERE / "bicl_reader.py").read_text(encoding="utf-8"), READ.replace("__CKPT__", ck).replace("__PIECE__", piece)],
          enable_gpu=True, machine_shape="NvidiaTeslaT4", dataset_sources=["stupidxie/ntl-v24-assets", "omerfarukmerey/ntl-company-rows"], kernel_sources=[], model_sources=[model])


if __name__ == "__main__":
    if sys.argv[1] == "rows":
        rows(sys.argv[2])
    else:
        kernel()
