"""exp135: topic twins read by a language model instead of counted words (exp134).

For a passage x and the answers r of the sibling models to a prompt on x's subject: how much better does a base model predict x after
reading r, and r after reading x? Centred over the siblings of that prompt, the gain is a vote for the author like exp134's
similarity. Also kept: mean hidden states of every text alone, for a similarity in the model's own space.

    PYTHONPATH=src:kaggle/nlm:experiments python kaggle/bicluster/build_twin_pmi.py refs <scratch dir>     pairs -> ntl-twin-refs/ (private dataset)
    PYTHONPATH=src:kaggle/nlm:experiments python kaggle/bicluster/build_twin_pmi.py kernel [--dry]         -> ntl-twin-pmi[-dry], private
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))

HERE = Path(__file__).resolve().parent
OWNER = "omerfarukmerey"
DATA = HERE / "ntl-twin-refs"
TOP, LEAST = 3, 0.12                    # prompts per passage, least closeness
FAMILY = lambda l: l.split("-")[0]


def refs(S):
    """Per fresh passage: the closest prompts with two or more siblings of the family our mix names, one answer per sibling (the length nearest)."""
    import numpy as np
    import pandas as pd

    import exp128_learned_stack as E

    z = np.load(S + "/exp134_pairs.npz", allow_pickle=False)
    labels = z["labels"].astype(str)
    fam = np.array([FAMILY(l) for l in labels])
    fam[fam == "kimi"] = "glm"                                              # single models join their usual confusion
    fam[fam == "qwen3.8"] = "glm"
    r = E.load(S + "/fe_s3", S + "/re_mistral", S + "/qwen32_nf4")
    X, _, w0 = E.features(r)
    guess = np.tensordot(w0, X, 1).argmax(1)
    q, g, close, lab, ratio, row = (z[k] for k in ("q", "g", "close", "label", "ratio", "row"))
    sets = z["query_set"].astype(str)
    fresh = np.flatnonzero(sets == "fresh")
    d = pd.DataFrame(dict(q=q, g=g, close=close, label=lab, off=np.abs(ratio.astype(float)), row=row))
    d = d[(d.q >= fresh[0]) & (d.q <= fresh[-1]) & (d.close >= LEAST)]
    d["q"] -= fresh[0]
    d = d[~np.load(S + "/fresh_known.npy")[d.q.to_numpy()]]                 # only prompts that no source of the pool holds
    d = d[fam[d.label.to_numpy()] == fam[guess[d.q.to_numpy()]]]
    d = d.sort_values("off").drop_duplicates(["q", "g", "label"])
    d = d[d.groupby(["q", "g"]).label.transform("size") >= 2].sort_values(["q", "g", "label"])
    d["rank"] = d.groupby("q").g.transform(lambda v: pd.factorize(v)[0])
    d = d[d["rank"] < TOP].reset_index(drop=True)
    # the texts, by the pair table's own order of the pool
    import exp134b_pairs as P

    pool = P.index_texts(S)
    truth = pd.read_csv(S + "/fe_s3/fresh_truth.csv", dtype={"id": str})
    kg = pd.read_csv(S + "/dl/kgen/ntl_kgen_all.csv", low_memory=False)
    f = truth.merge(kg[kg.passed_filter == True].drop_duplicates(["prompt_id", "model", "words"])[["prompt_id", "model", "words", "text"]], on=["prompt_id", "model", "words"], how="left")  # noqa: E712
    use = np.unique(d.row)
    d["ref"] = np.searchsorted(use, d.row)
    DATA.mkdir(exist_ok=True)
    pd.DataFrame(dict(id=f.id, text=f.text)).to_parquet(DATA / "queries.parquet", index=False)
    pd.DataFrame(dict(text=pool.text.to_numpy()[use], label=pool.model.to_numpy()[use])).to_parquet(DATA / "refs.parquet", index=False)
    assert (pool.model.to_numpy()[d.row] == labels[d.label]).all()
    d[["q", "ref", "label", "rank", "close"]].to_parquet(DATA / "pairs.parquet", index=False)
    json.dump(dict(title="ntl-twin-refs", id=f"{OWNER}/ntl-twin-refs", licenses=[dict(name="other")]), open(DATA / "dataset-metadata.json", "w"))
    words = f.text.str.split().str.len().to_numpy()[d.q].sum() + pool.text.str.split().str.len().to_numpy()[d.row].sum()
    print("queries", d.q.nunique(), "of", len(f), "| pairs", len(d), "| refs", len(use), "| million words in pairs", round(words / 1e6, 2), "| pairs per query", round(len(d) / d.q.nunique(), 1))


RUN = r'''import glob, json, os, sys, threading, time
import numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
DRY = __DRY__
find = lambda pat, piece="": next(p for p in sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True)) if piece in p)
Q, R, P = (pd.read_parquet(find(n + ".parquet", "twin-refs")) for n in ("queries", "refs", "pairs"))
if DRY:
    P = P[P.q < 6]
base = os.path.dirname(find("config.json", "/4b-base/"))
tok = AutoTokenizer.from_pretrained(base)
sep = tok("\n\n", add_special_tokens=False)["input_ids"]
q = [tok(t, add_special_tokens=False)["input_ids"][:384] for t in Q.text]
r = [tok(t, add_special_tokens=False)["input_ids"][:384] for t in R.text]
# jobs: (kind, index, context, target); a text alone has the separator as its context
used_q, used_r = np.unique(P.q), np.unique(P.ref)
jobs = [("q", int(i), sep, q[i]) for i in used_q] + [("r", int(i), sep, r[i]) for i in used_r]
jobs += [("q|r", n, r[b] + sep, q[a]) for n, (a, b) in enumerate(zip(P.q, P.ref))]
jobs += [("r|q", n, q[a] + sep, r[b]) for n, (a, b) in enumerate(zip(P.q, P.ref))]
say("queries", len(used_q), "refs", len(used_r), "pairs", len(P), "jobs", len(jobs), "tokens", sum(len(c) + len(t) for _, _, c, t in jobs))
LAYERS = (9, 18, 27, 36)
order = sorted(range(len(jobs)), key=lambda i: -(len(jobs[i][2]) + len(jobs[i][3])))
batches, cur = [], []
for i in order:                                              # equal lengths together, at most BUDGET tokens
    L = len(jobs[(cur or [i])[0]][2]) + len(jobs[(cur or [i])[0]][3])
    if cur and (len(cur) + 1) * L > 12000:
        batches.append(cur)
        cur = []
    cur.append(i)
batches.append(cur)
out, state, errors, lock = {}, {}, [], threading.Lock()
queue = list(range(len(batches)))

def work(dev):
    try:
        m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32 if DRY else torch.float16, attn_implementation="sdpa").to(dev).eval()
        if DRY:
            m.model.layers = m.model.layers[:2]
        n = 0
        while True:
            with lock:
                if not queue:
                    return
                b = batches[queue.pop(0)]
            L = max(len(jobs[i][2]) + len(jobs[i][3]) for i in b)
            ids, att = torch.zeros((len(b), L), dtype=torch.long), torch.zeros((len(b), L), dtype=torch.long)
            for k, i in enumerate(b):
                s = jobs[i][2] + jobs[i][3]
                ids[k, : len(s)], att[k, : len(s)] = torch.tensor(s), 1
            ids, att = ids.to(dev), att.to(dev)
            alone = [k for k, i in enumerate(b) if jobs[i][0] in ("q", "r")]
            with torch.inference_mode():
                o = m.model(input_ids=ids, attention_mask=att, output_hidden_states=bool(alone), use_cache=False)
                h = o.last_hidden_state
                for k, i in enumerate(b):
                    kind, n_, c, t = jobs[i]
                    a, e = len(c), len(c) + len(t)
                    lp = torch.log_softmax(m.lm_head(h[k, a - 1: e - 1]).float(), -1)
                    got = lp.gather(1, ids[k, a:e, None])[:, 0].cpu().numpy().astype(np.float16)
                    with lock:
                        out[kind, n_] = got
                for k in alone:
                    kind, n_, c, t = jobs[b[k]]
                    v = torch.stack([o.hidden_states[min(l, len(o.hidden_states) - 1)][k, len(c): len(c) + len(t)].float().mean(0) for l in LAYERS])
                    with lock:
                        state[kind, n_] = v.cpu().numpy().astype(np.float16)
            n += 1
            if n % 100 == 0:
                say(dev, n, "batches,", len(queue), "left")
    except Exception as e:
        errors.append(repr(e)[:500])
        raise

devs = ["cpu"] if DRY else ["cuda:0", "cuda:1"]
threads = [threading.Thread(target=work, args=(d,)) for d in devs]
[t.start() for t in threads]; [t.join() for t in threads]
assert not errors and len(out) == len(jobs), (errors, len(out), len(jobs))
flat = lambda kind, idx: (np.concatenate([out[kind, int(i)] for i in idx]), np.cumsum([0] + [len(out[kind, int(i)]) for i in idx]))
res = {}
for kind, idx in (("q", used_q), ("r", used_r), ("q|r", range(len(P))), ("r|q", range(len(P)))):
    res[kind + "__lp"], res[kind + "__at"] = flat(kind, idx)
res["q__idx"], res["r__idx"] = used_q, used_r
res["q__h"], res["r__h"] = np.stack([state["q", int(i)] for i in used_q]), np.stack([state["r", int(i)] for i in used_r])
for c in P.columns:
    res["pair_" + c] = P[c].to_numpy()
np.savez_compressed("/kaggle/working/twin_pmi.npz", **res)
gain = np.array([out["q|r", n].astype(float).mean() - out["q", int(a)].astype(float).mean() for n, a in enumerate(P.q)])
say("done; mean gain per token of a passage after a twin", round(float(gain.mean()), 4), "| finite", bool(np.isfinite(gain).all()))
'''


def kernel(dry):
    name = "ntl-twin-pmi" + ("-dry" if dry else "")
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp135: topic twins read by a language model. Private."}, code(RUN.replace("__DRY__", str(dry)))],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    from build_readereval import DOCKER

    meta = {"id": f"{OWNER}/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": not dry, "enable_tpu": False,
            "enable_internet": False, "keywords": [], "dataset_sources": [f"{OWNER}/ntl-twin-refs"], "kernel_sources": [], "competition_sources": [],
            "model_sources": ["qwen-lm/qwen-3/Transformers/4b-base/1"], "docker_image": DOCKER}
    if not dry:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (HERE / name).mkdir(exist_ok=True)
    (HERE / name / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / name / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", name)


if __name__ == "__main__":
    if sys.argv[1] == "refs":
        refs(sys.argv[2])
    else:
        kernel("--dry" in sys.argv)
