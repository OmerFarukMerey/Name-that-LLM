"""exp143: the passages of the topic-twin index and of the judged sets in the space of a sentence-embedding model (Qwen3-Embedding-0.6B,
Apache-2.0), to find a passage's twins by meaning instead of shared words.

    PYTHONPATH=src:kaggle/nlm python kaggle/bicluster/build_embed.py [--dry]     -> ntl-embed-pool[-dry], private
Output: emb_index.npy (passages of ntl-twins-index in its order, the first DIM numbers of the vector, unit length, fp16),
emb_sets.npz ({set}__e, {set}__ids), hash_index.npy (8-byte blake2b of the texts).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIM = 512
RUN = r'''import glob, hashlib, json, os, threading, time
os.environ["TOKENIZERS_PARALLELISM"] = "true"
import numpy as np, pandas as pd, torch
from transformers import AutoModel, AutoTokenizer
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
DRY, DIM = __DRY__, __DIM__
find = lambda pat, piece="": next(p for p in sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True)) if piece in p)
p = pd.read_parquet(find("passages.parquet", "ntl-twins-index"))
tr = pd.read_csv(find("train.csv", "name-that-llm"), dtype={"id": str})
st = pd.read_parquet(find("stack_rows.parquet"))
ex = pd.read_parquet(find("validation_vault_2700.parquet"))
g = pd.read_csv(find("ntl_kgen_all.csv"), low_memory=False)
g = g[(g.passed_filter == True) & (g.finish.fillna("stop") == "stop") & g.text.notna()]
sets = {"official": (tr.id, tr.text), "stack": (st.id, st.text), "exam": (ex.id, ex.text), "kirderf": (g.prompt_id.astype(str) + "|" + g.model + "|" + g.words.astype(str), g.text)}
index = p.text.astype(str).tolist()
if DRY:
    index, sets = index[:300], {k: (a.iloc[:40], b.iloc[:40]) for k, (a, b) in sets.items()}
texts, where = list(index), {"index": (0, len(index))}
for k, (_, t) in sets.items():
    where[k] = (len(texts), len(texts) + len(t))
    texts += t.astype(str).tolist()
base = os.path.dirname(find("config.json", "/0.6b/"))
tok = AutoTokenizer.from_pretrained(base)
auto, plain = tok("hello")["input_ids"], tok("hello", add_special_tokens=False)["input_ids"]
eos = auto[-1] if len(auto) > len(plain) and auto[-1] != plain[-1] else tok.convert_tokens_to_ids("<|endoftext|>")
ids = []
for a in range(0, len(texts), 20000):
    ids += [x + [eos] for x in tok(texts[a:a + 20000], add_special_tokens=False, truncation=True, max_length=383)["input_ids"]]
size = np.array([len(x) for x in ids])
say(len(texts), "texts,", int(size.sum()), "tokens; end token", eos, tok.convert_ids_to_tokens(eos))
order = np.argsort(-size, kind="stable")
batches, a = [], 0
while a < len(order):                                       # equal lengths together, at most BUDGET tokens
    n = max(1, min(512, (1500 if DRY else 32768) // int(size[order[a]])))
    batches.append(order[a:a + n])
    a += n
E = np.zeros((len(texts), DIM), np.float16)
todo, lock, errors, done = list(range(len(batches)))[::-1], threading.Lock(), [], [0]

def work(dev):
    try:
        m = AutoModel.from_pretrained(base, dtype=torch.float32 if DRY else torch.float16, attn_implementation="sdpa").to(dev).eval()
        while True:
            with lock:
                if not todo:
                    return
                b = batches[todo.pop()]
            L = int(size[b].max())
            x, att = torch.full((len(b), L), eos), torch.zeros((len(b), L), dtype=torch.long)
            for r, i in enumerate(b):
                x[r, : size[i]], att[r, : size[i]] = torch.tensor(ids[i]), 1
            with torch.inference_mode():
                h = m(input_ids=x.to(dev), attention_mask=att.to(dev), use_cache=False).last_hidden_state
                v = h[torch.arange(len(b), device=dev), torch.tensor(size[b] - 1, device=dev)].float()[:, :DIM]
                E[b] = torch.nn.functional.normalize(v, dim=-1).cpu().numpy().astype(np.float16)
            with lock:
                done[0] += int(size[b].sum())
                if len(todo) % 200 == 0:
                    say(dev, len(todo), "batches left,", round(done[0] / (time.time() - T1)), "tokens/s")
    except Exception as e:  # noqa: BLE001
        errors.append(repr(e)[:500])
        raise

T1 = time.time()
threads = [threading.Thread(target=work, args=(d,)) for d in (["cpu"] if DRY else [f"cuda:{i}" for i in range(torch.cuda.device_count())])]
[t.start() for t in threads]; [t.join() for t in threads]
assert not errors and np.isfinite(E).all() and np.abs(np.linalg.norm(E.astype(np.float32), axis=1) - 1).max() < 0.02, errors
np.save("/kaggle/working/emb_index.npy", E[: len(index)])
np.save("/kaggle/working/hash_index.npy", np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in index], np.uint64))
np.savez("/kaggle/working/emb_sets.npz", **{k + "__e": E[a:b] for k, (a, b) in where.items() if k != "index"}, **{k + "__ids": sets[k][0].to_numpy().astype("U") for k in sets})
# a passage's own prompt is closer than another one
key = pd.factorize(p.key.iloc[: len(index)])[0]
q = np.random.default_rng(0).choice(len(index), min(2000, len(index)), replace=False)
S = E[q].astype(np.float32) @ E[: len(index)].astype(np.float32).T
S[np.arange(len(q)), q] = -1
own = key[S.argmax(1)] == key[q]
say("nearest other passage of the index is of the same prompt:", round(float(own.mean()), 3), "| median similarity to it", round(float(np.median(S.max(1))), 3), "| to a random passage", round(float(np.median(S)), 3))
say("DONE")
'''


def main(dry):
    name = "ntl-embed-pool" + ("-dry" if dry else "")
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    run = RUN.replace("__DRY__", str(dry)).replace("__DIM__", str(DIM))
    compile(run, name, "exec")
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp143: sentence embeddings of the topic-twin index. Private."}, code(run)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    sys.path.insert(0, str(HERE.parent / "nlm"))
    from build_readereval import DOCKER

    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": not dry, "enable_tpu": False,
            "enable_internet": False, "keywords": [], "docker_image": DOCKER, "dataset_sources": ["kirderf/ntl-proxy-gens", "jamesweatherhead/name-that-llm-18-model-verified-corpus"],
            "kernel_sources": ["omerfarukmerey/ntl-twins-index", "omerfarukmerey/ntl-extra-prep"], "competition_sources": ["name-that-llm"], "model_sources": ["qwen-lm/qwen-3-embedding/Transformers/0.6b/1"]}
    if not dry:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (HERE / name).mkdir(exist_ok=True)
    (HERE / name / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    (HERE / name / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", name)


if __name__ == "__main__":
    main("--dry" in sys.argv)
