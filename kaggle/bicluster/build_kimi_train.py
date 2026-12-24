"""exp111: Kimi-K3 (INT3, the build and prefix of the pipeline) on official passages, one streaming pass.

exp110 shows that Kimi's mean log-probabilities improve the GLM stage's head. The pipeline reads the INT3 build of
andy2709, for which no train features are public, so this kernel scores train passages with the notebook's own reader
modules (taken byte for byte from a built notebook). One pass costs ~1.2 TB of reading whatever the number of passages, so
it takes as many positions as the state memory allows: every passage of the two GLMs, claude-fable-5 and kimi-k3, then the
others in order of GLM + Fable + Kimi mass under honest out-of-fold readers (outputs/exp110/heads_*.npz).

Output: per-token log-prob, entropy, second moment and top-1 flag, and the pooled states of several layers (the pipeline's
probe uses layer 69). Private.

    PYTHONPATH=src:kaggle/nlm python kaggle/bicluster/build_kimi_train.py [positions]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE, ROOT = Path(__file__).resolve().parent, Path(__file__).resolve().parents[2]
SOURCE_BUILD = "ntl-bicl-m5q-k6"
text = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])

RUN = r'''import json, os, sys, time, traceback
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, pandas as pd, torch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, os.getcwd())
import kimi_plan as plan, kimi_reader as reader, kimi_worker as worker
from stream_author import balanced_splits
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
ORDER, POSITIONS, LAYERS, LEAST_MBS = __ORDER__, __POSITIONS__, __LAYERS__, __LEAST__
log("gpus", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "ram", open("/proc/meminfo").readline().split()[1])
assert torch.cuda.device_count() == 2
roots, data, weights = plan.verify_inputs(Path("/kaggle/input"))
log("inputs verified", [str(r) for r in roots][:2])

# a slow mount would make the pass take most of a day: measure it first and leave
files = sorted(p for r in roots[1:3] for p in Path(r).glob("*.safetensors"))[:12]
def part(p, n=512 << 20):
    with open(p, "rb", buffering=0) as fh:
        fh.seek(1 << 30); got = 0
        while got < n:
            b = fh.read(min(16 << 20, n - got))
            if not b: break
            got += len(b)
    return got
t = time.time()
with ThreadPoolExecutor(12) as ex:
    got = sum(ex.map(part, files))
speed = got / 1e6 / (time.time() - t)
log(f"mount: {got / 1e9:.1f} GB at {speed:.0f} MB/s; the pass reads 1,189 GB = {1189e3 / speed / 60:.0f} min")
if speed < LEAST_MBS:
    log("too slow: stopping before the pass")
    json.dump(dict(status="slow", mb_s=speed), open("/kaggle/working/kimi_train.json", "w"))
    raise SystemExit(0)

comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
tr = pd.read_csv(comp + "/train.csv", dtype={"id": str}).set_index("id")
cfg = reader.Cfg(json.loads((roots[0] / "config.json").read_text())["text_config"])
assert (cfg.L, cfg.H, cfg.E) == (93, 7168, 896)
tok = reader.Tok(roots[0] / "tiktoken.model")
prefix = tok.prefix(data / plan.PREFIX)
assert len(prefix) == 37 and prefix[-1] == 163589
ids, seqs, used = [], [], 0
for i in ORDER:                         # as kimi_worker.prepare_pass: whole passages, 512 tokens at most
    s = tok.encode(str(tr.text.loc[i]))[:512]
    if len(s) <= 16:
        continue
    if used + len(s) + 1 > POSITIONS:
        break
    ids.append(i); seqs.append([prefix[-1]] + s); used += len(s) + 1
splits = balanced_splits(np.array([len(s) for s in seqs]), ["cuda:0", "cuda:1"])
log(f"{len(ids)} passages, {used} positions, per card {[int(sum(len(seqs[j]) for j in b)) for _, b in splits]}")
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
store = reader.Store(roots, threads=32, piece_mb=8, many=True)
try:
    groups = [(d, [seqs[j] for j in b]) for d, b in splits]
    with torch.inference_mode():
        out = reader.run_groups(store, cfg, prefix[:-1], groups, chunk=16, sub=4, log=lambda s: log(s), stats_every=5, bank_host=True, gpu_banks=__BANKS__,
                                dq_fn=worker.exact_dequantizer(reader), pool_layers=tuple(LAYERS), layers=None, final=True)
finally:
    store.close()
log("times", out[0]["times"], "peak GiB", [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(2)])
n = len(ids)
S = {l: np.zeros((n, cfg.H), np.float16) for l in LAYERS}
tokens = {k: [None] * n for k in ("logp", "ent", "m2", "top1")}
for g, (_, block) in zip(out, splits, strict=True):
    for j, i in enumerate(block):
        for l in LAYERS:
            S[l][i] = g["pooled"][l][j].numpy()
        for k in tokens:
            v = np.asarray(g[k][j]); assert len(v) == len(seqs[i]) - 1 and np.isfinite(v).all()
            tokens[k][i] = v
off = np.concatenate([[0], np.cumsum([len(v) for v in tokens["logp"]])])
np.savez_compressed("/kaggle/working/kimi_int3_train_tokens.npz", ids=np.array(ids), offsets=off, **{k: np.concatenate(v).astype(np.float32) for k, v in tokens.items()})
np.savez("/kaggle/working/kimi_int3_train_states.npz", ids=np.array(ids), **{f"layer_{l}": S[l] for l in LAYERS})
means = np.array([plan.reference_stats(v.astype(float)) for v in tokens["logp"]])
y = tr.model.loc[ids].to_numpy()
log("mean log-prob by class", {c: round(float(means[y == c, 0].mean()), 3) for c in sorted(set(y))})
p = plan.probe_logits(S[plan.PROBE_LAYER], weights)
spec = json.loads((data / plan.CONTRAST).read_text())
log("layer-69 probe accuracy on these rows (it was fitted on them)", round(float((np.array(spec["labels"])[p.argmax(1)] == y).mean()), 3))
json.dump(dict(status="done", mb_s=speed, rows=n, positions=used, times={k: float(v) for k, v in out[0]["times"].items()}, seconds=time.time() - T0), open("/kaggle/working/kimi_train.json", "w"))
log("DONE")
'''


def build(positions=150_000):
    nb = json.loads((HERE / SOURCE_BUILD / f"{SOURCE_BUILD}.ipynb").read_text(encoding="utf-8"))
    meta0 = json.loads((HERE / SOURCE_BUILD / "kernel-metadata.json").read_text(encoding="utf-8"))
    cell = lambda h: next(text(c) for c in nb["cells"] if c["cell_type"] == "code" and text(c).startswith(h))
    tr = pd.read_csv(ROOT / "data/raw/train.csv", dtype={"id": str})
    labels = sorted(tr.model.unique())
    B = np.mean([np.load(ROOT / f"outputs/exp110/heads_{s}.npz")["B"] for s in range(4)], 0)
    key = [labels.index(k) for k in ("glm-5.3", "glm-5.3-flash", "claude-fable-5", "kimi-k3")]
    mass = np.exp(B)[:, key].sum(1)
    first = tr.model.isin([labels[k] for k in key]).to_numpy()
    order = tr.id.to_numpy()[np.lexsort((-mass, ~first))].tolist()
    name = "ntl-kimi-train"
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    run = RUN.replace("__ORDER__", repr(order[:1700])).replace("__POSITIONS__", str(positions)).replace("__LAYERS__", repr([30, 45, 60, 69, 78, 88])) \
        .replace("__LEAST__", "150").replace("__BANKS__", "3")
    cells = [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp111: Kimi-K3 INT3 on official passages for the GLM stage's head. Private."}] \
        + [code(cell(h)) for h in ("%%writefile kimi_plan.py", "%%writefile stream_author.py", "%%writefile kimi_reader.py", "%%writefile kimi_worker.py")] + [code(run)]
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps({"cells": cells, "metadata": nb["metadata"], "nbformat": 4, "nbformat_minor": 4}, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = dict(meta0, id=f"omerfarukmerey/{name}", title=name, code_file=f"{name}.ipynb", is_private=True, enable_gpu=True, enable_internet=False,
                dataset_sources=[d for d in meta0["dataset_sources"] if d.startswith("siddhantrajhans/")], kernel_sources=[],
                model_sources=[m for m in meta0["model_sources"] if "kimi-k3-int3-t4" in m])
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}: {len(cells)} cells, up to {positions} positions; {int(first.sum())} passages of the four classes first; inputs", meta["dataset_sources"], len(meta["model_sources"]), "model parts")


if __name__ == "__main__":
    build(int(sys.argv[1]) if len(sys.argv) > 1 else 150_000)
