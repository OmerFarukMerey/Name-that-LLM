"""exp099: an NF4 copy of a reader's base model, so that the reader loads in minutes.

Loading Mistral-Small-24B-Base in 4 bits from the Kaggle model mount took 2,030 s in exp096 (47 GB read at ~25 MB/s and
quantised on the fly). This kernel loads it once that way, saves the quantised model (about 14 GB) and the tokenizer to
its output, reloads the copy and checks the Bi-Cluster reader on train rows the checkpoint saw (0.887 on the fly). The
output is attached to other private kernels as a kernel source. Private: nothing here is published.

    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_nf4.py mistral
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
from build_readereval import DOCKER, READERS  # noqa: E402

HERE = Path(__file__).resolve().parent

RUN = r'''import glob, json, os, shutil, subprocess, sys, time
import numpy as np, pandas as pd, torch
import bicl_reader
NAME, CKPT, FIND, OUT = "__NAME__", "__CKPT__", "__FIND__", "/kaggle/working/__TAG__-nf4"
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
base = os.path.dirname(sorted(p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if FIND in p)[0])
model = bicl_reader.load_model_4bit(base, log)
log("loaded; saving")
model.save_pretrained(OUT, safe_serialization=True, max_shard_size="4GB")
for f in os.listdir(base):
    if f.startswith(("tokenizer", "special_tokens", "tekken", "added_tokens", "vocab", "merges", "chat_template")):
        shutil.copy(os.path.join(base, f), os.path.join(OUT, f))
del model
import gc; gc.collect(); torch.cuda.empty_cache()
size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
log("saved", sorted(os.listdir(OUT)), f"{size / 2**30:.2f} GiB")
assert "quantization_config" in json.load(open(os.path.join(OUT, "config.json")))

# the reader on the copy, through the worker, on train rows the checkpoint saw
comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
tr = pd.read_csv(comp + "/train.csv", dtype={"id": str})
tr = tr[tr.prompt_id.isin(sorted(tr.prompt_id.unique())[:3])].reset_index(drop=True)
labels = sorted(pd.read_csv(comp + "/train.csv", usecols=["model"]).model.unique())
os.makedirs("/kaggle/temp/nf4", exist_ok=True)
tr[["id", "text"]].to_csv("/kaggle/temp/nf4/q.csv", index=False)
np.save("/kaggle/temp/nf4/g.npy", np.unique(tr.prompt_id, return_inverse=True)[1])
v24 = next(p for p in ("/kaggle/input/datasets/stupidxie/ntl-v24-assets", "/kaggle/input/ntl-v24-assets") if os.path.isdir(p))
spec = dict(name=NAME, path=OUT, ckpt=f"{v24}/{CKPT}/{CKPT}", quant_4bit=True, labels=labels)
t = time.time()
subprocess.run([sys.executable, "-u", "bicl_worker.py", "--query", "/kaggle/temp/nf4/q.csv", "--groups", "/kaggle/temp/nf4/g.npy",
                "--spec", json.dumps(spec), "--out", "/kaggle/temp/nf4/out.npz"], check=True)
r = np.load("/kaggle/temp/nf4/out.npz")
y = tr.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
acc = float((r["plain"].argmax(1) == y).mean())
log(f"reader on the NF4 copy: in-sample accuracy {acc:.3f} on {len(tr)} train rows, {time.time() - t:.0f} s including the load")
assert acc >= 0.8, acc
np.savez("/kaggle/working/nf4_check.npz", ids=tr.id.values.astype("U"), plain=r["plain"], cent=r["cent"])
'''


def build(tag):
    name_, ckpt, model, find, _ = READERS[tag]
    name = f"ntl-{tag}-nf4"
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    cells = [{"cell_type": "markdown", "metadata": {}, "source":
              f"# {name}\n\nexp099: an NF4 copy of `{model}` for the Bi-Cluster reader `{ckpt}`, with a check of the "
              "reader on it. Private."},
             code("%%writefile bicl_reader.py\n" + (HERE / "bicl_reader.py").read_text(encoding="utf-8")),
             code("%%writefile bicl_worker.py\n" + (HERE / "bicl_worker.py").read_text(encoding="utf-8")),
             code(RUN.replace("__NAME__", name_).replace("__CKPT__", ckpt).replace("__FIND__", find).replace("__TAG__", tag))]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": ["stupidxie/ntl-v24-assets", "lightningv08/ntl-olmo2-native24-final-inference-assets"],
            "competition_sources": ["name-that-llm"], "kernel_sources": [], "model_sources": [model],
            "docker_image": DOCKER, "machine_shape": "NvidiaTeslaT4", "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}: {len(cells)} cells")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "mistral")
