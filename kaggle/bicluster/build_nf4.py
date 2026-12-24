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
TEXT_OF_MULTIMODAL = {"gemma"}
# the reader check on the copy runs with the settings a submission would use (OLMo-3.1 32B: passages up to 448 tokens,
# so a cluster of four needs 1,900)
CHECK_SPEC = {"olmo": {"max_cluster_tokens": 1900}}

RUN = r'''import glob, json, os, shutil, subprocess, sys, time
import numpy as np, pandas as pd, torch
import bicl_reader
NAME, CKPT, FIND, OUT = "__NAME__", "__CKPT__", "__FIND__", "/kaggle/working/__TAG__-nf4"
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
import threading
_wd = threading.Timer(4500, lambda: (print("WATCHDOG: 75 minutes, stopping", flush=True), os._exit(1)))
_wd.daemon = True
_wd.start()
src = os.path.dirname(sorted(p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if FIND in p)[0])
# several readers at once and a local copy: 58 GiB took 939 s this way, where 47 GB read through from_pretrained took 2,030 s
base = bicl_reader.fast_copy(src, "/tmp/__TAG__-base", log, threads=12)
model = bicl_reader.load_model_4bit(base, log)
log("loaded; saving")
model.save_pretrained(OUT, safe_serialization=True, max_shard_size="4GB")
for f in os.listdir(base):
    if f.startswith(("tokenizer", "special_tokens", "tekken", "added_tokens", "vocab", "merges", "chat_template")):
        shutil.copy(os.path.join(base, f), os.path.join(OUT, f))
del model
import gc; gc.collect(); torch.cuda.empty_cache()
shutil.rmtree(base, ignore_errors=True)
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
spec = dict(name=NAME, path=OUT, ckpt=f"{v24}/{CKPT}/{CKPT}", quant_4bit=True, labels=labels, **json.loads('__SPEC__'))
log("check spec", {k: v for k, v in spec.items() if k != "labels"})
t = time.time()
subprocess.run([sys.executable, "-u", "bicl_worker.py", "--query", "/kaggle/temp/nf4/q.csv", "--groups", "/kaggle/temp/nf4/g.npy",
                "--spec", json.dumps(spec), "--out", "/kaggle/temp/nf4/out.npz"], check=True)
r = np.load("/kaggle/temp/nf4/out.npz")
y = tr.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
acc = float((r["plain"].argmax(1) == y).mean())
log(f"reader on the NF4 copy: in-sample accuracy {acc:.3f} on {len(tr)} train rows, {time.time() - t:.0f} s including the load")
assert acc >= 0.8, acc
np.savez("/kaggle/working/nf4_check.npz", ids=tr.id.values.astype("U"), plain=r["plain"], cent=r["cent"])
_wd.cancel()
'''


# exp101: the text model of a multimodal checkpoint (Gemma-4 31B). The reader's LoRA was trained on Gemma4TextModel, so the
# copy holds that model alone: it then loads and reads exactly like the Mistral copy. Before the copy is saved the reader is
# checked on the freshly quantised model with three attention masks for the sliding-attention layers, because the
# checkpoint does not say whether its clusters were read with windows.
RUN_TEXT = r'''import gc, glob, json, os, shutil, subprocess, sys, threading, time, traceback
import numpy as np, pandas as pd, torch
import bicl_reader
NAME, CKPT, FIND, OUT = "__NAME__", "__CKPT__", "__FIND__", "/kaggle/working/__TAG__-nf4"
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
# a session cannot be cancelled through the API: end it from inside if something hangs
_wd = threading.Timer(6000, lambda: (print("WATCHDOG: 100 minutes, stopping", flush=True), os._exit(1)))
_wd.daemon = True
_wd.start()
times = {}
src = os.path.dirname(sorted(p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if FIND in p)[0])
log("base", src, {f: round(os.path.getsize(os.path.join(src, f)) / 2**30, 2) for f in sorted(os.listdir(src))})
log("disk /tmp GiB free", round(shutil.disk_usage("/tmp").free / 2**30))
t = time.time()
base = bicl_reader.fast_copy(src, "/tmp/__TAG__-base", log, threads=12)
times["copy_s"] = time.time() - t

from transformers import AutoConfig, AutoModel, BitsAndBytesConfig
bicl_reader.ensure_bitsandbytes(log)
cfg = AutoConfig.from_pretrained(base)
nl = cfg.text_config.num_hidden_layers
dmap = {"language_model.embed_tokens": 0, "language_model.rotary_emb": 0, "language_model.norm": 1}
dmap.update({f"language_model.layers.{i}": (0 if i < nl // 2 else 1) for i in range(nl)})
try:        # every other module that holds weights (vision tower, projector) goes to GPU 0: names from a weightless skeleton
    from accelerate import init_empty_weights
    with init_empty_weights():
        skel = AutoModel.from_config(cfg)
    keys = list(skel.state_dict())
    for k in keys:
        if not any(k == p or k.startswith(p + ".") for p in dmap):
            parts = k.split(".")
            dmap[".".join(parts[:2]) if parts[0] == "language_model" and len(parts) > 2 else parts[0]] = 0
    log("skeleton", type(skel).__name__, len(keys), "tensors; device-map keys beside the layers:", {k: v for k, v in dmap.items() if ".layers." not in k})
    del skel
except Exception as e:
    log("skeleton failed:", repr(e)[:300])
    dmap.update({"vision_tower": 0, "embed_vision": 0})
t = time.time()
q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=False)
model = AutoModel.from_pretrained(base, quantization_config=q, device_map=dmap, dtype=torch.float16, low_cpu_mem_usage=True)
model.eval()
lm = model.language_model
times["load_quantise_s"] = time.time() - t
gib = lambda: [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]
log("loaded", type(model).__name__, "| text model", type(lm).__name__, "| layers", len(lm.layers), "| attention",
    getattr(lm.config, "_attn_implementation", None), "| gpu GiB", gib(), f"| {times['load_quantise_s']:.0f} s")
log("text model children:", [n for n, _ in lm.named_children()], "| layer 0:", [n for n, _ in lm.layers[0].named_children()])

comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
tr = pd.read_csv(comp + "/train.csv", dtype={"id": str})
labels = sorted(tr.model.unique())
tr = tr[tr.prompt_id.isin(sorted(tr.prompt_id.unique())[:8])].reset_index(drop=True)
texts, groups = tr.text.fillna("").astype(str).tolist(), np.unique(tr.prompt_id, return_inverse=True)[1]
y = tr.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
v24 = next(p for p in ("/kaggle/input/datasets/stupidxie/ntl-v24-assets", "/kaggle/input/ntl-v24-assets") if os.path.isdir(p))
ck = f"{v24}/{CKPT}/{CKPT}"
rcfg = json.load(open(ck + "/meta.json"))["cfg"]
res, summary = {}, {}

def score(tag, lp, cent, sec):
    tw = bicl_reader.lsm(lp + 0.15 * cent)
    f = lambda z: (float((z.argmax(1) == y).mean()), float(-z[np.arange(len(y)), y].mean()))
    summary[tag] = dict(acc=f(lp)[0], nll=f(lp)[1], acc_twin=f(tw)[0], nll_twin=f(tw)[1], seconds=sec)
    log(f"READ {tag}: accuracy {f(lp)[0]:.3f}, nll {f(lp)[1]:.3f} | with the centred head {f(tw)[0]:.3f}, {f(tw)[1]:.3f} | "
        f"{len(y)} train rows, {sec:.0f} s, peak GiB {[round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]}")

try:
    n_lora = bicl_reader.attach_lora(lm, ck + "/adapter/adapter_model.safetensors", rcfg["alpha"] / rcfg["r"])
    log("LoRA pairs attached", n_lora, "| gpu GiB", gib(), "| read layers", rcfg["layers"], "| max_pass_len", rcfg["max_pass_len"])
    for tag, kw in (("full1900", dict(max_cluster_tokens=1900)), ("w1024", dict(max_cluster_tokens=1900, window=1024)),
                    ("w512", dict(max_cluster_tokens=1900, window=512)), ("full1280", dict())):
        try:
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
            r = bicl_reader.predict(dict(name=f"{NAME}:{tag}", path=base, ckpt=ck, quant_4bit=True, labels=labels, **kw),
                                    texts, groups, log, model=lm)
            res[tag] = r
            score(tag, r["plain"], r["cent"], r["seconds"])
        except Exception:
            log("READ FAILED", tag)
            traceback.print_exc()
except Exception:
    log("reader check on the fresh model FAILED")
    traceback.print_exc()

# the copy: the text model alone, in NF4, with the tokenizer
t = time.time()
kind = "text"
try:
    lm.config.quantization_config = model.config.quantization_config
    lm.save_pretrained(OUT, safe_serialization=True, max_shard_size="4GB")
    assert "quantization_config" in json.load(open(OUT + "/config.json")), "no quantization_config in the saved config"
except Exception:
    log("saving the text model alone FAILED; saving the whole model instead")
    traceback.print_exc()
    shutil.rmtree(OUT, ignore_errors=True)
    kind = "whole"
    model.save_pretrained(OUT, safe_serialization=True, max_shard_size="4GB")
for f in os.listdir(base):
    if f.startswith(("tokenizer", "special_tokens", "tekken", "added_tokens", "vocab", "merges", "chat_template")):
        shutil.copy(os.path.join(base, f), os.path.join(OUT, f))
times["save_s"] = time.time() - t
size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
cj = json.load(open(OUT + "/config.json"))
log("saved", kind, sorted(os.listdir(OUT)), f"{size / 2**30:.2f} GiB, {times['save_s']:.0f} s | architectures", cj.get("architectures"),
    "| model_type", cj.get("model_type"))
del model, lm, res
gc.collect(); torch.cuda.empty_cache()
shutil.rmtree(base, ignore_errors=True)

# the reader on the copy, through the worker, as the pipeline runs it
if kind == "text":
    try:
        os.makedirs("/kaggle/temp/nf4", exist_ok=True)
        tr[["id", "text"]].to_csv("/kaggle/temp/nf4/q.csv", index=False)
        np.save("/kaggle/temp/nf4/g.npy", groups)
        spec = dict(name=NAME, path=OUT, ckpt=ck, quant_4bit=True, labels=labels, max_cluster_tokens=1900)
        t = time.time()
        subprocess.run([sys.executable, "-u", "bicl_worker.py", "--query", "/kaggle/temp/nf4/q.csv", "--groups", "/kaggle/temp/nf4/g.npy",
                        "--spec", json.dumps(spec), "--out", "/kaggle/temp/nf4/out.npz"], check=True)
        r = np.load("/kaggle/temp/nf4/out.npz")
        times["reload_and_read_s"] = time.time() - t
        score("copy_full1900", r["plain"], r["cent"], times["reload_and_read_s"])
        np.savez("/kaggle/working/nf4_check.npz", ids=tr.id.values.astype("U"), y=y, plain=r["plain"], cent=r["cent"])
    except Exception:
        log("reader on the copy FAILED")
        traceback.print_exc()
json.dump(dict(kind=kind, times=times, summary=summary, gib=size / 2**30), open("/kaggle/working/nf4_report.json", "w"), indent=1)
log("REPORT", json.dumps(dict(kind=kind, times={k: round(v) for k, v in times.items()}, summary=summary)))
_wd.cancel()
'''


def build(tag, suffix=""):
    """suffix: a second kernel for the same copy (the first Mistral one was deleted on 2026-12-23: 'ntl-mistral-nf4-p')."""
    name_, ckpt, model, find, _ = READERS[tag]
    name = f"ntl-{tag}-nf4{suffix}"
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    cells = [{"cell_type": "markdown", "metadata": {}, "source":
              f"# {name}\n\nexp099: an NF4 copy of `{model}` for the Bi-Cluster reader `{ckpt}`, with a check of the "
              "reader on it. Private."},
             code("%%writefile bicl_reader.py\n" + (HERE / "bicl_reader.py").read_text(encoding="utf-8")),
             code("%%writefile bicl_worker.py\n" + (HERE / "bicl_worker.py").read_text(encoding="utf-8")),
             code((RUN_TEXT if tag in TEXT_OF_MULTIMODAL else RUN)
                  .replace("__NAME__", name_).replace("__CKPT__", ckpt).replace("__FIND__", find).replace("__TAG__", tag)
                  .replace("__SPEC__", json.dumps(CHECK_SPEC.get(tag, {}))))]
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
    build(sys.argv[1] if len(sys.argv) > 1 else "mistral", sys.argv[2] if len(sys.argv) > 2 else "")
