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
from build_readereval import DOCKER, READERS, SEED, SOURCE  # noqa: E402
from build_fresheval import FRESH  # noqa: E402

HERE = Path(__file__).resolve().parent
TEXT_OF_MULTIMODAL = {"gemma"}
# the reader check on the copy runs with the settings a submission would use (OLMo-3.1 32B: passages up to 448 tokens,
# so a cluster of four needs 1,900)
CHECK_SPEC = {"olmo": {"max_cluster_tokens": 1900}, "qwen32": {"max_cluster_tokens": 1900}}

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


# exp102: the copy kernel again for a reader whose check came in low (OLMo-3.1 32B: 0.717 on the 53 rows where the other
# four readers give 0.85-0.89). Same copy and save as RUN, then, on the model in memory, readings that separate a weak
# checkpoint from a reading that does not match its training: no LoRA, single passages, causal masks on all / sliding /
# full layers, the 1,280-token cap; the two best again on 8 prompts. Nothing is asserted: the kernel completes and its
# output is the copy.
RUN_DIAG = r'''import gc, glob, importlib, inspect, json, os, shutil, sys, threading, time, traceback
import numpy as np, pandas as pd, torch
import bicl_reader
NAME, CKPT, FIND, OUT = "__NAME__", "__CKPT__", "__FIND__", "/kaggle/working/__TAG__-nf4"
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
_wd = threading.Timer(4800, lambda: (print("WATCHDOG: 80 minutes, stopping", flush=True), os._exit(1)))
_wd.daemon = True
_wd.start()
import transformers
log("transformers", transformers.__version__, "torch", torch.__version__)
src = os.path.dirname(sorted(p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if FIND in p)[0])
cj = json.load(open(src + "/config.json"))
lt = cj.get("layer_types") or []
log("config", json.dumps({k: v for k, v in cj.items() if k != "layer_types"}))
log("layer_types", {t: lt.count(t) for t in set(lt)}, "first", lt[:8])
try:
    _m = importlib.import_module("transformers.models." + cj["model_type"] + ".modeling_" + cj["model_type"])
    log("module", _m.__file__, "functions", [n for n in dir(_m) if inspect.isfunction(getattr(_m, n))])
    for _n in dir(_m):
        _c = getattr(_m, _n)
        if inspect.isfunction(_c) and _c.__module__ == _m.__name__:
            print(f"===== {_n}", flush=True)
            print(inspect.getsource(_c), flush=True)
        if not (inspect.isclass(_c) and _c.__module__ == _m.__name__) or _n.endswith("PreTrainedModel") \
                or not _n.endswith(("Attention", "DecoderLayer", "Model", "Embedding")):
            continue
        for _f in ("__init__", "forward"):
            try:
                print(f"===== {_n}.{_f}", flush=True)
                print(inspect.getsource(getattr(_c, _f)), flush=True)
            except Exception as e:
                print("   (no source)", repr(e)[:100], flush=True)
except Exception:
    traceback.print_exc()

base = bicl_reader.fast_copy(src, "/tmp/__TAG__-base", log, threads=12)
model = bicl_reader.load_model_4bit(base, log)
log("loaded", [n for n, _ in model.named_children()], "attention", getattr(model.config, "_attn_implementation", None), "; saving")
model.save_pretrained(OUT, safe_serialization=True, max_shard_size="4GB")
for f in os.listdir(base):
    if f.startswith(("tokenizer", "special_tokens", "tekken", "added_tokens", "vocab", "merges", "chat_template")):
        shutil.copy(os.path.join(base, f), os.path.join(OUT, f))
shutil.rmtree(base, ignore_errors=True)
size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
log("saved", sorted(os.listdir(OUT)), f"{size / 2**30:.2f} GiB")
assert "quantization_config" in json.load(open(os.path.join(OUT, "config.json")))

comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
full = pd.read_csv(comp + "/train.csv", dtype={"id": str})
labels = sorted(full.model.unique())
prompts = sorted(full.prompt_id.unique())
tr = full[full.prompt_id.isin(prompts[:8])].reset_index(drop=True)
small = tr.prompt_id.isin(prompts[:3]).to_numpy()          # the 53 rows of the first check
y = tr.model.map({l: i for i, l in enumerate(labels)}).to_numpy()
g = np.unique(tr.prompt_id, return_inverse=True)[1]
v24 = next(p for p in ("/kaggle/input/datasets/stupidxie/ntl-v24-assets", "/kaggle/input/ntl-v24-assets") if os.path.isdir(p))
ck = f"{v24}/{CKPT}/{CKPT}"
cfg = json.load(open(ck + "/meta.json"))["cfg"]
spec = dict(name=NAME, path=OUT, ckpt=ck, quant_4bit=True, labels=labels, **json.loads('__SPEC__'))
quiet = lambda *a: None
summary, saved = {}, {}
_orig = bicl_reader._ORIG_SDPA


def _causal_on(which):
    # the block mask of the reader, made causal on: 'all' layers, the 'sliding' ones or the 'full' ones
    def f(query, key, value, attn_mask=None, **kw):
        local = bool(getattr(bicl_reader._TLS, "local", False))
        if attn_mask is not None and attn_mask.dtype == torch.bool and (which == "all" or (which == "sliding") == local):
            L = attn_mask.shape[-1]
            attn_mask = attn_mask & torch.ones(L, L, dtype=torch.bool, device=attn_mask.device).tril()
        return _orig(query, key, value, attn_mask=attn_mask, **kw)
    return f


def reading(tag, rows, groups=None, causal=None, **kw):
    idx = np.flatnonzero(rows)
    t = time.time()
    try:
        if causal:
            bicl_reader._ORIG_SDPA = _causal_on(causal)
        r = bicl_reader.predict(dict(spec, **kw), tr.text.iloc[idx].tolist(), (g[idx] if groups is None else groups), quiet,
                                model=model)
    except Exception:
        log("reading", tag, "FAILED")
        traceback.print_exc()
        return
    finally:
        bicl_reader._ORIG_SDPA = _orig
        bicl_reader.uninstall()
    yy = y[idx]
    out = {}
    for k, z in (("plain", r["plain"]), ("comb", bicl_reader.lsm(r["plain"] + 0.15 * r["cent"]))):
        out[k] = (float((z.argmax(1) == yy).mean()), float(-z[np.arange(len(yy)), yy].mean()))
    summary[tag] = dict(n=len(idx), plain=out["plain"], comb=out["comb"], s=round(time.time() - t))
    saved[tag] = (idx, r["plain"], r["cent"])
    log(f"reading {tag:22s} n {len(idx):3d}  plain acc {out['plain'][0]:.3f} nll {out['plain'][1]:.3f}  "
        f"plain+0.15 centred acc {out['comb'][0]:.3f} nll {out['comb'][1]:.3f}  {time.time() - t:.0f} s")


reading("no_lora", small)
n = bicl_reader.attach_lora(model, ck + "/adapter/adapter_model.safetensors", cfg["alpha"] / cfg["r"])
log(n, "LoRA pairs attached, scale", cfg["alpha"] / cfg["r"])
reading("base", small)
reading("single_passages", small, groups=np.arange(int(small.sum())))
reading("cap1280", small, max_cluster_tokens=1280)
reading("causal_all", small, causal="all", window=10**6)
reading("causal_sliding", small, causal="sliding", window=10**6)
reading("causal_full", small, causal="full", window=10**6)
sw = cj.get("sliding_window")
if sw and sw < 1900:
    reading(f"window{sw}", small, window=int(sw))
alll = np.ones(len(tr), bool)
ranked = sorted((k for k in summary if k not in ("no_lora", "base")), key=lambda k: summary[k]["plain"][1])
reading("base_8prompts", alll)
for k in ranked[:1]:
    if summary[k]["plain"][1] < summary["base"]["plain"][1] - 0.02:      # a variant that reads clearly better: on 8 prompts too
        kw = dict(single_passages=dict(groups=np.arange(len(tr))), cap1280=dict(max_cluster_tokens=1280),
                  causal_all=dict(causal="all", window=10**6), causal_sliding=dict(causal="sliding", window=10**6),
                  causal_full=dict(causal="full", window=10**6)).get(k, dict(window=int(sw)) if sw else {})
        reading(k + "_8prompts", alll, **kw)
if "base_8prompts" in saved:
    idx, pl, ce = saved["base_8prompts"]
    sub = small[idx]
    summary["base_8prompts_first3"] = float((pl[sub].argmax(1) == y[idx][sub]).mean())
    log("base on 8 prompts, its first three prompts:", round(summary["base_8prompts_first3"], 3), "(the first check through the worker: 0.717)")
    np.savez("/kaggle/working/nf4_check.npz", ids=tr.id.values.astype("U"), plain=pl, cent=ce)
peak = [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]
json.dump(dict(summary=summary, peak=peak, gib=size / 2**30), open("/kaggle/working/nf4_report.json", "w"), indent=1)
log("REPORT", json.dumps(dict(summary=summary, peak=peak)))
_wd.cancel()
'''


# exp104: the copy, then (from the model in memory) the train check and the fresh rows of ntl-fresheval-s3, whose members'
# terms are saved: what the reader adds to the mix is then an offline question. A failed reading does not lose the copy.
RUN_FRESH = r'''import gc, glob, json, os, shutil, sys, threading, time, traceback
import numpy as np, pandas as pd, torch
import bicl_reader
NAME, CKPT, FIND, OUT = "__NAME__", "__CKPT__", "__FIND__", "/kaggle/working/__TAG__-nf4"
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
_wd = threading.Timer(__LIMIT__, lambda: (print("WATCHDOG: time limit, stopping", flush=True), os._exit(1)))
_wd.daemon = True
_wd.start()
src = os.path.dirname(sorted(p for p in glob.glob("/kaggle/input/**/config.json", recursive=True) if FIND in p)[0])
log("base", src)
root = lambda d: next((p for p in (f"/kaggle/input/datasets/stupidxie/{d}", f"/kaggle/input/{d}") if os.path.isdir(p)), "")
ck = next(p for p in (f"{root('ntl-v24-assets')}/{CKPT}/{CKPT}", f"{root('ntl-v20-models')}/{CKPT}") if os.path.isfile(p + "/meta.json"))
assert all(os.path.isfile(f"{ck}/{f}") for f in ("heads.safetensors", "adapter/adapter_model.safetensors")), ck
times = {}
t = time.time()
base = bicl_reader.fast_copy(src, "/tmp/__TAG__-base", log, threads=12)
times["copy_s"] = time.time() - t; t = time.time()
model = bicl_reader.load_model_4bit(base, log)
times["quantise_s"] = time.time() - t; t = time.time()
model.save_pretrained(OUT, safe_serialization=True, max_shard_size="4GB")
for f in os.listdir(base):
    if f.startswith(("tokenizer", "special_tokens", "tekken", "added_tokens", "vocab", "merges", "chat_template")):
        shutil.copy(os.path.join(base, f), os.path.join(OUT, f))
shutil.rmtree(base, ignore_errors=True)
size = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
assert "quantization_config" in json.load(open(os.path.join(OUT, "config.json")))
times["save_s"] = time.time() - t
log("saved", sorted(os.listdir(OUT)), f"{size / 2**30:.2f} GiB", {k: round(v) for k, v in times.items()})

rep = dict(times=times, gib=size / 2**30)
try:
    comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
    tr = pd.read_csv(comp + "/train.csv", dtype={"id": str})
    labels = sorted(tr.model.unique())
    ix = {l: i for i, l in enumerate(labels)}
    tr = tr[tr.prompt_id.isin(sorted(tr.prompt_id.unique())[:__PROMPTS__])].reset_index(drop=True)
    cfg = json.load(open(ck + "/meta.json"))["cfg"]
    n = bicl_reader.attach_lora(model, ck + "/adapter/adapter_model.safetensors", cfg["alpha"] / cfg["r"])
    log("LoRA pairs", n, "| read layers", cfg["layers"], "| max_pass_len", cfg["max_pass_len"])
    spec = dict(name=NAME, path=OUT, ckpt=ck, quant_4bit=True, labels=labels, **json.loads('__SPEC__'))
    f = lambda z, y: (float((z.argmax(1) == y).mean()), float(-z[np.arange(len(y)), y].mean()))
    y = tr.model.map(ix).to_numpy()
    r = bicl_reader.predict(spec, tr.text.fillna("").astype(str).tolist(), np.unique(tr.prompt_id, return_inverse=True)[1], log, model=model)
    first3 = tr.prompt_id.isin(sorted(tr.prompt_id.unique())[:3]).to_numpy()
    rep["train"] = dict(plain=f(r["plain"], y), twin=f(bicl_reader.lsm(r["plain"] + 0.15 * r["cent"]), y), first3=float((r["plain"].argmax(1) == y)[first3].mean()), rows=len(y))
    log("TRAIN CHECK (accuracy, nll)", json.dumps(rep["train"]))
    np.savez("/kaggle/working/nf4_check.npz", ids=tr.id.values.astype("U"), plain=r["plain"], cent=r["cent"])
    terms = next(p for p in glob.glob("/kaggle/input/**/terms.npz", recursive=True) if "fresheval" in p)
    z = np.load(terms, allow_pickle=False)
    te = pd.read_csv("/kaggle/temp/freshdata/test.csv", dtype={"id": str})
    truth = pd.read_csv("/kaggle/working/fresh_truth.csv", dtype={"id": str})
    ref = pd.read_csv(os.path.join(os.path.dirname(terms), "fresh_truth.csv"), dtype={"id": str})
    assert z["ids"].astype(str).tolist() == te.id.tolist() == truth.id.tolist()
    assert ref[["id", "prompt_id", "model"]].equals(truth[["id", "prompt_id", "model"]]), "the fresh rows differ from the earlier run"
    assert z["labels"].astype(str).tolist() == labels
    yf = truth.model.map(ix).to_numpy()
    r = bicl_reader.predict(spec, te.text.fillna("").astype(str).tolist(), z["groups"], log, model=model)
    np.savez(f"/kaggle/working/{NAME}.npz", ids=te.id.values.astype("U"), plain=r["plain"], cent=r["cent"], multi=r["multi"], seconds=r["seconds"])
    ba = lambda p: float(np.mean([(p[yf == c] == c).mean() for c in sorted(set(yf.tolist()))]))
    rep["fresh"] = dict(plain=ba(r["plain"].argmax(1)), twin=ba((r["plain"] + 0.15 * r["cent"]).argmax(1)), rows=len(yf), seconds=float(r["seconds"]))
    log("FRESH ROWS (balanced accuracy over 12 classes)", json.dumps(rep["fresh"]))
except Exception:
    log("READING FAILED; the copy is saved")
    traceback.print_exc()
rep["peak"] = [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]
json.dump(rep, open("/kaggle/working/nf4_report.json", "w"), indent=1)
log("REPORT", json.dumps(rep))
_wd.cancel()
'''


def build(tag, suffix="", diag=False, fresh=False):
    """fresh: RUN_FRESH. suffix: a second kernel for the same copy (the first Mistral one was deleted on 2026-12-23: 'ntl-mistral-nf4-p').
    diag: the copy with the diagnostic readings of RUN_DIAG instead of the pass / fail check."""
    name_, ckpt, model, find, _ = READERS[tag]
    name = f"ntl-{tag}-nf4{suffix}"
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    cells = [{"cell_type": "markdown", "metadata": {}, "source":
              f"# {name}\n\nexp099: an NF4 copy of `{model}` for the Bi-Cluster reader `{ckpt}`, with a check of the "
              "reader on it. Private."},
             code("%%writefile bicl_reader.py\n" + (HERE / "bicl_reader.py").read_text(encoding="utf-8")),
             code("%%writefile bicl_worker.py\n" + (HERE / "bicl_worker.py").read_text(encoding="utf-8")),
             *([code(FRESH.replace("__SEED__", str(SEED)))] if fresh else []),
             code((RUN_FRESH if fresh else RUN_DIAG if diag else RUN_TEXT if tag in TEXT_OF_MULTIMODAL else RUN)
                  .replace("__LIMIT__", "3300").replace("__PROMPTS__", "8")
                  .replace("__NAME__", name_).replace("__CKPT__", ckpt).replace("__FIND__", find).replace("__TAG__", tag)
                  .replace("__SPEC__", json.dumps(CHECK_SPEC.get(tag, {}))))]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
            "dataset_sources": ["stupidxie/ntl-v20-models" if tag == "qwen32" else "stupidxie/ntl-v24-assets",
                                "lightningv08/ntl-olmo2-native24-final-inference-assets"] + (["kirderf/ntl-proxy-gens"] if fresh else []),
            "competition_sources": ["name-that-llm"], "kernel_sources": [SOURCE] if fresh else [], "model_sources": [model],
            "docker_image": DOCKER, "machine_shape": "NvidiaTeslaT4", "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}: {len(cells)} cells")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "mistral", sys.argv[2] if len(sys.argv) > 2 else "",
          diag=len(sys.argv) > 3 and sys.argv[3] == "diag", fresh=len(sys.argv) > 3 and sys.argv[3] == "fresh")
