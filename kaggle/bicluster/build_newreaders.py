"""exp130: independent public readers of other teams on the fresh rows (the 1,460 of ntl-fresheval-s3, same groups).

exp128 showed what the learned mix values most: not one more reader of the same team but the Qwen3.8-27B reader of another one.
Two sources, both Apache-2.0:
  run6a_closest / _soup   tarunnn123 (team at 0.778): LoRA r16 on Qwen3.8-27B, 0.711 on their held-out fold; the average of it and
                          its sister trained on all official passages (the two adapters are 0.07-0.15 apart, so averaging works).
                          Same base and same pooling as the e162 reader in use (r27_multi.py loads it once).
  e152                    nischaydnk's other published run (unrelated to e162's weights: cosine 0), CC0-licensed sister of e162.
  pair                    generalsubhra: LoRA r64 on 28 layers of Qwen3-14B, reads a passage after another answer to the same
                          prompt; 0.695 out of fold with a partner, 0.655 without (pair_reader.py; three of the five folds).
Every reader is first checked on 108 official passages.

    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_newreaders.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
from build_fresheval import FRESH  # noqa: E402
from build_readereval import DOCKER, SEED, SOURCE  # noqa: E402

HERE = Path(__file__).resolve().parent
NAME = "ntl-newreaders"
RUN = r'''import glob, json, os, shutil, subprocess, sys, time
import numpy as np, pandas as pd
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
terms = next(p for p in glob.glob("/kaggle/input/**/terms.npz", recursive=True) if "fresheval" in p)
z = np.load(terms, allow_pickle=False)
test = pd.read_csv("/kaggle/temp/freshdata/test.csv", dtype={"id": str})
truth = pd.read_csv("/kaggle/working/fresh_truth.csv", dtype={"id": str})
ref = pd.read_csv(os.path.join(os.path.dirname(terms), "fresh_truth.csv"), dtype={"id": str})
assert z["ids"].astype(str).tolist() == test.id.tolist() == truth.id.tolist() and ref[["id", "prompt_id", "model"]].equals(truth[["id", "prompt_id", "model"]])
LAB = z["labels"].astype(str).tolist()
ix = {l: i for i, l in enumerate(LAB)}
comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
tr = pd.read_csv(comp + "/train.csv", dtype={"id": str})
tr = tr[tr.prompt_id.isin(sorted(tr.prompt_id.unique())[:6])].reset_index(drop=True)
both = pd.concat([tr[["id", "text"]], test[["id", "text"]]], ignore_index=True)
both.to_csv("/kaggle/temp/query.csv", index=False)
group = np.concatenate([np.unique(tr.prompt_id, return_inverse=True)[1], z["groups"] + tr.prompt_id.nunique()])
y, n = np.concatenate([tr.model.map(ix), truth.model.map(ix)]).astype(int), len(tr)
# the partner: the next passage of the same group (none for a passage on its own)
partner = np.full(len(both), -1)
for g in np.unique(group):
    i = np.flatnonzero(group == g)
    if len(i) > 1:
        partner[i] = np.roll(i, -1)
np.save("/kaggle/temp/partners.npy", partner)
say("rows", len(both), "official", n, "with a partner", int((partner >= 0).sum()))
cls = sorted(set(y[n:].tolist()))
def show(name, logits, labels):
    lp = logits[:, [labels.index(l) for l in LAB]].astype(np.float64)
    lp -= np.logaddexp.reduce(lp, 1, keepdims=True)
    p, t = lp[n:], y[n:]
    has = partner[n:] >= 0
    say(f"{name}: official accuracy {(lp[:n].argmax(1) == y[:n]).mean():.3f} | fresh BA {np.mean([(p.argmax(1)[t == c] == c).mean() for c in cls]):.4f}, NLL {-p[np.arange(len(t)), t].mean():.4f}, "
        f"accuracy with a mate in the group {(p.argmax(1) == t)[has].mean():.4f}, alone {(p.argmax(1) == t)[~has].mean():.4f}")
at = lambda owner, slug: next(p for p in (f"/kaggle/input/datasets/{owner}/{slug}", f"/kaggle/input/{slug}") if os.path.isdir(p))
def run(cmd):
    say("$", " ".join(cmd)[:200])
    return subprocess.run([sys.executable, "-u", *cmd], env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")).returncode
from safetensors.torch import load_file, save_file
_a, _b = at("tarunnn123", "ntl-run6a-closest-fold0"), at("tarunnn123", "ntl-run6a-final") + "/adapter"
_x, _y = load_file(_a + "/adapter_model.safetensors"), load_file(_b + "/adapter_model.safetensors")
assert _x.keys() == _y.keys() and json.load(open(_a + "/adapter_config.json"))["labels"] == json.load(open(_b + "/adapter_config.json"))["labels"]
os.makedirs("/kaggle/temp/run6a_soup", exist_ok=True)
save_file({k: (_x[k].float() + _y[k].float()) / 2 for k in _x}, "/kaggle/temp/run6a_soup/adapter_model.safetensors")
shutil.copy(_a + "/adapter_config.json", "/kaggle/temp/run6a_soup/adapter_config.json")
del _x, _y
adapters = [["run6a_soup", "/kaggle/temp/run6a_soup"], ["run6a_closest", _a], ["e152", at("nischaydnk", "ntl-27b-adapters-pub") + "/e152_adapter"]]
wheels = os.path.dirname(os.path.dirname(os.path.dirname(sorted(glob.glob("/kaggle/input/**/name-that-llm-artifacts/qwen38-offline-linux/*.whl", recursive=True))[0])))
shards = [f"{at('nischaydnk', f'ntl-27b-nf4-shard{i}')}/model-{i:05d}-of-00004.safetensors" for i in range(1, 5)]
code = run(["r27_multi.py", "--query", "/kaggle/temp/query.csv", "--adapters", json.dumps(adapters), "--out-dir", "/kaggle/working/r27", "--wheels-assets", wheels,
            "--reference", at("takasuh168", "qwen38-27b-nf4-name-that-llm")] + [x for s in shards for x in ("--shard", s)])
say("27B readers: exit", code)
for name, _ in adapters:
    if os.path.isfile(f"/kaggle/working/r27/{name}.npz"):
        r = np.load(f"/kaggle/working/r27/{name}.npz")
        assert r["ids"].astype(str).tolist() == both.id.tolist()
        show(name, r["logits"], r["labels"].astype(str).tolist())
shutil.rmtree("/kaggle/temp/r27", ignore_errors=True)
pair = at("emilianoneosephiroth", "ntl-qwen3-14b-pair-adapters")
base = os.path.dirname(next(p for p in sorted(glob.glob("/kaggle/input/**/config.json", recursive=True)) if "/14b-base/" in p))
code = run(["pair_reader.py", "--query", "/kaggle/temp/query.csv", "--partners", "/kaggle/temp/partners.npy", "--base", base,
            "--folds", json.dumps([f"{pair}/fold{k}" for k in (0, 1, 2)]), "--out", "/kaggle/working/pair.npz"])
say("pair readers: exit", code)
if os.path.isfile("/kaggle/working/pair.npz"):
    r = np.load("/kaggle/working/pair.npz")
    lab, folds = r["labels"].astype(str).tolist(), [k for k in r.files if k.startswith("fold")]
    for k in folds:
        show("pair " + k, r[k], lab)
    show("pair mean of " + "+".join(folds), sum(r[k] for k in folds) / len(folds), lab)
np.savez("/kaggle/working/rows.npz", ids=both.id.values.astype("U"), y=y, group=group, partner=partner, official=n, labels=np.array(LAB))
say("DONE")
'''

DRY = r'''# rehearsal on a CPU session: every input, the libraries, and that each adapter tensor fits a layer of its base
exec(RUN_HEAD)
import torch
from safetensors import safe_open
def names(path):
    with safe_open(path, "pt") as f:
        return {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
def fits(tag, sd, mods, strip, r):
    bad = []
    for k, s in sd.items():
        if ".lora_A." in k:
            m = mods.get(strip(k.split(".lora_A")[0]))
            b = sd[k.replace("lora_A", "lora_B")]
            if m is None or s != (r, m[0]) or b != (m[1], r):
                bad.append((k, s, b, m))
    n = sum(".lora_A." in k for k in sd)
    say(tag, len(sd), "tensors,", n, "LoRA layers, not fitting:", len(bad), bad[:3], "| head", [(k, v) for k, v in sd.items() if "score" in k])
    assert n and not bad
from transformers import AutoConfig, AutoModel, AutoTokenizer
import transformers
say("image transformers", transformers.__version__)
cfg = AutoConfig.from_pretrained(base); cfg.num_hidden_layers = 28
if getattr(cfg, "layer_types", None): cfg.layer_types = cfg.layer_types[:28]
with torch.device("meta"):
    m = AutoModel.from_config(cfg)
mods = {n: (x.in_features, x.out_features) for n, x in m.named_modules() if isinstance(x, torch.nn.Linear)}
for k in range(5):
    c = json.load(open(f"{pair}/fold{k}/adapter_config.json"))
    sd = names(f"{pair}/fold{k}/adapter_model.safetensors")
    fits(f"pair fold{k} r {c['r']} alpha {c['lora_alpha']}", sd, mods, lambda s: s.removeprefix("base_model.model.").removeprefix("model."), c["r"])
import pair_reader as PR
tok = AutoTokenizer.from_pretrained(base)
seqs = PR.sequences(tok, both.text.astype(str).tolist(), partner)
say("separator id", tok.convert_tokens_to_ids("<|im_start|>"), "| tokens per sequence", np.quantile([len(a) for a, _ in seqs], [0, .5, .9, 1]).tolist(), "total", sum(len(a) for a, _ in seqs))
say("shards", [round(os.path.getsize(p) / 2**30, 2) for p in shards], "wheels", wheels)
check = "import sys; sys.path[:0] = ['.', '/kaggle/temp/py38']\nimport json, torch, transformers, r27_stage as R\nfrom transformers import AutoConfig, AutoModelForSequenceClassification\n" \
    "cfg = AutoConfig.from_pretrained(sys.argv[1], local_files_only=True)\nP = AutoModelForSequenceClassification._model_mapping[type(cfg)]\n" \
    "torch.set_default_device('meta')\nm = P(cfg)\njson.dump({n: (x.in_features, x.out_features) for n, x in m.named_modules() if isinstance(x, torch.nn.Linear)}, open('/kaggle/temp/mods27.json', 'w'))\nprint(transformers.__version__, type(m).__name__)"
from pathlib import Path
import r27_stage as R
R.install_wheels(Path(wheels), Path("/kaggle/temp/py38"))
ref = at("takasuh168", "qwen38-27b-nf4-name-that-llm")
ref = ref + "/base" if os.path.isfile(ref + "/base/config.json") else ref
r = subprocess.run([sys.executable, "-c", check, ref], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH="/kaggle/temp/py38"))
say("27B config:", r.returncode, r.stdout.strip()[-200:], r.stderr.strip()[-600:])
mods = {k: tuple(v) for k, v in json.load(open("/kaggle/temp/mods27.json")).items()}
for name, d in adapters:
    d = d + "/adapter" if os.path.isdir(d + "/adapter") else d
    c = json.load(open(d + "/adapter_config.json"))
    say(name, {k: c[k] for k in ("r", "lora_alpha", "task_type") if k in c}, "labels", c.get("labels", [])[:3])
    fits(name, names(d + "/adapter_model.safetensors"), mods, lambda s: s.replace("base_model.model.model.layers.", "model.language_model.layers.", 1).replace("base_model.model.model.", "model.", 1), c["r"])
say("DONE")
'''


def main():
    dry = "dry" in sys.argv[1:]
    src = json.loads((HERE / "ntl-bicl-m6q-k6-o8" / "ntl-bicl-m6q-k6-o8.ipynb").read_text(encoding="utf-8"))["cells"]
    stage = next(c["source"] for c in src if c["cell_type"] == "code" and c["source"].startswith("%%writefile r27_stage.py"))
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    cells = [{"cell_type": "markdown", "metadata": {}, "source": f"# {globals()['NAME']}\n\nexp130: independent public readers on the fresh rows of {SOURCE}. Private experiment."},
             code(stage), code("%%writefile r27_context.py\n" + (HERE / "r27_context.py").read_text(encoding="utf-8")), code("%%writefile r27_multi.py\n" + (HERE / "r27_multi.py").read_text(encoding="utf-8")),
             code("%%writefile pair_reader.py\n" + (HERE / "pair_reader.py").read_text(encoding="utf-8")),
             code(FRESH.replace("__SEED__", str(SEED)))]
    if dry:         # RUN's own first part (inputs, rows, partners, paths) with the two reader calls left out
        head = RUN.replace('code = run(["r27_multi.py"', 'code = 0 and run(["r27_multi.py"').replace('code = run(["pair_reader.py"', 'code = 0 and run(["pair_reader.py"')
        assert head.count("code = 0 and run(") == 2
        cells.append(code("RUN_HEAD = " + repr(head) + "\n" + DRY))
    else:
        cells.append(code(RUN))
    NAME = globals()["NAME"] + ("-dry" if dry else "")
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    out = HERE / NAME
    out.mkdir(exist_ok=True)
    (out / f"{NAME}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{NAME}", "title": NAME, "code_file": f"{NAME}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": not dry, "enable_tpu": False, "enable_internet": False, "keywords": [],
            "dataset_sources": ["kirderf/ntl-proxy-gens", "lightningv08/ntl-olmo2-native24-final-inference-assets", "tarunnn123/ntl-run6a-closest-fold0", "tarunnn123/ntl-run6a-final", "nischaydnk/ntl-27b-adapters-pub",
                                *[f"nischaydnk/ntl-27b-nf4-shard{i}" for i in range(1, 5)], "takasuh168/qwen38-27b-nf4-name-that-llm", "emilianoneosephiroth/ntl-qwen3-14b-pair-adapters"],
            "competition_sources": ["name-that-llm"], "kernel_sources": [SOURCE], "model_sources": ["qwen-lm/qwen-3/Transformers/14b-base/1"],
            "docker_image": DOCKER, **({} if dry else {"machine_shape": "NvidiaTeslaT4"})}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", NAME, len(cells), "cells")


if __name__ == "__main__":
    main()
