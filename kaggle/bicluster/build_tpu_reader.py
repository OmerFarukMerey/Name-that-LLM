"""exp106: the notebook that trains a Bi-Cluster reader on Kaggle's free TPU v5e-8 (tpu_cluster.py, tpu_run.py).

    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_tpu_reader.py mistral [suffix] ['<json overrides>']

Private kernel; Internet on for the pinned JAX stack (the versions of a public 31B LoRA trainer that runs on this machine).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
from build_fresheval import FRESH  # noqa: E402
from build_readereval import SEED, SOURCE  # noqa: E402

HERE = Path(__file__).resolve().parent
# tag -> (dataset of the checkpoint, checkpoint folder inside it, Kaggle model, a piece of its path, least fresh-row accuracy, settings)
BASES = {
    "mistral": ("stupidxie/ntl-v24-assets", "cluster_mistral24b_soup_v20_v18r_final/cluster_mistral24b_soup_v20_v18r_final",
                "mistral-ai/mistral-small-24b/Transformers/mistral-small-24b-base-2501/1", "/mistral-small-24b-base-2501/", 0.70, {}),
    "qwen32": ("stupidxie/ntl-v20-models", "cluster_qwen32b_v23_soup_final", "qwen-lm/qwen-3/Transformers/32b/1", "/32b/", 0.70,
               {"max_pass_len": 448}),
    "q14": ("stupidxie/ntl-v24-assets", "cluster_q14_soup_v20_v18r_final/cluster_q14_soup_v20_v18r_final",
            "qwen-lm/qwen-3/Transformers/14b-base/1", "/14b-base/", 0.69, {"rows": 8}),
}
ADISAK, BARNEY = "adisak/name-that-llm-generated-passages-18-models", "markbarney/ntl-matched-passages-five-models-1k"
# sources published after the readers' own pool (their v20 pool dates from the first days of December)
NEW = ["adisak/", "kaanefekeles/", "markbarney/", "coiland1/", "ghazarosbarseghyan91/", "tongyuexiao/", "c0nn1e/", "tadeuhayashida/"]
ARGS = dict(deadline_s=29900, exclude_sources=["kirderf/", "coltondowning/"], max_pass_len=384, class_power=1.0, fidelity_clip=[0.7, 1.3],
            new_sources=NEW, old_keep=0.5, rows=6, length=1408, slots=112, dropout=0.25, smoothing=0.05, wd=0.02, lr=3e-5, head_lr=1e-4,
            lr2=1.2e-5, head_lr2=6e-5, ema=0.999, official_copies=4, stage2_passes=4, max_passes=3.0, eval_at=[0.35, 0.7], seed=0)
PINS = ["jax[tpu]==0.10.2", "libtpu==0.0.42.1", "numpy==2.4.6", "safetensors==0.7.0", "tokenizers==0.22.2", "pandas", "pyarrow"]

RUN = r'''import glob, json, os, shutil, subprocess, sys, time
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:7.0f}s] nb:", *a, flush=True)
mem = {k: v.strip() for k, v in (l.split(":", 1) for l in open("/proc/meminfo") if ":" in l)}
say("python", sys.version.split()[0], "| cpus", os.cpu_count(), "| memory", mem.get("MemTotal"), "| /tmp free GiB", round(shutil.disk_usage("/tmp").free / 2**30))
find = lambda pat, piece="": next(p for p in sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True)) if piece in p)
args = json.loads('__ARGS__')
args.update(t0=T0, out="/kaggle/working/reader", base=os.path.dirname(find("config.json", "__FIND__")),
            ckpt=next(p for p in (f"/kaggle/input/datasets/__DATASET__/__CKPT__", "/kaggle/input/" + "__DATASET__".split("/")[1] + "/__CKPT__") if os.path.isdir(p)),
            pool=find("clean_pool_v1.parquet"), label_check=find("clean_pool_label_check.csv"),
            regroup={"__ADISAK__": find("name_that_llm_generated_passages.parquet"), "__BARNEY__": find("passages.csv", "five-models")}, vault=find("validation_vault_2700.parquet"),
            train_csv=next(p for p in ("/kaggle/input/competitions/name-that-llm/train.csv", "/kaggle/input/name-that-llm/train.csv") if os.path.isfile(p)),
            fresh_test="/kaggle/temp/freshdata/test.csv", fresh_truth="/kaggle/working/fresh_truth.csv", fresh_terms=find("terms.npz", "fresheval"))
say({k: args[k] for k in ("base", "ckpt", "pool", "vault", "fresh_terms")})
os.makedirs(args["out"], exist_ok=True)
if args.get("cpu_test"):      # rehearsal on a CPU session: the real data, tokenizer and environment, a tiny random model
    import torch
    from safetensors.torch import save_file
    from transformers import MistralConfig, MistralModel
    torch.manual_seed(0)
    cfg = json.load(open(args["base"] + "/config.json"))
    MistralModel(MistralConfig(vocab_size=cfg["vocab_size"], hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8,
                               num_key_value_heads=8, head_dim=8, rope_theta=10000.0)).save_pretrained("/kaggle/temp/tiny")
    shutil.copy(args["base"] + "/tokenizer.json", "/kaggle/temp/tiny/tokenizer.json")
    meta = json.load(open(args["ckpt"] + "/meta.json"))
    meta["cfg"].update(layers=[1, 2, 4], r=4, alpha=4)
    os.makedirs("/kaggle/temp/ck/adapter", exist_ok=True)
    json.dump(meta, open("/kaggle/temp/ck/meta.json", "w"))
    dims = {"self_attn.q_proj": (64, 64), "self_attn.k_proj": (64, 64), "self_attn.v_proj": (64, 64), "self_attn.o_proj": (64, 64),
            "mlp.gate_proj": (128, 64), "mlp.up_proj": (128, 64), "mlp.down_proj": (64, 128)}
    save_file({f"base_model.model.layers.{i}.{m}.lora_{x}.weight": torch.randn(*((4, b) if x == "A" else (a, 4))) * 0.05
               for i in range(4) for m, (a, b) in dims.items() for x in "AB"}, "/kaggle/temp/ck/adapter/adapter_model.safetensors")
    h = {f"{k}_norms.{i}.{w}": torch.full((64,), 1.0 if w == "weight" else 0.0) for k in ("eos", "mean") for i in range(3) for w in ("weight", "bias")}
    h.update({f"{k}.weight": torch.randn(18, 384) * 0.01 for k in ("plain", "centered")}, **{f"{k}.bias": torch.zeros(18) for k in ("plain", "centered")})
    save_file(h, "/kaggle/temp/ck/heads.safetensors")
    args.update(base="/kaggle/temp/tiny", ckpt="/kaggle/temp/ck")
    os.environ.update(JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=8")

# the pinned stack in its own environment
os.environ["UV_HTTP_TIMEOUT"] = "300"
sh = lambda cmd: subprocess.run(cmd, capture_output=True, text=True)
for attempt in range(3):
    a = sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    b = sh(["uv", "venv", "--clear", "-p", "3.11", "/tmp/venv"])
    c = sh(["uv", "pip", "install", "-p", "/tmp/venv/bin/python", *__PINS__])
    say("environment", a.returncode, b.returncode, c.returncode, (c.stderr or "")[-600:])
    if c.returncode == 0:
        break
    time.sleep(20)
assert c.returncode == 0, "the environment could not be installed"
env = dict(os.environ, PYTHONUNBUFFERED="1", XLA_FLAGS=(os.environ.get("XLA_FLAGS", "") + " --xla_llvm_disable_expensive_passes=true").strip())
p = subprocess.Popen(["/tmp/venv/bin/python", "-u", "tpu_run.py", json.dumps(args)], env=env)
code = None
while code is None:
    try:
        code = p.wait(timeout=30)
    except subprocess.TimeoutExpired:
        if time.time() - T0 > args["deadline_s"] + 900:
            say("deadline: stopping the run; the checkpoints written so far stay")
            p.kill()
            code = "killed"
say("exit", code)
for r, _, fs in os.walk(args["out"]):
    say(r, [(f, round(os.path.getsize(os.path.join(r, f)) / 2**20, 1)) for f in sorted(fs)])
'''


def build(tag, suffix="", **over):
    dataset, ckpt, model, piece, least, own = BASES[tag]
    name = f"ntl-tpu-{tag}{suffix}"
    args = {**ARGS, "init_fresh_min": least, **own, **over}
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    run = RUN.replace("__ARGS__", json.dumps(args)).replace("__FIND__", piece).replace("__DATASET__", dataset).replace("__CKPT__", ckpt) \
        .replace("__PINS__", repr(PINS)).replace("__ADISAK__", ADISAK).replace("__BARNEY__", BARNEY)
    assert "__" not in run.replace("__init__", "").replace("__name__", ""), [l for l in run.split("\n") if "__" in l]
    cells = [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp106: the Bi-Cluster reader `{ckpt.split('/')[-1]}` trained further on "
              "the newest public pool, on a TPU v5e-8. Private."},
             code("%%writefile tpu_cluster.py\n" + (HERE / "tpu_cluster.py").read_text(encoding="utf-8")),
             code("%%writefile tpu_run.py\n" + (HERE / "tpu_run.py").read_text(encoding="utf-8")),
             code(FRESH.replace("__SEED__", str(SEED))), code(run)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": True, "enable_internet": True, "keywords": [],
            "dataset_sources": [dataset, "oporstone/ntl-clean-pool-v1", ADISAK, BARNEY, "jamesweatherhead/name-that-llm-18-model-verified-corpus", "kirderf/ntl-proxy-gens"],
            "kernel_sources": [SOURCE], "competition_sources": ["name-that-llm"], "model_sources": [model], "machine_shape": "TpuV5E8"}
    if args.get("cpu_test"):
        meta.update(enable_tpu=False)
        meta.pop("machine_shape")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}: {len(cells)} cells;", json.dumps(args))


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "mistral", sys.argv[2] if len(sys.argv) > 2 else "", **(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}))
