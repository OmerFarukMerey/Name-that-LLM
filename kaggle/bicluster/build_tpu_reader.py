"""exp106: the notebook that trains a Bi-Cluster reader on Kaggle's free TPU v5e-8 (tpu_cluster.py, tpu_run.py).

    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_tpu_reader.py mistral[+qwen32+q14] [suffix] ['<json overrides>']

Several readers are trained one after another in one session, each in its own process with its share ("shares", else equal parts) of the time that is
left (a TPU session waits about a day in the queue and only one may wait). Private kernel; Internet on for the pinned JAX stack (the versions of a public 31B LoRA trainer that runs on this machine).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
from build_fresheval import FRESH  # noqa: E402
from build_pairs import ITEMS, RUN as PAIRS_RUN  # noqa: E402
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
    "phi4": ("stupidxie/ntl-v24-assets", "cluster_phi4_soup3_v22_v18r12_final/cluster_phi4_soup3_v22_v18r12_final",
             "jagatkiran/microsoft-phi-4/Transformers/nyxkrage-uploaded/1", "/nyxkrage-uploaded/", 0.70, {"rows": 8, "max_pass_len": 448}),
    "gemma": ("stupidxie/ntl-v24-assets", "cluster_gemma4_31b_soup3_v21r_final/cluster_gemma4_31b_soup3_v21r_final",
              "google/gemma-4/Transformers/gemma-4-31b/1", "/gemma-4-31b/", 0.60, {"max_pass_len": 448}),
    "olmo": ("stupidxie/ntl-v24-assets", "cluster_olmo32b_v22clean_448_final/cluster_olmo32b_v22clean_448_final",
             "esthermaria/olmo-3-1-32b-instruct/Transformers/32b-instruct-bf16/1", "/32b-instruct-bf16/", 0.60, {"max_pass_len": 448}),
}
# exp132: the public Qwen3.8-27B readers (single passages) go on with the other answers to the prompt in view (tpu_hybrid.py).
# Their full-precision base is a public dataset. Evaluations read everything three times (alone, both orders), hence fewer of them.
Q38 = dict(hybrid=True, rows=8, max_pass_len=448, dropout=0.1, lr=5e-5, head_lr=1e-4, lr2=2e-5, head_lr2=5e-5,
           sets=dict(init=["fresh", "exam", "stack"], mid=["fresh"], stage1=["fresh"], close=["fresh"], final=["fresh", "exam", "stack", "pairs"], soup=["fresh", "exam", "stack"]))
# exp133: run6a_closest left one official fold out: an honest check on the competition's own passages (tpu_run.py, "folds")
# exp135: half of the clusters have labelled answers to a near-twin prompt in front (tpu_hybrid.show_twins), the judged ones are read
# with and without the answers a submission would look up (eval_refs.npz)
_two = ["fresh", "official"]
HELD = dict(folds="official_folds.json", lr=6e-5, head_lr=1.5e-4, lr2=2.5e-5, head_lr2=1e-4, dropout=0.05, official_copies=2, stage2_passes=3, soup=0.0, near_p=0.20,
            show_p=0.5, show_min=0.15, show_most=7, eval_refs="eval_refs.npz", shown_sets=dict(mid=_two, stage1=_two, close=_two, final=_two, all=["fresh", "stack"]),
            sets=dict(init=["fresh", "exam", "official"], mid=_two, stage1=_two, close=_two, final=["fresh", "pairs", "official"], all=["fresh", "exam", "stack"]))
Q38_BASE = "keithtyser/ntl-base-qwen38-27b-bf16"
BASES.update({
    "q38": ("nischaydnk/ntl-27b-adapters-pub", "e162_adapter", "dataset:" + Q38_BASE, "/ntl-base-qwen38-27b-bf16/", 0.66, Q38),
    "q38a": ("tarunnn123/ntl-run6a-final", "adapter", "dataset:" + Q38_BASE, "/ntl-base-qwen38-27b-bf16/", 0.60, Q38),
    "q38c": ("tarunnn123/ntl-run6a-closest-fold0", "", "dataset:" + Q38_BASE, "/ntl-base-qwen38-27b-bf16/", 0.60, {**Q38, **HELD}),
})
# session a's reader trained on: from before its last, official-only stage; other passages are drawn, a smaller step
BASES["q38d"] = ("kernel:ntl-tpu-a", "q38c/close", "dataset:" + Q38_BASE, "/ntl-base-qwen38-27b-bf16/", 0.60, {**Q38, **HELD, "lr": 4e-5, "head_lr": 1e-4, "seed": 1})
ADISAK, BARNEY = "adisak/name-that-llm-generated-passages-18-models", "markbarney/ntl-matched-passages-five-models-1k"
# sources published after the readers' own pool (their v20 pool dates from the first days of December)
NEW = ["adisak/", "kaanefekeles/", "markbarney/", "coiland1/", "ghazarosbarseghyan91/", "tongyuexiao/", "c0nn1e/", "tadeuhayashida/"]
ARGS = dict(deadline_s=29900, exclude_sources=["kirderf/", "coltondowning/"], max_pass_len=384, class_power=1.0, fidelity_clip=[0.7, 1.3],
            new_sources=NEW, old_keep=0.3, rows=6, length=1408, slots=112, dropout=0.25, smoothing=0.05, wd=0.02, lr=3e-5, head_lr=1e-4,
            lr2=1.2e-5, head_lr2=6e-5, ema=0.999, official_copies=4, stage2_passes=4, max_passes=3.0, eval_at=[0.35, 0.7], impostor=0.03, near_p=0.30, near_min=0.30, distinct=True, extra_min=0.6, soup=0.5, seed=0,
            # exp133 (all of it needs style_file; without one the trainer samples by source fidelity alone)
            more_rows="more_rows.parquet", near_official="near_official.npy", style_file="style.npz", style_power=0.7, style_clip=[0.15, 5.0], least_chance=0.05,
            # exp147: 0.3 of the loss compares a passage only with the models that answered its prompt too, so that a subject gives no author away
            panel=0.3,
            close_passages=30000, close_power=1.5, close_official=1, close_lr=2.5e-5, close_head_lr=1e-4)
PINS = ["jax[tpu]==0.10.2", "libtpu==0.0.42.1", "numpy==2.4.6", "safetensors==0.7.0", "tokenizers==0.22.2", "pandas", "pyarrow"]

# exp114's evaluation rows (a passage alone, with a mate of its own author, with another author's); optional
PAIRS = "try:\n" + "".join("    " + l + "\n" if l else "\n" for l in (
    PAIRS_RUN[:PAIRS_RUN.index('os.makedirs("/kaggle/temp/pairs"')].replace("__N__", repr(ITEMS))
    + 'os.makedirs("/kaggle/temp/pairs", exist_ok=True)\nf.to_csv("/kaggle/temp/pairs/pairs.csv", index=False)').split("\n")) \
    + "except Exception as error:\n    print('no pair evaluation:', repr(error)[:300])\n"

RUN = r'''import glob, json, os, shutil, subprocess, sys, time
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:7.0f}s] nb:", *a, flush=True)
mem = {k: v.strip() for k, v in (l.split(":", 1) for l in open("/proc/meminfo") if ":" in l)}
say("python", sys.version.split()[0], "| cpus", os.cpu_count(), "| memory", mem.get("MemTotal"), "| /tmp free GiB", round(shutil.disk_usage("/tmp").free / 2**30))
find = lambda pat, piece="": next(p for p in sorted(glob.glob("/kaggle/input/**/" + pat, recursive=True)) if piece in p)
JOBS = json.loads('__JOBS__')          # [tag, checkpoint dataset, checkpoint folder, piece of the base's path, settings]
END = T0 + JOBS[0][4]["deadline_s"]
shared = dict(pool=find("clean_pool_v1.parquet"), label_check=find("clean_pool_label_check.csv"),
              regroup={"__ADISAK__": find("name_that_llm_generated_passages.parquet"), "__BARNEY__": find("passages.csv", "five-models")}, vault=find("validation_vault_2700.parquet"),
              train_csv=next(p for p in ("/kaggle/input/competitions/name-that-llm/train.csv", "/kaggle/input/name-that-llm/train.csv") if os.path.isfile(p)),
              fresh_test="/kaggle/temp/freshdata/test.csv", fresh_truth="/kaggle/working/fresh_truth.csv", fresh_terms=find("terms.npz", "fresheval"), pairs="/kaggle/temp/pairs/pairs.csv",
              near_file=find("near_prompts.npz"), extra_pool=find("extra_pool.parquet"), stack_rows=find("stack_rows.parquet"))
runs = []
for tag, dataset, ckpt, piece, own in JOBS:
    # "kernel:<name>": a checkpoint of an earlier session of ours
    places = [os.path.dirname(p) for p in glob.glob(f"/kaggle/input/**/{dataset[7:]}/{ckpt}/meta.json", recursive=True)] if dataset.startswith("kernel:") else \
        ["/kaggle/input/datasets/" + dataset + "/" + ckpt, "/kaggle/input/" + dataset.split("/")[1] + "/" + ckpt]
    runs.append(dict(own, **shared, tag=tag, out="/kaggle/working/" + tag, base=os.path.dirname(find("config.json", piece)),
                     ckpt=next(p.rstrip("/") for p in places if os.path.isdir(p))))
    os.makedirs(runs[-1]["out"], exist_ok=True)
    say({k: runs[-1][k] for k in ("tag", "base", "ckpt", "pool", "vault", "fresh_terms")})
for args in [r for r in runs if r.get("cpu_test") and r.get("hybrid")]:      # the same for the hybrid decoder
    import torch
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel
    torch.manual_seed(0)
    cfg = json.load(open(args["base"] + "/config.json")); cfg = cfg.get("text_config") or cfg
    tiny = Qwen3_5TextModel(Qwen3_5TextConfig(vocab_size=cfg["vocab_size"], hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8,
        num_key_value_heads=4, head_dim=16, layer_types=["linear_attention"] * 3 + ["full_attention"], linear_num_key_heads=8, linear_num_value_heads=24,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4, rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=0.25)))
    folder, ck = "/kaggle/temp/tiny-" + args["tag"], "/kaggle/temp/ck-" + args["tag"]
    os.makedirs(folder, exist_ok=True); os.makedirs(ck, exist_ok=True)
    save_file({"model.language_model." + k: v.contiguous() for k, v in tiny.state_dict().items()}, folder + "/model.safetensors")
    json.dump({"model_type": "qwen3_5", "text_config": json.loads(tiny.config.to_json_string(use_diff=False))}, open(folder + "/config.json", "w"))
    shutil.copy(args["base"] + "/tokenizer.json", folder + "/tokenizer.json")
    real = json.load(open(args["ckpt"] + "/adapter_config.json"))
    say("published adapter:", {k: real.get(k) for k in ("r", "lora_alpha", "task_type", "labels")})
    sd = {"base_model.model.score.weight": torch.randn(18, 64) * 0.1}
    for n, m in tiny.named_modules():
        if isinstance(m, torch.nn.Linear):
            sd[f"base_model.model.model.language_model.{n}.lora_A.weight"], sd[f"base_model.model.model.language_model.{n}.lora_B.weight"] = torch.randn(4, m.in_features) * 0.05, torch.randn(m.out_features, 4) * 0.05
    save_file(sd, ck + "/adapter_model.safetensors")
    json.dump(dict({"r": 4, "lora_alpha": 8, "task_type": "SEQ_CLS"}, **({"labels": real["labels"]} if real.get("labels") else {})), open(ck + "/adapter_config.json", "w"))
    args.update(base=folder, ckpt=ck)
    os.environ.update(JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=8")
for args in [r for r in runs if r.get("cpu_test") and not r.get("hybrid")]:      # rehearsal on a CPU session: the real data, tokenizer and environment, a tiny random model
    import torch
    from safetensors.torch import save_file
    from transformers import MistralConfig, MistralModel
    torch.manual_seed(0)
    cfg = json.load(open(args["base"] + "/config.json")); cfg = cfg.get("text_config") or cfg
    if cfg["model_type"] == "gemma4_text":
        from transformers.models.gemma4.modeling_gemma4 import Gemma4TextConfig, Gemma4TextModel
        tiny = Gemma4TextModel(Gemma4TextConfig(
            vocab_size=cfg["vocab_size"], hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=4, num_global_key_value_heads=2, head_dim=8, global_head_dim=16,
            attention_k_eq_v=True, hidden_size_per_layer_input=0, num_kv_shared_layers=0, enable_moe_block=False, sliding_window=1024, layer_types=["sliding_attention", "full_attention"] * 2,
            rope_parameters=cfg["rope_parameters"], pad_token_id=0))
    else:
        tiny = MistralModel(MistralConfig(vocab_size=cfg["vocab_size"], hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=8,
                                          num_key_value_heads=8, head_dim=8, rope_theta=10000.0))
    tiny.save_pretrained("/kaggle/temp/tiny-" + args["tag"])
    if cfg["model_type"] == "gemma4_text":          # the keys of the real config.json; some versions of transformers save others
        import transformers
        file = "/kaggle/temp/tiny-" + args["tag"] + "/config.json"
        small = {**json.load(open(file)), **{k: cfg[k] for k in ("model_type", "vocab_size", "rope_parameters", "attention_k_eq_v", "enable_moe_block", "hidden_activation", "num_kv_shared_layers", "hidden_size_per_layer_input", "rms_norm_eps")},
                 "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 4, "num_global_key_value_heads": 2, "head_dim": 8, "global_head_dim": 16,
                 "layer_types": ["sliding_attention", "full_attention"] * 2}
        json.dump(small, open(file, "w"))
        say("tiny Gemma by transformers", transformers.__version__, {n: tuple(m.weight.shape) for n, m in tiny.named_modules() if isinstance(m, torch.nn.Linear) and n.startswith(("layers.0.self", "layers.1.self"))})
    shutil.copy(args["base"] + "/tokenizer.json", "/kaggle/temp/tiny-" + args["tag"] + "/tokenizer.json")
    meta = json.load(open(args["ckpt"] + "/meta.json"))
    meta["cfg"].update(layers=[1, 2, 4], r=4, alpha=4)
    os.makedirs("/kaggle/temp/ck-" + args["tag"] + "/adapter", exist_ok=True)
    json.dump(meta, open("/kaggle/temp/ck-" + args["tag"] + "/meta.json", "w"))
    dims = {n: tuple(m.weight.shape) for n, m in tiny.named_modules() if isinstance(m, torch.nn.Linear)}
    save_file({f"base_model.model.{n}.lora_{x}.weight": torch.randn(*((4, b) if x == "A" else (a, 4))) * 0.05
               for n, (a, b) in dims.items() for x in "AB"}, "/kaggle/temp/ck-" + args["tag"] + "/adapter/adapter_model.safetensors")
    h = {f"{k}_norms.{i}.{w}": torch.full((64,), 1.0 if w == "weight" else 0.0) for k in ("eos", "mean") for i in range(3) for w in ("weight", "bias")}
    h.update({f"{k}.weight": torch.randn(18, 384) * 0.01 for k in ("plain", "centered")}, **{f"{k}.bias": torch.zeros(18) for k in ("plain", "centered")})
    save_file(h, "/kaggle/temp/ck-" + args["tag"] + "/heads.safetensors")
    args.update(base="/kaggle/temp/tiny-" + args["tag"], ckpt="/kaggle/temp/ck-" + args["tag"])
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
for j, args in enumerate(runs):
    now = time.time()
    budget = (END - now) * args.get("share", 1.0) / sum(r.get("share", 1.0) for r in runs[j:])      # its part of what is left; a reader that fails leaves its time to the next
    if budget < args.get("least_s", 3600):
        say("skipping", args["tag"], f"only {budget:.0f} s left")
        continue
    args.update(t0=now, deadline_s=budget)
    say("==", args["tag"], f"{budget:.0f} s")
    p = subprocess.Popen(["/tmp/venv/bin/python", "-u", "tpu_run.py", json.dumps(args)], env=env)
    code = None
    while code is None:
        try:
            code = p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            if time.time() > now + budget + 600:
                say("deadline: stopping the run; the checkpoints written so far stay")
                p.kill()
                p.wait()
                code = "killed"
    say("exit", args["tag"], code, f"{time.time() - now:.0f} s")
for r, _, fs in os.walk("/kaggle/working"):
    say(r, [(f, round(os.path.getsize(os.path.join(r, f)) / 2**20, 1)) for f in sorted(fs)][:20])
'''


def build(tag, suffix="", **over):
    tags = tag.split("+")
    name = f"ntl-tpu-{'-'.join(tags)}{suffix}"
    shares = over.pop("shares", None) or [1.0] * len(tags)
    jobs = [[t, BASES[t][0], BASES[t][1], BASES[t][3], {**ARGS, "init_fresh_min": BASES[t][4], **BASES[t][5], **over, "share": s}] for t, s in zip(tags, shares, strict=True)]
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    run = RUN.replace("__JOBS__", json.dumps(jobs)).replace("__PINS__", repr(PINS)).replace("__ADISAK__", ADISAK).replace("__BARNEY__", BARNEY)
    assert "__" not in run.replace("__init__", "").replace("__name__", "").replace("__version__", ""), [l for l in run.split("\n") if "__" in l]
    cells = [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp106: the Bi-Cluster readers {[BASES[t][1].split('/')[-1] for t in tags]} trained further on "
              "the newest public pool with independently drawn authors, on a TPU v5e-8. Private."},
             code("%%writefile tpu_cluster.py\n" + (HERE / "tpu_cluster.py").read_text(encoding="utf-8")),
             *([code("%%writefile tpu_hybrid.py\n" + (HERE / "tpu_hybrid.py").read_text(encoding="utf-8"))] if any(BASES[t][5].get("hybrid") for t in tags) else []),
             code("%%writefile pool_keys.py\n" + (HERE / "pool_keys.py").read_text(encoding="utf-8")),
             code("%%writefile tpu_run.py\n" + (HERE / "tpu_run.py").read_text(encoding="utf-8")),
             code(FRESH.replace("__SEED__", str(SEED))), code(PAIRS), code(run)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": True, "enable_internet": True, "keywords": [],
            "dataset_sources": sorted({BASES[t][0] for t in tags if not BASES[t][0].startswith("kernel:")} | {BASES[t][2][8:] for t in tags if BASES[t][2].startswith("dataset:")}) + ["oporstone/ntl-clean-pool-v1", ADISAK, BARNEY, "jamesweatherhead/name-that-llm-18-model-verified-corpus", "kirderf/ntl-proxy-gens"],
            "kernel_sources": [SOURCE, "omerfarukmerey/ntl-pool-near", "omerfarukmerey/ntl-extra-prep"], "competition_sources": ["name-that-llm"], "model_sources": [BASES[t][2] for t in tags if not BASES[t][2].startswith("dataset:")], "machine_shape": "TpuV5E8"}
    if over.get("cpu_test"):
        meta.update(enable_tpu=False)
        meta.pop("machine_shape")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}: {len(cells)} cells;", json.dumps(jobs))


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "mistral", sys.argv[2] if len(sys.argv) > 2 else "", **(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}))
