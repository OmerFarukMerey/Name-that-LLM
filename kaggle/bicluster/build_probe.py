"""exp094: can the public "Bi-Cluster" readers of the 0.771 team (stupidxie/ntl-v24-assets, CC0; weights only, no
inference code) be run from their meta.json alone?

Each reader is a base LLM with a LoRA (r 32, alpha 64, all linear modules), read bidirectionally over one prompt cluster
("Instruction: ..." header, then "[Response j]" passage "[/Response]<eos>" per passage), pooled per passage at 8 layers
(EOS state + mean state, one LayerNorm each) into two linear heads (plain, cluster-centred). The exact forward is not
published, so this notebook extracts the raw pooled states under several attention / position variants and saves them;
the recipe (norm, scale, block order, centring) is then searched offline against in-sample train accuracy (the "final"
models saw all of train) and checked on kirderf's exact proxy generations of 12-19..21 (after the weights' release).

    python kaggle/bicluster/build_probe.py [phi4|q14]     # writes kaggle/bicluster/ntl-bicl-probe-<tag>/
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER = "gcr.io/kaggle-private-byod/python@sha256:2757e0c7d1e0a9cb43da657b97e223c321a98f5014bdf64f44f2f6b083ad2b2f"
READERS = {
    "phi4": dict(model="jagatkiran/microsoft-phi-4/Transformers/nyxkrage-uploaded/1",
                 ckpt="cluster_phi4_soup3_v22_v18r12_final", base_glob="nyxkrage-uploaded"),
    "q14": dict(model="qwen-lm/qwen-3/Transformers/14b-base/1",
                ckpt="cluster_q14_soup_v20_v18r_final", base_glob="14b-base"),
}

LIB = r'''import glob, json, os, re, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

T0 = time.time()
def log(*a): print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)

# ---- attention override: every SDPA call uses OVR['mask'] (bool, True = attend) when it is set ----
_orig_sdpa = F.scaled_dot_product_attention
OVR = {"mask": None, "calls": 0}
def _sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    if OVR["mask"] is not None:
        OVR["calls"] += 1
        return _orig_sdpa(query, key, value, attn_mask=OVR["mask"].to(query.device), dropout_p=0.0, is_causal=False, **kw)
    return _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)
F.scaled_dot_product_attention = _sdpa
torch.nn.functional.scaled_dot_product_attention = _sdpa


def find_dir(pattern, must):
    hits = sorted(p for p in glob.glob(pattern, recursive=True) if must in p)
    assert hits, (pattern, must)
    return os.path.dirname(hits[0])


def load_reader(base_glob, ckpt):
    base = find_dir("/kaggle/input/**/config.json", base_glob)
    ck = find_dir(f"/kaggle/input/**/{ckpt}/**/meta.json", ckpt)
    meta = json.load(open(os.path.join(ck, "meta.json")))
    cfg = meta["cfg"]
    log("base", base, "| ckpt", ck)
    tok = AutoTokenizer.from_pretrained(base)
    from transformers import AutoConfig
    nl = AutoConfig.from_pretrained(base).num_hidden_layers
    # 13.6 B layer weights in fp16 = 12.7 GiB per T4; the embedding table loads on GPU 0 and moves to the CPU below
    # (a "cpu" entry in the device map leaves it as meta tensors under accelerate's offload hooks): ~1.8 GiB left per GPU
    dmap = {"embed_tokens": 0, "rotary_emb": 0, "embed_dropout": 0, "norm": 1}
    dmap.update({f"layers.{i}": (0 if i < nl // 2 else 1) for i in range(nl)})
    kw = dict(dtype=torch.float16, device_map=dmap, low_cpu_mem_usage=True)
    try:
        model = AutoModel.from_pretrained(base, attn_implementation="sdpa", **kw)
    except Exception as e:  # noqa: BLE001
        log("sdpa load failed:", repr(e)[:300]); model = AutoModel.from_pretrained(base, **kw)
    model.eval()
    from accelerate.hooks import remove_hook_from_module
    remove_hook_from_module(model.embed_tokens)
    model.embed_tokens.to("cpu")
    torch.cuda.empty_cache()
    log("loaded", type(model).__name__, "layers", len(model.layers), "devices", sorted({str(p.device) for p in model.parameters()}))
    # merge the LoRA: W += (alpha / r) * B @ A
    sd = load_file(os.path.join(ck, "adapter", "adapter_model.safetensors"))
    scale = cfg["alpha"] / cfg["r"]
    mods = dict(model.named_modules())
    n = 0
    for k in sorted(sd):
        if ".lora_A." not in k:
            continue
        name = k.split(".lora_A.")[0].replace("base_model.model.", "", 1)
        m = mods[name]
        A, B = sd[k], sd[k.replace(".lora_A.", ".lora_B.")]
        W = m.weight
        try:
            d = (B.to(W.device, torch.float32) @ A.to(W.device, torch.float32)) * scale
            W.data.add_(d.to(W.dtype)); del d
        except RuntimeError:
            torch.cuda.empty_cache()
            d = ((B.float() @ A.float()) * scale).to(W.dtype)
            W.data.add_(d.to(W.device)); del d
        n += 1
    torch.cuda.empty_cache()
    log("merged", n, "LoRA pairs, scale", scale, "| mem", [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())])
    heads = load_file(os.path.join(ck, "heads.safetensors"))
    return tok, model, cfg, meta, heads


def build_cluster(cfg, tok_ids):
    """ids, block index per token (0 = header, j = passage j), per passage (passage start, passage end, eos index)."""
    ids = list(cfg["header_ids"]); blk = [0] * len(ids); spans = []
    for j, p in enumerate(tok_ids):
        o = cfg["open_ids_list"][j]
        b0 = len(ids)
        ids += o; s = len(ids); ids += p; e = len(ids); ids += cfg["close_ids"]
        spans.append((b0, s, e, len(ids) - 1))
        blk += [j + 1] * (len(ids) - b0)
    return ids, np.array(blk), spans


class Extractor:
    def __init__(self, model, cfg):
        self.model, self.cfg, self.cap = model, cfg, {}
        self.dev = next(model.layers[0].parameters()).device
        for li in cfg["layers"]:
            model.layers[li - 1].register_forward_hook(self._hook(li))
        model.norm.register_forward_hook(self._hook("post"))
        self.spans = None

    def _hook(self, key):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            h = h[0].float()                      # (L, D), batch of one cluster
            rows = []
            for (b0, s, e, eos) in self.spans:
                rows.append(torch.stack([h[eos], h[s:e].mean(0), h[b0:eos + 1].mean(0)]))
            self.cap[key] = torch.stack(rows).to(torch.float16).cpu()      # (k, 3, D)
        return f

    @torch.no_grad()
    def run(self, tok_ids, variant="bi"):
        ids, blk, spans = build_cluster(self.cfg, tok_ids)
        L = len(ids); self.spans = spans; self.cap = {}
        pos = np.arange(L)
        if variant == "bi":
            m = torch.ones(L, L, dtype=torch.bool)
        elif variant == "causal":
            m = torch.tril(torch.ones(L, L, dtype=torch.bool))
        elif variant == "nocross":         # a passage block sees the header and itself; the header sees itself
            b = torch.from_numpy(blk)
            m = (b[:, None] == b[None, :]) | (b[None, :] == 0)
        elif variant == "restart":         # full attention, positions restart at every passage block
            m = torch.ones(L, L, dtype=torch.bool)
            H = len(self.cfg["header_ids"])
            for (b0, s, e, eos) in spans:
                pos[b0:eos + 1] = H + np.arange(eos + 1 - b0)
        else:
            raise ValueError(variant)
        OVR["mask"] = m[None, None]
        emb = self.model.embed_tokens(torch.tensor([ids])).to(self.dev)      # the table lives on the CPU
        try:
            self.model(inputs_embeds=emb, position_ids=torch.tensor([pos], device=self.dev))
        finally:
            OVR["mask"] = None
        keys = list(self.cfg["layers"]) + ["post"]
        return torch.stack([self.cap[k] for k in keys], 1).numpy(), L      # (k, 9, 3, D)


def self_test(ex, tok):
    """Change the last token of passage 2: passage 1's pooled states move only if attention is bidirectional."""
    a = tok("The quick brown fox jumps over the lazy dog.", add_special_tokens=False).input_ids
    b = tok("A slow green turtle crawls under the old fence.", add_special_tokens=False).input_ids
    b2 = list(b); b2[-1] = a[0]
    out = {}
    for v in ("bi", "causal", "nocross"):
        c0 = OVR["calls"]
        fa, _ = ex.run([a, b], v); fb, _ = ex.run([a, b2], v)
        d = np.abs(fa.astype(np.float32) - fb.astype(np.float32))
        out[v] = dict(slot0=float(d[0].max()), slot1=float(d[1].max()), sdpa_calls=OVR["calls"] - c0)
    log("self-test (max |diff| of pooled states after changing the last token of passage 2):", out)
    return out


def quick_logits(feats, heads, cfg, order="eos_first", post=False, mean_kind=1):
    """Default recipe: LayerNorm per block, x block_scale, concat, plain head. feats (N, 9, 3, D)."""
    f = torch.from_numpy(feats.astype(np.float32))
    nl = len(cfg["layers"]); blocks_e, blocks_m = [], []
    for i in range(nl):
        src = f[:, nl] if (post and i == nl - 1) else f[:, i]
        e = F.layer_norm(src[:, 0], src[:, 0].shape[-1:], heads[f"eos_norms.{i}.weight"].float(), heads[f"eos_norms.{i}.bias"].float())
        m = F.layer_norm(src[:, mean_kind], src[:, mean_kind].shape[-1:], heads[f"mean_norms.{i}.weight"].float(), heads[f"mean_norms.{i}.bias"].float())
        blocks_e.append(e); blocks_m.append(m)
    if order == "eos_first":
        z = torch.cat(blocks_e + blocks_m, -1)
    else:
        z = torch.cat([t for p in zip(blocks_e, blocks_m) for t in p], -1)
    z = z * cfg.get("block_scale", 1.0)
    return (z @ heads["plain.weight"].float().T + heads["plain.bias"].float()).numpy()
'''

RUN = r'''exec(open('/tmp/bicl.py').read())
import transformers, sys
log("torch", torch.__version__, "transformers", transformers.__version__, "gpus", torch.cuda.device_count())
TAG, BASE_GLOB, CKPT = "__TAG__", "__BASE_GLOB__", "__CKPT__"
N_TRAIN_PROMPTS, N_VAR_PROMPTS, MAX_FRESH = 50, 17, 2000
BUDGET_S = 3 * 3600

TRAIN = next(p for p in glob.glob('/kaggle/input/**/train.csv', recursive=True) if 'name-that-llm' in p)
KGEN = glob.glob('/kaggle/input/**/ntl_kgen_all.csv', recursive=True)[0]
tr = pd.read_csv(TRAIN, dtype={"id": str})
g = pd.read_csv(KGEN, low_memory=False)
g["day"] = g.day.astype(str).str.replace(".0", "", regex=False).str.replace("-", "")
fresh = g[g.day.isin(["20261219", "20261220", "20261221"]) & g.passed_filter & (g.finish == "stop") & g.error.isna()].copy()
fresh = fresh[fresh.text.astype(str).str.len() > 50].reset_index(drop=True)
fresh["id"] = ["k%05d" % i for i in range(len(fresh))]
rng = np.random.default_rng(94)
if len(fresh) > MAX_FRESH:
    fresh = fresh.iloc[np.sort(rng.choice(len(fresh), MAX_FRESH, replace=False))].reset_index(drop=True)
prompts = sorted(tr.prompt_id.unique())
sub = tr[tr.prompt_id.isin(prompts[:N_TRAIN_PROMPTS])].reset_index(drop=True)
log("train subset", len(sub), "fresh", len(fresh), fresh.model.value_counts().to_dict())

tok, model, cfg, meta, heads = load_reader(BASE_GLOB, CKPT)
LABELS = meta["labels"]; L2I = {l: i for i, l in enumerate(LABELS)}
ex = Extractor(model, cfg)
st = self_test(ex, tok)

def encode(texts):
    return [tok(t, add_special_tokens=False).input_ids[:cfg["max_pass_len"]] for t in texts]

def clusters_of(df, sizes, seed):
    """Random clusters inside each prompt, sizes drawn from `sizes`."""
    r = np.random.default_rng(seed); out = []
    for _, idx in df.groupby("prompt_id").indices.items():
        idx = r.permutation(idx)
        while len(idx):
            k = int(r.choice(sizes)); out.append(idx[:k].tolist()); idx = idx[k:]
    return out

def run_set(df, clusters, variant, tag):
    enc = encode(df.text.fillna("").astype(str).tolist())
    D = None; feats = None; meta_rows = []; ntok = 0; t = time.time()
    for ci, cl in enumerate(clusters):
        f, L = ex.run([enc[i] for i in cl], variant)
        if feats is None:
            feats = np.zeros((len(df),) + f.shape[1:], dtype=np.float16)
        for j, i in enumerate(cl):
            feats[i] = f[j]; meta_rows.append((i, ci, j, len(cl), len(enc[i])))
        ntok += L
        if ci % 200 == 0:
            log(f"  {tag}/{variant}: cluster {ci}/{len(clusters)} tokens {ntok} ({ntok / max(time.time() - t, 1e-6):.0f} tok/s)")
    m = pd.DataFrame(meta_rows, columns=["row", "cluster", "slot", "k", "n_tok"]).sort_values("row").reset_index(drop=True)
    m["id"] = df.id.values; m["prompt_id"] = df.prompt_id.values; m["model"] = df.model.values
    log(f"{tag}/{variant}: {len(df)} rows, {len(clusters)} clusters, {ntok} tokens, {time.time() - t:.0f} s")
    return feats, m

def report(feats, m, tag):
    y = m.model.map(L2I).to_numpy()
    for order in ("eos_first", "interleaved"):
        for post in (False, True):
            for mk in (1, 2):
                lg = quick_logits(feats, heads, cfg, order, post, mk)
                lp = lg - np.logaddexp.reduce(lg, 1, keepdims=True)
                acc = float((lg.argmax(1) == y).mean()); nll = float(-lp[np.arange(len(y)), y].mean())
                log(f"   {tag:28s} order={order:11s} post={int(post)} mean={mk}: acc {acc:.4f} nll {nll:.3f}")

os.makedirs("/kaggle/working/out", exist_ok=True)
def save(feats, m, name):
    np.save(f"/kaggle/working/out/{name}.npy", feats); m.to_csv(f"/kaggle/working/out/{name}.csv", index=False)

# 1. variants on a small in-sample subset (the same clusters for every variant, sizes 2-4)
var = sub[sub.prompt_id.isin(prompts[:N_VAR_PROMPTS])].reset_index(drop=True)
vcl = clusters_of(var, [2, 3, 4], 1)
for v in ("bi", "causal", "nocross", "restart"):
    f, m = run_set(var, vcl, v, "var"); report(f, m, f"var-{v}"); save(f, m, f"{TAG}_var_{v}")
f, m = run_set(var, [[i] for i in range(len(var))], "bi", "var-single"); report(f, m, "var-single-bi"); save(f, m, f"{TAG}_var_single_bi")
f, m = run_set(var, [[i] for i in range(len(var))], "causal", "var-single"); report(f, m, "var-single-causal"); save(f, m, f"{TAG}_var_single_causal")

# 2. the main variant on the fresh rows (cluster sizes 1-3, as in the hidden test) and on the larger train subset
best = "bi"
if time.time() - T0 < BUDGET_S:
    f, m = run_set(fresh, clusters_of(fresh, [1, 2, 3], 2), best, "fresh"); report(f, m, "fresh"); save(f, m, f"{TAG}_fresh_{best}")
if time.time() - T0 < BUDGET_S:
    f, m = run_set(sub, clusters_of(sub, [1, 2, 3, 4], 3), best, "train"); report(f, m, "train"); save(f, m, f"{TAG}_train_{best}")
if time.time() - T0 < BUDGET_S:
    f, m = run_set(fresh, [[i] for i in range(len(fresh))], best, "fresh-single"); report(f, m, "fresh-single"); save(f, m, f"{TAG}_fresh_single_{best}")
fresh[["id", "prompt_id", "model", "text", "day"]].to_csv("/kaggle/working/out/fresh_rows.csv", index=False)
json.dump({"labels": LABELS, "cfg": cfg, "self_test": st}, open(f"/kaggle/working/out/{TAG}_info.json", "w"))
log("done")
'''


def build(tag):
    r = READERS[tag]
    name = f"ntl-bicl-probe-{tag}"
    run = RUN.replace("__TAG__", tag).replace("__BASE_GLOB__", r["base_glob"]).replace("__CKPT__", r["ckpt"])
    cells = [{"cell_type": "markdown", "metadata": {}, "source":
              f"# {name}\n\nexp094: raw pooled states of the public Bi-Cluster reader `{r['ckpt']}` "
              "(stupidxie/ntl-v24-assets) under several attention / position variants, on a train subset and on "
              "kirderf's exact proxy generations of 12-19..21. Private experiment."},
             {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
              "source": "%%writefile /tmp/bicl.py\n" + LIB},
             {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": run}]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": ["stupidxie/ntl-v24-assets", "kirderf/ntl-proxy-gens"],
            "competition_sources": ["name-that-llm"], "kernel_sources": [], "model_sources": [r["model"]],
            "docker_image": DOCKER, "machine_shape": "NvidiaTeslaT4", "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}: {len(cells)} cells")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "phi4")
