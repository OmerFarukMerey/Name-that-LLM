"""Bi-Cluster readers: inference for the public checkpoints of stupidxie/ntl-v24-assets and ntl-v20-models (CC0).

The checkpoints (team "Yang Kuang Ou", public LB 0.771, pipeline spec in stupidxie/ntl-e11b-audit-oofs) ship weights and a
meta.json but no inference code. This module rebuilds the forward from meta.json and the public L24 reader design:

  * the passages of one inferred prompt are read together, in one sequence
        header  [Response 1] passage 1 [/Response]<eos>  [Response 2] passage 2 [/Response]<eos> ...
    with the token ids stored in meta.json (header_ids, open_ids_list, close_ids);
  * attention is bidirectional inside a cluster (no causal mask), positions run from 0 inside each cluster;
  * per passage and per read layer: the state at its <eos> and the mean state over its own tokens, one LayerNorm each,
    concatenated as [eos blocks..., mean blocks...] and scaled by block_scale;
  * two linear heads: `plain` on that vector, `centered` on the vector minus its cluster mean (clusters of 2+).

Several clusters are packed into one forward (block-diagonal attention mask), which equals reading them one by one.
The causal mask is replaced by overriding torch's scaled_dot_product_attention while a pack is read.

The base model is split over two GPUs (first half of the layers on one, second half on the other). Two threads read
packs at once, each GPU holding one pack at a time, so both GPUs stay busy; the mask and the pooled states are kept per
thread.
"""
import gc
import json
import os
import shutil
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

_ORIG_SDPA = F.scaled_dot_product_attention
_TLS = threading.local()        # per thread: mask (the pack's attention mask), spans, cap (pooled states), held (gate),
                                # calls (attention calls that used the mask), local / mask_local (windowed layers)


def _sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    mask = getattr(_TLS, "mask", None)
    if mask is not None:
        _TLS.calls = getattr(_TLS, "calls", 0) + 1
        if getattr(_TLS, "local", False) and getattr(_TLS, "mask_local", None) is not None:
            mask = _TLS.mask_local
        return _ORIG_SDPA(query, key, value, attn_mask=mask.to(query.device), dropout_p=0.0, is_causal=False, **kw)
    return _ORIG_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kw)


def install():
    F.scaled_dot_product_attention = _sdpa
    torch.nn.functional.scaled_dot_product_attention = _sdpa


def uninstall():
    F.scaled_dot_product_attention = _ORIG_SDPA
    torch.nn.functional.scaled_dot_product_attention = _ORIG_SDPA


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def make_clusters(groups, n_tok, max_k=4, max_tokens=1900, overhead=12):
    """Split every prompt group into clusters of at most max_k passages and max_tokens tokens, in row order."""
    out = []
    order = np.argsort(groups, kind="stable")
    g_sorted = np.asarray(groups)[order]
    start = 0
    for end in list(np.flatnonzero(np.diff(g_sorted)) + 1) + [len(order)]:
        idx = order[start:end].tolist()
        start = end
        n_parts = max(1, -(-len(idx) // max_k))
        parts = [idx[i::n_parts] for i in range(n_parts)] if n_parts > 1 else [idx]
        for part in parts:
            cur, cur_tok = [], 0
            for i in sorted(part):
                t = n_tok[i] + overhead
                if cur and cur_tok + t > max_tokens:
                    out.append(cur)
                    cur, cur_tok = [], 0
                cur.append(i)
                cur_tok += t
            if cur:
                out.append(cur)
    return out


def family(label):
    """Kimi and Qwen join GLM, their usual confusion (as in tpu_run.py)."""
    f = label.split("-")[0]
    return "glm" if f in ("kimi", "qwen3.8") else f


def with_labelled(groups, n_tok, refs, n_ref, cfg, max_k=4, most=4, length=1408):
    """exp141, the choice of tpu_cluster.predict_shown: per cluster of passages the labelled answers to near-twin prompts that join it.
    refs: dict(lists: per passage [(rank of the prompt, number of an answer)], label: author per answer, guess: author per passage as read
    so far). -> [(passages, answers)], clusters without any answer left out."""
    over, tag = max(len(o) for o in cfg["open_ids_list"]) + len(cfg["close_ids"]), max(len(t) for t in cfg["label_ids"])
    out = []
    for c in make_clusters(groups, n_tok, max_k, length // 2, over):
        fams, seen, got = {family(refs["guess"][i]) for i in c}, set(), []
        room = length - len(cfg["header_ids"]) - sum(n_tok[i] + over for i in c)
        for rank, r in sorted((x for i in c for x in refs["lists"][i]), key=lambda x: x[0]):
            if len(got) >= min(most, len(cfg["open_ids_list"]) - len(c)):
                break
            key, need = (rank, refs["label"][r]), n_ref[r] + over + tag
            if r in seen or key in seen or family(refs["label"][r]) not in fams or room < need:
                continue
            seen.update((r, key))
            got.append(r)
            room -= need
        if got:
            out.append((c, got))
    return out


def build_cluster(cfg, tok_ids):
    """Token ids of one cluster and, per passage, (first passage token, end, eos index)."""
    ids = list(cfg["header_ids"])
    spans = []
    for j, p in enumerate(tok_ids):
        ids += cfg["open_ids_list"][j]
        s = len(ids)
        ids += p
        e = len(ids)
        ids += cfg["close_ids"]
        spans.append((s, e, len(ids) - 1))
    return ids, spans


def make_packs(lengths, max_tokens):
    """Greedy packs of cluster indices, longest first, each at most max_tokens tokens."""
    order = np.argsort(-np.asarray(lengths), kind="stable")
    packs, cur, cur_tok = [], [], 0
    for c in order:
        if cur and cur_tok + lengths[c] > max_tokens:
            packs.append(cur)
            cur, cur_tok = [], 0
        cur.append(int(c))
        cur_tok += lengths[c]
    if cur:
        packs.append(cur)
    return packs


def _layers_of(model):
    return model.layers if hasattr(model, "layers") else model.model.layers


def fast_copy(src, dst, log=print, threads=8, chunk=256 << 20):
    """Copy the files of one directory with several readers at once: a single reader gets as little as 25 MB/s from a
    Kaggle input mount, and from_pretrained reads through one."""
    from concurrent.futures import ThreadPoolExecutor

    os.makedirs(dst, exist_ok=True)
    jobs, total = [], 0
    for f in sorted(os.listdir(src)):
        a, b = os.path.join(src, f), os.path.join(dst, f)
        if not os.path.isfile(a):
            continue
        n = os.path.getsize(a)
        with open(b, "wb") as fh:
            fh.truncate(n)
        jobs += [(a, b, off, min(chunk, n - off)) for off in range(0, n, chunk)]
        total += n
    t, done, lock = time.time(), [0, 0], threading.Lock()

    def work(job):
        a, b, off, n = job
        fi, fo = os.open(a, os.O_RDONLY), os.open(b, os.O_WRONLY)
        try:
            pos = off
            while pos < off + n:
                buf = os.pread(fi, min(16 << 20, off + n - pos), pos)
                if not buf:
                    raise OSError(f"short read of {a} at {pos}")
                os.pwrite(fo, buf, pos)
                pos += len(buf)
        finally:
            os.close(fi)
            os.close(fo)
        with lock:
            done[0] += n
            if done[0] - done[1] >= 8 << 30:
                done[1] = done[0]
                log(f"  copy: {done[0] / 2**30:.0f} of {total / 2**30:.0f} GiB, {done[0] / 2**20 / max(time.time() - t, 1e-6):.0f} MB/s")

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(work, jobs))
    for f in os.listdir(dst):
        assert os.path.getsize(os.path.join(dst, f)) == os.path.getsize(os.path.join(src, f)), f
    log(f"  copied {total / 2**30:.1f} GiB in {time.time() - t:.0f} s "
        f"({total / 2**20 / max(time.time() - t, 1e-6):.0f} MB/s, {threads} readers)")
    return dst


def ensure_bitsandbytes(log=print):
    """bitsandbytes for the 4-bit readers: the image's own, else the wheel shipped with the public 27B reader assets."""
    try:
        import bitsandbytes  # noqa: F401
        return
    except Exception:  # noqa: BLE001
        pass
    import glob
    import subprocess
    import sys

    wheels = sorted(glob.glob("/kaggle/input/**/bitsandbytes*.whl", recursive=True))
    assert wheels, "no bitsandbytes wheel among the inputs"
    target = "/kaggle/temp/bicl-bnb"
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--disable-pip-version-check",
                    "--quiet", "--target", target, wheels[-1]], check=True)
    sys.path.insert(0, target)
    import bitsandbytes  # noqa: F401

    log("  bicl: bitsandbytes installed from", wheels[-1])


def load_model_4bit(path, log=print, n0=None):
    """NF4 over two GPUs (half of the layers on each); the LoRA is added at run time, see attach_lora.

    n0: layers on GPU 0 when not half. GPU 0 also holds the embedding table (2.8 GiB for Gemma-4), which with half of the
    layers left it 1.5 GiB of headroom at the peak of a 1,900-token pack."""
    import transformers
    from transformers import AutoModel, BitsAndBytesConfig

    ensure_bitsandbytes(log)
    cj = json.load(open(os.path.join(path, "config.json")))
    nl = (cj.get("text_config") or cj)["num_hidden_layers"]
    two = torch.cuda.device_count() >= 2
    # (names a model does not have are ignored: "rotary_embs" is OLMo-3's, one table per attention type)
    dmap = {"embed_tokens": 0, "rotary_emb": 0, "rotary_embs": 0, "embed_dropout": 0, "norm": 1 if two else 0}
    dmap.update({f"layers.{i}": (0 if (i < (n0 or nl // 2) or not two) else 1) for i in range(nl)})
    kw = dict(device_map=dmap, dtype=torch.float16, low_cpu_mem_usage=True)
    if "quantization_config" not in cj:
        # (a copy saved in NF4 already, kaggle/bicluster/build_nf4.py, is 14 GB to read instead of 47 GB to read and quantise)
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=False)
    try:
        model = AutoModel.from_pretrained(path, **kw)
    except (ValueError, KeyError) as e:
        # the text model of a multimodal checkpoint saved on its own (Gemma-4): AutoModel may not map its config
        cls = getattr(transformers, (cj.get("architectures") or [""])[0], None)
        if cls is None:
            raise
        log("  bicl base: AutoModel refused the config, loading", cls.__name__, "|", repr(e)[:120])
        model = cls.from_pretrained(path, **kw)
    model.eval()
    log("  bicl base (NF4)", type(model).__name__, "layers", nl, "gpu GiB",
        [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())])
    return model


def attach_lora(model, adapter_file, scale):
    """Run-time LoRA on quantised linears: out + scale * B(A x)."""
    sd = load_file(adapter_file)
    mods = dict(model.named_modules())
    n = 0
    for k in sorted(sd):
        if ".lora_A." not in k:
            continue
        name = k.split(".lora_A.")[0].replace("base_model.model.", "", 1)
        if name not in mods and ("model." + name) in mods:
            name = "model." + name
        mod = mods[name]
        dev = next(mod.parameters()).device
        A = sd[k].to(dev, torch.float16)
        B = sd[k.replace(".lora_A.", ".lora_B.")].to(dev, torch.float16)
        assert A.shape[1] == mod.in_features and B.shape[0] == mod.out_features, name

        def hook(m, args, out, A=A, B=B):
            x = args[0]
            return out + (F.linear(F.linear(x.to(A.dtype), A), B) * scale).to(out.dtype)

        mod.register_forward_hook(hook)
        n += 1
    return n


def load_model(path, log=print):
    """fp16 over two GPUs, half of the layers on each, the embedding table on the CPU."""
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module, remove_hook_from_module
    from transformers import AutoConfig, AutoModel

    nl = AutoConfig.from_pretrained(path).num_hidden_layers
    n_gpu = torch.cuda.device_count()
    if n_gpu >= 2:
        # The embedding table loads on GPU 0 and then moves to the CPU: a "cpu" entry in the device map would leave it
        # as meta tensors under accelerate's offload hooks. If GPU 0 cannot hold the table next to half of the layers
        # while loading, it loads with one layer fewer and that layer moves over afterwards.
        def _load(n0):
            dmap = {"embed_tokens": 0, "rotary_emb": 0, "embed_dropout": 0, "norm": 1}
            dmap.update({f"layers.{i}": (0 if i < n0 else 1) for i in range(nl)})
            return AutoModel.from_pretrained(path, dtype=torch.float16, device_map=dmap, low_cpu_mem_usage=True)

        try:
            model, moved = _load(nl // 2), None
        except RuntimeError as e:
            log("  bicl base: half split did not fit while loading, retrying with one layer fewer on GPU 0:", repr(e)[:120])
            gc.collect()
            torch.cuda.empty_cache()
            model, moved = _load(nl // 2 - 1), nl // 2 - 1
        remove_hook_from_module(model.embed_tokens)
        model.embed_tokens.to("cpu")
        torch.cuda.empty_cache()
        if moved is not None:
            layer = _layers_of(model)[moved]
            remove_hook_from_module(layer, recurse=True)
            layer.to("cuda:0")
            add_hook_to_module(layer, AlignDevicesHook(execution_device=torch.device("cuda:0"), place_submodules=True))
            torch.cuda.empty_cache()
    else:
        model = AutoModel.from_pretrained(path, dtype=torch.float16, device_map={"": 0 if n_gpu else "cpu"})
        if n_gpu:
            model.embed_tokens.to("cpu")
    model.eval()
    log("  bicl base", type(model).__name__, "layers", nl, "gpu GiB",
        [round(torch.cuda.memory_allocated(i) / 2**30, 2) for i in range(n_gpu)])
    return model


def merge_lora(model, adapter_file, scale):
    sd = load_file(adapter_file)
    mods = dict(model.named_modules())
    n = 0
    for k in sorted(sd):
        if ".lora_A." not in k:
            continue
        name = k.split(".lora_A.")[0].replace("base_model.model.", "", 1)
        if name not in mods and ("model." + name) in mods:
            name = "model." + name
        W = mods[name].weight
        A, B = sd[k], sd[k.replace(".lora_A.", ".lora_B.")]
        try:
            d = (B.to(W.device, torch.float32) @ A.to(W.device, torch.float32)) * scale
            W.data.add_(d.to(W.dtype))
        except RuntimeError:            # out of memory on the layer's GPU: build the delta on the CPU
            torch.cuda.empty_cache()
            d = ((B.float() @ A.float()) * scale).to(W.dtype)
            W.data.add_(d.to(W.device))
        del d
        n += 1
    torch.cuda.empty_cache()
    return n


class Reader:
    def __init__(self, model, cfg, heads, split=None, window=None, cross=None, content=False):
        self.model, self.cfg = model, cfg
        self.layers = list(cfg["layers"])
        layers = _layers_of(model)
        self.n_layers = len(layers)
        self.dev = next(layers[0].parameters()).device
        # window: on the model's sliding-attention layers a token sees only cluster tokens closer than `window`
        # (None: every layer sees the whole cluster)
        self.window = window
        self.window_hooks = []
        if window:
            types = list(model.config.layer_types)
            self.window_hooks = [l.register_forward_pre_hook(self._local(t == "sliding_attention"))
                                 for l, t in zip(layers, types)]
        # cross: the share of the layers, from the first one on, in which the passages of a cluster see each other; after
        # them a passage sees the header and itself (None: every layer). content: other passages show their text only,
        # not their markers and <eos>, and these look at their own passage only.
        self.cross, self.content = cross, content
        assert not (window and (cross is not None or content))
        if cross is not None:
            self.window_hooks = [l.register_forward_pre_hook(self._local(i >= round(cross * len(layers)))) for i, l in enumerate(layers)]
        self.hooks = [layers[li - 1].register_forward_hook(self._hook(li)) for li in self.layers[:-1]]
        # One pack per GPU at a time: a thread takes gate 0 before the first layer and trades it for gate 1 at the
        # first layer that lives on the second GPU.
        devs = [next(l.parameters()).device for l in layers]
        if split is None:
            split = next((i for i, d in enumerate(devs) if d != devs[0]), None)
        self.gates = (threading.Semaphore(1), threading.Semaphore(1)) if split is not None else None
        if self.gates:
            self.hooks.append(layers[0].register_forward_pre_hook(self._gate(0)))
            self.hooks.append(layers[split].register_forward_pre_hook(self._gate(1)))
        # the last read layer is taken after the model's final norm, as output_hidden_states gives it
        last = model.norm if self.layers[-1] == len(layers) else layers[self.layers[-1] - 1]
        self.hooks.append(last.register_forward_hook(self._hook(self.layers[-1])))
        nl = len(self.layers)
        self.eos_norm = [(heads[f"eos_norms.{i}.weight"].float(), heads[f"eos_norms.{i}.bias"].float()) for i in range(nl)]
        self.mean_norm = [(heads[f"mean_norms.{i}.weight"].float(), heads[f"mean_norms.{i}.bias"].float()) for i in range(nl)]

    def close(self):
        for h in self.hooks + self.window_hooks:
            h.remove()

    @staticmethod
    def _local(flag):
        def f(mod, args):
            _TLS.local = flag
        return f

    def _gate(self, k):
        def f(mod, args):
            self.gates[k].acquire()
            if k == 1:
                self.gates[0].release()
            _TLS.held = k
        return f

    def _hook(self, key):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            h = h[0].float()                                   # (L, D): one pack
            eos = torch.stack([h[e] for (_, _, e) in _TLS.spans])
            mean = torch.stack([h[s:t].mean(0) for (s, t, _) in _TLS.spans])
            _TLS.cap[key] = (eos.cpu(), mean.cpu())
        return f

    @torch.no_grad()
    def read_pack(self, clusters_tok):
        """clusters_tok: list of clusters, each a list of passage token-id lists. Returns Z (n_passages, 2 * nl * D)."""
        ids, pos, spans, bounds, part = [], [], [], [], []
        for tok_ids in clusters_tok:
            c_ids, c_spans = build_cluster(self.cfg, tok_ids)
            off = len(ids)
            part += [0] * len(self.cfg["header_ids"])           # 0: a header; k: the k-th passage of the pack with its markers
            for _, _, x in c_spans:
                part += [max(part) + 1] * (off + x + 1 - len(part))
            bounds.append((off, off + len(c_ids)))
            spans += [(s + off, e + off, x + off) for (s, e, x) in c_spans]
            ids += c_ids
            pos += list(range(len(c_ids)))
        L = len(ids)
        mask = torch.zeros(L, L, dtype=torch.bool)
        for a, b in bounds:
            mask[a:b, a:b] = True
        _TLS.spans, _TLS.cap, _TLS.held = spans, {}, None
        cap = _TLS.cap
        emb = self.model.embed_tokens(torch.tensor([ids], device=self.model.embed_tokens.weight.device))
        _TLS.calls, _TLS.local, _TLS.mask_local = 0, False, None
        if self.window:
            at = torch.arange(L)
            _TLS.mask_local = (mask & ((at[:, None] - at[None, :]).abs() < self.window))[None, None]
        if self.cross is not None or self.content:
            part, text = torch.tensor(part), torch.zeros(L, dtype=torch.bool)
            for s, e, _ in spans:
                text[s:e] = True
            head = part == 0
            own = mask & ((part[:, None] == part[None, :]) | head[None, :])
            if self.cross is not None:
                _TLS.mask_local = own[None, None]
            if self.content:
                mask = mask & (own | head[:, None] | (text[:, None] & text[None, :]))
        _TLS.mask = mask[None, None]
        try:
            self.model(inputs_embeds=emb.to(self.dev), position_ids=torch.tensor([pos], device=self.dev))
        finally:
            _TLS.mask = _TLS.mask_local = None
            _TLS.local = False
            if self.gates and _TLS.held is not None:
                self.gates[_TLS.held].release()
                _TLS.held = None
        # every layer's attention must have gone through the override: a model that attends another way would be read
        # with its causal mask, silently
        if _TLS.calls < self.n_layers:
            raise RuntimeError(f"attention override used {_TLS.calls} times for {self.n_layers} layers")
        scale = float(self.cfg.get("block_scale", 1.0))
        eos = [F.layer_norm(cap[k][0], cap[k][0].shape[-1:], *self.eos_norm[i]) for i, k in enumerate(self.layers)]
        mean = [F.layer_norm(cap[k][1], cap[k][1].shape[-1:], *self.mean_norm[i]) for i, k in enumerate(self.layers)]
        return (torch.cat(eos + mean, -1) * scale).numpy(), L


def predict(spec, texts, groups, log=print, model=None, known=None, refs=None):
    """Log-probabilities of one reader for every text: dict(plain (N, 18), cent (N, 18), multi (N,) bool, seconds).

    model: a base that is loaded already, with this checkpoint's LoRA on it (several readings of one load).
    known: per text its author's number in spec["labels"], or -1: a checkpoint trained with labelled answers (meta.json has label_ids,
    exp141) reads such a text with the author's tag behind it. They come last in their group, as in the training.
    refs: dict(lists, text, label, guess), see with_labelled: such a checkpoint reads the passages that have labelled answers a second time
    beside them; spec: shown_w, the weight of that reading (1), shown_only, no first reading for them, most, max_k_shown, shown_tokens, by_family."""
    from transformers import AutoTokenizer

    t0 = time.time()
    ck = spec["ckpt"]
    meta = json.load(open(os.path.join(ck, "meta.json")))
    cfg = meta["cfg"]
    labels = meta["labels"] if spec.get("own_labels") else spec["labels"]      # a specialist keeps its own classes
    perm = [meta["labels"].index(l) for l in labels]
    heads = load_file(os.path.join(ck, "heads.safetensors"))
    tok = AutoTokenizer.from_pretrained(spec["path"])
    enc = [tok(t, add_special_tokens=False).input_ids[: cfg["max_pass_len"]] for t in texts]
    if known is not None:
        enc = [e if k < 0 else e + list(cfg["label_ids"][meta["labels"].index(spec["labels"][k])]) for e, k in zip(enc, known)]
    n_tok = [len(e) for e in enc]
    # A 2,048-token pack needs ~1.5 GiB of activations per T4 (the attention matrix grows with the square of the pack),
    # more than Phi-4 in fp16 leaves free: packs and clusters stay at 1,280 tokens, and a pack that still runs out of
    # memory is read in halves.
    clusters = make_clusters(groups, n_tok, spec.get("max_k", 4), spec.get("max_cluster_tokens", 1280))
    again = {}                      # passage -> its entry in the second reading
    if refs is not None and cfg.get("label_ids"):
        ref_enc = [tok(t, add_special_tokens=False).input_ids[: cfg["max_pass_len"]] for t in refs["text"]]
        tags = dict(zip(meta["labels"], cfg["label_ids"]))
        by = groups
        if spec.get("by_family"):               # the passages of a group that go by one vendor together: all their labelled answers are of its models
            _, by = np.unique([f"{g}|{family(l)}" for g, l in zip(groups, refs["guess"])], return_inverse=True)
        second = with_labelled(by, n_tok, refs, [len(e) for e in ref_enc], cfg, int(spec.get("max_k_shown", 4)), int(spec.get("most", 4)),
                               int(spec.get("shown_tokens", 1408 if spec.get("quant_4bit") else 1280)))      # a pack of 1,280 tokens is what Phi-4 in fp16 has room for
        if spec.get("shown_only"):
            done = {i for c, _ in second for i in c}
            clusters = [c for c in ([i for i in c if i not in done] for c in clusters) if c]
        for c, got in second:
            first = len(enc)
            again.update({i: first + k for k, i in enumerate(c)})
            enc += [enc[i] for i in c] + [ref_enc[r] + list(tags[refs["label"][r]]) for r in got]
            clusters.append(list(range(first, len(enc))))
        n_tok = [len(e) for e in enc]
        log(f"  bicl {spec['name']}: {len(again)} of {len(texts)} passages are read beside labelled answers, {sum(len(g) for _, g in second) / max(1, len(second)):.1f} per cluster")
    if spec.get("reverse"):         # a second reading with the passages of every cluster in the opposite order
        clusters = [cl[::-1] for cl in clusters]
    lengths = [len(cfg["header_ids"]) + sum(n_tok[i] + len(cfg["open_ids_list"][0]) + len(cfg["close_ids"]) for i in cl)
               for cl in clusters]
    packs = make_packs(lengths, spec.get("pack_tokens", 2048 if spec.get("quant_4bit") else 1280))
    install()
    if model is not None:
        n = -1
    elif spec.get("quant_4bit"):
        local = None
        if spec.get("precopy"):     # an NF4 copy on a notebook-output mount: copy it with several readers, then load
            local = f"/tmp/bicl-base-{spec['name']}"
            try:
                fast_copy(spec["path"], local, log)
            except Exception as e:  # noqa: BLE001
                log("  bicl: the copy failed, loading from the mount:", repr(e)[:160])
                shutil.rmtree(local, ignore_errors=True)
                local = None
        model = load_model_4bit(local or spec["path"], log, spec.get("gpu0_layers"))
        if local:
            shutil.rmtree(local, ignore_errors=True)
        n = attach_lora(model, os.path.join(ck, "adapter", "adapter_model.safetensors"), cfg["alpha"] / cfg["r"])
    else:
        model = load_model(spec["path"], log)
        n = merge_lora(model, os.path.join(ck, "adapter", "adapter_model.safetensors"), cfg["alpha"] / cfg["r"])
    log(f"  bicl {spec['name']}: {n} LoRA pairs merged, {len(clusters)} clusters in {len(packs)} packs, "
        f"{sum(lengths)} tokens, load {time.time() - t0:.0f} s")
    reader = Reader(model, cfg, heads, window=spec.get("window"), cross=spec.get("cross"), content=bool(spec.get("content")))
    Z = np.zeros((len(enc), heads["plain.weight"].shape[1]), np.float32)
    t1, stat = time.time(), dict(tok=0, halved=0, packs=0)
    workers = int(spec.get("workers", 2)) if reader.gates else 1

    def read(pack):
        try:
            return [(pack,) + reader.read_pack([[enc[i] for i in clusters[c]] for c in pack])]
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or len(pack) == 1:
                raise
            gc.collect()
            torch.cuda.empty_cache()
            return read(pack[: len(pack) // 2]) + read(pack[len(pack) // 2:])

    def work(pack):
        parts = read(pack)
        for sub, z, L in parts:
            Z[[i for c in sub for i in clusters[c]]] = z       # rows of different packs never overlap
            stat["tok"] += L
        stat["halved"] += len(parts) > 1
        stat["packs"] += 1
        if stat["packs"] % 100 == 1:
            log(f"  bicl {spec['name']}: pack {stat['packs']}/{len(packs)}, {stat['tok'] / max(time.time() - t1, 1e-6):.0f} tok/s, "
                f"packs halved {stat['halved']}, threads {workers}")

    try:
        if workers > 1:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(workers) as pool:
                for fut in [pool.submit(work, pack) for pack in packs]:
                    fut.result()
        else:
            for pack in packs:
                work(pack)
    finally:
        reader.close()
        uninstall()
        del reader, model
        gc.collect()
        torch.cuda.empty_cache()
    assert np.isfinite(Z).all(), "non-finite reader features"
    Wp, bp = heads["plain.weight"].float().numpy()[perm], heads["plain.bias"].float().numpy()[perm]
    Wc, bc = heads["centered.weight"].float().numpy()[perm], heads["centered.bias"].float().numpy()[perm]
    T = float(spec.get("temp", 1.0))
    plain = lsm((Z @ Wp.T + bp) / T)
    Zc = np.zeros_like(Z)
    multi = np.zeros(len(enc), bool)
    for cl in clusters:
        if len(cl) >= 2:
            d = Z[cl] - Z[cl].mean(0, keepdims=True)
            if cfg.get("bessel_center"):
                d *= (len(cl) / (len(cl) - 1)) ** 0.5
            Zc[cl] = d
            multi[cl] = True
    cent = lsm((Zc @ Wc.T + bc) / T)
    if again:                       # the second reading joins the first one (or stands in for it)
        i, j, w = np.array(list(again)), np.array(list(again.values())), 1.0 if spec.get("shown_only") else float(spec.get("shown_w", 1.0))
        plain[i], cent[i], multi[i] = lsm((1 - w) * plain[i] + w * plain[j]), lsm((1 - w) * cent[i] + w * cent[j]), multi[i] | (w > 0) & multi[j]
    plain, cent, multi = plain[: len(texts)], cent[: len(texts)], multi[: len(texts)]
    peak = [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]
    log(f"  bicl {spec['name']}: {len(texts)} texts, {int(multi.sum())} in clusters of 2+, {stat['tok']} tokens at "
        f"{stat['tok'] / max(time.time() - t1, 1e-6):.0f} tok/s, {time.time() - t0:.0f} s, peak GPU GiB {peak}")
    return dict(plain=plain, cent=cent, multi=multi, seconds=time.time() - t0, Z=Z if spec.get("keep_z") else None,
                clusters=clusters)
