"""exp106: training a Bi-Cluster reader on Kaggle's free TPU v5e-8 (JAX), from one of the published readers.

A Bi-Cluster reader (see bicl_reader.py) reads the answers to one prompt together: header + per passage open ids, tokens,
close ids; no causal mask inside a cluster; the state at every passage's <eos> and the mean state over its tokens at eight
depths, each through a LayerNorm, times block_scale; a plain head, and a centred head on the vector minus its cluster mean.
This module is the same forward in JAX with a trainable LoRA and heads, tensor-parallel over the 8 chips:

- frozen base in bf16, column-parallel q / k / v / gate / up, row-parallel o / down, the residual stream sharded on the
  hidden dimension between layers, one remat per layer, one scan per read depth;
- LoRA and heads kept in fp32 (bf16 where the forward reads them), AdamW, label smoothing, plain + 0.5 centred loss;
- fixed batch shape (rows x length), clusters packed into rows with a block mask, positions restarting per cluster.

Output: checkpoints in the published layout (meta.json, heads.safetensors, adapter/adapter_model.safetensors), which
bicl_reader.py reads as they are. tests/test_tpu_cluster.py compares this forward with bicl_reader.py on tiny models.
"""
import json
import math
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

T0 = time.time()
MODS = ("q", "k", "v", "o", "gate", "up", "down")
HF = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
      "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
ROW_PARALLEL = ("o", "down")
bf16 = jnp.bfloat16


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------------ safetensors on a mount
class Shards:
    """Read-only view of a folder of safetensors files (bf16 included), with a parallel read-ahead into the page cache."""

    TYPES = {"BF16": np.dtype(jnp.bfloat16), "F16": np.dtype("<f2"), "F32": np.dtype("<f4")}

    def __init__(self, folder, files=None):
        self.where, self.files = {}, []
        for f in sorted(files or os.listdir(folder)):
            if not f.endswith(".safetensors") or f.startswith("consolidated"):
                continue
            p = os.path.join(folder, f)
            with open(p, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                head = json.loads(fh.read(n))
            self.files.append(p)
            for k, v in head.items():
                if k != "__metadata__":
                    a, b = v["data_offsets"]
                    self.where[k] = (p, 8 + n + a, b - a, v["dtype"], tuple(v["shape"]))

    def keys(self):
        return self.where.keys()

    def get(self, name):
        p, off, size, dt, shape = self.where[name]
        with open(p, "rb") as fh:
            fh.seek(off)
            return np.frombuffer(fh.read(size), dtype=self.TYPES[dt]).reshape(shape)

    def read_ahead(self, threads=32, chunk=128 << 20):
        jobs = [(p, o) for p in self.files for o in range(0, os.path.getsize(p), chunk)]
        done, t = [0], time.time()

        def one(job):
            with open(job[0], "rb", buffering=0) as fh:
                fh.seek(job[1])
                left = chunk
                while left > 0:
                    b = fh.read(min(left, 16 << 20))
                    if not b:
                        break
                    left -= len(b)
                    done[0] += len(b)

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, jobs))
        log(f"read ahead {done[0] / 2**30:.1f} GiB in {time.time() - t:.0f} s ({done[0] / 1e6 / max(time.time() - t, 1e-6):.0f} MB/s)")


# ------------------------------------------------------------------------------------------------------------ the model
def yarn(theta, dim, c):
    """Inverse frequencies and attention factor of a "yarn" rope_scaling entry (transformers' _compute_yarn_parameters)."""
    pos = theta ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    at = lambda turns: dim * math.log(c["original_max_position_embeddings"] / (turns * 2 * math.pi)) / (2 * math.log(theta))
    low, high = max(math.floor(at(c.get("beta_fast") or 32)), 0), min(math.ceil(at(c.get("beta_slow") or 1)), dim - 1)
    keep = 1 - np.clip((np.arange(dim // 2) - low) / (high - low if high > low else 0.001), 0, 1)
    f = c.get("attention_factor")
    return 1 / (c["factor"] * pos) * (1 - keep) + 1 / pos * keep, f if f is not None else 0.1 * math.log(c["factor"]) + 1.0


class Arch:
    """The five decoders in use. mistral and qwen3: pre-norm, separate matrices (qwen3 normalises queries and keys per head).
    phi3: the same with q / k / v and gate / up fused into one matrix each, so their LoRA shares its A. olmo3: norms after
    attention and MLP instead of before, queries and keys normalised over all heads, the full-attention layers with
    rescaled rotary frequencies (their sliding window of 4,096 tokens never binds here). gemma4_text: norms before and after both
    blocks, a factor on every layer's output, two kinds of layers of different shapes ("s", with a sliding window the T4 reader
    does not apply inside a cluster, and "f", whose keys are the values too and carry positions in a quarter of their numbers only).

    groups: runs of layers of one shape; ends: whether a run ends at a depth that is read; types: "s", "f" or None per run."""

    def __init__(self, base, read_layers):
        c = json.load(open(os.path.join(base, "config.json")))
        c = c.get("text_config") or c
        self.kind = c["model_type"]
        assert self.kind in ("mistral", "qwen3", "phi3", "olmo3", "gemma4_text"), self.kind
        self.D, self.NL = c["hidden_size"], c["num_hidden_layers"]
        self.H, self.K = c["num_attention_heads"], c["num_key_value_heads"]
        self.hd = c.get("head_dim") or self.D // self.H
        self.F, self.V = c["intermediate_size"], c["vocab_size"]
        self.eps = c["rms_norm_eps"]
        self.read = list(read_layers)
        assert self.read[-1] == self.NL and self.read == sorted(self.read)
        self.share, self.scaled = {}, None
        if self.kind == "gemma4_text":
            self._gemma(c)
            return
        par = c.get("rope_parameters") or {}
        scaling = c.get("rope_scaling") or {}
        if "full_attention" in par:                              # one entry per kind of layer (transformers 5)
            scaling, par = par["full_attention"], par["sliding_attention"]
        elif par.get("rope_type", "default") != "default":
            scaling = par
        self.theta = float(c.get("rope_theta") or par.get("rope_theta") or scaling.get("rope_theta"))
        assert float(c.get("partial_rotary_factor") or 1.0) == 1.0
        self.qk_norm = self.kind in ("qwen3", "olmo3")
        self.post_norm = self.kind == "olmo3"
        if self.kind == "olmo3":
            self.full = [t == "full_attention" for t in c["layer_types"]]
            if scaling.get("rope_type", "default") == "yarn":
                self.scaled = yarn(self.theta, self.hd, scaling)            # (inverse frequencies, factor) of the full-attention layers
            else:
                assert scaling.get("rope_type", "default") == "default", scaling
        else:
            assert scaling.get("rope_type", scaling.get("type", "default")) == "default", scaling
        self.share = {"k": "q", "v": "q", "up": "gate"} if self.kind == "phi3" else {}         # whose LoRA A a matrix uses
        self.groups = list(zip([0] + self.read[:-1], self.read))        # layers [a, b) end at read depth b
        self.ends, self.types = [True] * len(self.groups), [None] * len(self.groups)

    def _gemma(self, c):
        assert c["attention_k_eq_v"] and not c.get("num_kv_shared_layers") and not c.get("hidden_size_per_layer_input") and not c.get("enable_moe_block")
        assert c["hidden_activation"] == "gelu_pytorch_tanh" and not c.get("attention_bias")
        self.qk_norm, self.post_norm = True, False
        self.per = {"s": (c["head_dim"], c["num_key_value_heads"]), "f": (c["global_head_dim"], c["num_global_key_value_heads"])}      # head size, key heads
        near, far = c["rope_parameters"]["sliding_attention"], c["rope_parameters"]["full_attention"]
        assert near["rope_type"] == "default" and far["rope_type"] == "proportional" and far.get("factor", 1.0) == 1.0
        d, D = self.per["s"][0], self.per["f"][0]
        turn = int(far.get("partial_rotary_factor", 1.0) * D // 2)
        self.waves = {"s": near["rope_theta"] ** -(np.arange(0, d, 2) / d), "f": np.r_[far["rope_theta"] ** -(np.arange(0, 2 * turn, 2) / D), np.zeros(D // 2 - turn)]}
        kinds = ["f" if t == "full_attention" else "s" for t in c["layer_types"]]
        assert len(kinds) == self.NL
        self.groups, self.ends, self.types, a = [], [], [], 0
        for i in range(1, self.NL + 1):
            if i in self.read or i == self.NL or kinds[i] != kinds[a]:
                self.groups.append((a, i)), self.ends.append(i in self.read), self.types.append(kinds[a])
                a = i

    def mods(self, t=None):
        """The matrices a layer of type t has."""
        return tuple(m for m in MODS if not (t == "f" and m == "v"))

    def row(self, m, t=None):
        """Sharded on the input side; four key heads cannot be split over eight chips, so they come out whole."""
        return m in ROW_PARALLEL or (t == "f" and m == "k")

    def shape(self, m, t=None):
        hd, K = (self.hd, self.K) if t is None else self.per[t]
        q, k = self.H * hd, K * hd
        return {"q": (q, self.D), "k": (k, self.D), "v": (k, self.D), "o": (self.D, q),
                "gate": (self.F, self.D), "up": (self.F, self.D), "down": (self.D, self.F)}[m]

    def where(self, m):
        """The module of the checkpoint that holds matrix m, and m's rows in it."""
        if self.kind != "phi3" or m in ROW_PARALLEL:
            return HF[m], slice(None)
        parts = ("q", "k", "v") if m in ("q", "k", "v") else ("gate", "up")
        at = sum(self.shape(x)[0] for x in parts[: parts.index(m)])
        return ("self_attn.qkv_proj" if m in ("q", "k", "v") else "mlp.gate_up_proj"), slice(at, at + self.shape(m)[0])


def spec_w(row):        # stacked weights (n, out, in)
    return P(None, None, "m") if row else P(None, "m", None)


def spec_ab(row):       # LoRA A (n, r, in), B (n, out, r)
    return (P(None, None, "m"), P()) if row else (P(), P(None, "m", None))


def load_base(shards, arch, mesh, dtype=bf16):
    pre = next(p for p in ("model.language_model.", "language_model.", "model.", "") if p + "embed_tokens.weight" in shards.keys())
    put = lambda x, s: jax.device_put(x, NamedSharding(mesh, s))
    cast = lambda x: x if x.dtype == np.dtype(dtype) else x.astype(np.dtype(dtype))
    base = {"embed": put(cast(shards.get(pre + "embed_tokens.weight")), P(None, "m")),
            "norm": put(shards.get(pre + "norm.weight").astype(np.float32), P()), "groups": []}
    for (a, b), t in zip(arch.groups, arch.types):
        g = {}
        for m in arch.mods(t):
            with ThreadPoolExecutor(8) as ex:
                name, rows = arch.where(m)
                part = list(ex.map(lambda i: cast(shards.get(f"{pre}layers.{i}.{name}.weight")[rows]), range(a, b)))
            assert part[0].shape == arch.shape(m, t), (m, part[0].shape, arch.shape(m, t))
            g[m] = put(np.stack(part), spec_w(arch.row(m, t)))
            del part
        if arch.kind == "gemma4_text":
            g["scalar"] = put(np.stack([shards.get(f"{pre}layers.{i}.layer_scalar").astype(np.float32).reshape(()) for i in range(a, b)]), P())
        for k, n in ((("ln1", "post_attention_layernorm"), ("ln2", "post_feedforward_layernorm")) if arch.post_norm else
                     (("ln1", "input_layernorm"), ("la", "post_attention_layernorm"), ("ln2", "pre_feedforward_layernorm"), ("lf", "post_feedforward_layernorm"))
                     if arch.kind == "gemma4_text" else (("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm"))):
            g[k] = put(np.stack([shards.get(f"{pre}layers.{i}.{n}.weight").astype(np.float32) for i in range(a, b)]), P())
        if arch.qk_norm:
            for k, n in (("qn", "q_norm"), ("kn", "k_norm")):
                g[k] = put(np.stack([shards.get(f"{pre}layers.{i}.self_attn.{n}.weight").astype(np.float32) for i in range(a, b)]), P())
        if arch.scaled:
            g["full"] = put(np.array(arch.full[a:b], np.float32), P())
        base["groups"].append(g)
    return base


def load_trainable(ckpt, arch, mesh):
    """The LoRA and heads of a published checkpoint, in fp32."""
    ad = Shards(os.path.join(ckpt, "adapter"))
    names = {k.replace("base_model.model.", "", 1).replace("model.layers.", "layers."): k for k in ad.keys()}
    f32 = lambda n: ad.get(names[n]).astype(np.float32)
    put = lambda x, s: jax.device_put(x, NamedSharding(mesh, s))
    lora = []
    for (a, b), t in zip(arch.groups, arch.types):
        g = {}
        for m in arch.mods(t):
            sa, sb = spec_ab(arch.row(m, t))
            name, rows = arch.where(m)
            g[m] = {"B": put(np.stack([f32(f"layers.{i}.{name}.lora_B.weight")[rows] for i in range(a, b)]), sb)}
            if m not in arch.share:
                g[m]["A"] = put(np.stack([f32(f"layers.{i}.{name}.lora_A.weight") for i in range(a, b)]), sa)
        lora.append(g)
    h = Shards(ckpt)
    n = len(arch.read)
    st = lambda kind, what: np.stack([h.get(f"{kind}_norms.{i}.{what}").astype(np.float32) for i in range(n)])
    heads = {"nw": np.concatenate([st("eos", "weight"), st("mean", "weight")]), "nb": np.concatenate([st("eos", "bias"), st("mean", "bias")]),
             "pw": h.get("plain.weight").astype(np.float32), "pb": h.get("plain.bias").astype(np.float32),
             "cw": h.get("centered.weight").astype(np.float32), "cb": h.get("centered.bias").astype(np.float32)}
    return {"lora": lora, "heads": {k: put(v, P()) for k, v in heads.items()}}


def rms(x, w, eps):
    y = x.astype(jnp.float32)
    return y * jax.lax.rsqrt(jnp.mean(y * y, -1, keepdims=True) + eps) * w


def forward(base, train, batch, arch, scale, block_scale, dtype=bf16):
    """Pooled features Z (slots, 2 * depths * D) in fp32: the <eos> blocks, then the mean blocks."""
    ids, pos, seg = batch["ids"], batch["pos"], batch["seg"]
    B, L = ids.shape
    def waves(inv, factor=1.0):
        ang = pos[..., None].astype(jnp.float32) * jnp.asarray(inv, jnp.float32)
        return jnp.stack([jnp.cos(ang), jnp.sin(ang)])[:, :, :, None, :] * factor

    gemma = arch.kind == "gemma4_text"
    turns = {t: waves(w) for t, w in arch.waves.items()} if gemma else {}
    plain = None if gemma else waves(1.0 / (arch.theta ** (np.arange(0, arch.hd, 2) / arch.hd)))
    full = waves(*arch.scaled) if arch.scaled else None
    mask = (seg[:, None, :] == seg[:, :, None])[:, None, None]               # (B, 1, 1, L, L)
    shard = lambda x: jax.lax.with_sharding_constraint(x, P(None, None, "m"))

    def dense(x, w, ab):
        y = jnp.einsum("bli,oi->blo", x, w)
        z = jnp.einsum("bli,ri->blr", x, ab["A"].astype(dtype))
        return y + scale * jnp.einsum("blr,or->blo", z, ab["B"].astype(dtype))

    def rope(x, w):
        cos, sin = w
        x1, x2 = jnp.split(x.astype(jnp.float32), 2, -1)
        return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).astype(dtype)

    def layer(x, pl):
        p, l = pl
        l = {m: {"A": l[arch.share.get(m, m)]["A"], "B": l[m]["B"]} for m in MODS}
        h = x if arch.post_norm else rms(x, p["ln1"], arch.eps).astype(dtype)
        q, k, v = (dense(h, p[m], l[m]) for m in ("q", "k", "v"))
        if arch.qk_norm and arch.post_norm:                      # over all heads together
            q, k = rms(q, p["qn"], arch.eps).astype(dtype), rms(k, p["kn"], arch.eps).astype(dtype)
        q, k, v = q.reshape(B, L, arch.H, arch.hd), k.reshape(B, L, arch.K, arch.hd), v.reshape(B, L, arch.K, arch.hd)
        if arch.qk_norm and not arch.post_norm:                  # per head
            q, k = rms(q, p["qn"], arch.eps).astype(dtype), rms(k, p["kn"], arch.eps).astype(dtype)
        w = plain if full is None else jnp.where(p["full"] > 0, full, plain)
        q, k = rope(q, w).reshape(B, L, arch.K, arch.H // arch.K, arch.hd), rope(k, w)
        s = jnp.einsum("bqkgd,bskd->bkgqs", q, k).astype(jnp.float32) / math.sqrt(arch.hd)
        s = jax.nn.softmax(jnp.where(mask, s, -1e30), -1).astype(dtype)
        o = dense(jnp.einsum("bkgqs,bskd->bqkgd", s, v).reshape(B, L, arch.H * arch.hd), p["o"], l["o"])
        x = shard(x + (rms(o, p["ln1"], arch.eps).astype(dtype) if arch.post_norm else o))
        h = x if arch.post_norm else rms(x, p["ln2"], arch.eps).astype(dtype)
        h = dense(jax.nn.silu(dense(h, p["gate"], l["gate"])) * dense(h, p["up"], l["up"]), p["down"], l["down"])
        return shard(x + (rms(h, p["ln2"], arch.eps).astype(dtype) if arch.post_norm else h)), None

    heads = lambda x: jax.lax.with_sharding_constraint(x, P(None, None, "m", None))

    def gemma_layer(t, x, pl):
        p, l = pl
        hd, K = arch.per[t]
        h = rms(x, p["ln1"], arch.eps).astype(dtype)
        q = heads(dense(h, p["q"], l["q"]).reshape(B, L, arch.H, hd))
        k = dense(h, p["k"], l["k"]).reshape(B, L, K, hd)
        v = k if t == "f" else dense(h, p["v"], l["v"]).reshape(B, L, K, hd)
        q, k = rope(rms(q, p["qn"], arch.eps), turns[t]), rope(rms(k, p["kn"], arch.eps), turns[t])
        v = rms(v, 1.0, arch.eps).astype(dtype)
        k, v = (heads(jnp.repeat(z, arch.H // K, 2)) for z in (k, v))
        s = jnp.einsum("bqhd,bshd->bhqs", q, k, preferred_element_type=jnp.float32)          # the learned norms stand in for 1 / sqrt(d)
        s = jax.nn.softmax(jnp.where(mask[:, :, 0], s, -1e30), -1).astype(dtype)
        o = dense(jnp.einsum("bhqs,bshd->bqhd", s, v).reshape(B, L, arch.H * hd), p["o"], l["o"])
        x = shard(x + rms(o, p["la"], arch.eps).astype(dtype))
        h = rms(x, p["ln2"], arch.eps).astype(dtype)
        h = dense(jax.nn.gelu(dense(h, p["gate"], l["gate"]), approximate=True) * dense(h, p["up"], l["up"]), p["down"], l["down"])
        return shard(((x + rms(h, p["lf"], arch.eps).astype(dtype)).astype(jnp.float32) * p["scalar"]).astype(dtype)), None

    steps = {t: jax.checkpoint(partial(gemma_layer, t) if gemma else layer, prevent_cse=False) for t in set(arch.types)}
    x = base["embed"][ids]
    root = arch.D ** 0.5 if dtype == jnp.float32 else float(np.float16(arch.D ** 0.5))         # Gemma's scale of the embeddings, as the T4 reader in fp16 has it
    x = shard((x.astype(jnp.float32) * root).astype(dtype) if gemma else x.astype(dtype))
    slots = batch["row"].shape[0]
    eos, mean = [], []
    for j, (g, l) in enumerate(zip(base["groups"], train["lora"])):
        x, _ = jax.lax.scan(steps[arch.types[j]], x, (g, l))
        if not arch.ends[j]:
            continue
        h = rms(x, base["norm"], arch.eps) if j == len(base["groups"]) - 1 else x.astype(jnp.float32)
        eos.append(h[batch["row"], batch["eos"]])
        tot = jax.ops.segment_sum(h.reshape(B * L, -1), batch["pid"].reshape(-1), num_segments=slots + 1)[1:]
        mean.append(tot / batch["cnt"][:, None])
    z = jnp.stack(eos + mean, 1)                                              # (slots, 2 * depths, D)
    mu = z.mean(-1, keepdims=True)
    z = (z - mu) * jax.lax.rsqrt(((z - mu) ** 2).mean(-1, keepdims=True) + 1e-5) * train["heads"]["nw"] + train["heads"]["nb"]
    return z.reshape(slots, -1) * block_scale


def heads_out(train, Z, batch, bessel, drop=0.0, rng=None):
    """Plain and centred logits; the centred ones are meaningful for clusters of 2+ (batch['size'] >= 2)."""
    h, slots = train["heads"], Z.shape[0]
    real = (batch["y"] >= 0)[:, None].astype(jnp.float32)
    c = jax.ops.segment_sum(Z * real, batch["cid"], num_segments=slots) / jnp.maximum(
        jax.ops.segment_sum(real, batch["cid"], num_segments=slots), 1.0)
    k = batch["size"][:, None].astype(jnp.float32)
    C = jnp.where(k >= 2, (Z - c[batch["cid"]]) * (jnp.sqrt(k / jnp.maximum(k - 1, 1.0)) if bessel else 1.0), 0.0)
    if drop > 0:
        r1, r2 = jax.random.split(rng)
        Z = Z * jax.random.bernoulli(r1, 1 - drop, Z.shape) / (1 - drop)
        C = C * jax.random.bernoulli(r2, 1 - drop, C.shape) / (1 - drop)
    return Z @ h["pw"].T + h["pb"], C @ h["cw"].T + h["cb"]


# ------------------------------------------------------------------------------------------------------------- batches
def make_clusters(groups, n_tok, max_k=4, max_tokens=1400, overhead=12):
    """bicl_reader.make_clusters: every prompt group in clusters of at most max_k passages and max_tokens tokens."""
    out, order = [], np.argsort(groups, kind="stable")
    g = np.asarray(groups)[order]
    start = 0
    for end in list(np.flatnonzero(np.diff(g)) + 1) + [len(order)]:
        idx = order[start:end].tolist()
        start = end
        parts = max(1, -(-len(idx) // max_k))
        for part in ([idx[i::parts] for i in range(parts)] if parts > 1 else [idx]):
            cur, tok = [], 0
            for i in sorted(part):
                t = n_tok[i] + overhead
                if cur and tok + t > max_tokens:
                    out.append(cur)
                    cur, tok = [], 0
                cur.append(i)
                tok += t
            if cur:
                out.append(cur)
    return out


class Packer:
    """Clusters -> batches of a fixed shape (rows x length, slots passages).

    With cfg["label_ids"] (exp141: per class the tokens of an author tag) ~i in a cluster stands for passage i with its author shown: its
    text ends with the tag, it belongs to the cluster like any answer, but nothing is learned from its own reading."""

    def __init__(self, cfg, rows, length, slots, pad=0):
        self.cfg, self.B, self.L, self.S, self.pad = cfg, rows, length, slots, pad
        self.over = max(len(o) for o in cfg["open_ids_list"]) + len(cfg["close_ids"])
        self.head = len(cfg["header_ids"])
        self.tags = cfg.get("label_ids")
        self.members, self.tag, self.ahead = len(cfg["open_ids_list"]), max(map(len, self.tags)) if self.tags else 0, False

    def cost(self, n_tok, cl):
        return self.head + sum(n_tok[i] + self.over if i >= 0 else n_tok[~i] + self.over + self.tag for i in cl)

    def batches(self, clusters, n_tok, window=600):
        """First-fit into rows inside a window of clusters; yields lists of rows, each a list of clusters."""
        for s in range(0, len(clusters), window):
            todo = sorted(clusters[s:s + window], key=lambda c: -self.cost(n_tok, c))
            rows = []           # [free tokens, passages, clusters]
            for c in todo:
                need = self.cost(n_tok, c)
                assert need <= self.L, (need, self.L)
                r = next((r for r in rows if r[0] >= need), None)
                if r is None:
                    r = [self.L, 0, []]
                    rows.append(r)
                r[0] -= need
                r[1] += len(c)
                r[2].append(c)
            rng = np.random.default_rng(s)
            rows = [rows[i] for i in rng.permutation(len(rows))]
            cur, used = [], 0
            for r in rows:
                if len(cur) == self.B or used + r[1] > self.S:
                    yield cur
                    cur, used = [], 0
                cur.append(r[2])
                used += r[1]
            if cur:
                yield cur

    def build(self, rows, toks, y=None, w=None, rules=None, known=None):
        """-> batch arrays and, per used slot, the passage index. rules: cluster -> excluded classes per member. known: the class of every
        passage that is shown (in training: y)."""
        B, L, S, c = self.B, self.L, self.S, self.cfg
        known = y if known is None else known
        b = dict(ids=np.full((B, L), self.pad, np.int32), pos=np.zeros((B, L), np.int32), seg=np.zeros((B, L), np.int32),
                 pid=np.zeros((B, L), np.int32), row=np.zeros(S, np.int32), eos=np.zeros(S, np.int32), cnt=np.ones(S, np.float32),
                 cid=np.full(S, S - 1, np.int32), size=np.zeros(S, np.int32), y=np.full(S, -1, np.int32), w=np.zeros(S, np.float32),
                 no=np.zeros((S, 18), bool))
        which, s, n_cl = [], 0, 0
        for r, clusters in enumerate(rows):
            at = 0
            for j, cl in enumerate(clusters):
                ids, start = list(c["header_ids"]), at
                if rules is not None:
                    b["no"][s:s + len(cl)] = rules(cl)
                for m, x in enumerate(cl):
                    i = x if x >= 0 else ~x
                    ids += c["open_ids_list"][m]
                    a = start + len(ids)
                    ids += list(toks[i]) + (list(self.tags[int(known[i])]) if x < 0 else [])
                    e = start + len(ids)
                    ids += c["close_ids"]
                    b["pid"][r, a:e] = s + 1
                    b["row"][s], b["eos"][s], b["cnt"][s] = r, start + len(ids) - 1, max(1, e - a)
                    b["cid"][s], b["size"][s] = n_cl, len(cl)
                    b["y"][s] = 0 if y is None else y[i]
                    b["w"][s] = 0.0 if x < 0 else 1.0 if w is None else w[i]
                    which.append(x)
                    s += 1
                at = start + len(ids)
                b["ids"][r, start:at], b["pos"][r, start:at], b["seg"][r, start:at] = ids, np.arange(len(ids)), j + 1
                n_cl += 1
        assert s <= S and n_cl <= S
        return b, np.asarray(which)


def training_clusters(rng, group_rows, model, n_tok, packer, p_k=(0.15, 0.27, 0.27, 0.19, 0.06, 0.06), impostor=0.05, n_all=None, near=None,
                      near_p=0.0, distinct=False):
    """One pass over the passages: every prompt's answers in random clusters of 1-6.

    distinct (the rule since #167, 2026-12-25): the answers to one prompt in a cluster are by different models, as in the
    official data; that the authors differ is true there and lets a reader tell siblings apart, so the loss keeps it.
    Without it authors are drawn with replacement where a prompt has several answers of a model, and `excluded` takes the
    rule out of the loss where it has not (the reading of exp113, which the board did not confirm).
    near: per prompt the passages of the prompts most like it; the pipeline's groups merge such prompts (exp124), so with
    probability near_p a part of a cluster comes from one of them, whoever wrote it (a passage on its own gets such a mate).
    With probability `impostor` one member of a cluster is swapped for a random passage."""
    out, home = [], []
    limit = packer.L - packer.head
    for g, rows in enumerate(group_rows):
        home += [g - 1] * (len(out) - len(home))
        cells = {}
        for i in rng.permutation(rows):
            cells.setdefault(int(model[i]), []).append(int(i))
        if distinct or len(cells) == len(rows):             # one answer per model: a random partition
            left = [int(i) for i in rng.permutation(rows)]
            while left:
                k = 1 + int(rng.choice(len(p_k), p=p_k)) if len(left) > 1 else 1
                cur, tok, skipped, seen = [], 0, [], set()
                for i in left:
                    t = n_tok[i] + packer.over
                    if len(cur) < k and tok + t <= limit and int(model[i]) not in seen:
                        cur.append(i)
                        seen.add(int(model[i]))
                        tok += t
                    else:
                        skipped.append(i)
                left = skipped
                out.append(cur)
            continue
        names, at, made = list(cells), dict.fromkeys(cells, 0), 0
        while made < len(rows):
            k, cur, tok, count = 1 + int(rng.choice(len(p_k), p=p_k)), [], 0, dict.fromkeys(names, 0)
            for _ in range(k):
                free = [m for m in names if count[m] < len(cells[m])]
                if not free:
                    break
                m = free[int(rng.integers(len(free)))]
                i = cells[m][at[m] % len(cells[m])]
                t = n_tok[i] + packer.over
                if cur and tok + t > limit:
                    break
                cur.append(i)
                tok += t
                at[m] += 1
                count[m] += 1
            out.append(cur)
            made += len(cur)
    home += [len(group_rows) - 1] * (len(out) - len(home))
    if near is not None and near_p > 0:
        for c, g in zip(out, home):
            if not near[g] or rng.random() >= near_p:
                continue
            twin = near[g][int(rng.integers(len(near[g])))]
            m = min(len(twin), int(rng.integers(1, max(2, len(c) // 2 + 1))))
            if distinct:                                    # the twin's own answers differ in their authors too
                new, seen = [], set()
                for i in rng.permutation(twin):
                    if len(new) < m and int(model[i]) not in seen:
                        new.append(int(i))
                        seen.add(int(model[i]))
                m = len(new)
            else:
                new = [int(i) for i in rng.choice(twin, m, replace=False)]
            kept = c[m:] if len(c) > 1 else list(c)
            both = [kept[i] if i < len(kept) else new[i - len(kept)] for i in rng.permutation(len(kept) + m)]
            if packer.cost(n_tok, both) <= packer.L:
                c[:] = both
    if impostor > 0 and n_all is not None:
        for c in out:
            if len(c) >= 2 and rng.random() < impostor:
                j, i = int(rng.integers(len(c))), int(rng.integers(n_all))
                if packer.cost(n_tok, c) - n_tok[c[j]] + n_tok[i] <= packer.L and i not in c:
                    c[j] = i
    return [out[i] for i in rng.permutation(len(out))]


def show_twins(rng, clusters, home, near, rows, model, family, source, n_tok, packer, p, most=7):
    """Adds labelled answers to a near-twin prompt to a share p of the clusters: mostly siblings of one of the cluster's authors (as a
    submission would look them up), mostly from other sources than the cluster's, one per model and prompt. ~i stands for passage i with
    its author shown. For the causal 27B reader they stand in front, for the cluster readers, which see everything, behind."""
    out = []
    for c, g in zip(clusters, home):
        if not near[g] or rng.random() >= p:
            out.append(c)
            continue
        room, want, inside = packer.L - packer.cost(n_tok, c), min(int(rng.integers(2, most + 1)), packer.members - len(c)), set(c)
        focus, own, refs = family[model[c[int(rng.integers(len(c)))]]], source[c[0]], []
        for t in near[g]:                                  # the closest first; some are passed over
            if len(refs) >= want or rng.random() < 0.3:
                continue
            seen = set()
            for i in rng.permutation(rows[t]):
                i = int(i)
                if int(model[i]) in seen or i in inside or (source[i] == own and rng.random() < 0.7) or (family[model[i]] != focus and rng.random() < 0.75):
                    continue
                if len(refs) >= want or room < n_tok[i] + packer.over + packer.tag:
                    break
                refs.append(i)
                inside.add(i)
                seen.add(int(model[i]))
                room -= n_tok[i] + packer.over + packer.tag
        out.append([~i for i in refs[::-1]] + list(c) if packer.ahead else list(c) + [~i for i in refs])      # the closest prompt next to the passages
    return out


def excluded(cluster, model, group, copies, classes=18):
    """(k, classes) bool: the classes a passage could not have had when its cluster was drawn: the authors of the other
    answers to the same prompt of which no further answer is left. copies[i]: answers of i's model to i's prompt."""
    no = np.zeros((len(cluster), classes), bool)
    for a, i in enumerate(cluster):
        others = [j for b, j in enumerate(cluster) if b != a and group[j] == group[i]]
        for j in others:
            no[a, model[j]] = sum(model[x] == model[j] for x in others) >= copies[j]
    return no


# ------------------------------------------------------------------------------------------------------------ training
def make_steps(arch, mesh, scale, block_scale, bessel, hp, dtype=bf16, forward=forward, heads_out=heads_out):
    """hp: dropout, smoothing, center_w, wd, clip, ema, panel -> (train_step, eval_step), jitted. (tpu_hybrid.py brings its own forward.)

    batch["no"] shuts classes out of a passage's softmax. panel (exp147): the share of the loss that does so, the rest compares with all
    18 models; without it the mask holds for the whole loss."""
    panel = hp.get("panel")

    def loss_fn(train, base, batch, rng):
        Z = forward(base, train, batch, arch, scale, block_scale, dtype)
        lp, lc = heads_out(train, Z, batch, bessel, hp["dropout"], rng)
        y, w = jnp.maximum(batch["y"], 0), batch["w"]

        def shut(l, no):
            l = jax.nn.log_softmax(jnp.where(no, -1e9, l), -1)
            even = jnp.where(no, 0.0, l).sum(-1) / jnp.maximum((~no).sum(-1), 1)
            return -((1 - hp["smoothing"]) * jnp.take_along_axis(l, y[:, None], 1)[:, 0] + hp["smoothing"] * even)

        def ce(l):
            if panel is None:
                return shut(l, batch["no"])
            return (1 - panel) * shut(l, jnp.zeros_like(batch["no"])) + panel * shut(l, batch["no"])

        many = (batch["size"] >= 2).astype(jnp.float32)
        den = jnp.maximum(w.sum(), 1e-6)
        total = (w * (ce(lp) + hp["center_w"] * many * ce(lc))).sum() / den
        ok = (lp.argmax(-1) == y).astype(jnp.float32)
        return total, dict(plain=(w * ce(lp)).sum() / den, acc=(ok * (w > 0)).sum() / jnp.maximum((w > 0).sum(), 1))

    def train_step(state, base, batch, rng, lr, head_lr, ema):
        (loss, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(state["p"], base, batch, rng)
        norm = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree.leaves(g)))
        good = jnp.isfinite(norm) & jnp.isfinite(loss)
        g = jax.tree.map(lambda x: jnp.where(good, x * jnp.minimum(1.0, hp["clip"] / (norm + 1e-6)), 0.0), g)
        t = state["t"] + good.astype(jnp.int32)
        b1, b2 = 0.9, 0.999
        c1, c2 = 1 - b1 ** t.astype(jnp.float32), 1 - b2 ** t.astype(jnp.float32)
        m = jax.tree.map(lambda a, x: jnp.where(good, b1 * a + (1 - b1) * x, a), state["m"], g)
        v = jax.tree.map(lambda a, x: jnp.where(good, b2 * a + (1 - b2) * x * x, a), state["v"], g)

        def upd(rate):
            def f(p, a, b):
                step = (a / jnp.maximum(c1, 1e-8)) / (jnp.sqrt(b / jnp.maximum(c2, 1e-8)) + 1e-8) + (hp["wd"] * p if p.ndim >= 2 else 0.0)
                return jnp.where(good, p - rate * step, p)
            return f

        p = {"lora": jax.tree.map(upd(lr), state["p"]["lora"], m["lora"], v["lora"]),
             "heads": jax.tree.map(upd(head_lr), state["p"]["heads"], m["heads"], v["heads"])}
        e = jax.tree.map(lambda a, x: ema * a + (1 - ema) * x, state["e"], p)
        return dict(p=p, m=m, v=v, e=e, t=t), dict(loss=loss, norm=norm, good=good, **aux)

    def eval_step(train, base, batch):
        Z = forward(base, train, batch, arch, scale, block_scale, dtype)
        lp, lc = heads_out(train, Z, batch, bessel)
        return jax.nn.log_softmax(lp, -1), jax.nn.log_softmax(lc, -1)

    return jax.jit(train_step, donate_argnums=(0,)), jax.jit(eval_step)


def init_state(train):
    z = lambda: jax.tree.map(lambda x: jnp.zeros_like(x), train)
    return dict(p=train, m=z(), v=z(), e=jax.tree.map(lambda x: x + 0.0, train), t=jnp.zeros((), jnp.int32))


def predict(eval_step, train, base, packer, toks, groups, max_k=4):
    """(plain, centred) log-probabilities in passage order and which passages sat in clusters of 2+."""
    n_tok = [len(t) for t in toks]
    clusters = make_clusters(groups, n_tok, max_k, packer.L - packer.head - 4, packer.over)
    plain, cent, multi = np.zeros((len(toks), 18)), np.zeros((len(toks), 18)), np.zeros(len(toks), bool)
    for rows in packer.batches(clusters, n_tok, window=10**9):
        b, which = packer.build(rows, toks)
        lp, lc = eval_step(train, base, b)
        n = len(which)
        plain[which], cent[which], multi[which] = np.asarray(lp)[:n], np.asarray(lc)[:n], b["size"][:n] >= 2
    return plain, cent, multi


def predict_shown(eval_step, train, base, packer, toks, groups, refs, ref_toks, ref_y, guess, family, max_k=4, most=4):
    """exp141: the reading with labelled answers to near-twin prompts in the cluster. refs: per passage [(rank of the prompt, number of a
    reference passage)], closest prompt first; guess: per passage the class it was read as without them (its family is looked up).
    -> log-probabilities, and which passages had a labelled answer beside them (the others keep zeros)."""
    n = len(toks)
    every, known = list(toks) + list(ref_toks), np.concatenate([np.zeros(n, np.int64), np.asarray(ref_y, np.int64)])
    n_tok = [len(t) for t in every]
    clusters, seqs = make_clusters(groups, n_tok[:n], max_k, packer.L // 2, packer.over), []
    for c in clusters:
        fams, room, seen, got = {int(family[guess[i]]) for i in c}, packer.L - packer.cost(n_tok, c), set(), []
        for rank, r in sorted((x for i in c for x in refs[i]), key=lambda x: x[0]):
            if len(got) >= min(most, packer.members - len(c)):
                break
            key, need = (rank, int(ref_y[r])), n_tok[n + r] + packer.over + packer.tag
            if r in seen or key in seen or int(family[ref_y[r]]) not in fams or room < need:
                continue
            seen.update((r, key))
            got.append(n + r)
            room -= need
        if got:
            seqs.append(list(c) + [~i for i in got])
    out, has = np.zeros((n, 18)), np.zeros(n, bool)
    for rows in packer.batches(seqs, n_tok, window=10**9):
        b, which = packer.build(rows, every, known=known)
        lp = np.asarray(eval_step(train, base, b)[0])[: len(which)]
        k = which >= 0
        out[which[k]], has[which[k]] = lp[k], True
    return out, has


def export(train, arch, cfg_dir_meta, out, dtype=np.float32):
    """A checkpoint in the published layout."""
    from safetensors.numpy import save_file

    os.makedirs(os.path.join(out, "adapter"), exist_ok=True)
    sd = {}
    for (a, b), t, g in zip(arch.groups, arch.types, train["lora"]):
        mods = arch.mods(t)
        host = {m: {k: np.asarray(jax.device_get(v)).astype(dtype) for k, v in g[m].items()} for m in mods}
        for m in mods:
            if m in arch.share:
                continue                                         # written with the matrix it is fused with
            fused = np.concatenate([host[x]["B"] for x in (m, *(y for y in mods if arch.share.get(y) == m))], 1)
            for i in range(a, b):
                n = f"base_model.model.layers.{i}.{arch.where(m)[0]}"
                sd[n + ".lora_A.weight"], sd[n + ".lora_B.weight"] = np.ascontiguousarray(host[m]["A"][i - a]), np.ascontiguousarray(fused[i - a])
    assert all(np.isfinite(v).all() for v in sd.values()), "non-finite adapter"
    save_file(sd, os.path.join(out, "adapter", "adapter_model.safetensors"))
    h = {k: np.asarray(jax.device_get(v)).astype(np.float32) for k, v in train["heads"].items()}
    n = len(arch.read)
    hs = {"plain.weight": h["pw"], "plain.bias": h["pb"], "centered.weight": h["cw"], "centered.bias": h["cb"]}
    for i in range(n):
        for j, kind in enumerate(("eos", "mean")):
            hs[f"{kind}_norms.{i}.weight"], hs[f"{kind}_norms.{i}.bias"] = h["nw"][i + j * n], h["nb"][i + j * n]
    assert all(np.isfinite(v).all() for v in hs.values()), "non-finite heads"
    save_file({k: np.ascontiguousarray(v) for k, v in hs.items()}, os.path.join(out, "heads.safetensors"))
    json.dump(cfg_dir_meta, open(os.path.join(out, "meta.json"), "w"))


class Feeder:
    """Builds batches in a background thread, a few ahead of the device."""

    def __init__(self, gen, depth=8):
        import queue

        self.q, self.stop = queue.Queue(depth), False
        self.t = threading.Thread(target=self._run, args=(gen,), daemon=True)
        self.t.start()

    def _run(self, gen):
        try:
            for x in gen:
                while not self.stop:
                    try:
                        self.q.put(x, timeout=1)
                        break
                    except Exception:  # noqa: BLE001  (queue.Full)
                        continue
                if self.stop:
                    return
            self.q.put(None)
        except Exception as e:  # noqa: BLE001
            self.q.put(e)

    def __iter__(self):
        while True:
            x = self.q.get()
            if x is None:
                return
            if isinstance(x, Exception):
                raise x
            yield x

    def close(self):
        self.stop = True


def devices_mesh():
    return jax.make_mesh((jax.device_count(),), ("m",), axis_types=(jax.sharding.AxisType.Auto,))
