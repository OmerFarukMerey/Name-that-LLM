"""exp132: the Qwen3.8-27B reader (transformers' qwen3_5 text model) in JAX, trainable on Kaggle's free TPU v5e-8.

The public 27B readers of this competition (nischaydnk's e162, tarunnn123's run 6A) are a LoRA on every matrix of the text model and
an 18-way linear head on the last token after the final norm; they read one passage at a time. This module is that forward, for
sequences that hold all the answers to one prompt behind each other:

    passage 1 <sep> passage 2 <sep> ... passage k        every passage is judged at its own last token

The model is causal, so the first passage is read as the published readers read it and the others see those before them; a second
sequence in reverse order gives every passage the rest of its group. It is trained from a published adapter.

The architecture repeats three gated-delta layers (linear attention with a decaying 128 x 128 state per head, updated by the delta
rule, behind a causal convolution of width 4) and one gated full-attention layer. As in tpu_cluster.py: frozen base in bf16, LoRA
and head in fp32, tensor-parallel over the 8 chips, several sequences packed into one row; the state, the convolution, the
attention and the positions restart with every sequence. tests/test_tpu_hybrid.py compares it with transformers' own model.

Same interface as tpu_cluster.py (Arch, load_base, load_trainable, make_steps, predict, export, Packer), so tpu_run.py drives both.
"""
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

import tpu_cluster as C
from tpu_cluster import Shards, bf16, log

LIN = ("lq", "lk", "lv", "z", "a", "b", "out", "gate", "up", "down")
ATT = ("q", "k", "v", "o", "gate", "up", "down")
HF = {"lq": "linear_attn.in_proj_qkv", "lk": "linear_attn.in_proj_qkv", "lv": "linear_attn.in_proj_qkv", "z": "linear_attn.in_proj_z",
      "a": "linear_attn.in_proj_a", "b": "linear_attn.in_proj_b", "out": "linear_attn.out_proj", "q": "self_attn.q_proj",
      "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj",
      "down": "mlp.down_proj"}
SHARE = {"lk": "lq", "lv": "lq"}                    # the fused q / k / v matrix has one LoRA A
ROW_PARALLEL = ("out", "o", "down", "k", "v")       # sharded on the input side; k and v come out whole (4 heads on 8 chips)
RESET = -60.0                                       # log-decay at the first token of a sequence: exp(-60) forgets the one before


class Arch:
    def __init__(self, base, read_layers=None):
        c = json.load(open(os.path.join(base, "config.json")))
        c = c.get("text_config") or c
        self.kind = c["model_type"]
        assert self.kind in ("qwen3_5_text", "qwen3_5"), self.kind
        self.D, self.F, self.V, self.eps = c["hidden_size"], c["intermediate_size"], c["vocab_size"], c["rms_norm_eps"]
        self.NL = c["num_hidden_layers"]
        assert c["layer_types"] == (["linear_attention"] * 3 + ["full_attention"]) * (self.NL // 4), "another layer pattern"
        self.n = self.NL // 4                                                   # blocks of four layers
        self.H, self.K, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.kh, self.vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.kd, self.vd, self.width = c["linear_key_head_dim"], c["linear_value_head_dim"], c["linear_conv_kernel_dim"]
        par = c["rope_parameters"]
        assert par.get("rope_type", "default") == "default" and not c.get("attention_bias")
        self.theta, self.rot = float(par["rope_theta"]), int(self.hd * par.get("partial_rotary_factor", 1.0))
        self.groups = [(0, self.NL)]
        self.read = [self.NL]

    def layer(self, block, j):
        """Index of the j-th gated-delta layer of a block; j = 3: its attention layer."""
        return 4 * block + j

    def shape(self, m):
        kd, vd, q, k = self.kh * self.kd, self.vh * self.vd, self.H * self.hd, self.K * self.hd
        return {"lq": (kd, self.D), "lk": (kd, self.D), "lv": (vd, self.D), "z": (vd, self.D), "a": (self.vh, self.D), "b": (self.vh, self.D),
                "out": (self.D, vd), "q": (2 * q, self.D), "k": (k, self.D), "v": (k, self.D), "o": (self.D, q),
                "gate": (self.F, self.D), "up": (self.F, self.D), "down": (self.D, self.F)}[m]

    def rows(self, m):
        """The rows of a matrix inside its module (the fused q / k / v projection)."""
        kd = self.kh * self.kd
        return {"lq": slice(0, kd), "lk": slice(kd, 2 * kd), "lv": slice(2 * kd, None)}.get(m, slice(None))


def spec_w(m, stack):       # weights stacked over blocks (and the three layers of a block)
    lead = (None,) * stack
    return P(*lead, None, "m") if m in ROW_PARALLEL else P(*lead, "m", None)


def spec_ab(m, stack):      # LoRA A (r x in), B (out x r)
    lead = (None,) * stack
    return (P(*lead, None, "m"), P()) if m in ROW_PARALLEL else (P(), P(*lead, "m", None))


def _stack(arch, get, kind, threads=8):
    """get(layer) for every layer of a kind: [blocks, 3, ...] for the gated-delta layers, [blocks, ...] for the attention layers."""
    with ThreadPoolExecutor(threads) as ex:
        if kind == "lin":
            x = list(ex.map(get, [arch.layer(b, j) for b in range(arch.n) for j in range(3)]))
            return np.stack(x).reshape(arch.n, 3, *x[0].shape)
        return np.stack(list(ex.map(get, [arch.layer(b, 3) for b in range(arch.n)])))


def load_base(shards, arch, mesh, dtype=bf16):
    pre = next(p for p in ("model.language_model.", "language_model.", "model.", "") if p + "embed_tokens.weight" in shards.keys())
    put = lambda x, s: jax.device_put(x, NamedSharding(mesh, s))
    cast = lambda x: x if x.dtype == np.dtype(dtype) else x.astype(np.dtype(dtype))
    f32 = lambda n: shards.get(n).astype(np.float32)
    base = {"embed": put(cast(shards.get(pre + "embed_tokens.weight")), P(None, "m")), "norm": put(1.0 + f32(pre + "norm.weight"), P())}
    for kind, mods in (("lin", LIN), ("att", ATT)):
        g, n = {}, 2 if kind == "lin" else 1
        for m in mods:
            x = _stack(arch, lambda i: cast(shards.get(f"{pre}layers.{i}.{HF[m]}.weight")[arch.rows(m)]), kind)
            assert x.shape[n:] == arch.shape(m), (m, x.shape, arch.shape(m))
            g[m] = put(x, spec_w(m, n))
            del x
        # (these two norms are stored minus one, the gated one inside the linear attention is not)
        for k, name in (("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm")):
            g[k] = put(1.0 + _stack(arch, lambda i: f32(f"{pre}layers.{i}.{name}.weight"), kind), P())
        if kind == "lin":
            for k, name in (("gn", "norm.weight"), ("alog", "A_log"), ("dt", "dt_bias")):
                g[k] = put(_stack(arch, lambda i: f32(f"{pre}layers.{i}.linear_attn.{name}"), kind), P())
            conv = _stack(arch, lambda i: f32(f"{pre}layers.{i}.linear_attn.conv1d.weight")[:, 0], kind)
            for k, m in (("cq", "lq"), ("ck", "lk"), ("cv", "lv")):
                g[k] = put(np.ascontiguousarray(conv[:, :, arch.rows(m)]), P(None, None, "m", None))
        else:
            for k, name in (("qn", "q_norm"), ("kn", "k_norm")):
                g[k] = put(1.0 + _stack(arch, lambda i: f32(f"{pre}layers.{i}.self_attn.{name}.weight"), kind), P())
        base[kind] = g
    return base


def adapter_config(ckpt):
    folder = os.path.join(ckpt, "adapter") if os.path.isfile(os.path.join(ckpt, "adapter", "adapter_config.json")) else ckpt
    return folder, json.load(open(os.path.join(folder, "adapter_config.json")))


# the head's order where adapter_config.json does not name it (nischaydnk's e162, r27_stage.py's LABELS_DEFAULT)
E162 = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash",
        "gemini-3.8-flash", "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "qwen3.8-max", "glm-5.3",
        "glm-5.3-flash", "kimi-k3"]


def load_trainable(ckpt, arch, mesh):
    """LoRA and head of a published adapter, in fp32; the head's rows in the sorted order of the labels."""
    folder, cfg = adapter_config(ckpt)
    ad = Shards(folder)
    short = lambda k: k.replace("base_model.model.", "", 1).replace("model.language_model.", "", 1).replace("model.layers.", "layers.", 1)
    names = {short(k): k for k in ad.keys()}
    f32 = lambda n: ad.get(names[n]).astype(np.float32)
    put = lambda x, s: jax.device_put(x, NamedSharding(mesh, s))
    lora = {}
    for kind, mods in (("lin", LIN), ("att", ATT)):
        lora[kind], n = {}, 2 if kind == "lin" else 1
        for m in mods:
            sa, sb = spec_ab(m, n)
            lora[kind][m] = {"B": put(_stack(arch, lambda i: f32(f"layers.{i}.{HF[m]}.lora_B.weight")[arch.rows(m)], kind), sb)}
            if m not in SHARE:
                lora[kind][m]["A"] = put(_stack(arch, lambda i: f32(f"layers.{i}.{HF[m]}.lora_A.weight"), kind), sa)
    labels = cfg.get("labels") or E162
    head = ad.get(next(k for k in ad.keys() if k.endswith("score.weight"))).astype(np.float32)
    assert head.shape == (18, arch.D) and len(set(labels)) == 18
    return {"lora": lora, "heads": {"score": put(np.ascontiguousarray(head[np.argsort(labels)]), P())}}


# --------------------------------------------------------------------------------------------------------- the gated delta rule
def unit_lower_inverse(T):
    """Inverse of unit lower-triangular matrices (..., n, n), n a power of two, by doubling the blocks on the diagonal: matrix
    products only, and as stable as substitution (a power series is not when neighbouring keys are alike)."""
    n = T.shape[-1]
    lead = T.shape[:-2]
    X, s = jnp.ones((*lead, n, 1, 1), T.dtype), 1               # the inverses of the diagonal blocks of size s
    while s < n:
        m = n // (2 * s)
        D = jnp.einsum("...iaib->...iab", T.reshape(*lead, m, 2 * s, m, 2 * s))
        A, B = X[..., 0::2, :, :], X[..., 1::2, :, :]
        low = -(B @ D[..., s:, :s] @ A)
        X = jnp.concatenate([jnp.concatenate([A, jnp.zeros_like(A)], -1), jnp.concatenate([low, B], -1)], -2)
        s *= 2
    return X[..., 0, :, :]


def gated_delta(q, k, v, g, beta, chunk=64):
    """The gated delta rule in fp32, all heads and sequences at once.

    q, k: (B, L, H, dk), unit length; v: (B, L, H, dv); g (log-decay, <= 0) and beta (step, 0-1): (B, L, H). Per head
        S_t = e^{g_t} S_{t-1} + beta_t k_t (v_t - k_t' e^{g_t} S_{t-1}),    output S_t' q_t / sqrt(dk).
    Inside a chunk the updates are solved in one go; only the state at the chunk borders is carried on."""
    B, L, H, dk = q.shape
    n = L // chunk
    assert n * chunk == L, "the row length must be a multiple of the chunk"
    cut = lambda x: x.astype(jnp.float32).reshape(B, n, chunk, H, -1).transpose(0, 3, 1, 2, 4)
    q, k, v = cut(q) / math.sqrt(dk), cut(k), cut(v)
    g, beta = cut(g[..., None])[..., 0], cut(beta[..., None])
    G = jnp.cumsum(g, -1)
    low = jnp.tril(jnp.ones((chunk, chunk), bool))
    decay = jnp.where(low, jnp.exp(jnp.where(low, G[..., :, None] - G[..., None, :], 0.0)), 0.0)
    kb, t = k * beta, lambda x: jnp.swapaxes(x, -1, -2)
    A = unit_lower_inverse(jnp.eye(chunk) + jnp.tril((kb @ t(k)) * decay, -1))
    v, kc = A @ (v * beta), A @ (kb * jnp.exp(G)[..., None])

    def step(S, x):
        q, k, v, kc, G, d = x
        new = v - kc @ S
        out = (q * jnp.exp(G)[..., None]) @ S + ((q @ t(k)) * d) @ new
        last = G[..., -1:]
        return S * jnp.exp(last)[..., None] + t(k * jnp.exp(last - G)[..., None]) @ new, out

    S0 = jnp.zeros((B, H, dk, v.shape[-1]), jnp.float32)
    _, out = jax.lax.scan(step, S0, tuple(jnp.moveaxis(x, 2, 0) for x in (q, k, v, kc, G, decay)))
    return out.transpose(1, 0, 3, 2, 4).reshape(B, L, H, -1)


def unit(x):
    x = x.astype(jnp.float32)
    return x * jax.lax.rsqrt((x * x).sum(-1, keepdims=True) + 1e-6)


def forward(base, train, batch, arch, scale, block_scale=1.0, dtype=bf16):
    """The state at every passage's last token after the final norm, in fp32: (slots, D)."""
    ids, pos, seg = batch["ids"], batch["pos"], batch["seg"]
    B, L = ids.shape
    shard = lambda x: jax.lax.with_sharding_constraint(x, P(None, None, "m"))
    heads = lambda x: jax.lax.with_sharding_constraint(x, P(None, None, "m", None))
    ang = pos[..., None].astype(jnp.float32) * jnp.asarray(1.0 / (arch.theta ** (np.arange(0, arch.rot, 2) / arch.rot)), jnp.float32)
    cos, sin = jnp.cos(ang)[:, :, None], jnp.sin(ang)[:, :, None]
    mask = ((seg[:, None, :] == seg[:, :, None]) & jnp.tril(jnp.ones((L, L), bool)))[:, None]                # (B, 1, L, L)
    back = lambda x, j: x if j == 0 else jnp.pad(x, [(0, 0), (j, 0)] + [(0, 0)] * (x.ndim - 2))[:, :L]       # x_{t - j}
    alike = [((seg == back(seg, j)) & (jnp.arange(L) >= j))[..., None] for j in range(arch.width)]           # t - j in the same sequence
    start = (seg != back(seg, 1)) | (jnp.arange(L) == 0)

    def dense(x, w, ab):
        y = jnp.einsum("bli,oi->blo", x, w)
        z = jnp.einsum("bli,ri->blr", x, ab["A"].astype(dtype))
        return y + scale * jnp.einsum("blr,or->blo", z, ab["B"].astype(dtype))

    def conv(x, w):         # the last weight belongs to the current token; summed in fp32, as the delta rule that follows
        x = x.astype(jnp.float32)
        return jax.nn.silu(sum(jnp.where(alike[j], back(x, j), 0) * w[:, arch.width - 1 - j] for j in range(arch.width)))

    def mlp(x, p, l):
        h = C.rms(x, p["ln2"], arch.eps).astype(dtype)
        return shard(x + dense(jax.nn.silu(dense(h, p["gate"], l["gate"])) * dense(h, p["up"], l["up"]), p["down"], l["down"]))

    def lora(l, mods):
        return {m: {"A": l[SHARE.get(m, m)]["A"], "B": l[m]["B"]} for m in mods}

    def delta_layer(x, p, l):
        l = lora(l, LIN)
        h = C.rms(x, p["ln1"], arch.eps).astype(dtype)
        q, k, v = (conv(dense(h, p[m], l[m]), p[c]) for m, c in (("lq", "cq"), ("lk", "ck"), ("lv", "cv")))
        rep = arch.vh // arch.kh
        q, k = (heads(jnp.repeat(unit(x.reshape(B, L, arch.kh, arch.kd)), rep, 2)) for x in (q, k))
        v = heads(v.reshape(B, L, arch.vh, arch.vd))
        beta = jax.nn.sigmoid(dense(h, p["b"], l["b"]).astype(jnp.float32))
        g = -jnp.exp(p["alog"]) * jax.nn.softplus(dense(h, p["a"], l["a"]).astype(jnp.float32) + p["dt"])
        y = heads(gated_delta(q, k, v, jnp.where(start[..., None], RESET, g), beta))
        z = dense(h, p["z"], l["z"]).reshape(B, L, arch.vh, arch.vd)
        y = (C.rms(y, p["gn"], arch.eps) * jax.nn.silu(z.astype(jnp.float32))).astype(dtype)
        return mlp(shard(x + dense(y.reshape(B, L, -1), p["out"], l["out"])), p, l)

    def rope(x):
        x = x.astype(jnp.float32)
        a, b, rest = x[..., : arch.rot // 2], x[..., arch.rot // 2 : arch.rot], x[..., arch.rot :]
        return jnp.concatenate([a * cos - b * sin, b * cos + a * sin, rest], -1).astype(dtype)

    def attention_layer(x, p, l):
        l = lora(l, ATT)
        h = C.rms(x, p["ln1"], arch.eps).astype(dtype)
        q = heads(dense(h, p["q"], l["q"]).reshape(B, L, arch.H, 2 * arch.hd))
        q, gate = q[..., : arch.hd], q[..., arch.hd :]
        k, v = (dense(h, p[m], l[m]).reshape(B, L, arch.K, arch.hd) for m in ("k", "v"))
        q, k = rope(C.rms(q, p["qn"], arch.eps)), rope(C.rms(k, p["kn"], arch.eps))
        k, v = (heads(jnp.repeat(t, arch.H // arch.K, 2)) for t in (k, v))
        s = jnp.einsum("bqhd,bshd->bhqs", q, k).astype(jnp.float32) / math.sqrt(arch.hd)
        s = jax.nn.softmax(jnp.where(mask, s, -1e30), -1).astype(dtype)
        o = jnp.einsum("bhqs,bshd->bqhd", s, v) * jax.nn.sigmoid(gate)
        return mlp(shard(x + dense(o.reshape(B, L, -1), p["o"], l["o"])), p, l)

    one, two = jax.checkpoint(delta_layer, prevent_cse=False), jax.checkpoint(attention_layer, prevent_cse=False)

    def block(x, pl):
        (pd, pa), (ld, la) = pl
        x, _ = jax.lax.scan(lambda x, y: (one(x, *y), None), x, (pd, ld))
        return two(x, pa, la), None

    x = shard(base["embed"][ids].astype(dtype))
    x, _ = jax.lax.scan(block, x, ((base["lin"], base["att"]), (train["lora"]["lin"], train["lora"]["att"])))
    return C.rms(x[batch["row"], batch["eos"]], base["norm"], arch.eps) * block_scale


def heads_out(train, Z, batch, bessel=False, drop=0.0, rng=None):
    """The 18 logits, and zeros in place of the cluster readers' centred head."""
    if drop > 0:
        Z = Z * jax.random.bernoulli(rng, 1 - drop, Z.shape) / (1 - drop)
    out = Z @ train["heads"]["score"].T
    return out, jnp.zeros_like(out)


def make_steps(arch, mesh, scale, block_scale, bessel, hp, dtype=bf16):
    return C.make_steps(arch, mesh, scale, block_scale, bessel, dict(hp, center_w=0.0), dtype, forward=forward, heads_out=heads_out)


init_state = C.init_state


# ------------------------------------------------------------------------------------------------------------------------ batches
class Packer(C.Packer):
    """Sequences "passage <sep> passage ..." in rows of a fixed length; a passage is judged at its own last token.

    With names (exp135, cfg["names"]: one token per class, cfg["unknown"]) every passage but the last is followed by a marker: the name
    of its author when that is known, else the unknown token. A cluster holds passage numbers; ~i stands for passage i with its author
    shown. The marker comes after the judged token, so a shown passage can be learned from like any other."""

    def __init__(self, cfg, rows, length, slots, pad=0):
        self.cfg, self.B, self.L, self.S, self.pad = cfg, rows, length, slots, pad
        self.names, self.unknown = cfg.get("names"), cfg.get("unknown")
        self.sep, self.over, self.head = int(cfg["sep_id"]), 2 if self.names else 1, 0
        self.shown_weight = float(cfg.get("shown_weight", 0.5))
        assert length % 64 == 0, length

    def cost(self, n_tok, cl):
        return sum(n_tok[i if i >= 0 else ~i] + self.over for i in cl)

    def build(self, rows, toks, y=None, w=None, rules=None, known=None):
        """known: the class of every passage that is shown (in training: y)."""
        B, L, S = self.B, self.L, self.S
        known = y if known is None else known
        b = dict(ids=np.full((B, L), self.pad, np.int32), pos=np.zeros((B, L), np.int32), seg=np.zeros((B, L), np.int32),
                 row=np.zeros(S, np.int32), eos=np.zeros(S, np.int32), size=np.zeros(S, np.int32), y=np.full(S, -1, np.int32),
                 w=np.zeros(S, np.float32), no=np.zeros((S, 18), bool))
        which, s = [], 0
        for r, clusters in enumerate(rows):
            at = 0
            for j, cl in enumerate(clusters):
                ids, start = [], at
                if rules is not None:
                    b["no"][s:s + len(cl)] = rules(cl)
                for m, e in enumerate(cl):
                    i = e if e >= 0 else ~e
                    ids += list(toks[i])
                    b["row"][s], b["eos"][s], b["size"][s] = r, start + len(ids) - 1, len(cl)
                    b["y"][s] = 0 if y is None else y[i]
                    b["w"][s] = (1.0 if w is None else w[i]) * (self.shown_weight if e < 0 else 1.0)
                    which.append(e)
                    s += 1
                    if m < len(cl) - 1:
                        if self.names:
                            ids.append(int(self.names[int(known[i])]) if e < 0 else int(self.unknown))
                        ids.append(self.sep)
                at = start + len(ids)
                b["ids"][r, start:at], b["pos"][r, start:at], b["seg"][r, start:at] = ids, np.arange(len(ids)), j + 1
        assert s <= S
        return b, np.asarray(which)


def show_twins(rng, clusters, home, near, rows, model, family, source, n_tok, packer, p, most=7):
    """Puts labelled answers to a near-twin prompt in front of a share p of the clusters: mostly siblings of one of the cluster's
    authors (as a submission would look them up), mostly from other sources than the cluster's, one per model and prompt."""
    out = []
    for c, g in zip(clusters, home):
        if not near[g] or rng.random() >= p:
            out.append(c)
            continue
        room, want, inside = packer.L - packer.cost(n_tok, c), int(rng.integers(2, most + 1)), set(c)
        focus, own, refs = family[model[c[int(rng.integers(len(c)))]]], source[c[0]], []
        for t in near[g]:                                  # the closest first; some are passed over
            if len(refs) >= want or rng.random() < 0.3:
                continue
            seen = set()
            for i in rng.permutation(rows[t]):
                i = int(i)
                if int(model[i]) in seen or i in inside or (source[i] == own and rng.random() < 0.7) or (family[model[i]] != focus and rng.random() < 0.75):
                    continue
                if len(refs) >= want or room < n_tok[i] + packer.over:
                    break
                refs.append(i)
                inside.add(i)
                seen.add(int(model[i]))
                room -= n_tok[i] + packer.over
        out.append([~i for i in refs[::-1]] + list(c))      # the closest prompt stands next to the passages
    return out


def predict(eval_step, train, base, packer, toks, groups, max_k=6):
    """Log-probabilities in passage order: the mean over the group read forwards and backwards; the reading without any context
    (every passage at the start of its sequence, as the published readers read) in place of the centred head; which passages had
    company."""
    n_tok = [len(t) for t in toks]
    clusters = C.make_clusters(groups, n_tok, max_k, packer.L - 8, packer.over)
    total, n = np.zeros((len(toks), 18)), np.zeros(len(toks))
    alone = np.zeros((len(toks), 18))
    multi = np.zeros(len(toks), bool)

    def read(cl):
        for rows in packer.batches(cl, n_tok, window=10**9):
            b, which = packer.build(rows, toks)
            yield which, np.asarray(eval_step(train, base, b)[0])[: len(which)], b["size"][: len(which)]

    # the single readings as well: how many of the group a passage had before it decides what a reading saw
    ahead = np.zeros(len(toks), np.int8)
    for c in clusters:
        ahead[c] = np.arange(len(c))
    single = {1: np.zeros((len(toks), 18), np.float32), -1: np.zeros((len(toks), 18), np.float32)}
    for order in (1, -1):
        for which, lp, size in read([c[::order] for c in clusters if order == 1 or len(c) > 1]):
            total[which] += lp
            n[which] += 1
            single[order][which] = lp
            multi[which] |= size >= 2
    for which, lp, _ in read([[i] for i in range(len(toks))]):
        alone[which] = lp
    assert (n >= 1).all()
    predict.extra = dict(fwd=single[1], bwd=single[-1], ahead=ahead)
    return C_lsm(total / n[:, None]), alone, multi


def predict_shown(eval_step, train, base, packer, toks, groups, refs, ref_toks, ref_y, guess, family, max_k=4, most=7):
    """The reading with labelled twins in front. refs: per passage [(rank of the prompt, number of a reference passage)], closest prompt
    first; ref_toks / ref_y: the reference passages; guess: per passage the class it was read as without them (its family is looked up).
    -> log-probabilities, and which passages had a labelled answer in front (the others keep zeros)."""
    n = len(toks)
    every, known = list(toks) + list(ref_toks), np.concatenate([np.zeros(n, np.int64), np.asarray(ref_y, np.int64)])
    n_tok = [len(t) for t in every]
    clusters, seqs = C.make_clusters(groups, n_tok[:n], max_k, packer.L // 2, packer.over), []
    for c in clusters:
        fams, room, seen, got = {int(family[guess[i]]) for i in c}, packer.L - packer.cost(n_tok, c), set(), []
        for rank, r in sorted((x for i in c for x in refs[i]), key=lambda x: x[0]):
            if len(got) >= most:
                break
            key = (rank, int(ref_y[r]))
            if r in seen or key in seen or int(family[ref_y[r]]) not in fams or room < n_tok[n + r] + packer.over:
                continue
            seen.update((r, key))
            got.append(n + r)
            room -= n_tok[n + r] + packer.over
        if got:
            seqs.append([~i for i in got[::-1]] + list(c))
    out, has = np.zeros((n, 18)), np.zeros(n, bool)
    for rows in packer.batches(seqs, n_tok, window=10**9):
        b, which = packer.build(rows, every, known=known)
        lp = np.asarray(eval_step(train, base, b)[0])[: len(which)]
        k = which >= 0
        out[which[k]], has[which[k]] = lp[k], True
    return out, has


def C_lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def export(train, arch, meta, out, dtype=np.float32):
    """The adapter in the published layout (PEFT names, the head as score.weight), which r27_stage.py and r27_multi.py read."""
    from safetensors.numpy import save_file

    os.makedirs(out, exist_ok=True)
    sd = {}
    for kind, mods in (("lin", LIN), ("att", ATT)):
        host = {m: {k: np.asarray(jax.device_get(v)).astype(dtype) for k, v in train["lora"][kind][m].items()} for m in mods}
        for m in mods:
            if m in SHARE:
                continue
            fused = np.concatenate([host[x]["B"] for x in (m, *(y for y in mods if SHARE.get(y) == m))], -2)
            for b in range(arch.n):
                for j in range(3) if kind == "lin" else (None,):
                    pick = (lambda x: x[b, j]) if kind == "lin" else (lambda x: x[b])
                    n = f"base_model.model.model.language_model.layers.{arch.layer(b, 3 if j is None else j)}.{HF[m]}"
                    sd[n + ".lora_A.weight"], sd[n + ".lora_B.weight"] = np.ascontiguousarray(pick(host[m]["A"])), np.ascontiguousarray(pick(fused))
    # the head in the order r27_stage.py expects, so that the adapter can stand in for e162 as it is
    order = E162 if set(E162) == set(meta["labels"]) else meta["labels"]
    sd["base_model.model.score.weight"] = np.ascontiguousarray(np.asarray(jax.device_get(train["heads"]["score"])).astype(np.float32)[[meta["labels"].index(l) for l in order]])
    assert all(np.isfinite(v).all() for v in sd.values()), "non-finite adapter"
    save_file(sd, os.path.join(out, "adapter_model.safetensors"))
    cfg = {"r": meta["cfg"]["r"], "lora_alpha": meta["cfg"]["alpha"], "task_type": "SEQ_CLS", "labels": order, "separator": meta["cfg"]["sep_id"]}
    if meta["cfg"].get("names"):                            # the author markers, by label
        cfg.update(names=dict(zip(meta["labels"], map(int, meta["cfg"]["names"]))), unknown=int(meta["cfg"]["unknown"]))
    json.dump(cfg, open(os.path.join(out, "adapter_config.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"))


def make_meta(ckpt, sep_id, max_pass_len=384, names=None, unknown=None):
    """What tpu_run.py expects of a checkpoint's meta.json."""
    _, cfg = adapter_config(ckpt)
    more = {"names": [int(i) for i in names], "unknown": int(unknown)} if names else {}
    return {"labels": sorted(cfg.get("labels") or E162), "cfg": {"r": int(cfg["r"]), "alpha": float(cfg["lora_alpha"]), "layers": [0], "block_scale": 1.0,
                                                                "bessel_center": False, "max_pass_len": max_pass_len, "sep_id": int(sep_id), **more}}
