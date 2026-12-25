"""The JAX Qwen3.8 reader (kaggle/bicluster/tpu_hybrid.py) against transformers' own model on tiny random weights, on the CPU.

Needs JAX and a transformers with the qwen3_5 architecture (5.x); skipped otherwise. Eight simulated devices stand in for the chips.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")
jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")
st = pytest.importorskip("safetensors.torch")
qwen = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
import jax.numpy as jnp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle" / "bicluster"))
import tpu_cluster as C  # noqa: E402
import tpu_hybrid as H  # noqa: E402

LABELS = [f"m{i:02d}" for i in range(18)]
R, ALPHA, SEP = 3, 6, 5


def _make(root, seed=0):
    """A tiny base (two blocks of four layers), an adapter on all its matrices with a head, and random passages."""
    torch.manual_seed(seed)
    cfg = qwen.Qwen3_5TextConfig(
        vocab_size=97, hidden_size=48, intermediate_size=64, num_hidden_layers=8, num_attention_heads=8, num_key_value_heads=4, head_dim=16,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2, linear_num_key_heads=8, linear_num_value_heads=24, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4, rms_norm_eps=1e-6, attention_bias=False,
        rope_parameters=dict(rope_type="default", rope_theta=10000.0, partial_rotary_factor=0.5, mrope_section=[2, 1, 1]))
    qwen.FusedRMSNormGated = None
    model = qwen.Qwen3_5TextModel(cfg).eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "layernorm" in n or n.endswith(("q_norm.weight", "k_norm.weight")) or n == "norm.weight":
                p.copy_(torch.randn_like(p) * 0.2)          # stored minus one
            elif p.ndim >= 2:
                p.copy_(torch.randn_like(p) * (0.6 if "conv1d" in n else 1.5 / np.sqrt(p.shape[-1])))
    base = root / "base"
    base.mkdir(parents=True)
    st.save_file({"model.language_model." + k: v.contiguous() for k, v in model.state_dict().items()}, str(base / "model.safetensors"))
    json.dump({"model_type": "qwen3_5", "text_config": json.loads(cfg.to_json_string(use_diff=False))}, open(base / "config.json", "w"))
    order = np.random.default_rng(1).permutation(18)          # the head's rows in another order than sorted
    sd = {}
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear):
            sd[f"base_model.model.model.language_model.{n}.lora_A.weight"] = torch.randn(R, m.in_features) * 0.15
            sd[f"base_model.model.model.language_model.{n}.lora_B.weight"] = torch.randn(m.out_features, R) * 0.15
    sd["base_model.model.score.weight"] = torch.randn(18, 48)
    ck = root / "adapter"
    ck.mkdir()
    st.save_file(sd, str(ck / "adapter_model.safetensors"))
    json.dump({"r": R, "lora_alpha": ALPHA, "task_type": "SEQ_CLS", "labels": [LABELS[i] for i in order]}, open(ck / "adapter_config.json", "w"))
    rng = np.random.default_rng(2)
    toks = [rng.integers(6, 97, int(n)).tolist() for n in rng.integers(3, 40, 23)]
    toks[4] = [9] * 30                                        # equal neighbours: the keys inside a chunk are alike
    groups = np.array([0, 0, 0, 1, 1, 2, 3, 3, 3, 3, 4, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 8, 9])
    return model, base, ck, sd, order, toks, groups


def _reference(model, sd, order, sequences):
    """[(passage, 18 log-probabilities in sorted label order)] of transformers' model with the LoRA merged, one sequence at a time."""
    import copy

    m = copy.deepcopy(model)
    with torch.no_grad():
        for k, A in sd.items():
            if ".lora_A." in k:
                name = k.replace("base_model.model.model.language_model.", "").split(".lora_A")[0]
                m.get_submodule(name).weight += ALPHA / R * sd[k.replace("lora_A", "lora_B")] @ A
        out = {}
        for seq, ends in sequences:
            h = m(input_ids=torch.tensor([seq])).last_hidden_state[0]
            for i, e in ends:
                z = (sd["base_model.model.score.weight"] @ h[e]).numpy().astype(np.float64)[np.argsort(order)]
                out[i] = z - np.logaddexp.reduce(z)
    return out


def _close(a, b):
    """Equal up to float32 rounding: against float64 both implementations are off by up to 0.02 (rms 0.002) on these random weights."""
    d = np.abs(np.asarray(a) - np.asarray(b))
    assert d.max() < 4e-2 and np.sqrt((d**2).mean()) < 5e-3, (d.max(), np.sqrt((d**2).mean()))


def _sequence(cl, toks):
    seq, ends = [], []
    for m, i in enumerate(cl):
        seq += ([SEP] if m else []) + toks[i]
        ends.append((i, len(seq) - 1))
    return seq, ends


def test_unit_lower_inverse():
    rng = np.random.default_rng(0)
    T = np.tril(rng.uniform(-1, 1, (3, 64, 64)), -1) * 0.3 + np.eye(64)
    T[1] = np.tril(np.ones((64, 64)))                         # the case a power series cannot do in fp32
    X = np.asarray(H.unit_lower_inverse(jnp.asarray(T, jnp.float32)))
    assert np.abs(X[1] - np.linalg.inv(T[1])).max() < 1e-5
    assert np.abs(X @ T - np.eye(64)).max() < 1e-3


def test_forward_matches_transformers(tmp_path):
    model, base, ck, sd, order, toks, groups = _make(tmp_path)
    mesh = C.devices_mesh()
    arch, meta = H.Arch(str(base)), H.make_meta(str(ck), SEP)
    assert meta["labels"] == LABELS and len(jax.devices()) == 8
    B, tr = H.load_base(C.Shards(str(base)), arch, mesh, jnp.float32), H.load_trainable(str(ck), arch, mesh)
    assert B["lin"]["lv"].sharding.is_fully_replicated is False
    hp = dict(dropout=0.0, smoothing=0.05, wd=0.0, clip=1.0)
    n_tok = [len(t) for t in toks]
    with jax.set_mesh(mesh):
        _, ev = H.make_steps(arch, mesh, ALPHA / R, 1.0, False, hp, jnp.float32)
        for shape in ((2, 256, 24), (3, 192, 16)):            # packed rows; the batch shape does not matter
            P = H.Packer(meta["cfg"], *shape)
            clusters = C.make_clusters(groups, n_tok, 6, P.L - 8, P.over)
            for order_ in (1, -1):
                cl = [c[::order_] for c in clusters]
                ref = _reference(model, sd, order, [_sequence(c, toks) for c in cl])
                for rows in P.batches(cl, n_tok, window=10**9):
                    b, which = P.build(rows, toks)
                    got = np.asarray(ev(tr, B, b)[0])[: len(which)]
                    _close(got, np.stack([ref[i] for i in which]))
            fwd = _reference(model, sd, order, [_sequence(c, toks) for c in clusters])
            rev = _reference(model, sd, order, [_sequence(c[::-1], toks) for c in clusters])
            single = _reference(model, sd, order, [_sequence([i], toks) for i in range(len(toks))])
            both, alone, multi = H.predict(ev, tr, B, P, toks, groups)
            mean = np.stack([(fwd[i] + rev[i]) / 2 for i in range(len(toks))])
            _close(both, mean - np.logaddexp.reduce(mean, 1, keepdims=True))
            _close(alone, np.stack([single[i] for i in range(len(toks))]))
            assert multi.tolist() == [bool((groups == g).sum() > 1) for g in groups]
        assert np.abs(both - alone)[multi].max() > 0.05       # company changes the reading
        H.export(tr, arch, meta, str(tmp_path / "copy"))
    a, b = (st.load_file(str(d / "adapter_model.safetensors")) for d in (ck, tmp_path / "copy"))
    assert a.keys() == b.keys()
    for k in a:                                               # tensor by tensor; the head now in sorted order
        want = a[k][torch.tensor(np.argsort(order))] if "score" in k else a[k]
        assert torch.equal(want.float(), b[k].float()), k
    assert json.load(open(tmp_path / "copy" / "adapter_config.json"))["labels"] == LABELS


def test_training_learns_and_sequences_do_not_leak(tmp_path):
    model, base, ck, sd, order, toks, groups = _make(tmp_path)
    mesh, arch, meta = C.devices_mesh(), H.Arch(str(base)), H.make_meta(str(ck), SEP)
    B, tr = H.load_base(C.Shards(str(base)), arch, mesh, jnp.float32), H.load_trainable(str(ck), arch, mesh)
    rng, n = np.random.default_rng(0), 240
    y = rng.integers(0, 18, n)                                # class = the token at the start of the passage
    tt = [[int(12 + c)] * 3 + rng.integers(40, 97, rng.integers(3, 7)).tolist() for c in y]
    P = H.Packer(meta["cfg"], 2, 128, 24)
    rows, n_tok = [np.arange(i, i + 6) for i in range(0, n, 6)], [len(t) for t in tt]
    hp = dict(dropout=0.05, smoothing=0.05, wd=0.01, clip=1.0)
    with jax.set_mesh(mesh):
        step, ev = H.make_steps(arch, mesh, ALPHA / R, 1.0, False, hp, jnp.float32)
        # a sequence reads the same wherever it stands in a row
        first = np.asarray(ev(tr, B, P.build([[[0, 1]]], tt)[0])[0])[:2]
        later = np.asarray(ev(tr, B, P.build([[[5, 6, 7], [8], [0, 1]]], tt)[0])[0])[4:6]
        _close(first, later)
        state, key, losses = H.init_state(tr), jax.random.PRNGKey(0), []
        for _ in range(14):
            for r in P.batches(C.training_clusters(rng, rows, y, n_tok, P, n_all=n), n_tok):
                b, which = P.build(r, tt, y, np.ones(n, np.float32))
                key, k = jax.random.split(key)
                state, aux = step(state, B, b, k, 3e-3, 3e-2, 0.9)
                assert bool(aux["good"])
                losses.append(float(aux["loss"]))
        assert np.mean(losses[-15:]) < 0.6 * np.mean(losses[:15]), (losses[:3], losses[-3:])
        H.export(state["e"], arch, meta, str(tmp_path / "new"))
        got, alone, _ = H.predict(ev, state["e"], B, P, toks[:6], groups[:6])
    new = st.load_file(str(tmp_path / "new" / "adapter_model.safetensors"))
    ref = _reference(model, new, np.arange(18), [_sequence([i], toks) for i in range(6)])
    _close(alone, np.stack([ref[i] for i in range(6)]))
