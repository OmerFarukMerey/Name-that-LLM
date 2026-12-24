"""The JAX trainer's reader (kaggle/bicluster/tpu_cluster.py) against bicl_reader.py on tiny random models, on the CPU.

Eight simulated devices stand in for the TPU's chips. Runs where JAX is installed (it is not a dependency of the repo).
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
import jax.numpy as jnp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle" / "bicluster"))
import bicl_reader  # noqa: E402
import test_bicl_reader as T  # noqa: E402
import tpu_cluster as C  # noqa: E402


def _make(root, kind):
    """The tiny checkpoint of test_bicl_reader with a LoRA on all seven projections."""
    from transformers import AutoModel, AutoTokenizer

    spec, texts, groups = T._make(root, kind)
    model = AutoModel.from_pretrained(spec["path"])
    mods, sd = dict(model.named_modules()), {}
    for i in range(T.NL):
        for m in C.MODS:
            w = mods[f"layers.{i}.{C.HF[m]}"].weight
            sd[f"base_model.model.layers.{i}.{C.HF[m]}.lora_A.weight"] = torch.randn(2, w.shape[1]) * 0.3
            sd[f"base_model.model.layers.{i}.{C.HF[m]}.lora_B.weight"] = torch.randn(w.shape[0], 2) * 0.3
    st.save_file(sd, os.path.join(spec["ckpt"], "adapter", "adapter_model.safetensors"))
    meta = json.load(open(os.path.join(spec["ckpt"], "meta.json")))
    tok = AutoTokenizer.from_pretrained(spec["path"])
    toks = [tok(t, add_special_tokens=False).input_ids[: meta["cfg"]["max_pass_len"]] for t in texts]
    return spec, texts, groups, meta, toks


def _jax(spec, meta, dtype=jnp.float32):
    mesh = C.devices_mesh()
    arch = C.Arch(spec["path"], meta["cfg"]["layers"])
    base = C.load_base(C.Shards(spec["path"]), arch, mesh, dtype)
    train = C.load_trainable(spec["ckpt"], arch, mesh)
    return mesh, arch, base, train


@pytest.mark.parametrize("kind", ["mistral", "qwen3"])
def test_forward_matches_the_reader(tmp_path, monkeypatch, kind):
    spec, texts, groups, meta, toks = _make(tmp_path, kind)
    T._float32(monkeypatch)
    ref = bicl_reader.predict(spec, texts, groups, lambda *a: None)
    cfg = meta["cfg"]
    mesh, arch, base, train = _jax(spec, meta)
    assert len(jax.devices()) == 8 and base["groups"][0]["q"].sharding.is_fully_replicated is False
    hp = dict(dropout=0.0, smoothing=0.05, center_w=0.5, wd=0.0, clip=1.0)
    with jax.set_mesh(mesh):
        _, ev = C.make_steps(arch, mesh, cfg["alpha"] / cfg["r"], cfg["block_scale"], True, hp, jnp.float32)
        for shape in ((2, 96, 16), (3, 64, 12)):             # the batch shape does not matter
            plain, cent, multi = C.predict(ev, train, base, C.Packer(cfg, *shape), toks, groups)
            assert np.array_equal(multi, ref["multi"])
            assert np.abs(plain - ref["plain"]).max() < 2e-4, kind
            assert np.abs(cent - ref["cent"])[multi].max() < 2e-4, kind


def test_training_export_and_reload(tmp_path, monkeypatch):
    """The loss falls on a toy task, the exported checkpoint reads the same in bicl_reader, and bf16 stays close."""
    spec, texts, groups, meta, toks = _make(tmp_path, "mistral")
    cfg = meta["cfg"]
    mesh, arch, base, train = _jax(spec, meta)
    rng = np.random.default_rng(0)
    n = 240                                                   # class = the token repeated at the start of the passage
    y = rng.integers(0, 18, n)
    toks_t = [[int(12 + c)] * 4 + rng.integers(12, 60, rng.integers(3, 7)).tolist() for c in y]
    n_tok = [len(t) for t in toks_t]
    packer = C.Packer(cfg, 2, 96, 16)
    rows = [np.arange(i, min(i + 6, n)) for i in range(0, n, 6)]
    hp = dict(dropout=0.05, smoothing=0.05, center_w=0.5, wd=0.01, clip=1.0)
    with jax.set_mesh(mesh):
        tr, ev = C.make_steps(arch, mesh, cfg["alpha"] / cfg["r"], cfg["block_scale"], True, hp, jnp.float32)
        state, losses, seen = C.init_state(train), [], 0
        key = jax.random.PRNGKey(0)
        for epoch in range(20):
            cl = C.training_clusters(rng, rows, y, n_tok, packer, n_all=n)
            if epoch == 0:
                flat = sorted(i for c in C.training_clusters(rng, rows, y, n_tok, packer, impostor=0.0) for i in c)
                assert flat == list(range(n))                  # one pass covers every passage once
            for r in packer.batches(cl, n_tok):
                b, which = packer.build(r, toks_t, y, np.ones(n, np.float32))
                assert (b["y"][: len(which)] == y[which]).all()
                key, k = jax.random.split(key)
                state, aux = tr(state, base, b, k, 3e-3, 3e-2, 0.9)
                losses.append(float(aux["loss"]))
                assert bool(aux["good"])
        assert np.mean(losses[-30:]) < 0.6 * np.mean(losses[:30]), (losses[:3], losses[-3:])
        out = tmp_path / "new"
        C.export(state["e"], arch, meta, str(out), np.float32)
        plain, cent, multi = C.predict(ev, state["e"], base, packer, toks, groups)
        b16 = C.load_base(C.Shards(spec["path"]), arch, mesh, jnp.bfloat16)
        _, ev16 = C.make_steps(arch, mesh, cfg["alpha"] / cfg["r"], cfg["block_scale"], True, hp, jnp.bfloat16)
        half, _, _ = C.predict(ev16, state["e"], b16, packer, toks, groups)
    T._float32(monkeypatch)
    ref = bicl_reader.predict(dict(spec, ckpt=str(out)), texts, groups, lambda *a: None)
    assert np.abs(plain - ref["plain"]).max() < 5e-4 and np.abs(cent - ref["cent"])[multi].max() < 5e-4
    assert np.abs(half - plain).max() < 0.5 and np.mean(half.argmax(1) == plain.argmax(1)) > 0.85
