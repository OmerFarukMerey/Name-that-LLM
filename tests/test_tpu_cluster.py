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
    """The tiny checkpoint of test_bicl_reader with a LoRA on every projection."""
    from transformers import AutoModel, AutoTokenizer

    spec, texts, groups = T._make(root, kind)
    model = AutoModel.from_pretrained(spec["path"])
    mods, sd = dict(model.named_modules()), {}
    for i in range(T.NL):
        for m in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj") if kind == "phi3" else C.HF.values():
            w = mods[f"layers.{i}.{m}"].weight
            sd[f"base_model.model.layers.{i}.{m}.lora_A.weight"] = torch.randn(2, w.shape[1]) * 0.3
            sd[f"base_model.model.layers.{i}.{m}.lora_B.weight"] = torch.randn(w.shape[0], 2) * 0.3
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


@pytest.mark.parametrize("kind", ["mistral", "qwen3", "phi3", "olmo3", "olmo3-yarn"])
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
            assert np.abs(plain - ref["plain"]).max() < 4e-4, kind
            assert np.abs(cent - ref["cent"])[multi].max() < 4e-4, kind
        if kind == "olmo3-yarn":                                 # the rescaled rotary frequencies matter
            arch.scaled = None
            _, ev = C.make_steps(arch, mesh, cfg["alpha"] / cfg["r"], cfg["block_scale"], True, hp, jnp.float32)
            assert np.abs(C.predict(ev, train, base, C.Packer(cfg, 2, 96, 16), toks, groups)[0] - ref["plain"]).max() > 0.02
        # the checkpoint survives a round trip, module by module
        C.export(train, arch, meta, str(tmp_path / "copy"))
    a, b = (st.load_file(str(Path(d) / "adapter" / "adapter_model.safetensors")) for d in (spec["ckpt"], tmp_path / "copy"))
    assert a.keys() == b.keys() and all(torch.equal(a[k].float(), b[k].float()) for k in a)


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
                once = [i for g in rows if len(set(y[g])) == len(g) for i in g]
                assert all(flat.count(i) == 1 for i in once)   # one answer per model: one pass covers every passage once
                assert n <= len(flat) <= 1.3 * n and len(set(flat)) > 0.75 * n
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


def test_distinct_authors_inside_a_prompt():
    """`distinct`: no cluster holds two answers of one model to one prompt, every passage is read once, and a member from a
    near-twin prompt may be by anyone, the other members' authors included."""
    packer = C.Packer(dict(header_ids=[1], open_ids_list=[[2]] * 6, close_ids=[3], eos_id=4, layers=[1]), 2, 96, 16)
    model = np.concatenate([np.tile(np.repeat(np.arange(6), 3), 300), np.tile(np.arange(8), 300)])
    rows = [np.arange(i * 18, i * 18 + 18) for i in range(300)] + [np.arange(5400 + i * 8, 5408 + i * 8) for i in range(300)]
    prompt = np.concatenate([np.full(len(g), k) for k, g in enumerate(rows)])
    n_tok = [4] * len(model)
    cl = C.training_clusters(np.random.default_rng(0), rows, model, n_tok, packer, impostor=0.0, distinct=True)
    assert sorted(i for c in cl for i in c) == list(range(len(model)))
    assert all(len({int(model[i]) for i in c}) == len(c) and len({int(prompt[i]) for i in c}) == 1 for c in cl)
    assert np.mean([len(c) >= 2 for c in cl]) > 0.6
    near = [[rows[(k + 1) % 600]] for k in range(600)]
    tw = C.training_clusters(np.random.default_rng(1), rows, model, n_tok, packer, impostor=0.0, near=near, near_p=1.0, distinct=True)
    inside, across = [], []
    for c in tw:
        for x, a in enumerate(c):
            for b in c[x + 1:]:
                (inside if prompt[a] == prompt[b] else across).append(model[a] == model[b])
    assert len(across) > 2000 and abs(np.mean(across) - 1 / 7) < 0.04      # independent authors: about one in seven of these pairs is a repeat
    assert not any(inside)


def test_independent_authors(tmp_path):
    """Clusters repeat an author as often as independent draws would, and where a prompt has one answer per model the other
    members' authors leave the loss: the logits of an excluded class get no gradient."""
    spec, texts, groups, meta, toks = _make(tmp_path, "mistral")
    cfg = meta["cfg"]
    packer = C.Packer(cfg, 2, 96, 16)
    rng = np.random.default_rng(0)
    # 300 prompts with three answers of each of six models, 300 with one answer of each of eight
    model = np.concatenate([np.tile(np.repeat(np.arange(6), 3), 300), np.tile(np.arange(8), 300)])
    rows = [np.arange(i * 18, i * 18 + 18) for i in range(300)] + [np.arange(5400 + i * 8, 5408 + i * 8) for i in range(300)]
    prompt = np.concatenate([np.full(len(g), k) for k, g in enumerate(rows)])
    copies = np.array([(model[rows[prompt[i]]] == model[i]).sum() for i in range(len(model))])
    n_tok = [4] * len(model)
    cl = C.training_clusters(rng, rows, model, n_tok, packer, impostor=0.0)
    pairs = lambda sel: [(model[a], model[b]) for c in cl if sel(c[0]) for x, a in enumerate(c) for b in c[x + 1:]]
    many, one = pairs(lambda i: i < 5400), pairs(lambda i: i >= 5400)
    assert abs(np.mean([a == b for a, b in many]) - 1 / 6) < 0.02 and not any(a == b for a, b in one)
    assert all(len(set(c)) == len(c) and len({prompt[i] for i in c}) == 1 for c in cl)
    for c in cl:
        no = C.excluded(c, model, prompt, copies)
        assert not no[np.arange(len(c)), model[c]].any()       # never the passage's own class
        if c[0] >= 5400:
            assert (no.sum(1) == len(c) - 1).all()
        elif len(c) <= 3:
            assert not no.any()                                # a further answer of every author was left
    assert not C.excluded([0, 5400], model, prompt, copies).any()     # a passage of another prompt excludes nothing
    # near-twin prompts: part of a cluster comes from one of the given neighbours, single passages get such a mate
    near = [[rows[(k + 1) % 600]] if k % 2 else [] for k in range(600)]
    tw = C.training_clusters(np.random.default_rng(1), rows, model, n_tok, packer, impostor=0.0, near=near, near_p=1.0)
    for c in tw:
        homes = {int(prompt[i]) for i in c}
        assert len(set(c)) == len(c) and packer.cost(n_tok, c) <= packer.L and len(homes) <= 2
        if len(homes) == 2:
            a, b = sorted(homes)
            assert (b == a + 1 and a % 2) or (a == 0 and b == 599)
    mixed = np.mean([len({int(prompt[i]) for i in c}) == 2 for c in tw])
    assert 0.4 < mixed < 0.6                                     # every cluster of the odd prompts
    # the loss: an excluded class is out of the softmax and gets no gradient
    mesh, arch, base, train = _jax(spec, meta)
    hp = dict(dropout=0.0, smoothing=0.05, center_w=0.0, wd=0.0, clip=1e9)
    y, prompt2, copies2 = np.array([3, 7]), np.zeros(2, int), np.ones(2, int)
    with jax.set_mesh(mesh):
        tr, ev = C.make_steps(arch, mesh, cfg["alpha"] / cfg["r"], cfg["block_scale"], True, hp, jnp.float32)
        b, _ = packer.build([[[0, 1]]], toks, y, np.ones(2, np.float32), lambda c: C.excluded(c, y, prompt2, copies2))
        assert b["no"][0].nonzero()[0].tolist() == [7] and b["no"][1].nonzero()[0].tolist() == [3]
        lp = np.asarray(ev(train, base, b)[0])[:2]
        want = 0.0
        for i in range(2):
            keep = ~b["no"][i]
            l = lp[i][keep] - np.logaddexp.reduce(lp[i][keep])
            want -= (0.95 * l[np.flatnonzero(keep).tolist().index(y[i])] + 0.05 * l.mean()) / 2
        before = np.asarray(train["heads"]["pb"]).copy()
        state, aux = tr(C.init_state(train), base, b, jax.random.PRNGKey(0), 0.0, 1.0, 0.0)
        assert abs(float(aux["loss"]) - want) < 1e-4
        # classes 3 and 7 are excluded for one member each, every other class for none: all biases move but by one step of
        # Adam's size; a class excluded for both members would stay
        b["no"][:2, 5] = True
        state, _ = tr(C.init_state(C.load_trainable(spec["ckpt"], arch, mesh)), base, b, jax.random.PRNGKey(0), 0.0, 1.0, 0.0)
        moved = np.abs(np.asarray(state["p"]["heads"]["pb"]) - before) > 1e-3
        assert not moved[5] and moved[[i for i in range(18) if i != 5]].all()
