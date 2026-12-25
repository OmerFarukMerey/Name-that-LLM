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
            if kind == "gemma4" and f"layers.{i}.{m}" not in mods:
                continue                                            # a global layer has no v_proj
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


GEMMA = pytest.param("gemma4", marks=pytest.mark.skipif(not __import__("importlib").util.find_spec("transformers.models.gemma4"), reason="transformers 5"))


@pytest.mark.parametrize("kind", ["mistral", "qwen3", "phi3", "olmo3", "olmo3-yarn", GEMMA])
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


@pytest.mark.parametrize("kind", ["mistral", "phi3"])
def test_labelled_answers_in_a_cluster(tmp_path, monkeypatch, kind):
    """exp141: answers with a visible author: the trainer and bicl_reader.py read the same, the tag changes the others' reading, nothing is
    learned from the tagged answer itself, and without labelled answers a batch is what it was."""
    spec, texts, groups, meta, toks = _make(tmp_path, kind)
    cfg = meta["cfg"]
    plain_packer = C.Packer(cfg, 2, 192, 24)
    cfg["label_ids"] = [[20 + c, 40 - c] for c in range(18)]
    json.dump(meta, open(os.path.join(spec["ckpt"], "meta.json"), "w"))
    packer = C.Packer(cfg, 2, 192, 24)
    assert packer.tag == 2 and packer.cost([5] * 9, [0, ~1]) == packer.cost([5] * 9, [0, 1]) + 2
    size = {g: int((groups == g).sum()) for g in np.unique(groups)}               # a cluster holds eight answers at most
    keep = np.array([size[g] <= 6 for g in groups])
    texts, toks, groups = [t for t, k in zip(texts, keep) if k], [t for t, k in zip(toks, keep) if k], groups[keep]
    n, some = len(toks), [[0, 1], [2]]
    for a, b in zip(plain_packer.build([some], toks)[0].values(), packer.build([some], toks)[0].values()):
        assert np.array_equal(a, b)
    # every group gets one or two answers of other groups with their author shown
    order = np.argsort(groups, kind="stable")
    names = np.unique(groups)
    refs, known = {}, {}
    for k, g in enumerate(names):
        other = [int(i) for i in order if groups[i] != g][k : k + 1 + k % 2]
        refs[g] = other
    clusters, more_text, more_group, more_known = [], [], [], []
    y = np.zeros(n, np.int64)
    for g in names:
        clusters.append([int(i) for i in np.flatnonzero(groups == g)] + [~i for i in refs[g]])
        for i in refs[g]:
            more_text.append(texts[i]), more_group.append(g), more_known.append((i * 5 + 3) % 18)
            known[i] = (i * 5 + 3) % 18
    for i, c in known.items():
        y[i] = c
    T._float32(monkeypatch)
    lab = list(spec["labels"])
    number = [lab.index(meta["labels"][c]) for c in more_known]                # bicl_reader takes the classes in the spec's order
    ref = bicl_reader.predict(dict(spec, max_k=8), texts + more_text, np.concatenate([groups, more_group]), lambda *a: None, known=[-1] * n + number)
    bare = bicl_reader.predict(dict(spec, max_k=8), texts + more_text, np.concatenate([groups, more_group]), lambda *a: None)
    mesh, arch, base, train = _jax(spec, meta)
    hp = dict(dropout=0.0, smoothing=0.05, center_w=0.5, wd=0.0, clip=1.0)
    out, seen = np.zeros((n, 18)), np.zeros(n, bool)
    with jax.set_mesh(mesh):
        tr, ev = C.make_steps(arch, mesh, cfg["alpha"] / cfg["r"], cfg["block_scale"], True, hp, jnp.float32)
        for rows in packer.batches(clusters, [len(t) for t in toks]):
            b, which = packer.build(rows, toks, known=y)
            assert (b["w"][: len(which)] == (which >= 0)).all()
            lp = np.asarray(ev(train, base, b)[0])[: len(which)]
            out[which[which >= 0]], seen[which[which >= 0]] = lp[which >= 0], True
            # the label of a tagged answer carries no loss
            y1, y2 = y.copy(), y.copy()
            for i in known:
                y2[i] = (y1[i] + 1) % 18
            b1, b2 = (dict(packer.build(rows, toks, v, None, known=y)[0]) for v in (y1, y2))
            tagged = set(known) - {int(i) for i in which if i >= 0}
            if tagged == set(known):
                assert np.isclose(float(tr(C.init_state(train), base, b1, jax.random.PRNGKey(0), 0.0, 0.0, 1.0)[1]["loss"]),
                                  float(tr(C.init_state(train), base, b2, jax.random.PRNGKey(0), 0.0, 0.0, 1.0)[1]["loss"]))
    assert seen.all() and np.abs(out - ref["plain"][:n]).max() < 4e-4, kind
    assert np.abs(ref["plain"][:n] - bare["plain"][:n]).max() > 1e-3                # the tag is seen


def test_predict_shown_looks_up_the_family():
    """The labelled answers a passage gets are by the models of the family it was read as, the closest prompt first, within the limits."""
    cfg = dict(header_ids=[1], open_ids_list=[[2]] * 8, close_ids=[3], eos_id=4, layers=[1], label_ids=[[5]] * 18)
    packer = C.Packer(cfg, 2, 96, 16)
    toks, ref_toks = [[7] * 5 for _ in range(4)], [[8] * 5 for _ in range(12)]
    ref_y, family = np.arange(12) % 6, np.array([0, 0, 0, 1, 1, 1] + [2] * 12)
    refs = [[(k // 6, k) for k in range(12)], [], [(0, 3), (0, 4)], [(0, 0)]]
    got = []

    def ev(train, base, b):
        return np.zeros((16, 18)), None

    keep, build = packer.build, []
    packer.build = lambda rows, *a, **k: (build.append(rows), keep(rows, *a, **k))[1]
    out, has = C.predict_shown(ev, None, None, packer, toks, np.array([0, 0, 1, 2]), refs, ref_toks, ref_y, np.array([1, 0, 4, 5]), family, most=4)
    got = [c for rows in build for r in rows for c in r]
    assert has.tolist() == [True, True, True, False]                                # the last one's only reference is of another family
    a = next(c for c in got if 0 in c)
    assert a[:2] == [0, 1] and [ref_y[~i - 4] for i in a[2:]] == [0, 1, 2, 0]           # prompt 0's three siblings, then prompt 1's


def test_second_reading_on_the_t4_equals_the_trainer(tmp_path, monkeypatch):
    """bicl_reader.predict(refs=...) reads what tpu_cluster.predict_shown reads; the two readings are weighted; without references, or with
    a checkpoint that knows no tags, nothing changes."""
    spec, texts, groups, meta, toks = _make(tmp_path, "mistral")
    cfg, n = meta["cfg"], len(texts)
    T._float32(monkeypatch)
    quiet = lambda *a: None
    first = bicl_reader.predict(spec, texts, groups, quiet)
    rng = np.random.default_rng(3)
    ref_text = [" ".join(f"w{i}" for i in rng.integers(0, 60, rng.integers(4, 12))) for _ in range(40)]
    ref_y, guess = rng.integers(0, 6, 40), rng.integers(0, 6, n)
    lists = [[(int(k // 5), int(r)) for k, r in enumerate(rng.permutation(40)[:15])] if groups[i] % 3 else [] for i in range(n)]
    refs = dict(lists=lists, text=ref_text, label=[meta["labels"][c] for c in ref_y], guess=[meta["labels"][c] for c in guess])
    same = bicl_reader.predict(spec, texts, groups, quiet, refs=refs)                # the published checkpoint has no tags
    assert np.array_equal(first["plain"], same["plain"]) and np.array_equal(first["cent"], same["cent"])
    cfg["label_ids"] = [[20 + c, 40 - c] for c in range(18)]
    json.dump(meta, open(os.path.join(spec["ckpt"], "meta.json"), "w"))
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(spec["path"])
    ref_toks = [tok(t, add_special_tokens=False).input_ids[: cfg["max_pass_len"]] for t in ref_text]
    mesh, arch, base, train = _jax(spec, meta)
    with jax.set_mesh(mesh):
        _, ev = C.make_steps(arch, mesh, cfg["alpha"] / cfg["r"], cfg["block_scale"], True, dict(dropout=0.0, smoothing=0.05, center_w=0.5, wd=0.0, clip=1.0), jnp.float32)
        want, has = C.predict_shown(ev, train, base, C.Packer(cfg, 2, 160, 24), toks, groups, lists, ref_toks, ref_y, guess, np.arange(18), most=4)
    assert 0.4 < has.mean() < 1
    only = bicl_reader.predict(dict(spec, shown_only=True, shown_tokens=160), texts, groups, quiet, refs=refs)
    assert np.abs(only["plain"] - want)[has].max() < 4e-4 and only["multi"][has].all() and len(only["plain"]) == n
    by = np.unique([f"{g}|{l}" for g, l in zip(groups, refs["guess"])], return_inverse=True)[1]                   # one vendor per cluster
    with jax.set_mesh(mesh):
        want2, has2 = C.predict_shown(ev, train, base, C.Packer(cfg, 2, 160, 24), toks, by, lists, ref_toks, ref_y, guess, np.arange(18), most=4)
    split = bicl_reader.predict(dict(spec, shown_only=True, shown_tokens=160, by_family=True), texts, groups, quiet, refs=refs)
    assert has2.sum() > 3 and np.abs(split["plain"] - want2)[has2].max() < 4e-4
    alone = np.array([(groups == g).sum() for g in groups]) == 1
    assert np.abs(only["plain"] - first["plain"])[~has & alone].max(initial=0) < 4e-4                     # untouched passages
    half = bicl_reader.predict(dict(spec, shown_w=0.4, shown_tokens=160), texts, groups, quiet, refs=refs)
    mix = 0.6 * first["plain"] + 0.4 * want
    mix = mix - np.log(np.exp(mix).sum(1, keepdims=True))
    assert np.abs(half["plain"] - mix)[has].max() < 6e-4 and np.abs(half["plain"] - first["plain"])[~has].max() < 4e-4


def test_panel_loss(tmp_path):
    """exp147: a share of the loss runs over the models that answered the passage's prompt. At 0 it is the plain loss, at 1 the one with
    the mask, in between their mix; nothing is learned about the models that are shut out when only the panel counts."""
    spec, texts, groups, meta, toks = _make(tmp_path, "mistral")
    cfg = meta["cfg"]
    mesh, arch, base, train = _jax(spec, meta)
    packer, rng = C.Packer(cfg, 2, 96, 16), np.random.default_rng(0)
    y = rng.integers(4, 17, len(toks))                                        # nobody here is by the models 0 to 3 and 17
    there = rng.random((len(toks), 18)) < 0.4
    there[:, [0, 1, 2, 3, 17]] = False
    there[np.arange(len(toks)), y] = True
    rows = next(packer.batches([[0, 1, 2], [3, 4], [5]], [len(t) for t in toks]))
    b, which = packer.build(rows, toks, y, None, lambda c: ~there[[i if i >= 0 else ~i for i in c]])
    assert (b["no"][: len(which)] == ~there[which]).all() and not b["no"][len(which):].any()
    free = dict(b, no=np.zeros_like(b["no"]))
    hp = dict(dropout=0.0, smoothing=0.05, center_w=0.5, wd=0.0, clip=1e9)
    loss, heads = {}, {}
    with jax.set_mesh(mesh):
        for name, h, batch in (("plain", hp, free), ("mask", hp, b), ("0", dict(hp, panel=0.0), b), ("1", dict(hp, panel=1.0), b), ("0.5", dict(hp, panel=0.5), b)):
            step, _ = C.make_steps(arch, mesh, cfg["alpha"] / cfg["r"], cfg["block_scale"], True, h, jnp.float32)
            state, aux = step(C.init_state(jax.tree.map(lambda x: x + 0.0, train)), base, batch, jax.random.PRNGKey(0), 0.0, 1.0, 1.0)
            loss[name], heads[name] = float(aux["loss"]), np.asarray(state["m"]["heads"]["pb"])
    assert np.isclose(loss["0"], loss["plain"], atol=1e-5) and np.isclose(loss["1"], loss["mask"], atol=1e-5)
    assert np.isclose(loss["0.5"], (loss["plain"] + loss["mask"]) / 2, atol=1e-5) and abs(loss["plain"] - loss["mask"]) > 0.1
    never = ~there[which].any(0)                                              # a model that is in no panel of the batch
    assert never.any() and np.abs(heads["1"][never]).max() < 1e-9 and np.abs(heads["plain"][never]).min() > 1e-6
