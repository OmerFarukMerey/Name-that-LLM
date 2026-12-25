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


def test_labelled_twins_in_front(tmp_path):
    """exp135: ~i is passage i with its author shown. The sequence, its judged positions and weights; predictions with labelled twins
    against transformers' own model on the same tokens."""
    model, base, ck, sd, order, toks, groups = _make(tmp_path)
    mesh, arch = C.devices_mesh(), H.Arch(str(base))
    names, unknown = list(range(60, 78)), 80
    meta = H.make_meta(str(ck), SEP, names=names, unknown=unknown)
    P, n_tok, y = H.Packer(meta["cfg"], 2, 256, 24), [len(t) for t in toks], np.arange(23) % 18
    b, which = P.build([[[~3, ~7, 1, 2]]], toks, y, np.ones(23, np.float32))
    want, ends = [], []
    for i, after in ((3, names[3]), (7, names[7]), (1, unknown), (2, None)):
        want += toks[i]
        ends.append(len(want) - 1)
        want += [after, SEP] if after is not None else []
    assert b["ids"][0, :len(want)].tolist() == want and which.tolist() == [~3, ~7, 1, 2] and P.cost(n_tok, [~3, ~7, 1, 2]) == len(want) + 2
    assert b["eos"][:4].tolist() == ends and b["w"][:4].tolist() == [0.5, 0.5, 1.0, 1.0] and b["y"][:4].tolist() == [3, 7, 1, 2]
    # prediction: passages 0-5 (groups 0, 1, 2), references 10-19; siblings of the guessed family only, one per prompt and class, closest prompt last
    family, guess = np.arange(18) // 6, np.array([10, 2, 3, 12, 13, 0])
    lists = [[(0, 0), (0, 1), (1, 2)], [(0, 1)], [], [(0, 3), (0, 4), (1, 5)], [(1, 9)], []]
    ref_y = y[10:20]                                          # classes 10-17, 0, 1 -> families 1 1 2 2 2 2 2 2 0 0
    B, tr = H.load_base(C.Shards(str(base)), arch, mesh, jnp.float32), H.load_trainable(str(ck), arch, mesh)
    with jax.set_mesh(mesh):
        _, ev = H.make_steps(arch, mesh, ALPHA / R, 1.0, False, dict(dropout=0.0, smoothing=0.05, wd=0.0, clip=1.0), jnp.float32)
        out, has = H.predict_shown(ev, tr, B, P, toks[:6], groups[:6], lists, toks[10:20], ref_y, guess, family, max_k=4, most=2)
    assert has.tolist() == [True] * 5 + [False] and not out[5].any()
    seqs = []
    for front, back in (([11, 10], [0, 1, 2]), ([14, 13], [3, 4])):      # group 0 guesses families 1 and 0: references 0, 1 (family 1); group 1: 3, 4 (family 2)
        ids, e = [], []
        for i in front:
            ids += toks[i] + [names[y[i]], SEP]
        for m, i in enumerate(back):
            ids += toks[i]
            e.append((i, len(ids) - 1))
            ids += [unknown, SEP] if m < len(back) - 1 else []
        seqs.append((ids, e))
    ref = _reference(model, sd, order, seqs)
    _close(out[:5], np.stack([ref[i] for i in range(5)]))


def test_show_twins_takes_the_right_passages():
    cfg = dict(sep_id=5, names=list(range(60, 78)), unknown=80)
    P, rng = H.Packer(cfg, 2, 512, 48), np.random.default_rng(0)
    rows = [np.arange(g * 12, g * 12 + 12) for g in range(200)]            # 200 prompts x 12 models, two sources
    model, prompt = np.tile(np.arange(12), 200), np.repeat(np.arange(200), 12)
    source, family, n_tok = (np.arange(2400) // 7) % 2, np.arange(18) // 4, [30] * 2400
    near = [[(g + 1) % 200, (g + 2) % 200] if g % 4 else [] for g in range(200)]
    cl = C.training_clusters(rng, rows, model, n_tok, P, impostor=0.0, distinct=True)
    home = [int(prompt[c[0]]) for c in cl]
    out = H.show_twins(rng, cl, home, near, rows, model, family, source, n_tok, P, 0.6)
    siblings, foreign, shown = [], [], 0
    for c, g, o in zip(cl, home, out):
        front = [~i for i in o if i < 0]
        assert [i for i in o if i >= 0] == c and o[len(front):] == c and P.cost(n_tok, o) <= P.L and len(front) <= 7
        shown += bool(front)
        assert not front or near[g]
        at = [int(prompt[i]) for i in front]
        assert set(at) <= set(near[g]) and len({(p, int(model[i])) for p, i in zip(at, front)}) == len(front)
        assert at == sorted(at, key=lambda p: -near[g].index(p))            # the closest prompt stands next to the passages
        siblings += [family[model[i]] in {family[model[j]] for j in c} for i in front]
        foreign += [source[i] != source[c[0]] for i in front]
    assert 0.35 < shown / len(cl) < 0.55 and np.mean(siblings) > 0.6 and np.mean(foreign) > 0.6


def test_the_t4_reader_reads_what_the_trainer_read(tmp_path, monkeypatch):
    """r27_context.py (torch, padded batches, both orders) against tpu_hybrid.predict, with transformers' model in fp32 as the base."""
    import types

    stage = types.ModuleType("r27_stage")                     # the public line's module; only its adapter hooks matter here

    def attach_adapter(model, folder, labels):
        cfg, sd_ = json.load(open(folder / "adapter_config.json")), st.load_file(str(folder / "adapter_model.safetensors"))
        assert cfg["labels"] == labels
        n = 0
        for k, A in sd_.items():
            if ".lora_A." in k:
                m, B_ = model.get_submodule(k.removesuffix(".lora_A.weight").replace("base_model.model.", "", 1)), sd_[k.replace("lora_A", "lora_B")]
                m.register_forward_hook(lambda m, a, out, A=A, B_=B_, s=cfg["lora_alpha"] / cfg["r"]: out + s * (a[0] @ A.T) @ B_.T)
                n += 1
        return sd_["base_model.model.score.weight"], n

    stage.attach_adapter = attach_adapter
    monkeypatch.setitem(sys.modules, "r27_stage", stage)
    sys.modules.pop("r27_context", None)
    import r27_context as X

    model, base, ck, sd, order, toks, groups = _make(tmp_path)
    mesh, arch, meta = C.devices_mesh(), H.Arch(str(base)), H.make_meta(str(ck), SEP)
    B, tr = H.load_base(C.Shards(str(base)), arch, mesh, jnp.float32), H.load_trainable(str(ck), arch, mesh)
    with jax.set_mesh(mesh):
        _, ev = H.make_steps(arch, mesh, ALPHA / R, 1.0, False, dict(dropout=0.0, smoothing=0.05, wd=0.0, clip=1.0), jnp.float32)
        want, _, multi = H.predict(ev, tr, B, H.Packer(meta["cfg"], 2, 256, 24), toks, groups)
        H.export(tr, arch, meta, str(tmp_path / "ours"))
    whole = types.SimpleNamespace(model=types.SimpleNamespace(language_model=model))
    whole.get_submodule = lambda n: model.get_submodule(n.removeprefix("model.language_model."))
    have = json.load(open(tmp_path / "ours" / "adapter_config.json"))["labels"]
    head, n = X.R.attach_adapter(whole, tmp_path / "ours", have)
    assert n == sum(isinstance(m, torch.nn.Linear) for m in model.modules())

    class Tok:
        pad_token_id, eos_token_id = 0, 0

        def __call__(self, texts, **kw):
            return {"input_ids": [toks[int(t)] for t in texts]}

    spec = dict(ckpt=str(tmp_path / "ours"), max_k=6, max_cluster_tokens=248, temp=1.0)
    out = X.predict(whole, Tok(), head, [have.index(l) for l in LABELS], spec, [str(i) for i in range(len(toks))], groups, log=lambda *a: None)
    _close(out["plain"], want)
    assert out["multi"].tolist() == multi.tolist()
    # exp135: an adapter with author markers, read without and with labelled twins in front
    names, unknown = list(range(60, 78)), 80
    meta = H.make_meta(str(ck), SEP, names=names, unknown=unknown)
    P, rng = H.Packer(meta["cfg"], 2, 256, 24), np.random.default_rng(4)
    ref_y, guess = rng.integers(0, 18, 12), rng.integers(0, 18, len(toks))
    lists = [sorted({(int(rng.integers(0, 3)), int(r)) for r in rng.choice(12, 5, replace=False)}) if i % 4 else [] for i in range(len(toks))]
    lists = [v + [(3, int(r)) for r in np.flatnonzero(ref_y == guess[i])[:1]] for i, v in enumerate(lists)]
    with jax.set_mesh(mesh):
        want, _, _ = H.predict(ev, tr, B, P, toks, groups)
        shown, has = H.predict_shown(ev, tr, B, P, toks, groups, lists, toks[5:17], ref_y, guess, np.arange(18), max_k=4, most=3)
        H.export(tr, arch, meta, str(tmp_path / "named"))
    assert 5 < has.sum() < len(toks)
    spec = dict(ckpt=str(tmp_path / "named"), max_k=6, max_cluster_tokens=248, temp=1.0, most=3, length=256, shown_w=0.6)
    refs = dict(lists=lists, text=[str(i) for i in range(5, 17)], label=[LABELS[c] for c in ref_y], guess=[LABELS[c] for c in guess])
    read = lambda sp, r: X.predict(whole, Tok(), head, [have.index(l) for l in LABELS], sp, [str(i) for i in range(len(toks))], groups, log=lambda *a: None, refs=r)
    # by_family: a sequence holds only passages of a prompt group that go by one vendor
    by = np.unique([f"{g}|{X.FAMILY(l)}" for g, l in zip(groups, refs["guess"])], return_inverse=True)[1]
    with jax.set_mesh(mesh):
        shown2, has2 = H.predict_shown(ev, tr, B, P, toks, by, lists, toks[5:17], ref_y, guess, np.arange(18), max_k=4, most=3)
    out = read(dict(spec, by_family=True), refs)
    assert np.array_equal(out["has"], has2) and has2.sum() >= 3
    _close(out["shown"][has2], shown2[has2])
    out = read(spec, refs)
    _close(out["without"], want)
    assert out["has"].tolist() == has.tolist() and not out["shown"][~has].any()
    _close(out["shown"][has], shown[has])
    _close(out["plain"][~has], want[~has])
    mix = 0.4 * out["without"] + 0.6 * out["shown"]
    assert np.abs(out["plain"] - (mix - np.logaddexp.reduce(mix, 1, keepdims=True)))[has].max() < 1e-9
    only = read(dict(spec, shown_only=True), refs)               # passages with twins are not read twice
    _close(only["plain"][has], shown[has])
    _close(only["plain"][~has], want[~has])
    _close(read(spec, None)["plain"], want)
    # two batches at once, as on two GPUs (here the second half of the layers plays the second one): the same scores, no gate left closed
    seqs = X.sequences(X.clusters_of(groups, [len(t) for t in toks], 6, 248, 2), toks, SEP, unknown)
    a, b = (X.read(whole, head, seqs, len(toks), 0, budget=64, batch=2, log=lambda *a: None, cut=c) for c in (None, 4))
    assert np.abs(a[0] - b[0]).max() < 1e-4 and (a[1] == b[1]).all()
    layers = whole.model.language_model.layers
    assert not layers[4]._forward_pre_hooks
    broken = layers[6].register_forward_pre_hook(lambda m, x: 1 / 0)       # an error in either half ends the reading, it does not hang it
    with pytest.raises(RuntimeError, match="division"):
        X.read(whole, head, seqs, len(toks), 0, budget=64, batch=2, log=lambda *a: None, cut=4)
    broken.remove()
