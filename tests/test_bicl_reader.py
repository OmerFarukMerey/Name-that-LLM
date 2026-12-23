"""The Bi-Cluster reader module (kaggle/bicluster/bicl_reader.py) on a tiny random model, on the CPU.

Checks the parts that do not need the real checkpoints: packing equals reading cluster by cluster, a preloaded base gives
the same result as loading inside predict(), the attention-override check fires when a model attends another way, and
window masks on sliding layers are a no-op when the window covers the cluster.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
st = pytest.importorskip("safetensors.torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle" / "bicluster"))
import bicl_reader  # noqa: E402

LABELS = [f"m{i:02d}" for i in range(18)]
D, NL, READ = 32, 4, [1, 2, 4]


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import MistralConfig, MistralModel, PreTrainedTokenizerFast

    root = tmp_path_factory.mktemp("bicl")
    torch.manual_seed(0)
    vocab = {w: i for i, w in enumerate(["<unk>", "<eos>"] + [f"w{i}" for i in range(60)])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    base = root / "base"
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", eos_token="<eos>").save_pretrained(base)
    cfg = MistralConfig(vocab_size=len(vocab), hidden_size=D, intermediate_size=64, num_hidden_layers=NL,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=512)
    MistralModel(cfg).save_pretrained(base)
    ck = root / "ckpt"
    (ck / "adapter").mkdir(parents=True)
    meta = dict(labels=LABELS, cfg=dict(layers=READ, max_pass_len=12, header_ids=[2, 3, 4], block_scale=0.25, r=2, alpha=4,
                                        open_ids_list=[[5, 6 + j] for j in range(8)], close_ids=[10, 1], bessel_center=True))
    (ck / "meta.json").write_text(json.dumps(meta))
    heads = {}
    for i in range(len(READ)):
        for kind in ("eos", "mean"):
            heads[f"{kind}_norms.{i}.weight"] = torch.rand(D) + 0.5
            heads[f"{kind}_norms.{i}.bias"] = torch.randn(D) * 0.1
    for h in ("plain", "centered"):
        heads[f"{h}.weight"] = torch.randn(18, 2 * len(READ) * D) * 0.2
        heads[f"{h}.bias"] = torch.randn(18) * 0.1
    st.save_file(heads, str(ck / "heads.safetensors"))
    lora = {}
    for i in range(NL):
        lora[f"base_model.model.layers.{i}.self_attn.q_proj.lora_A.weight"] = torch.randn(2, D) * 0.3
        lora[f"base_model.model.layers.{i}.self_attn.q_proj.lora_B.weight"] = torch.randn(D, 2) * 0.3
    st.save_file(lora, str(ck / "adapter" / "adapter_model.safetensors"))
    rng = np.random.default_rng(0)
    texts = [" ".join(f"w{rng.integers(60)}" for _ in range(rng.integers(3, 16))) for _ in range(23)]
    groups = np.array([0] * 4 + [1] * 3 + [2] * 6 + [3] * 1 + [4] * 2 + [5] * 7)
    spec = dict(name="tiny", path=str(base), ckpt=str(ck), labels=LABELS, workers=1)
    return spec, texts, groups


def _float32(monkeypatch):
    """The CPU has no half-precision kernels for everything a decoder uses: load the tiny model in float32."""
    from transformers import AutoModel

    monkeypatch.setattr(bicl_reader, "load_model", lambda path, log=print: AutoModel.from_pretrained(path).eval())


def test_packs_equal_single_clusters(setup, monkeypatch):
    spec, texts, groups = setup
    _float32(monkeypatch)
    quiet = lambda *a: None
    packed = bicl_reader.predict(dict(spec, pack_tokens=1280), texts, groups, quiet)
    single = bicl_reader.predict(dict(spec, pack_tokens=1), texts, groups, quiet)
    assert np.abs(packed["plain"] - single["plain"]).max() < 1e-4
    assert np.abs(packed["cent"] - single["cent"]).max() < 1e-4
    assert packed["multi"].sum() == 22 and np.allclose(np.exp(packed["plain"]).sum(1), 1, atol=1e-5)
    assert torch.nn.functional.scaled_dot_product_attention is bicl_reader._ORIG_SDPA      # the override is taken off again


def test_preloaded_base_and_window(setup, monkeypatch):
    spec, texts, groups = setup
    _float32(monkeypatch)
    from transformers import AutoModel

    quiet = lambda *a: None
    ref = bicl_reader.predict(spec, texts, groups, quiet)
    model = AutoModel.from_pretrained(spec["path"]).eval()
    ck = Path(spec["ckpt"])
    cfg = json.loads((ck / "meta.json").read_text())["cfg"]
    assert bicl_reader.merge_lora(model, str(ck / "adapter" / "adapter_model.safetensors"), cfg["alpha"] / cfg["r"]) == NL
    pre = bicl_reader.predict(spec, texts, groups, quiet, model=model)
    assert np.abs(pre["plain"] - ref["plain"]).max() < 1e-5
    # windows on the "sliding" layers: no change when the window covers every cluster, a change when it does not
    model.config.layer_types = ["sliding_attention", "full_attention"] * (NL // 2)
    wide = bicl_reader.predict(dict(spec, window=4096), texts, groups, quiet, model=model)
    narrow = bicl_reader.predict(dict(spec, window=3), texts, groups, quiet, model=model)
    assert np.abs(wide["plain"] - ref["plain"]).max() < 1e-5
    assert np.abs(narrow["plain"] - ref["plain"]).max() > 1e-3


def test_override_check_fires(setup, monkeypatch):
    spec, texts, groups = setup
    from transformers import AutoModel

    # eager attention never calls scaled_dot_product_attention: the reader must refuse instead of reading causally
    monkeypatch.setattr(bicl_reader, "load_model",
                        lambda path, log=print: AutoModel.from_pretrained(path, attn_implementation="eager").eval())
    with pytest.raises(RuntimeError, match="attention override"):
        bicl_reader.predict(spec, texts, groups, lambda *a: None)
    assert torch.nn.functional.scaled_dot_product_attention is bicl_reader._ORIG_SDPA
