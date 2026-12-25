"""generalsubhra's pair readers (Apache-2.0; name-that-llm-qwen3-14b-pair, on Kaggle as emilianoneosephiroth/ntl-qwen3-14b-pair-adapters).

A passage is read after another answer to the same prompt, by any author: [partner cut to 256 tokens + <|im_start|>] + passage cut to
512 tokens, causal attention, the first layers of the base and its final norm; the mean of the last hidden state over the passage's
tokens goes through a linear head. Without a partner the passage is read alone. The base is loaded once, the folds take turns.

    python pair_reader.py --query q.csv --partners p.npy --base <Qwen3-14B-Base> --folds '["…/fold0", "…/fold1"]' --out pair.npz
"""
import argparse
import json
import os
import time

import numpy as np

CLASSES = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash",
           "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
           "kimi-k3", "qwen3.8-max"]


def load_base(path, layers=28, log=print):
    """The first `layers` layers and the final norm in fp16, half on each GPU (fp32 on the CPU when there is none)."""
    import torch
    from transformers import AutoConfig, AutoModel

    cfg = AutoConfig.from_pretrained(path)
    cfg.num_hidden_layers = layers
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:layers]
    if getattr(cfg, "max_window_layers", None):
        cfg.max_window_layers = min(cfg.max_window_layers, layers)
    n = torch.cuda.device_count()
    if n >= 2:
        dmap = {"embed_tokens": 0, "rotary_emb": 0, "norm": 1}
        dmap.update({f"layers.{i}": int(i >= layers // 2) for i in range(layers)})
    else:
        dmap = {"": 0 if n else "cpu"}
    model = AutoModel.from_pretrained(path, config=cfg, dtype=torch.float16 if n else torch.float32, device_map=dmap, low_cpu_mem_usage=True).eval()
    assert len(model.layers) == layers
    log("pair reader base:", layers, "layers, gpu GiB", [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(n)])
    return model


def attach(model, folder):
    """Run-time LoRA (out + alpha / r * B(A x)) as forward hooks. Returns the head and the hooks' handles."""
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file

    cfg, sd = json.load(open(f"{folder}/adapter_config.json")), load_file(f"{folder}/adapter_model.safetensors")
    scale, handles = cfg["lora_alpha"] / cfg["r"], []
    for k in sorted(k for k in sd if ".lora_A." in k):
        mod = model.get_submodule(k.removeprefix("base_model.model.").split(".lora_A")[0].removeprefix("model."))
        dev, dt = mod.weight.device, mod.weight.dtype
        A, B = sd[k].to(dev, dt), sd[k.replace("lora_A", "lora_B")].to(dev, dt)
        assert A.shape[1] == mod.in_features and B.shape[0] == mod.out_features, k
        handles.append(mod.register_forward_hook(lambda m, args, out, A=A, B=B: out + (F.linear(F.linear(args[0], A), B) * scale).to(out.dtype)))
    head = sd["base_model.model.score.weight"].float()
    assert len(handles) == 7 * len(model.layers) and head.shape == (18, model.config.hidden_size), (len(handles), head.shape)
    return head, handles


def sequences(tok, texts, partners):
    """Token ids and the number of leading tokens that are not the passage's own."""
    sep = tok.convert_tokens_to_ids("<|im_start|>")
    own = tok(list(texts), truncation=True, max_length=512)["input_ids"]
    out = []
    for i, t in enumerate(own):
        p = partners[i]
        pre = tok(str(texts[p]), truncation=True, max_length=256)["input_ids"] + [sep] if p >= 0 else []
        out.append((pre + (t or [tok.eos_token_id]), len(pre)))
    return out


def predict(model, head, seqs, budget=3072):
    """18 logits per sequence; batches of similar length."""
    import torch

    order, out, i = np.argsort([-len(s) for s, _ in seqs], kind="stable"), np.zeros((len(seqs), 18), np.float32), 0
    first = next(model.embed_tokens.parameters()).device
    with torch.inference_mode():
        while i < len(order):
            L = len(seqs[order[i]][0])
            idx = order[i:i + max(1, budget // L)]
            x, keep, own = torch.zeros(len(idx), L, dtype=torch.long), torch.zeros(len(idx), L, dtype=torch.long), torch.zeros(len(idx), L)
            for r, j in enumerate(idx):
                s, n = seqs[j]
                x[r, :len(s)], keep[r, :len(s)], own[r, n:len(s)] = torch.tensor(s), 1, 1.0
            h = model(input_ids=x.to(first), attention_mask=keep.to(first), use_cache=False).last_hidden_state.float()
            w = own.to(h.device)[..., None]
            out[idx] = ((h * w).sum(1) / w.sum(1) @ head.to(h.device).T).cpu().numpy()
            i += len(idx)
    return out


def main():
    import pandas as pd
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    for k in ("query", "partners", "base", "folds", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--rows", default="")
    a = ap.parse_args()
    t0 = time.time()
    q = pd.read_csv(a.query, dtype={"id": str})
    texts, partners = q.text.fillna("").astype(str).tolist(), np.load(a.partners)
    assert len(partners) == len(texts) and all(p != i for i, p in enumerate(partners))
    tok = AutoTokenizer.from_pretrained(a.base)
    seqs = sequences(tok, texts, partners)
    rows = np.load(a.rows) if a.rows else np.arange(len(texts))
    model = load_base(a.base)
    print(f"[{time.time() - t0:.0f}s] pair reader ready, {len(rows)} passages, {int((partners[rows] >= 0).sum())} with a partner", flush=True)
    res = {}
    for folder in json.loads(a.folds):
        t = time.time()
        head, handles = attach(model, folder)
        logits = np.full((len(texts), 18), np.nan, np.float32)
        logits[rows] = predict(model, head, [seqs[i] for i in rows])
        assert np.isfinite(logits[rows]).all(), folder
        for h in handles:
            h.remove()
        res[os.path.basename(folder.rstrip("/"))] = logits
        np.savez(a.out, ids=q.id.values.astype("U"), labels=np.array(CLASSES), rows=rows, partners=partners, seconds=time.time() - t0, **res)
        print(f"[{time.time() - t0:.0f}s] {os.path.basename(folder.rstrip('/'))}: {len(rows)} passages in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
