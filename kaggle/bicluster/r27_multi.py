"""Several LoRA readers on one Qwen3.8-27B NF4 base: the base is loaded once and the adapters take turns.

The forward (chunked gated delta rule, last real token after the final norm, 18-way head) is r27_stage.py's, the module of the
public line; the reading loop is r27_context.py's (two batches at once on the two GPUs, after a check that this changes nothing);
the loop over adapters is new. --rows: read these rows of the query only (the others stay NaN).

    python r27_multi.py --query q.csv --adapters '[["run6a", "/kaggle/input/.../"]]' --out-dir out --reference ... --shard ...
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import r27_context as X
import r27_stage as R


def drop_new_hooks(model, before):
    for m in model.modules():
        for k in [k for k in m._forward_hooks if k not in before[id(m)]]:
            del m._forward_hooks[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--shard", action="append", required=True)
    ap.add_argument("--rows", default="")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--work", default="/kaggle/temp/r27/base")
    ap.add_argument("--wheels-assets", default="")
    a = ap.parse_args()
    if a.wheels_assets:
        target = R.install_wheels(Path(a.wheels_assets), Path("/kaggle/temp/py38"))
        if not os.environ.get("_NTL_R27_REEXEC"):
            env = dict(os.environ, PYTHONPATH=str(target) + ((":" + os.environ["PYTHONPATH"]) if os.environ.get("PYTHONPATH") else ""),
                       _NTL_R27_REEXEC="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
            os.execve(sys.executable, [sys.executable, "-u", os.path.abspath(__file__)] + sys.argv[1:], env)
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    q = pd.read_csv(a.query, dtype={"id": str})
    q["text"] = q["text"].fillna("").astype(str)
    todo = np.load(a.rows) if a.rows else np.arange(len(q))
    reference = Path(a.reference)
    if (reference / "base" / "config.json").is_file():
        reference = reference / "base"
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    shards = R.stage_shards([Path(p) for p in a.shard], work / "staged")
    model = R.load_backbone(R.build_base(work / "qwen38-27b-nf4-text", shards, reference))
    tok = AutoTokenizer.from_pretrained(reference, local_files_only=True)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    R.log(f"27B NF4 ready in {time.time() - t0:.0f} s, {len(todo)} of {len(q)} passages")
    ids = tok(q.text.iloc[todo].tolist(), add_special_tokens=True, truncation=True, max_length=a.max_len)["input_ids"]
    ids = [x or [tok.eos_token_id] for x in ids]
    order = np.argsort([-len(x) for x in ids], kind="stable")
    os.makedirs(a.out_dir, exist_ok=True)
    before = {id(m): set(m._forward_hooks) for m in model.modules()}
    seqs, streams, pad = [(x, [(k, len(x) - 1)]) for k, x in enumerate(ids)], 0, tok.pad_token_id
    for name, folder in json.loads(a.adapters):
        folder = Path(folder)
        if (folder / "adapter" / "adapter_config.json").is_file():
            folder = folder / "adapter"
        labels = json.loads((folder / "adapter_config.json").read_text()).get("labels", R.LABELS_DEFAULT)
        head, n = R.attach_adapter(model, folder, labels)
        assert n > 300 and len(set(labels)) == 18, (n, labels)
        logits, capacity, i, t = np.full((len(q), 18), np.nan, np.float32), a.batch_size, 0, time.time()
        try:
            streams = streams or X.two_at_once(model, head, seqs, len(ids), pad, R.log)
            lp, seen = X.read(model, head, seqs, len(ids), pad, batch=a.batch_size, log=R.log, streams=streams)
            assert (seen == 1).all()
            logits[todo] = lp
            i = len(order)
        except Exception as e:  # noqa: BLE001
            R.log("the old loop reads this adapter:", repr(e)[:300])
        while i < len(order):
            bs = R.packs(len(ids[order[i]]), capacity)
            idx = order[i:i + bs]
            try:
                with torch.inference_mode():
                    batch = tok.pad({"input_ids": [ids[j] for j in idx]}, padding=True, return_tensors="pt")
                    x, mask = batch.input_ids.to("cuda:0"), batch.attention_mask.to("cuda:0")
                    hidden = model.model.language_model(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
                    last = hidden[torch.arange(len(hidden), device=hidden.device), (mask.sum(1) - 1).to(hidden.device)]
                    logits[todo[idx]] = F.linear(last.to(head.device, torch.float32), head).cpu().numpy()
            except torch.cuda.OutOfMemoryError:
                if bs == 1:
                    raise
                torch.cuda.empty_cache()
                capacity = max(1, bs // 2)
                R.log("out of memory, batch size now", capacity)
                continue
            i += len(idx)
        assert np.isfinite(logits[todo]).all(), name
        np.savez(os.path.join(a.out_dir, name + ".npz"), ids=q.id.values.astype("U"), labels=np.array(labels), logits=logits, rows=todo, seconds=time.time() - t)
        R.log(f"{name}: {n} LoRA layers, {len(todo)} passages in {time.time() - t:.0f} s")
        drop_new_hooks(model, before)


if __name__ == "__main__":
    main()
