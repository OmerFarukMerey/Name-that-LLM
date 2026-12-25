"""Run one Bi-Cluster reader in its own process and save its log-probabilities.

A reader loads a 14B model over both GPUs. In-process, transformers' allocator warm-up leaves one large cached block per
GPU, and a single small tensor left inside it keeps the whole block (13.5 GiB) from being returned: the next stage that
runs as a subprocess (the 27B reader) then finds no memory. A subprocess gives everything back when it exits.

    python bicl_worker.py --query q.csv --groups g.npy --spec '<json>' --out out.npz [--rows rows.npy | --plan plan.npz] [--refs refs.npz]

plan.npz: rows (passage per entry), groups (cluster per entry), main (entries whose output is kept; the others are context).
refs.npz: labelled answers to near-twin prompts (twins_refs.py), for a checkpoint that was trained with them (exp141).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd

T0 = time.time()


def log(*x):
    print(f"[bicl {time.time() - T0:6.0f}s]", *x, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="")
    ap.add_argument("--plan", default="")
    ap.add_argument("--refs", default="")
    a = ap.parse_args()
    import bicl_reader

    spec = json.loads(a.spec)
    q = pd.read_csv(a.query, dtype={"id": str})
    texts = q.text.fillna("").astype(str).tolist()
    groups = np.load(a.groups)
    assert groups.shape == (len(texts),)
    rows = np.load(a.rows) if a.rows else np.arange(len(texts))
    if a.plan:
        with np.load(a.plan) as p:
            entry, cluster, main = p["rows"], p["groups"], p["main"]
        keep = np.flatnonzero(main)
        assert len(entry) == len(cluster) == len(main) and len(set(entry[keep].tolist())) == len(keep)
        r = bicl_reader.predict(spec, [texts[i] for i in entry], cluster, log)
        r, rows = {k: v[keep] if k in ("plain", "cent", "multi") else v for k, v in r.items()}, entry[keep]
    else:
        refs = None
        if a.refs:
            with np.load(a.refs, allow_pickle=False) as z:
                of = [[] for _ in texts]
                for q_, rank, ref in zip(z["q"], z["rank"], z["ref"]):
                    of[q_].append((int(rank), int(ref)))
                raw, at, guess = z["text_bytes"].tobytes(), z["text_at"], z["guess"].astype(str)
                refs = dict(lists=[of[i] for i in rows], text=[raw[s:e].decode() for s, e in zip(at[:-1], at[1:])], label=z["label"].astype(str).tolist(), guess=[guess[i] for i in rows])
        r = bicl_reader.predict(spec, [texts[i] for i in rows], groups[rows], log, refs=refs)
    assert r["plain"].shape[0] == len(rows) and np.isfinite(r["plain"]).all() and np.isfinite(r["cent"]).all()
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, ids=q.id.values[rows].astype("U"), rows=rows, plain=r["plain"].astype(np.float32),
             cent=r["cent"].astype(np.float32), multi=r["multi"], seconds=r["seconds"])
    os.replace(tmp, a.out)
    log("saved", a.out, r["plain"].shape)


if __name__ == "__main__":
    main()
