"""exp150g: does the n-gram model's gain on official passages come from pool prompts on the same subjects? Fits without them.

  flagged   the extra passages flagged as close to official train topics (near_official.npy, 208 hashes)
  c         also every pool prompt that an official passage finds with similarity c or more (eval_refs.npz: its six closest prompts)

    NGRAM_BITS=22 PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp150g_ngram_leak.py <scratch dir>
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import exp150_ngram_data as N
import exp150f_ngram_search as J
import ngram_model as M

if __name__ == "__main__":
    M.guard(18.0)
    S = Path(sys.argv[1]) / "ngram"
    T0 = time.time()
    say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
    p = pd.read_parquet(S / "pool.parquet")
    off = pd.read_parquet(S / "official.parquet")
    labels = sorted(off.model.unique())
    L = {l: i for i, l in enumerate(labels)}
    judge = J.Judge(sys.argv[1], off, labels)
    h = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in p.text], np.uint64)
    code, names = pd.factorize(p.key)
    y, style = p.model.map(L).to_numpy(), p["style"].to_numpy(float)
    panel = np.zeros((len(names), 18), bool)
    panel[code, y] = True
    near = np.isin(h, np.load("kaggle/bicluster/ntl-tpu-code/near_official.npy"))
    z = np.load("kaggle/bicluster/ntl-tpu-code/eval_refs.npz")
    hc, cc = z["official__h"], z["official__close"].astype(float)
    texts = p.text.tolist()
    del p
    space = N.Space(["char", "word", "shape"], texts, dict(char=8), log=say)
    X = space(texts, space.most)
    del texts
    XO = space(off.text.tolist())
    q = off.model.map(L).to_numpy()
    w = np.clip(np.exp(0.35 * style), 0.15, 5)
    cases = {"all": np.zeros(len(y), bool), "without the flagged ones": near}
    for c in (0.35, 0.25, 0.20):
        cases[f"without prompts at {c:.2f} or closer"] = near | np.isin(code, np.unique(code[np.isin(h, hc[cc >= c])]))
    rng = np.random.default_rng(0)
    out = cases["without prompts at 0.20 or closer"]
    cases["without as many prompts at random"] = np.isin(code, rng.choice(len(names), len(np.unique(code[out])), replace=False))
    for name, out in cases.items():
        r = np.flatnonzero(~out)
        u = w / np.bincount(y[r], w[r], 18)[y] * len(r) / 18
        W, b = M.fit(X, y, u, panel, code, rows=r, lam=0.5, share=0.3, lr=0.5, epochs=8)
        Z = M.predict(*XO[:3], W, b).astype(float)
        m = judge(Z)
        say(f"{name:38s} {len(r)} passages, {len(np.unique(code[r]))} prompts | official alone {np.mean([(Z.argmax(1)[q == c] == c).mean() for c in range(18)]):.4f}, in the mix (weight {m[0]:.1f}): NLL {m[1]:+.4f} BA {m[2]:+.4f}")
