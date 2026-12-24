"""exp118: does limiting the attention between the passages of a cluster remove the readers' "all authors differ"?

ntl-bicl-cross-<reader>: exp114's rows (a passage x with a mate: same author / other author from the same other prompt, or
another author's answer to x's own prompt) read with `cross` (passages see each other in the first part of the layers only)
and `content` (they see each other's text, not the markers). Reference: exp114's unrestricted reading and x read alone.

    python experiments/exp118_cross.py <folder of ntl-bicl-cross-phi4> <folder of ntl-bicl-pairs> [phi4]
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

d, ref, tag = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "phi4"
f = pd.read_csv(f"{d}/pairs_rows.csv", dtype={"id": str})
lsm = lambda v: v - np.logaddexp.reduce(v, 1, keepdims=True)
r0 = pd.read_csv(f"{ref}/pairs_rows.csv", dtype={"id": str})
z0 = np.load(f"{ref}/pairs_phi4.npz", allow_pickle=False)
LAB = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash",
       "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3", "qwen3.8-max"]
ix = {l: i for i, l in enumerate(LAB)}
y = f.model.map(ix).to_numpy()
alone = r0.setting == "single"
one = pd.Series(np.arange(len(r0))[alone], index=pd.MultiIndex.from_frame(r0[alone][["source", "item"]]))
full = z0["plain"][(~alone).to_numpy()]
assert (r0[~alone].id.to_numpy() == f.id.to_numpy()).all()
read = {"full": full} if tag == "phi4" else {}
for p in sorted(glob.glob(f"{d}/{tag}_*.npz")):
    z = np.load(p, allow_pickle=False)
    assert z["ids"].astype(str).tolist() == f.id.tolist()
    read[os.path.basename(p)[len(tag) + 1:-4]] = z["plain"]
x = (f.role == "x").to_numpy()
key = pd.MultiIndex.from_frame(f[["source", "item"]])
single = lsm(z0["plain"][one.loc[key[x]].to_numpy()].astype(float))
base_ok = single.argmax(1) == y[x]
rng = np.random.default_rng(0)
print(f"x alone: accuracy {base_ok.mean():.4f} (over all settings)")
print("variant     | accuracy of x with a mate: same author, other author, own prompt | minus alone, with 90% intervals | equal labels same / other / own | 1/18 mix (own) accuracy, NLL")
for k, v in read.items():
    L = lsm(v.astype(float))
    ok, nl = L.argmax(1) == y, -L[np.arange(len(y)), y]
    acc, diff, eq = [], [], []
    for s in ("same", "other", "own"):
        m = (f.setting == s).to_numpy() & x
        dlt = ok[m].astype(float) - base_ok[m[x]]
        bs = np.mean(rng.choice(dlt, (1000, len(dlt))), 1)
        acc.append(ok[m].mean())
        diff.append(f"{dlt.mean():+.3f} [{np.quantile(bs, .05):+.3f}, {np.quantile(bs, .95):+.3f}]")
        q = f[f.setting == s].assign(p=L.argmax(1)[(f.setting == s).to_numpy()]).groupby("group").p.agg(lambda a: a.iloc[0] == a.iloc[-1])
        eq.append(q.mean())
    w = {s: ok[(f.setting == s).to_numpy()].mean() for s in ("same", "own")}
    n = {s: nl[(f.setting == s).to_numpy()].mean() for s in ("same", "own")}
    print(f"{k:11s} | {acc[0]:.3f} {acc[1]:.3f} {acc[2]:.3f} | {'  '.join(diff)} | {eq[0]:.3f} {eq[1]:.3f} {eq[2]:.3f} | {w['same'] / 18 + w['own'] * 17 / 18:.4f} {n['same'] / 18 + n['own'] * 17 / 18:.4f}")
