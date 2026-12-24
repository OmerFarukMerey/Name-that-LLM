"""exp107: do the slow readers have to read every prompt cluster? On the fresh rows, the last reader (Qwen3-32B) reads only
clusters in which some passage is still open after the earlier members (max probability below tau, or a small margin);
elsewhere the earlier mix stands. Reports the share of tokens read and the accuracy against reading everything.

    PYTHONPATH=src:experiments python experiments/exp107_skip_confident.py <fe_s3> <re_mistral> <qwen32 output>
"""
import sys

import numpy as np
import pandas as pd

import exp095_fresh_blend as F

d, dm, dq = sys.argv[1:4]
r = F.Run(d)
for name, path in (("bicl_mistral", f"{dm}/bicl_mistral.npz"), ("bicl_qwen32", f"{dq}/bicl_qwen32.npz")):
    z = np.load(path, allow_pickle=False)
    r.bicl[name] = (z["plain"].astype(np.float64), z["cent"].astype(np.float64), z["multi"])
words = pd.read_csv(f"{d}/fresh_truth.csv").words.to_numpy()
LEAN = ("ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean")
W = {"bicl_phi4": 0.14982, "bicl_q14": 0.12258, "bicl_mistral": 0.2987, "bicl_qwen32": 0.30}
base = np.log(np.maximum(r.blend(drop=LEAN), 1e-15))
S = 0.7


def mix(names):
    return F.lsm((1 - S) * base + S * r.bicl_lp(names, weights=W))


g = r.groups
cost = words * 1.35 + 14
for first in (["bicl_phi4", "bicl_q14"], ["bicl_phi4", "bicl_q14", "bicl_mistral"]):
    a, b = mix(first), mix(first + ["bicl_qwen32"])
    P = np.exp(a)
    top = np.sort(P, 1)
    print(f"\n{first} then Qwen3-32B: {r.ba(a):.4f} -> {r.ba(b):.4f}; decisions changed {np.mean(a.argmax(1) != b.argmax(1)):.3f}")
    for tau in (0.7, 0.8, 0.9, 0.95, 0.98):
        open_ = top[:, -1] < tau
        read = np.isin(g, np.unique(g[open_]))
        z = np.where(read[:, None], b, a)
        print(f"  tau {tau}: open passages {open_.mean():.3f}, clusters read hold {cost[read].sum() / cost.sum():.3f} of the tokens, BA {r.ba(z):.4f} "
              f"({r.ba(z) - r.ba(b):+.4f} vs reading all), changed decisions kept {np.mean((a.argmax(1) != b.argmax(1))[read]) * read.mean() / max(1e-9, np.mean(a.argmax(1) != b.argmax(1))):.3f}")
    acc = [(lo, hi, float((a.argmax(1) == r.y)[(top[:, -1] >= lo) & (top[:, -1] < hi)].mean()), int(((top[:, -1] >= lo) & (top[:, -1] < hi)).sum())) for lo, hi in ((0, .5), (.5, .7), (.7, .8), (.8, .9), (.9, .95), (.95, .98), (.98, 1.01))]
    print("  accuracy by confidence of the earlier mix:", [(f"{lo}-{hi}", round(x, 3), n) for lo, hi, x, n in acc])

# the chain of the notebook: Phi-4 and Qwen3-14B read everything, then every slower reader reads the clusters that are
# open at its turn; a passage's readers are averaged over those that read it
print("\nchain: Phi-4, Qwen3-14B on all rows; Mistral, then Qwen3-32B on open clusters")


def partial(read):
    """read: reader -> row mask. The mix with, per row, the weights normalised over the readers that read it."""
    num, den = 0.0, np.zeros(len(r.y))
    for k, m in read.items():
        num = num + (W[k] * m)[:, None] * r.bicl_lp([k])
        den = den + W[k] * m
    return F.lsm((1 - S) * base + S * num / den[:, None])


every = np.ones(len(r.y), bool)
full = partial({k: every for k in W})
assert np.abs(full - mix(list(W))).max() < 1e-9
for tau in (0.6, 0.7, 0.8, 0.9):
    read, used = {"bicl_phi4": every, "bicl_q14": every}, {}
    for k in ("bicl_mistral", "bicl_qwen32"):
        p = np.exp(partial(read)).max(1)
        read[k] = np.isin(g, np.unique(g[p < tau]))
        used[k] = cost[read[k]].sum() / cost.sum()
    z = partial(read)
    print(f"  tau {tau}: tokens read by Mistral {used['bicl_mistral']:.3f}, Qwen3-32B {used['bicl_qwen32']:.3f}; BA {r.ba(z):.4f} vs {r.ba(full):.4f} reading all; "
          f"{int((z.argmax(1) != full.argmax(1)).sum())} of {len(r.y)} decisions differ; mean max probability {np.exp(z).max(1).mean():.4f} vs {np.exp(full).max(1).mean():.4f}")
