"""exp104: the Qwen3-32B Bi-Cluster reader (stupidxie/ntl-v20-models) on the fresh rows of ntl-fresheval-s3, alone and in
the lean mix of the submissions (27B reader + DeBERTa + n-gram core, readers at a share of the log blend, native q8 off).

    PYTHONPATH=src:experiments python experiments/exp104_sixth_reader.py <fe_s3 dir> <re_mistral dir> <qwen32 output dir>
"""
import sys

import numpy as np

import exp095_fresh_blend as F

d, dm, dq = sys.argv[1:4]
r = F.Run(d)
for name, path in (("bicl_mistral", f"{dm}/bicl_mistral.npz"), ("bicl_qwen32", f"{dq}/bicl_qwen32.npz")):
    z = np.load(path, allow_pickle=False)
    r.bicl[name] = (z["plain"].astype(np.float64), z["cent"].astype(np.float64), z["multi"])
y, n = r.y, np.arange(len(r.y))
nll = lambda lp: float(-F.lsm(lp)[n, y].mean())
print("alone: balanced accuracy over the 12 classes present, NLL over 18; then the best temperature on these rows")
for k in r.bicl:
    lp = r.bicl_lp([k], temps=False)
    ts = {t: nll(lp / t) for t in np.arange(0.8, 1.61, 0.05).round(2)}
    print(f"  {k:13s} BA {r.ba(r.bicl[k][0]):.4f}  + 0.15 centred {r.ba(lp):.4f}  NLL {nll(lp):.4f}  T* {min(ts, key=ts.get)} ({min(ts.values()):.4f})")
LEAN = ("ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean")
P55 = {"bicl_phi4": 0.14982, "bicl_q14": 0.12258, "bicl_mistral": 0.2987}
P = r.blend(drop=LEAN)
base = np.log(np.maximum(P, 1e-15))
mix = lambda names, w, s: F.lsm((1 - s) * base + s * r.bicl_lp(names, weights=w))
three = ["bicl_phi4", "bicl_q14", "bicl_mistral"]
rng = np.random.default_rng(0)
prompts = np.unique(r.prompt)
where = {p: np.flatnonzero(r.prompt == p) for p in prompts}
boots = [np.concatenate([where[p] for p in rng.choice(prompts, len(prompts))]) for _ in range(300)]


def ba_rows(pred, idx):
    yy, pp = y[idx], pred[idx]
    return np.mean([(pp[yy == c] == c).mean() for c in r.cls if (yy == c).any()])


ref = {s: mix(three, P55, s) for s in (0.5, 0.7, 0.8, 0.9)}
print("\nreaders alone / lean mix at share s; three readers (55 / 45), then with Qwen3-32B at weight w; difference with its 90% bootstrap over prompts")
print("  three          alone %.4f |" % r.ba(r.bicl_lp(three, weights=P55)), " ".join(f"s{s} {r.ba(ref[s]):.4f} (nll {nll(ref[s]):.4f})" for s in ref))
for w in (0.1, 0.2, 0.3, 0.4):
    W = dict(P55, bicl_qwen32=w)
    line = []
    for s in ref:
        m = mix(three + ["bicl_qwen32"], W, s)
        dd = [ba_rows(m.argmax(1), b) - ba_rows(ref[s].argmax(1), b) for b in boots]
        line.append(f"s{s} {r.ba(m):.4f} ({r.ba(m) - r.ba(ref[s]):+.4f} [{np.quantile(dd, .05):+.4f}, {np.quantile(dd, .95):+.4f}], nll {nll(m):.4f})")
    print(f"  + qwen32 {w:.1f}   alone {r.ba(r.bicl_lp(three + ['bicl_qwen32'], weights=W)):.4f} |", " ".join(line))
agree = {a: {b: float((r.bicl[a][0].argmax(1) == r.bicl[b][0].argmax(1)).mean()) for b in r.bicl} for a in r.bicl}
print("\nagreement of the readers' decisions:", {a: {b: round(v, 3) for b, v in d.items()} for a, d in agree.items()})
