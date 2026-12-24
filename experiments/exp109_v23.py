"""exp109: the v23 soups of stupidxie/ntl-v20-models against the readers in use, on the fresh rows of ntl-fresheval-s3.

    PYTHONPATH=src:experiments python experiments/exp109_v23.py <fe_s3> <re_mistral> <qwen32 output> <re_v23>
"""
import sys

import numpy as np

import exp095_fresh_blend as F

d, dm, dq, dv = sys.argv[1:5]
r = F.Run(d)
ld = lambda p: (lambda z: (z["plain"].astype(np.float64), z["cent"].astype(np.float64), z["multi"]))(np.load(p, allow_pickle=False))
r.bicl["bicl_mistral"], r.bicl["bicl_qwen32"] = ld(f"{dm}/bicl_mistral.npz"), ld(f"{dq}/bicl_qwen32.npz")
for k in ("phi4", "q14", "mistral"):
    r.bicl[f"bicl_{k}_v23"] = ld(f"{dv}/bicl_{k}_v23.npz")
y, n = r.y, np.arange(len(r.y))
nll = lambda lp: float(-F.lsm(lp)[n, y].mean())
LEAN = ("ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean")
base = np.log(np.maximum(r.blend(drop=LEAN), 1e-15))
W = {"phi4": 0.14982, "q14": 0.12258, "mistral": 0.2987, "qwen32": 0.30}


def one(name, twin=0.15):
    """A reader's log-probabilities with the centred head, at the temperature that is best for it on these rows."""
    p, c, m = r.bicl[name]
    z = F.lsm(p) + twin * np.where(m[:, None], F.lsm(c), 0.0)
    t = min(np.arange(0.8, 1.5, 0.05), key=lambda t: nll(z / t))
    return F.lsm(z / t), t


L = {k: one(k) for k in r.bicl}
print("reader                 BA     NLL   best T")
for k, (z, t) in L.items():
    print(f"  {k:20s} {r.ba(z):.4f} {nll(z):.4f} {t:.2f}")
rng = np.random.default_rng(0)
pr = np.unique(r.prompt)
wh = {p: np.flatnonzero(r.prompt == p) for p in pr}
B = [np.concatenate([wh[p] for p in rng.choice(pr, len(pr))]) for _ in range(400)]
ba = lambda pred, i: np.mean([(pred[i][y[i] == c] == c).mean() for c in r.cls])


def mix(parts, s=0.7):
    w = sum(v for v in parts.values())
    return F.lsm((1 - s) * base + s * sum(v * L[k][0] for k, v in parts.items()) / w)


now = {f"bicl_{k}": w for k, w in W.items()}
sets = {"in use": now,
        "v23 for the three": {(f"bicl_{k}_v23" if k != "qwen32" else "bicl_qwen32"): w for k, w in W.items()},
        "both versions (half weight each)": {**{f"bicl_{k}": w / 2 for k, w in W.items() if k != "qwen32"}, **{f"bicl_{k}_v23": w / 2 for k, w in W.items() if k != "qwen32"}, "bicl_qwen32": W["qwen32"]},
        "v23 Phi-4 and Mistral, Qwen3-14B in use": {"bicl_phi4_v23": W["phi4"], "bicl_q14": W["q14"], "bicl_mistral_v23": W["mistral"], "bicl_qwen32": W["qwen32"]}}
print("\nmix (share 0.7 / 0.8)                        BA     NLL     |  0.8   | difference at 0.7 with its 90% bootstrap over prompts")
ref = mix(now)
for k, p in sets.items():
    m = mix(p)
    dd = [ba(m.argmax(1), i) - ba(ref.argmax(1), i) for i in B]
    print(f"  {k:42s} {r.ba(m):.4f} {nll(m):.4f} | {r.ba(mix(p, .8)):.4f} | {r.ba(m) - r.ba(ref):+.4f} [{np.quantile(dd, .05):+.4f}, {np.quantile(dd, .95):+.4f}]  NLL {nll(m) - nll(ref):+.4f}")
print("agreement of each pair of versions:", {k: round(float((L[f'bicl_{k}'][0].argmax(1) == L[f'bicl_{k}_v23'][0].argmax(1)).mean()), 3) for k in ("phi4", "q14", "mistral")})
