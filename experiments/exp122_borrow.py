"""exp122: borrowed mates (build_borrow.py): the Phi-4 reader on 600 fresh passages alone and with pool passages as mates.

    python experiments/exp122_borrow.py <folder with borrow_rows.csv, borrow_sims.csv and borrow_*.npz>
"""
import sys

import numpy as np
import pandas as pd

d = sys.argv[1]
f = pd.read_csv(f"{d}/borrow_rows.csv", dtype={"id": str}).set_index("id")
sims = pd.read_csv(f"{d}/borrow_sims.csv")
LAB = ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash",
       "gemini-3.8-flash", "glm-5.3", "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3", "qwen3.8-max"]
ix = {l: i for i, l in enumerate(LAB)}
lsm = lambda v: v - np.logaddexp.reduce(v, 1, keepdims=True)
out = {}
for s in ("alone", "far1", "far3", "near1", "near3"):
    z = np.load(f"{d}/borrow_{s}.npz", allow_pickle=False)
    r = f.loc[z["ids"].astype(str)]
    m = (r.role == "x").to_numpy()
    L = lsm(z["plain"][m].astype(float))
    y = r.model[m].map(ix).to_numpy()
    out[s] = pd.DataFrame(dict(item=r["item"][m].to_numpy(), ok=L.argmax(1) == y, nll=-L[np.arange(len(y)), y])).set_index("item").sort_index()
    out[s, "L"], out[s, "y"] = L[np.argsort(r["item"][m].to_numpy())], y[np.argsort(r["item"][m].to_numpy())]
rng = np.random.default_rng(0)
a = out["alone"]
print(f"alone: accuracy {a.ok.mean():.4f}, NLL {a.nll.mean():.4f}, {len(a)} passages")
for s in ("far1", "far3", "near1", "near3"):
    b = out[s]
    assert (a.index == b.index).all()
    dl = b.ok.astype(float) - a.ok
    bs = rng.choice(dl.to_numpy(), (2000, len(dl))).mean(1)
    q = sims[sims.kind == s[:-1]].set_index("item").loc[a.index].sim
    hi = q > q.median()
    both = lsm((out["alone", "L"] + out[s, "L"]) / 2)
    y = out[s, "y"]
    print(f"{s}: {b.ok.mean():.4f} ({dl.mean():+.4f} [{np.quantile(bs, .05):+.4f}, {np.quantile(bs, .95):+.4f}]), NLL {b.nll.mean():.4f}; more / less similar half {dl[hi].mean():+.4f} / {dl[~hi].mean():+.4f}; "
          f"averaged with the reading alone {np.mean(both.argmax(1) == y) - a.ok.mean():+.4f}, NLL {-both[np.arange(len(y)), y].mean():.4f}")
