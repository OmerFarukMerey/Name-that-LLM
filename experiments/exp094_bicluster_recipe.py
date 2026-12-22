"""exp094: find the feature recipe of the public Bi-Cluster readers (stupidxie/ntl-v24-assets) from their weights.

The probe kernel (kaggle/bicluster/build_probe.py) saves raw pooled states per passage, shape (N, 9, 3, D):
axis 1 = the 8 read layers + the last layer after the model's final norm, axis 2 = EOS state / mean over the passage
tokens / mean over the whole "[Response j] ... [/Response]<eos>" block. This script tries every combination of block
order, last-layer source, mean span, L2 / scale and centring, and scores the published heads on (a) train rows the
"final" checkpoint saw (in-sample: the right recipe is near-perfect) and (b) kirderf's exact proxy generations made
after the weights were published (12 of the 18 classes).

    PYTHONPATH=src python experiments/exp094_bicluster_recipe.py <probe_out_dir> <heads.safetensors> <tag> [set ...]
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def lsm(z):
    return z - np.logaddexp.reduce(z, 1, keepdims=True)


def blocks(feats, heads, nl, post, mean_kind, l2):
    """Per-layer LayerNorm'd EOS and mean blocks, each (N, D)."""
    f = torch.from_numpy(feats.astype(np.float32))
    eos, mean = [], []
    for i in range(nl):
        src = f[:, nl] if (post and i == nl - 1) else f[:, i]
        e, m = src[:, 0], src[:, mean_kind]
        if l2 == "pre_last" and i == nl - 1:
            e, m = F.normalize(e, dim=-1) * e.shape[-1] ** 0.5, F.normalize(m, dim=-1) * m.shape[-1] ** 0.5
        e = F.layer_norm(e, e.shape[-1:], heads[f"eos_norms.{i}.weight"].float(), heads[f"eos_norms.{i}.bias"].float())
        m = F.layer_norm(m, m.shape[-1:], heads[f"mean_norms.{i}.weight"].float(), heads[f"mean_norms.{i}.bias"].float())
        if l2 == "block" or (l2 == "last" and i == nl - 1):
            e, m = F.normalize(e, dim=-1), F.normalize(m, dim=-1)
        eos.append(e)
        mean.append(m)
    return eos, mean


def assemble(eos, mean, order, scale, l2):
    if order == "eos_first":
        z = torch.cat(eos + mean, -1)
    elif order == "mean_first":
        z = torch.cat(mean + eos, -1)
    elif order == "inter_em":
        z = torch.cat([t for p in zip(eos, mean) for t in p], -1)
    else:
        z = torch.cat([t for p in zip(mean, eos) for t in p], -1)
    if l2 == "all":
        z = F.normalize(z, dim=-1)
    return z * scale


def centre(z, clusters, bessel):
    zc = torch.zeros_like(z)
    for c in np.unique(clusters):
        ii = np.flatnonzero(clusters == c)
        if len(ii) < 2:
            continue
        d = z[ii] - z[ii].mean(0, keepdim=True)
        if bessel:
            d = d * (len(ii) / (len(ii) - 1)) ** 0.5
        zc[ii] = d
    return zc


def score(lg, y, classes=None):
    lp = lsm(lg)
    acc = float((lg.argmax(1) == y).mean())
    nll = float(-lp[np.arange(len(y)), y].mean())
    out = dict(acc=acc, nll=nll)
    if classes is not None:      # restricted to the classes present (fresh rows have 12 of 18)
        sub = lg[:, classes]
        out["acc_sub"] = float((np.asarray(classes)[sub.argmax(1)] == y).mean())
    return out


def main():
    out_dir, heads_path, tag = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    sets = sys.argv[4:] or ["var_bi", "var_causal", "var_nocross", "var_restart", "var_single_bi", "var_single_causal"]
    heads = load_file(heads_path)
    info = json.loads((out_dir / f"{tag}_info.json").read_text()) if (out_dir / f"{tag}_info.json").exists() else None
    labels = info["labels"] if info else None
    nl = 8
    Wp, bp = heads["plain.weight"].float(), heads["plain.bias"].float()
    Wc, bc = heads["centered.weight"].float(), heads["centered.bias"].float()
    rows = []
    for name in sets:
        fp = out_dir / f"{tag}_{name}.npy"
        if not fp.exists():
            print("missing", fp)
            continue
        feats = np.load(fp, mmap_mode="r")
        m = pd.read_csv(out_dir / f"{tag}_{name}.csv")
        lab = labels or sorted(m.model.unique())
        y = m.model.map({l: i for i, l in enumerate(lab)}).to_numpy()
        present = sorted(set(y.tolist()))
        cl = m.cluster.to_numpy()
        for post, mk, l2 in itertools.product((False, True), (1, 2), ("none", "block", "last", "pre_last", "all")):
            eos, mean = blocks(np.asarray(feats), heads, nl, post, mk, l2)
            for order, scale in itertools.product(("eos_first", "mean_first", "inter_em", "inter_me"), (0.25, 1.0)):
                z = assemble(eos, mean, order, scale, l2)
                lg = (z @ Wp.T + bp).numpy()
                r = dict(set=name, post=post, mean=mk, l2=l2, order=order, scale=scale, **score(lg, y, present))
                for bessel in (True, False):
                    zc = centre(z, cl, bessel)
                    lgc = (zc @ Wc.T + bc).numpy()
                    multi = np.bincount(cl)[cl] >= 2
                    if multi.any():
                        sc = score(lgc[multi], y[multi], present)
                        r[f"cen_acc_b{int(bessel)}"] = sc["acc"]
                        r[f"cen_nll_b{int(bessel)}"] = sc["nll"]
                rows.append(r)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    for name, g in df.groupby("set", sort=False):
        print(f"\n=== {name}: best 8 by plain NLL")
        print(g.sort_values("nll").head(8).drop(columns="set").round(4).to_string(index=False))
    df.to_csv(out_dir / f"{tag}_recipe_search.csv", index=False)


if __name__ == "__main__":
    main()
