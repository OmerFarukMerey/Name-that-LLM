"""exp138: topic twins read by a base language model (kaggle/bicluster/build_twin_pmi.py), as votes beside exp134's.

For a passage x and a sibling's answer r on its subject: how much better are the tokens of x predicted after reading r, how much better
those of r after x, how close are the two in the model's hidden space. Every quantity is centred over the siblings of one prompt (their
subject is the same), weighted with the prompt's closeness and summed per author.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp138_pmi_votes.py <scratch dir> <folder with twin_pmi.npz>

1. inside a prompt: how often is the true author's answer the one with the highest value (chance: one over the siblings present);
2. votes on top of the submissions' mix and on top of mix + 0.3 x exp134's votes, coefficient cross-validated by prompt, on the fresh
   rows whose prompt no pool source holds (the only ones the run contains).
"""
import sys

import numpy as np
import pandas as pd

import twins
from exp134e_model import Judge, lsm


def values(z):
    """{name: one number per pair}"""
    q, r = z["pair_q"], z["pair_ref"]
    qa, ra = z["q__at"], z["r__at"]
    qi, ri = np.searchsorted(z["q__idx"], q), np.searchsorted(z["r__idx"], r)
    assert (z["q__idx"][qi] == q).all() and (z["r__idx"][ri] == r).all()
    out = {k: np.zeros(len(q)) for k in ("x after r, mean", "x after r, clipped", "x after r, rare tokens", "x after r, common tokens", "r after x, mean", "r after x, clipped", "r after x, common tokens")}
    for n in range(len(q)):
        for name, alone, at, i, both, bat in (("x after r", z["q__lp"], qa, qi[n], z["q|r__lp"], z["q|r__at"]), ("r after x", z["r__lp"], ra, ri[n], z["r|q__lp"], z["r|q__at"])):
            a, b = alone[at[i]: at[i + 1]].astype(float), both[bat[n]: bat[n + 1]].astype(float)
            d = b - a
            out[f"{name}, mean"][n] = d.mean()
            out[f"{name}, clipped"][n] = np.clip(d, -1, 1).mean()
            out[f"{name}, common tokens"][n] = np.where(a > -2.0, d, 0).mean()              # the wording, not the subject's names
            if name == "x after r":
                out[f"{name}, rare tokens"][n] = np.where(a <= -2.0, d, 0).mean()
    H, R = z["q__h"].astype(np.float32), z["r__h"].astype(np.float32)
    both = np.concatenate([H, R])
    for l in range(H.shape[1]):
        m, s = both[:, l].mean(0), both[:, l].std(0) + 1e-6
        a, b = (H[qi, l] - m) / s, (R[ri, l] - m) / s
        out[f"hidden state {l}"] = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return out


def votes(z, v, n, power=2.0, shrink=0.1, scaled=False):
    """[n, 18] sum over the prompts of closeness^power x (value - mean of the siblings in the prompt), over the weights + shrink."""
    q, lab, rank = z["pair_q"].astype(int), z["pair_label"].astype(int), z["pair_rank"].astype(int)
    w = z["pair_close"].astype(float) ** power
    k = q * 8 + rank
    size = np.maximum(np.bincount(k), 1)
    d = v - (np.bincount(k, v) / size)[k]
    if scaled:
        d = d / np.maximum(np.sqrt(np.bincount(k, d * d) / size)[k], 1e-4)
    cell, m = q * 18 + lab, n * 18
    s = np.bincount(cell, w * d, minlength=m) / (np.bincount(cell, w, minlength=m) + shrink)
    return s.reshape(n, 18)


def main():
    S, folder = sys.argv[1:3]
    with np.load(folder + "/twin_pmi.npz", allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    truth = pd.read_csv(S + "/fe_s3/fresh_truth.csv", dtype={"id": str})
    old = np.load(S + "/twin_pairs_fresh.npz", allow_pickle=False)["labels"].astype(str).tolist()
    y = truth.model.map({l: i for i, l in enumerate(old)}).to_numpy()
    V = values(z)
    q, lab, rank = z["pair_q"].astype(int), z["pair_label"].astype(int), z["pair_rank"].astype(int)
    print("pairs", len(q), "passages", len(np.unique(q)), "| mean gain of x after r", round(float(V["x after r, mean"].mean()), 4))
    d = pd.DataFrame(dict(V, q=q, rank=rank, lab=lab, close=z["pair_close"]))
    d["hit"] = d.lab == y[d.q]
    d["size"], d["there"] = d.groupby(["q", "rank"]).lab.transform("size"), d.groupby(["q", "rank"]).hit.transform("any")
    e = d[d.there]
    print("\n1. the true author's answer has the highest value inside its prompt (chance", round(float((1 / e.groupby(["q", "rank"])["size"].first()).mean()), 3), ")")
    for name in V:
        best = e.loc[e.groupby(["q", "rank"])[name].idxmax()]
        far = best.close > 0.35
        print(f"   {name:26s} {best.hit.mean():.3f}   close prompts {best.hit[far].mean():.3f} ({int(far.sum())})   others {best.hit[~far].mean():.3f} ({int((~far).sum())})")
    j = Judge(S)
    inside = np.isin(np.flatnonzero(j.new), np.unique(q))
    print(f"\n2. on the mix, {j.new.sum()} clean rows, {inside.sum()} of them with pairs")
    res = {}
    for name, v in V.items():
        for scaled in (False, True):
            u = votes(z, v, len(y), scaled=scaled)
            res[name, scaled] = u / (u[np.unique(q)].std() + 1e-9)
            print(f"   {name:26s} {'in units of the spread' if scaled else 'as it is':24s} {j(res[name, scaled])}")
    have = np.load(S + "/exp134_z.npz", allow_pickle=False)
    key = next((k for k in have.files if "fresh" in k), None)
    if key is None or have[key].shape != (len(y), 18):
        print("no exp134 votes for the fresh rows in exp134_z.npz:", have.files)
        return
    base = j.base
    j.base = lsm(base + 0.3 * twins.centred(have[key])[j.new])
    print("\n3. on mix + 0.3 x exp134's votes")
    for (name, scaled), u in res.items():
        print(f"   {name:26s} {'in units of the spread' if scaled else 'as it is':24s} {j(u)}")
    pick = [("x after r, clipped", True), ("r after x, clipped", True), ("hidden state 2", True)]
    print(f"   {'mean of ' + ', '.join(p[0] for p in pick):51s} {j(np.mean([res[p] for p in pick], 0))}")


if __name__ == "__main__":
    main()
