"""exp139: labelled topic twins as company for the published cluster readers (kaggle/bicluster/build_company.py), judged.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp139_company.py <scratch dir> <folder with company_*.npz>

1. the Phi-4 reader alone: the pipeline's groups as they are, and with two / four answers to a near-twin prompt beside them;
2. the same readings inside the mix (all four readers; Phi-4 as the only reader, which shows what the change is worth if every reader
   gets it);
3. the hypothesis test: per open passage the reader's belief in candidate s next to the other candidates' answers, as a vote on the mix
   and on mix + 0.3 x exp134's votes (coefficient cross-validated by prompt).
Differences are paired and bootstrapped over prompts.
"""
import sys

import numpy as np
import pandas as pd

import exp095_fresh_blend as F
import exp128_learned_stack as E
import twins
from exp134e_model import Judge, lsm


def main():
    S, folder = sys.argv[1:3]
    rows = pd.read_parquet("kaggle/bicluster/ntl-company-rows/rows.parquet").set_index("id")
    info = pd.read_csv("kaggle/bicluster/ntl-company-rows/info.csv")
    r = E.load(S + "/fe_s3", S + "/re_mistral", S + "/qwen32_nf4")
    X, names, w0 = E.features(r)
    labels, y, prompt, n = list(r.labels), r.y, np.asarray(r.prompt), len(r.y)
    clean = np.flatnonzero(~np.load(S + "/fresh_known.npy"))
    cls = sorted(set(y[clean]))
    ba = lambda z, i=clean: float(np.mean([(z[i][y[i] == c].argmax(1) == c).mean() for c in cls if (y[i] == c).any()]))
    nll = lambda z, i=clean: float(-lsm(z)[i, y[i]].mean())
    ups = np.unique(prompt[clean])
    where = {p: clean[prompt[clean] == p] for p in ups}
    boots = [np.concatenate([where[p] for p in np.random.default_rng(i).choice(ups, len(ups))]) for i in range(400)]

    def against(a, b):
        d = [ba(a, i) - ba(b, i) for i in boots]
        e = [nll(a, i) - nll(b, i) for i in boots]
        return f"BA {ba(a) - ba(b):+.4f} [{np.quantile(d, .05):+.4f}, {np.quantile(d, .95):+.4f}], NLL {nll(a) - nll(b):+.4f} [{np.quantile(e, .05):+.4f}, {np.quantile(e, .95):+.4f}]"

    T = F.BICL_W["bicl_phi4"][1]
    read = {}
    for s in ("own", "own2", "own4"):
        with np.load(f"{folder}/company_{s}.npz", allow_pickle=False) as z:
            assert z["labels"].astype(str).tolist() == labels
            t = rows.loc[z["ids"].astype(str)]
            k = (t.role == "x").to_numpy()
            at = t["item"].to_numpy()[k]
            assert sorted(at) == clean.tolist()
            p, c = np.zeros((n, 18)), np.zeros((n, 18))
            p[at], c[at] = lsm(z["plain"][k].astype(float) / T), np.where(z["multi"][k][:, None], lsm(z["cent"][k].astype(float) / T), 0.0)
            read[s] = p, c
    whole = {s: p + 0.15 * (c - c.mean(1, keepdims=True)) for s, (p, c) in read.items()}
    size = pd.Series(r.groups[clean] if hasattr(r, "groups") else prompt[clean]).map(pd.Series(r.groups[clean] if hasattr(r, "groups") else prompt[clean]).value_counts()).to_numpy()
    g = rows[(rows.setting == "own") & (rows.role == "x")].drop_duplicates("item").set_index("item")
    close = info[info.kind == "own2"].reset_index(drop=True)
    grp = np.load(S + "/fe_s3/terms.npz", allow_pickle=False)["groups"][clean]
    cl = pd.Series(grp).map(dict(zip(close.group, close.close))).to_numpy()
    print("1. the reader alone")
    for s in whole:
        print(f"   {s:5s} BA {ba(whole[s]):.4f} NLL {nll(whole[s]):.4f}" + ("" if s == "own" else "   against own: " + against(whole[s], whole["own"])))
    d = {s: (-lsm(whole[s])[clean, y[clean]]) for s in whole}
    for name, k in (("alone in their group", size == 1), ("pairs", size == 2), ("three or more", size >= 3), ("twin closer than 0.42", cl > 0.42), ("others", cl <= 0.42)):
        i = clean[k]
        print(f"   {name:24s} {k.sum():4d} rows   accuracy " + "  ".join(f"{s} {np.mean(whole[s][i].argmax(1) == y[i]):.4f}" for s in whole) + "   NLL " + "  ".join(f"{s} {d[s][k].mean():.4f}" for s in whole))
    print("2. inside the mix")
    a, b = names.index("bicl_phi4"), names.index("bicl_phi4_cent")
    others = [i for i, m in enumerate(names) if m.startswith("bicl_") and i not in (a, b)]
    for title, w in (("all four readers", w0.copy()), ("Phi-4 the only reader", None)):
        if w is None:
            w = w0.copy()
            w[others] = 0.0
            w[a], w[b] = 0.7, 0.7 * 0.15
        mix = {}
        for s, (p, c) in read.items():
            Z = X.copy()
            Z[a], Z[b] = p - p.mean(1, keepdims=True), c - c.mean(1, keepdims=True)
            mix[s] = np.tensordot(w, Z, 1)
        half = (mix["own"] + mix["own2"]) / 2
        print(f"   {title}: own BA {ba(mix['own']):.4f} NLL {nll(mix['own']):.4f} | own2 {against(mix['own2'], mix['own'])} | own4 {against(mix['own4'], mix['own'])} | own + own2 averaged {against(half, mix['own'])}")
    print("3. the hypothesis test")
    with np.load(f"{folder}/company_hyp.npz", allow_pickle=False) as z:
        t = rows.loc[z["ids"].astype(str)].reset_index()
        lp = lsm(z["plain"].astype(float) / T)
        ce = np.where(z["multi"][:, None], lsm(z["cent"].astype(float) / T), 0.0)
    ix = {l: i for i, l in enumerate(labels)}
    t["h"], t["m"] = t.hyp.map(ix), t.model.map(ix)
    v = {}
    for name, L in (("plain", lp), ("plain + 0.15 centred", lp + 0.15 * (ce - ce.mean(1, keepdims=True)))):
        t["x"] = L[np.arange(len(t)), t.h]                                  # the passage read as the hypothesis (role x)
        t["mate"] = lp[np.arange(len(t)), t.m]                              # a pool answer read as its known author
        own = t[t.role == "x"].set_index("group")
        mates = t[t.role == "mate"].groupby("group").mate.sum()
        for kind, val in ((name, own.x), (name + ", with the answers' own labels", own.x + mates.reindex(own.index).fillna(0.0))):
            e = pd.DataFrame(dict(item=own["item"], h=own.h, v=val))
            e["v"] -= e.groupby("item").v.transform("mean")
            m = np.zeros((n, 18))
            m[e["item"].astype(int), e.h.astype(int)] = e.v
            v[kind] = m
    first = whole["own"]
    have = np.load(S + "/exp134_z.npz", allow_pickle=False)["fresh__z"]
    j = Judge(S)
    b1, b2 = j.base, lsm(j.base + 0.3 * twins.centred(have)[j.new])
    e = t[t.role == "x"]
    for kind, m in v.items():
        i = np.unique(e["item"].to_numpy())
        inside = np.array([y[k] in e.h[e["item"] == k].to_numpy() for k in i])
        i = i[inside]
        cand = np.full((n, 18), -1e9)
        cand[e["item"].astype(int), e.h.astype(int)] = 0.0
        print(f"   {kind}: the true author wins {np.mean((m + cand)[i].argmax(1) == y[i]):.4f} of {len(i)} passages with him among the candidates; the reader without company {np.mean((first + cand)[i].argmax(1) == y[i]):.4f}, the mix "
              f"{np.mean((np.tensordot(w0, X, 1) + cand)[i].argmax(1) == y[i]):.4f}")
        for title, base in (("mix", b1), ("mix + 0.3 x exp134", b2)):
            j.base = base
            print(f"      on {title:20s} {j(m)}")


if __name__ == "__main__":
    main()
