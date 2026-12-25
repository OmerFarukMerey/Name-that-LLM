"""exp149: what every late stage of the submission does to the current mix, on the 18-class stack passages (build_stack_late.py).

Stage by stage: accuracy, plain and weighted towards the official style (exp133b), with prompt bootstraps, what was changed, fixed and
broken, and where (vendor kept or not). Then the weights of the stages that keep their numbers are replayed: the sibling residual, the
GPT class-tag reader, the ATLAS pairs, and with the GLM run the likelihood member and the sibling odds.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp149_late_stages.py <scratch dir> <output folder of ntl-stack-late or -glm>
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

S, OUT = sys.argv[1], sys.argv[2]
LATE = OUT + "/late"
t = pd.read_csv(OUT + "/fresh_truth.csv", dtype={"id": str})
q = np.load(LATE + "/scores.npz", allow_pickle=False)
labels = q["labels"].astype(str).tolist()
L = {l: i for i, l in enumerate(labels)}
y, prompt = t.model.map(L).to_numpy(), t.prompt_id.to_numpy()
fam = np.array([l.split("-")[0] for l in labels])
st = pd.read_parquet(S + "/extraout/stack_rows.parquet")
u = np.load(S + "/judge_style.npz")["stack"][pd.Series(range(len(st)), index=st.id).loc[t.id].to_numpy()]
by = lambda v: pd.Series(v).groupby(y).transform("mean").to_numpy()
u = np.exp(np.clip(u - by(u), -3, 3))
u = np.clip(u / by(u), 0.1, 6)
ups = np.unique(prompt)
where = {p: np.flatnonzero(prompt == p) for p in ups}
rng = np.random.default_rng(1)
boots = [np.concatenate([where[p] for p in rng.choice(ups, len(ups))]) for _ in range(400)]


def ba(p, w=None, i=slice(None)):
    ok, c = (p[i] == y[i]).astype(float), y[i]
    w = np.ones(len(c)) if w is None else w[i]
    return float(np.sum(np.bincount(c, ok * w, 18) / np.maximum(np.bincount(c, w, 18), 1e-9)) / (np.bincount(c, minlength=18) > 0).sum())


def against(p, ref):
    d, dw = ([ba(p, w, i) - ba(ref, w, i) for i in boots] for w in (None, u))
    ch = p != ref
    keep = fam[p] == fam[ref]
    return (f"BA {ba(p) - ba(ref):+.4f} (se {np.std(d):.4f}), official style {ba(p, u) - ba(ref, u):+.4f} (se {np.std(dw):.4f}) | changed {ch.sum()}, "
            f"fixed {((p == y) & (ref != y)).sum()}, broken {((p != y) & (ref == y)).sum()} | inside a vendor {(ch & keep).sum()}: +{((p == y) & (ref != y) & keep).sum()} -{((p != y) & (ref == y) & keep).sum()}")


stages = json.load(open(LATE + "/stages.json"))
P = [pd.read_parquet(f"{LATE}/stage_{k}.parquet").set_index("id").model.loc[t.id].map(L).to_numpy() for k in range(len(stages))]
print(len(y), "passages,", len(ups), "prompts\n")
print(f"{'stage':52s} BA     official style")
for k, (name, b) in enumerate(stages):
    assert abs(ba(P[k]) - b) < 1e-4
    print(f"{name:52s} {ba(P[k]):.4f} {ba(P[k], u):.4f}" + (f" | against the stage before: {against(P[k], P[k - 1])}" if k else ""))
print(f"{'all late stages together':52s}               | against the base mix: {against(P[-1], P[0])}")
rec = lambda p: np.array([(p[y == c] == c).mean() for c in range(18)])
print("\nrecall: base mix -> end:", {labels[c]: (round(a, 2), round(b, 2)) for c, a, b in zip(range(18), rec(P[0]), rec(P[-1]))})

base, refined, post = (q[k].astype(float) for k in ("base", "refined", "post"))
print("\nsibling residual alone, share of its step:")
for a in (0, 0.5, 1, 2, 4):
    p = (base + a * (refined - base)).argmax(1)
    print(f"  {a:3.1f}: {against(p, base.argmax(1))}")
names = [n for n, _ in stages]
k = names.index("GPT class-tag reader")
parts = sorted(glob.glob(OUT + "/clm/out_*.npz"))
if parts:
    ids, prob = [], []
    for f in parts:
        with np.load(f, allow_pickle=False) as z:
            ok = z["ok"].astype(bool)
            ids += z["ids"].astype(str)[ok].tolist()
            prob.append(z["p"][ok])
    prob = np.log(np.concatenate(prob).astype(float) + 1e-9)
    ix = pd.Series(range(len(t)), index=t.id).loc[ids].to_numpy()
    G = [L[c] for c in ("gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra")]
    src = post if bool(q["applied"]) else base
    truly = np.isin(y[ix], G)
    print(f"\nGPT class-tag reader: {len(ix)} passages routed, {truly.mean():.2f} of them by one of its four classes; alone right on {(np.array(G)[prob.argmax(1)] == y[ix])[truly].mean():.3f}, the mix on {(np.array(G)[src[ix][:, G].argmax(1)] == y[ix])[truly].mean():.3f}")
    for w in (0, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 1.0):
        p = P[k - 1].copy()
        p[ix] = np.array(G)[(src[ix][:, G] + w * prob).argmax(1)]
        print(f"  weight {w:4.2f}: {against(p, P[k - 1])}")
if glob.glob(LATE + "/compare_0.npz"):
    k = names.index("ATLAS pairs and cross-family review")
    d = pd.read_parquet(LATE + "/duels_0.parquet")
    z = np.load(LATE + "/compare_0.npz")
    n = len(z["pairs"])
    ix = pd.Series(range(len(t)), index=t.id).loc[d.id[:n]].to_numpy()
    a, b = z["pairs"].T
    cur = P[k - 1]
    assert (cur[ix] == a).all()
    s = refined
    gap = s[ix, a] - s[ix, b]
    print(f"\nATLAS pairs: {n} passages, {(y[ix] == a).mean():.2f} by the first and {(y[ix] == b).mean():.2f} by the second author; the pair reader alone right on {np.where(z['delta'] > 0, y[ix] == b, y[ix] == a)[(y[ix] == a) | (y[ix] == b)].mean():.3f} of these, the mix on {(y[ix] == a)[(y[ix] == a) | (y[ix] == b)].mean():.3f}")
    for w in (0, 0.1, 0.2, 0.3, 0.44, 0.6, 0.9):
        p = cur.copy()
        p[ix] = np.where(w * z["delta"] > gap, b, a)
        print(f"  weight {w:4.2f} (against the refined scores): {against(p, cur)}")
if bool(q["applied"]):
    g = np.load(LATE + "/glm_member.npz", allow_pickle=False)
    order = [g["labels"].astype(str).tolist().index(l) for l in labels]
    sel, ll = g["sel"], g["ll"][:, order].astype(float)
    print(f"\nGLM likelihood member: {len(sel)} passages read; alone right on {(ll.argmax(1) == y[sel]).mean():.3f} of them, the mix on {(base[sel].argmax(1) == y[sel]).mean():.3f}")
    glm = [L["glm-5.3"], L["glm-5.3-flash"]]
    rest = [c for c in range(18) if c not in glm]
    m3 = np.zeros_like(ll)                                       # GLM classes against the rest only (v1_stage.marginal_logodds)
    o = np.log(np.exp(ll[:, rest]).mean(1))
    m3[:, glm] = ll[:, glm] - o[:, None]
    for name, x in (("all 18 classes", ll), ("GLM classes against the rest", m3)):
        for w in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
            z = base.copy()
            z[sel] += w * x
            print(f"  {name}, weight {w:3.1f}: {against(z.argmax(1), base.argmax(1))}")
    print(f"  the stage as submitted:              {against(post.argmax(1), base.argmax(1))}")
