"""exp131: the ensemble's weights fitted on fresh passages of all 18 classes (ntl-stack-a / -b, jessieyang22's passages, CC0).

Prompt-grouped cross-validation of three mixes of the submissions' members:
  hand     the submissions' mix (readers at share 0.7 with the published weights, centred head 0.15)
  global   one non-negative weight per term
  family   global + one weight per term and family for the split inside it, pulled towards zero (penalty chosen inside the folds)
each for the terms every passage has (`small`: base members + the two fast readers) and for all (`full`), and for the pipeline's
rule (the large readers skip prompt groups that the small mix leaves without a passage below 0.8). Then the test that counts:
weights fitted here, judged on kirderf's 1,460 passages (12 classes, other prompts, other route) with the members both have.
Writes the fitted parts for kaggle/bicluster/stack_mix.py.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp131_fit_stack.py <out.json> <stack dir> [<stack dir> ...] [--style]
--style: passages count by how official they look (exp133b), in the fit and in the choice of the penalty.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import exp095_fresh_blend as F
from exp128_learned_stack import LEAN, W0, load
from exp130_new_readers import fit
import stack_mix as M

S = "/private/tmp/claude-501/s/266829341968/scratchpad"
WEIGHTS = dict(W0, bicl_gemma=0.2652, bicl_olmo=0.1637)
FAST = ("bicl_phi4", "bicl_q14")
LAMS = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


class Data:
    """Terms of the base members and calibrated readers on labelled passages."""

    def __init__(self, labels, y, prompt, LP, BICL):
        self.labels, self.y, self.prompt, self.LP, self.BICL = labels, y, prompt, LP, BICL
        self.cls = np.array(sorted(set(y.tolist())))

    @classmethod
    def stack(cls, dirs):
        LP, BICL, first = {}, {}, None
        for d in map(Path, dirs):
            z, t = np.load(d / "terms.npz", allow_pickle=False), pd.read_csv(d / "fresh_truth.csv", dtype={"id": str})
            labels = z["labels"].astype(str).tolist()
            assert z["ids"].astype(str).tolist() == t.id.tolist() and (first is None or (first[0] == labels and first[1].id.tolist() == t.id.tolist()))
            first = (labels, t)
            LP.update({k[4:]: z[k].astype(np.float64) for k in z.files if k.startswith("lp__")})
            for k in z.files:
                if k.endswith("__plain"):
                    n = k[6:-7]
                    BICL[n] = {f: z[f"bicl__{n}__{f}"].astype(np.float64) for f in ("plain", "cent")}
                    BICL[n].update(multi=z[f"bicl__{n}__multi"].astype(bool), rows=z[f"bicl__{n}__rows"].astype(bool))
        labels, t = first
        return cls(labels, t.model.map({l: i for i, l in enumerate(labels)}).to_numpy(), t.prompt_id.to_numpy(), LP, BICL)

    @classmethod
    def kirderf(cls):
        r = load(S + "/fe_s3", S + "/re_mistral", S + "/qwen32_nf4")
        T = dict({k: v[1] for k, v in F.BICL_W.items()}, bicl_qwen32=0.98)
        BICL = {n: dict(plain=F.lsm(p / T[n]), cent=F.lsm(c / T[n]), multi=m, rows=np.ones(len(r.y), bool)) for n, (p, c, m) in r.bicl.items() if n in WEIGHTS}
        return cls(r.labels, r.y, r.prompt, r.lp, BICL)

    def terms(self, readers):
        """[terms, rows, classes] centred over the classes, their names, the submissions' weights."""
        base = [k for k, v in self.LP.items() if abs(v).max() > 0 and not any(k == d or k.startswith(d + "_") for d in LEAN)]
        tot = sum(WEIGHTS[n] for n in readers)
        names = base + [n + h for n in readers for h in ("", "_cent")]
        w = [0.3 / len(base)] * len(base) + [0.7 * WEIGHTS[n] / tot * c for n in readers for c in (1.0, 0.15)]
        X = np.stack([M.term(n, self.LP, self.BICL)[0] for n in names])
        return X - X.mean(2, keepdims=True), names, np.array(w)

    def ba(self, s, rows=None, inside=False):
        c = self.cls
        p = c[s[:, c].argmax(1)] if inside else s.argmax(1)
        y = self.y if rows is None else self.y[rows]
        p = p if rows is None else p[rows]
        return float(np.mean([(p[y == k] == k).mean() for k in c if (y == k).any()]))

    def nll(self, s, inside=False):
        c = self.cls if inside else np.arange(len(self.labels))
        lp = F.lsm(s[:, c])
        return float(-lp[np.arange(len(self.y)), np.searchsorted(c, self.y)].mean())

    def boots(self, n=300):
        ups = np.unique(self.prompt)
        where = {p: np.flatnonzero(self.prompt == p) for p in ups}
        rng = np.random.default_rng(1)
        return [np.concatenate([where[p] for p in rng.choice(ups, len(ups))]) for _ in range(n)]


def blocks(X, labels):
    """X, then one copy per family holding only the split inside it."""
    fam = [M.family(l) for l in labels]
    names, parts = [f for f in sorted(set(fam)) if fam.count(f) > 1], []
    for f in names:
        i = [k for k, v in enumerate(fam) if v == f]
        P = np.zeros_like(X)
        P[:, :, i] = X[:, :, i] - X[:, :, i].mean(2, keepdims=True)
        parts.append(P)
    return np.concatenate([X] + parts), names


def fit_family(XF, y, w0, n, lam, weight=None):
    k = len(w0)
    g = fit(XF[:k], y, w0, np.maximum(w0, 0.02), 1e-3, nonneg=k, weight=weight)
    size = np.concatenate([np.maximum(g, 0.02)] * (1 + n))
    return g, fit(XF, y, np.concatenate([g, np.zeros(k * n)]), size, lam, weight=weight)


def choose(XF, y, prompt, w0, n, seed=0, weight=None):
    """The penalty by four prompt-grouped folds inside the given passages. weight: how much every passage counts."""
    u = np.ones(len(y)) if weight is None else weight / weight.mean()
    ups = np.unique(prompt)
    fold = dict(zip(ups, np.random.default_rng(seed).permutation(len(ups)) % 4))
    k = np.array([fold[p] for p in prompt])
    loss = []
    for lam in LAMS:
        v = 0.0
        for f in range(4):
            a, b = k != f, k == f
            s = np.tensordot(fit_family(XF[:, a], y[a], w0, n, lam, None if weight is None else weight[a])[1], XF[:, b], 1)
            v += -(u[b] * F.lsm(s)[np.arange(b.sum()), y[b]]).sum()
        loss.append(v / len(y))
    return LAMS[int(np.argmin(loss))], loss


def cross(D, readers, reps=2, K=8, weight=None):
    X, names, w0 = D.terms(readers)
    XF, fams = blocks(X, D.labels)
    ups, out = np.unique(D.prompt), {"hand": [np.tensordot(w0, X, 1)] * reps, "global": [], "family": []}
    picked = []
    for rep in range(reps):
        fold = dict(zip(ups, np.random.default_rng(rep).permutation(len(ups)) % K))
        k = np.array([fold[p] for p in D.prompt])
        g, h = np.zeros(X.shape[1:]), np.zeros(X.shape[1:])
        for f in range(K):
            a, b = k != f, k == f
            u = None if weight is None else weight[a]
            lam, _ = choose(XF[:, a], D.y[a], D.prompt[a], w0, len(fams), seed=f, weight=u)
            picked.append(lam)
            wg, wf = fit_family(XF[:, a], D.y[a], w0, len(fams), lam, u)
            g[b], h[b] = np.tensordot(wg, X[:, b], 1), np.tensordot(wf, XF[:, b], 1)
        out["global"].append(g), out["family"].append(h)
    return out, {l: picked.count(l) for l in LAMS}


def official_likeness(D, ids, low=0.1, high=6.0):
    """How much a stack passage looks like the competition's own (exp133b), 1 on average for every author."""
    st = pd.read_parquet(S + "/extraout/stack_rows.parquet")
    u = np.load(S + "/judge_style.npz")["stack"][pd.Series(range(len(st)), index=st.id).loc[ids].to_numpy()]
    by = lambda v: pd.Series(v).groupby(D.y).transform("mean").to_numpy()
    u = np.exp(np.clip(u - by(u), -3, 3))
    return np.clip(u / by(u), low, high)


def part(name, D, readers, family=True, weight=None):
    X, names, w0 = D.terms(readers)
    XF, fams = blocks(X, D.labels)
    lam, loss = choose(XF, D.y, D.prompt, w0, len(fams), weight=weight)
    g, w = fit_family(XF, D.y, w0, len(fams), lam, weight)
    w = w if family else np.concatenate([g, np.zeros(len(g) * len(fams))])
    n = len(names)
    terms = [[names[i], float(w[i]), {f: float(w[n * (1 + j) + i]) for j, f in enumerate(fams)} if family else {}] for i in range(n)]
    s, _ = M.score(dict(terms=terms), D.labels, D.LP, D.BICL)
    assert np.abs(s - np.tensordot(w, XF, 1)).max() < 1e-8                # the module computes what was fitted
    return dict(name=name, terms=terms, scale=1.0, lam=lam), (names, w0, g, w, fams)


def compare(D, ref, new, boots, inside=False):
    pr = [(D.cls[s[:, D.cls].argmax(1)] if inside else s.argmax(1)) for s in (ref, new)]
    b = lambda p, i: np.mean([(p[i][D.y[i] == c] == c).mean() for c in D.cls if (D.y[i] == c).any()])
    d = [b(pr[1], i) - b(pr[0], i) for i in boots]
    return (f"{D.ba(new, inside=inside) - D.ba(ref, inside=inside):+.4f} [{np.quantile(d, .05):+.4f}, {np.quantile(d, .95):+.4f}] "
            f"fixed {int(((pr[1] == D.y) & (pr[0] != D.y)).sum())} broken {int(((pr[1] != D.y) & (pr[0] == D.y)).sum())}")


def main():
    out_file, dirs = sys.argv[1], [a for a in sys.argv[2:] if a != "--style"]
    D, V = Data.stack(dirs), Data.kirderf()
    weight = official_likeness(D, pd.read_csv(dirs[0] + "/fresh_truth.csv", dtype={"id": str}).id.tolist()) if "--style" in sys.argv else None
    readers = [n for n in WEIGHTS if n in D.BICL]
    readers = [n for n in ("bicl_phi4", "bicl_q14", "bicl_mistral", "bicl_gemma", "bicl_qwen32", "bicl_olmo") if n in readers]
    bs = D.boots()
    print(len(D.y), "passages,", len(np.unique(D.prompt)), "prompts,", len(D.cls), "classes; readers", readers)
    print("\nalone (balanced accuracy)")
    X, names, _ = D.terms(readers)
    for n, x in zip(names, X):
        r = [(x.argmax(1)[D.y == c] == c).mean() for c in D.cls]
        print(f"  {n:18s} {np.mean(r):.4f} | " + " ".join(f"{D.labels[c]}:{v:.2f}" for c, v in zip(D.cls, r)))
    res = {}
    for name, rs in (("small", list(FAST)), ("full", readers)):
        res[name], lams = cross(D, rs, weight=weight)
        hand = res[name]["hand"][0]
        print(f"\n{name}: {len(rs)} readers; penalties chosen {lams}")
        for k, v in res[name].items():
            print(f"  {k:7s} BA {np.mean([D.ba(s) for s in v]):.4f}  NLL {np.mean([D.nll(s) for s in v]):.4f}" + ("" if k == "hand" else "  minus hand " + compare(D, hand, v[0], bs)))
        best = res[name]["family"][0]
        rec = lambda s: np.array([(s.argmax(1)[D.y == c] == c).mean() for c in D.cls])
        print("  recall hand -> family:", {D.labels[c]: (round(a, 2), round(b, 2)) for c, a, b in zip(D.cls, rec(hand), rec(best))})
    # the pipeline: large readers only in prompt groups with a passage below 0.8 (stand-in for the groups: the passages themselves)
    p = np.exp(F.lsm(res["small"]["hand"][0] / 1.15)).max(1) < 0.8
    pipe = {k: np.where(p[:, None], res["full"][k][0], res["small"][k][0]) for k in ("hand", "global", "family")}
    print(f"\nlarge readers on the {p.mean():.3f} open passages: " + "; ".join(f"{k} {D.ba(s):.4f}" + ("" if k == "hand" else " " + compare(D, pipe["hand"], s, bs)) for k, s in pipe.items()))
    # transfer to the other fresh set
    common = [n for n in readers if n in V.BICL]
    vb = V.boots()
    XV, nv, w0 = V.terms(common)
    hand = np.tensordot(w0, XV, 1)
    print(f"\nfitted here, judged on {len(V.y)} passages of kirderf ({len(V.cls)} classes) with the common members {common}")
    print(f"  hand    BA {V.ba(hand):.4f}, inside its classes {V.ba(hand, inside=True):.4f}, NLL inside {V.nll(hand, True):.4f}")
    for fam in (False, True):
        q, _ = part("t", D, common, family=fam, weight=weight)
        s, _ = M.score(q, V.labels, V.LP, V.BICL)
        print(f"  {'family' if fam else 'global':7s} BA {V.ba(s):.4f}, inside {V.ba(s, inside=True):.4f}, NLL inside {V.nll(s, True):.4f} | all 18 {compare(V, hand, s, vb)} | inside {compare(V, hand, s, vb, True)}")
    parts = []
    for name, rs in (("full", readers), ("small", list(FAST))):
        q, (names, w0, g, w, fams) = part(name, D, rs, weight=weight)
        parts.append(q)
        print(f"\n{name}: penalty {q['lam']:g}; term, hand-set, global | family weights " + " ".join(fams))
        for i, n in enumerate(names):
            print(f"  {n:18s} {w0[i]:.3f} {g[i]:.3f} | {w[i]:.3f} " + " ".join(f"{w[len(names) * (1 + j) + i]:+.3f}" for j in range(len(fams))))
    Path(out_file).write_text(json.dumps(parts, indent=1))
    print("\nwrote", out_file)


if __name__ == "__main__":
    main()
