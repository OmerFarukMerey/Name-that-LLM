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
--reader <name>=<eval_*.npz of a TPU session>[:plain|alone|shown|both] (may be repeated): retrained readers, see take_in. A new one gets a
part of its own in front: the passages it did not read fall back to the part without it.
--lp <name>=<pred_*.npz of exp150b>: a further member of the base blend (the own n-gram model); weight 0 in the hand-set mix.
--votes <votes.npz of ntl-twins-model>: the topic-twin votes as a member too. With either, the file holds the parts with these members
first and the parts without them behind: a submission that lacks one falls back.
"""
import json
import os
import re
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
# members the hand-set mix does not have: where the fit starts and how far it may go cheaply (exp150e, exp137)
PRIOR = {"ngram": 0.3, "votes": 0.3, "mbert": 0.3}
start_of = lambda names, w: np.array([PRIOR.get(n, v) if v == 0 else v for n, v in zip(names, w)])
LAMS = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)
# the submissions run without these: stack_mix leaves out a part with a term that is not there, so no weight may be fitted for them.
# STACK_ALL=1 keeps them, to measure what they would add.
DROPPED = () if os.environ.get("STACK_ALL") else ("deb", "bicl_olmo")
kept = lambda name: not any(name == d or name.startswith(d + "_") for d in DROPPED)


class Data:
    """Terms of the base members and calibrated readers on labelled passages."""

    def __init__(self, labels, y, prompt, LP, BICL):
        self.labels, self.y, self.prompt, self.LP, self.BICL, self.extra = labels, y, prompt, LP, BICL, []
        self.cls = np.array(sorted(set(y.tolist())))

    @classmethod
    def stack(cls, dirs):
        LP, BICL, first = {}, {}, None
        for d in map(Path, dirs):
            z, t = np.load(d / "terms.npz", allow_pickle=False), pd.read_csv(d / "fresh_truth.csv", dtype={"id": str})
            labels = z["labels"].astype(str).tolist()
            assert z["ids"].astype(str).tolist() == t.id.tolist() and (first is None or (first[0] == labels and first[1].id.tolist() == t.id.tolist()))
            first = (labels, t)
            LP.update({k[4:]: z[k].astype(np.float64) for k in z.files if k.startswith("lp__") and kept(k[4:])})
            for k in z.files:
                if k.endswith("__plain") and kept(k[6:-7]):
                    n = k[6:-7]
                    BICL[n] = {f: z[f"bicl__{n}__{f}"].astype(np.float64) for f in ("plain", "cent")}
                    BICL[n].update(multi=z[f"bicl__{n}__multi"].astype(bool), rows=z[f"bicl__{n}__rows"].astype(bool))
        labels, t = first
        return cls(labels, t.model.map({l: i for i, l in enumerate(labels)}).to_numpy(), t.prompt_id.to_numpy(), LP, BICL)

    @classmethod
    def kirderf(cls):
        r = load(S + "/fe_s3", S + "/re_mistral", S + "/qwen32_nf4")
        T = dict({k: v[1] for k, v in F.BICL_W.items()}, bicl_qwen32=0.98)
        BICL = {n: dict(plain=F.lsm(p / T[n]), cent=F.lsm(c / T[n]), multi=m, rows=np.ones(len(r.y), bool)) for n, (p, c, m) in r.bicl.items() if n in WEIGHTS and kept(n)}
        return cls(r.labels, r.y, r.prompt, {k: v for k, v in r.lp.items() if kept(k)}, BICL)

    def terms(self, readers):
        """[terms, rows, classes] centred over the classes, their names, the submissions' weights."""
        base = [k for k, v in self.LP.items() if abs(v).max() > 0 and k not in self.extra and not any(k == d or k.startswith(d + "_") for d in LEAN)]
        tot = sum(WEIGHTS[n] for n in readers)
        names = base + self.extra + [n + h for n in readers for h in ("", "_cent")]
        w = [0.3 / len(base)] * len(base) + [0.0] * len(self.extra) + [0.7 * WEIGHTS[n] / tot * c for n in readers for c in (1.0, 0.15)]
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


R27_W = 2.2                                                             # infer.py's weight of the public 27B stage inside the base blend


def reading(path, ids, which="both", rows="stack"):
    """One reading of a TPU session's evaluation file (tpu_run.py) for the given passages: dict(plain, cent, multi). which: plain (with the
    rest of the group), alone (27B reader only), shown (beside labelled answers, where some were found, else plain), both (their mean)."""
    with np.load(path, allow_pickle=False) as z:
        i = pd.Series(range(len(z[rows + "__ids"])), index=z[rows + "__ids"].astype(str)).loc[ids].to_numpy()
        plain, cent, multi = (z[f"{rows}__{k}"][i] for k in ("plain", "cent", "multi"))
        hybrid = rows + "__fwd" in z.files
        has = z[rows + "__has"][i] if rows + "__has" in z.files else np.zeros(len(i), bool)
        shown = np.where(has[:, None], z[rows + "__shown"][i], plain) if has.any() else plain
        y = z[rows + "__y"][i]
    plain, cent, shown = (v.astype(np.float64) for v in (plain, cent, shown))
    if which == "alone":
        assert hybrid, "only the 27B reader reads every passage alone in the evaluation"
        v = cent
    else:
        v = {"plain": plain, "shown": shown, "both": (plain + shown) / 2}[which]
    return dict(plain=F.lsm(v), cent=np.zeros_like(cent) if hybrid else F.lsm(cent), multi=multi & (not hybrid), rows=np.ones(len(i), bool)), y


def take_in(D, ids, specs, rows="stack"):
    """specs: ["bicl_q38=<eval file>:both", "r27=<eval file>:alone", ...]: a reader of the mix is replaced, another one added; "r27"
    stands for the public 27B stage of the base blend."""
    for s in specs:
        name, rest = s.split("=", 1)
        path, which = rest.rsplit(":", 1) if rest.rsplit(":", 1)[-1] in ("plain", "alone", "shown", "both") else (rest, "both")
        r, y = reading(path, ids, which, rows)
        assert (y == D.y).all(), "other rows or another order of the labels"
        if name == "r27":
            D.LP["r27"] = R27_W * r["plain"]
        else:
            D.BICL[name] = r
            WEIGHTS.setdefault(name, 0.6)
    return D


def add_lp(D, ids, specs, rows="stack"):
    """specs: ["ngram=<pred_*.npz>", ...]: log-probabilities of a further base member for the given passages."""
    for s in specs:
        name, path = s.split("=", 1)
        with np.load(path, allow_pickle=False) as z:
            i = pd.Series(range(len(z[rows + "__id"])), index=z[rows + "__id"].astype(str)).loc[ids].to_numpy()
            assert z["labels"].astype(str).tolist() == list(D.labels)
            D.LP[name] = F.lsm(z[rows][i].astype(np.float64))
        D.extra.append(name)
    return D


def add_votes(D, ids, path, rows="stack"):
    """The topic-twin votes (additive scores) as a base member "votes"; kirderf's rows: the votes of the local index (exp134i)."""
    import twins

    with np.load(path, allow_pickle=False) as z:
        i = pd.Series(range(len(z[rows + "__ids"])), index=z[rows + "__ids"].astype(str)).loc[ids].to_numpy()
        assert z["labels"].astype(str).tolist() == list(D.labels)
        D.LP["votes"] = twins.combine(*(z[f"{rows}__{k}"][i].astype(np.float64) for k in ("linear", "trees", "trees_family")), D.labels)
    D.extra.append("votes")
    return D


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
    if D.extra:                                             # the hand-set mix with the new members simply added
        out = {"hand": out["hand"], "hand + new": [np.tensordot(start_of(names, w0), X, 1)] * reps, "global": [], "family": []}
    w0 = start_of(names, w0)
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
    w0 = start_of(names, w0)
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
    args, new = sys.argv[2:], []
    while "--reader" in args:
        i = args.index("--reader")
        new.append(args[i + 1])
        del args[i : i + 2]
    lps = []
    while "--lp" in args:
        i = args.index("--lp")
        lps.append(args[i + 1])
        del args[i : i + 2]
    votes = args.pop(args.index("--votes") + 1) if "--votes" in args else None
    out_file, dirs = sys.argv[1], [a for a in args if a not in ("--style", "--votes")]
    D, V = Data.stack(dirs), Data.kirderf()
    ids = pd.read_csv(dirs[0] + "/fresh_truth.csv", dtype={"id": str}).id.tolist()
    weight = official_likeness(D, ids) if "--style" in sys.argv else None
    old = [n for n in ("bicl_phi4", "bicl_q14", "bicl_mistral", "bicl_gemma", "bicl_qwen32", "bicl_olmo") if n in D.BICL]
    if new:
        take_in(D, ids, new)
        take_in(V, pd.read_csv(S + "/fe_s3/fresh_truth.csv", dtype={"id": str}).id.tolist(), new, "fresh")
    if lps:                                                 # kirderf's rows: a fit without his passages, if there is one beside the file
        add_lp(D, ids, lps)
        add_lp(V, pd.read_csv(S + "/fe_s3/fresh_truth.csv", dtype={"id": str}).id.tolist(), [re.sub(r"pred_full_\w+\.npz", "pred_nokird_plain.npz", s) for s in lps], "fresh")
    if votes:
        add_votes(D, ids, votes)
        z = np.load(S + "/exp134i_z.npz")
        assert (z["fresh__y"] == V.y).all()
        V.LP["votes"] = z["fresh__z"].astype(np.float64)
        V.extra.append("votes")
    added = [n for n in D.BICL if n not in old]
    readers = old + added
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
    plan = ([("all", readers)] if added else []) + [("full", old), ("small", list(FAST))]
    plan = [(n + ("+" if D.extra else ""), rs, True) for n, rs in plan] + ([(n, rs, False) for n, rs in plan] if D.extra else [])
    extra = D.extra
    for name, rs, more in plan:
        D.extra = extra if more else []
        gone = {k: D.LP.pop(k) for k in extra} if not more else {}
        q, (names, w0, g, w, fams) = part(name, D, rs, weight=weight)
        D.LP.update(gone)
        parts.append(q)
        print(f"\n{name}: penalty {q['lam']:g}; term, hand-set, global | family weights " + " ".join(fams))
        for i, n in enumerate(names):
            print(f"  {n:18s} {w0[i]:.3f} {g[i]:.3f} | {w[i]:.3f} " + " ".join(f"{w[len(names) * (1 + j) + i]:+.3f}" for j in range(len(fams))))
    Path(out_file).write_text(json.dumps(parts, indent=1))
    print("\nwrote", out_file)


if __name__ == "__main__":
    main()
