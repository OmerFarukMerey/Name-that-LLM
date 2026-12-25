"""exp146: what should be read, by whom and how often, inside the nine hours? Accuracy and T4 time of reading plans on the stack passages.

A plan is a list of steps (reader, reading, threshold): the step reads the prompt groups that still hold a passage below the threshold
in the mix so far (1: everything), as the notebook does. Every passage is scored with learned weights over exactly the readers that read
it (cross-validated by prompt, exp131), so a plan is judged as it would run. Seconds are for 4,000 passages on two T4s, from the logs:
load time and tokens per second of every reader, tokens counted on these passages (labelled answers included).

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp146_plan.py <scratch dir> <plans.json> <stack dir> [<stack dir> ...]
        [--reader <name>=<eval_*.npz>:<reading> ...] [--votes <votes.npz>] [--style]
plans.json: {"title": [["bicl_phi4", 1.0], ["bicl_mistral", 0.8], ...], ...}; a name may be a published reader or one given by --reader
(several readings of one retrained reader are given different names, e.g. bicl_q38_alone=...:alone, bicl_q38_both=...:both).
"""
import json
import sys

import numpy as np
import pandas as pd

import exp095_fresh_blend as F
import exp131_fit_stack as E
import twins

N = 4000
# seconds to load, tokens per second
SPEED = {"phi4": (150, 881), "q14": (110, 906), "mistral": (300, 499), "gemma": (270, 337), "qwen32": (270, 248), "olmo": (280, 240), "q38": (300, 380)}
OVER = 14                                                               # tokens around a passage in a cluster

args, new = sys.argv[1:], []
while "--reader" in args:
    i = args.index("--reader")
    new.append(args[i + 1])
    del args[i : i + 2]
votes = None
if "--votes" in args:
    i = args.index("--votes")
    votes = args[i + 1]
    del args[i : i + 2]
style = "--style" in args
S, plans, dirs = args[0], json.load(open(args[1])), [a for a in args[2:] if a != "--style"]
D = E.Data.stack(dirs)
ids = pd.read_csv(dirs[0] + "/fresh_truth.csv", dtype={"id": str}).id.tolist()
st = pd.read_parquet(S + "/extraout/stack_rows.parquet").set_index("id").loc[ids]
u = E.official_likeness(D, ids)
group = np.unique(st["group"], return_inverse=True)[1]
tokens = st.text.str.split().str.len().to_numpy(float) * 1.35 + OVER
reading, shown_cost = {}, {}
for spec in new:
    name, rest = spec.split("=", 1)
    path, which = rest.rsplit(":", 1)
    r, y = E.reading(path, ids, which)
    assert (y == D.y).all()
    D.BICL[name] = r
    E.WEIGHTS.setdefault(name, 0.6 if "q38" in name else 0.3)
    reading[name] = which
size = np.bincount(group)[group]
answers = 7.0


def cost(name, rows):
    """Seconds of a step that reads these passages of the stack set, scaled to N passages."""
    kind = next(k for k in SPEED if k in name)
    load, speed = SPEED[kind]
    which = reading.get(name, "plain")
    t = tokens[rows]
    k = np.minimum(size[rows], 4)
    beside = t + (answers if kind == "q38" else 4.0) * (tokens.mean() + 8) / k                # labelled answers, shared by a cluster
    both_orders = 2.0 if kind == "q38" and which != "alone" else 1.0                           # the 27B reader reads a group forwards and backwards
    total = {"alone": t.sum(), "plain": both_orders * np.where(size[rows] > 1, 1.0, 1 / both_orders).dot(t), "shown": beside.sum()}
    total["both"] = total["plain"] + total["shown"]
    return load + total[which] * N / len(D.y) / speed


cache = {}


def fitted(names):
    """Out-of-fold scores of the learned weights over the base members and these readers."""
    key = tuple(sorted(names))
    if key not in cache:
        out, _ = E.cross(D, list(key), reps=1, weight=u if style else None)
        cache[key] = out["family"][0], out["hand"][0]
    return cache[key]


def run(plan):
    score = None
    have, reached = [], np.ones(len(D.y), bool)
    seconds, share = 0.0, []
    base = [n for n, t in plan if t >= 1.0]
    learned, hand = fitted(base)
    score, seen = learned.copy(), hand.copy()
    seconds += sum(cost(n, np.arange(len(D.y))) for n in base)
    have = list(base)
    for name, limit in [(n, t) for n, t in plan if t < 1.0]:
        p = np.exp(F.lsm(seen / 1.15)).max(1)
        open_ = np.isin(group, np.unique(group[p < limit])) & reached
        have.append(name)
        learned, hand = fitted(have)
        rows = np.flatnonzero(open_)
        score[rows], seen[rows] = learned[rows], hand[rows]
        seconds += cost(name, rows)
        share.append(f"{name.replace('bicl_', '')} {open_.mean():.2f}")
        reached = open_
    return score, seconds, share


ba = lambda s, w=None: float(np.mean([np.average(s[D.y == c].argmax(1) == c, weights=None if w is None else w[D.y == c]) for c in D.cls]))
V = None
if votes:
    q = np.load(votes, allow_pickle=False)
    i = pd.Series(range(len(q["stack__ids"])), index=q["stack__ids"].astype(str)).loc[ids].to_numpy()
    V = twins.combine(*(q[f"stack__{k}"][i].astype(float) for k in ("linear", "trees", "trees_family")), D.labels)
first = None
for title, plan in plans.items():
    s, sec, share = run([(n, float(t)) for n, t in plan])
    s = s if V is None else s + 0.4 * V
    first = s if first is None else first
    print(f"{title:44s} {sec / 60:5.0f} min | BA {ba(s):.4f} ({ba(s) - ba(first):+.4f}) | official style {ba(s, u):.4f} ({ba(s, u) - ba(first, u):+.4f}) | NLL {D.nll(s):.4f} | {', '.join(share)}", flush=True)
