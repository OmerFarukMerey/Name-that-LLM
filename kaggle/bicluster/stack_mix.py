"""The learned mix of the base ensemble (exp131): weights fitted on fresh passages of all 18 classes instead of set by hand.

A stack is a list of parts; a part names its terms with one weight over all classes and one more weight per family of labels for the
split inside that family:

    score(passage, class) = scale * sum_terms [ w * (v - mean over 18) + w_family * (v - mean over the class's family) ]

v is a base member's term as infer.py sums it, a reader's calibrated log-probabilities ("bicl_x") or its centred head's
("bicl_x_cent", zero for a passage read alone). Every passage gets the first part whose readers all read it (the large readers
skip prompt groups that are decided already); without one it keeps the hand-set mix.
"""
import numpy as np

family = lambda label: label.split("-")[0]


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def term(name, LP, BICL):
    """The values of a term, and which passages have it."""
    if name in LP:
        v = np.asarray(LP[name], np.float64)
        return v, np.ones(len(v), bool)
    head = "cent" if name.endswith("_cent") else "plain"
    r = BICL[name[:-5] if head == "cent" else name]
    v = np.asarray(r[head], np.float64)
    if head == "cent":
        v = np.where(np.asarray(r["multi"], bool)[:, None], v, 0.0)
    return v, np.asarray(r["rows"], bool)


def score(part, labels, LP, BICL):
    fams = {}
    for i, l in enumerate(labels):
        fams.setdefault(family(l), []).append(i)
    total, has = 0.0, True
    for name, w, inside in part["terms"]:
        v, rows = term(name, LP, BICL)
        x = w * (v - v.mean(1, keepdims=True))
        for f, u in inside.items():
            i = fams[f]
            x[:, i] += u * (v[:, i] - v[:, i].mean(1, keepdims=True))
        total, has = total + x, has & rows
    return total * part.get("scale", 1.0), has


def apply(P, labels, LP, BICL, stack, log=print):
    """P (rows x 18, the hand-set mix) with the learned mix in place wherever a part's terms are all there."""
    out, left = np.array(P, np.float64), np.ones(len(P), bool)
    for part in stack:
        names = [t[0] for t in part["terms"]]
        missing = [n for n in names if n not in LP and n.removesuffix("_cent") not in BICL]
        if missing:
            log(f"  learned mix: part {part['name']} left out, without {missing}")
            continue
        s, has = score(part, labels, LP, BICL)
        use = left & has & np.isfinite(s).all(1)
        out[use] = np.exp(lsm(s[use]))
        left &= ~use
        log(f"  learned mix: part {part['name']} ({len(names)} terms) on {int(use.sum())} passages")
    assert np.isfinite(out).all() and np.allclose(out.sum(1), 1, atol=1e-6)
    log(f"learned mix: {int((out.argmax(1) != P.argmax(1)).sum())} / {len(P)} decisions differ from the hand-set mix, {int(left.sum())} passages keep it")
    return out
