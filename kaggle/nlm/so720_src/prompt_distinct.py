"""Ours (Name-that-LLM experiments/exp075_prompt_distinct.py): one label per prompt.

Train is a full 150 x 18 board (each prompt answered once by every model) and the hidden test keeps 1-3 answers per
prompt, so two answers to one prompt should carry two different labels. Test texts are linked when the TF-IDF cosine of
their words (1-2 grams, English stop words, sublinear tf, min_df 2, fitted on train + test) exceeds TAU. Inside a linked
component of 2..MAX_SIZE texts, the texts that share a label are re-assigned jointly over their TOP best labels by the
GLM stage's post log-probs (the other texts of the component keep theirs, all labels distinct), and only when the best
distinct assignment costs less than DELTA. Scores are in T' units (T' x post, T' = the stage's temperature to the
member's entropy_ref), so DELTA means the same whatever the stack's sharpness.
"""
import itertools

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer

TAU, DELTA, TOP, MAX_SIZE = 0.20, 3.0, 4, 6


def entropy(z):
    return float(-(np.exp(z) * z).sum(1).mean())


def match_temperature(z, h_ref):
    lo, hi = 1e-3, 1e3
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if entropy(log_softmax(z * mid, 1)) > h_ref else (lo, mid)
    return float(np.sqrt(lo * hi))


def link(texts, fit_texts, tau=TAU):
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, stop_words="english")
    vec.fit(list(fit_texts) + list(texts))
    m = vec.transform(texts)
    adj = ((m @ m.T) > tau).tocsr()
    adj.setdiag(False)
    adj.eliminate_zeros()
    return adj


def distinct(pred, scores, adj, delta=DELTA, top=TOP, max_size=MAX_SIZE):
    """pred: label index per text; scores: (n, 18); adj: symmetric link matrix. Returns new label indices."""
    pred = np.asarray(pred).copy()
    n, comp = connected_components(adj, directed=False)
    for c in np.flatnonzero(np.bincount(comp, minlength=n) >= 2):
        g = np.flatnonzero(comp == c)
        if len(g) > max_size:
            continue
        dup = [i for i in g if (pred[g] == pred[i]).sum() > 1]
        if not dup:
            continue
        fixed = {int(pred[i]) for i in g if i not in dup}
        best, arg = -np.inf, None
        for combo in itertools.product(*[np.argsort(-scores[i])[:top] for i in dup]):
            if len(set(combo)) == len(combo) and not fixed & set(combo):
                s = sum(scores[i, k] for i, k in zip(dup, combo))
                if s > best:
                    best, arg = s, combo
        if arg is not None and sum(scores[i, pred[i]] for i in dup) - best < delta:
            pred[dup] = arg
    return pred


def apply(pred_labels, labels, base_lp, post, entropy_ref, texts, fit_texts):
    """pred_labels: the final labels (strings); base_lp: the stack's logits in `labels` order; post: the stage's post
    log-probs in `labels` order (None when the stage did not apply). Returns the new labels and a short report."""
    labels = list(labels)
    zl = log_softmax(np.asarray(base_lp, dtype=np.float64), 1)
    scores = match_temperature(zl, entropy_ref) * (zl if post is None else np.asarray(post, dtype=np.float64))
    pred = np.array([labels.index(p) for p in pred_labels])
    adj = link(texts, fit_texts)
    new = distinct(pred, scores, adj)
    sizes = np.bincount(connected_components(adj, directed=False)[1])
    rep = dict(links=int(adj.nnz // 2), linked_texts=int((sizes[sizes >= 2]).sum()), changed=int((new != pred).sum()),
               post=post is not None)
    return np.asarray(labels, dtype=object)[new], rep
