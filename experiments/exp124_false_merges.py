"""exp124: how often would different prompts of the hidden test fall into one group?

The pipeline groups passages by embedding similarity. With P prompts there are P(P-1)/2 chances for two prompts on nearly the
same topic. The 150 official prompts are a sample of the host's prompts: similarity of two passages of one prompt against
two passages of different prompts (TF-IDF, words without stop words, fitted on the official passages), and what the rate of
close pairs among 150 prompts means for 1,000-3,000 prompts.

    python experiments/exp124_false_merges.py
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

tr = pd.read_csv("data/raw/train.csv")
X = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2).fit_transform(tr.text)
S = (X @ X.T).toarray()
g = pd.factorize(tr.prompt_id)[0]
P = g.max() + 1
iu = np.triu_indices(len(tr), 1)
s, same = S[iu], g[iu[0]] == g[iu[1]]
print("similarity of two passages of one prompt: quantiles 5/25/50/75%", np.quantile(s[same], [0.05, 0.25, 0.5, 0.75]).round(3), "| of two prompts 50/99/99.9%", np.quantile(s[~same], [0.5, 0.99, 0.999]).round(3))
M = np.zeros((P, P))                    # mean similarity between the passages of two prompts (average link)
for a in range(P):
    for b in range(P):
        M[a, b] = S[np.ix_(g == a, g == b)].mean()
own = np.array([(S[np.ix_(g == a, g == a)].sum() - (g == a).sum()) / ((g == a).sum() * ((g == a).sum() - 1)) for a in range(P)])
print("average similarity inside a prompt", own.mean().round(3), "; closest pairs of different prompts:")
A, B = np.triu_indices(P, 1)
o = np.argsort(-M[A, B])
for k in o[:14]:
    a, b = A[k], B[k]
    print(f"  {M[a, b]:.3f} (inside: {own[a]:.3f}, {own[b]:.3f}) | {tr.text[g == a].iloc[0][:105]!r} | {tr.text[g == b].iloc[0][:105]!r}")
print("\nif two passages are grouped above a similarity t: recall inside a prompt, chance for a pair of different prompts, and the precision with P prompts of 2 passages each")
for t in (0.06, 0.08, 0.10, 0.12, 0.16, 0.20):
    rec, fa = (s[same] > t).mean(), (s[~same] > t).mean()
    print(f"  t {t:.2f}: recall {rec:.3f}, false {fa:.5f} | " + ", ".join(f"P {p}: precision {rec * p / (rec * p + fa * (2 * p) * (2 * p - 2) / 2):.2f}" for p in (150, 600, 2000)))
