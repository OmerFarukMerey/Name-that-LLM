"""exp150f: a better n-gram model? Every variant is fitted on the pool only (no official text) and judged on official passages alone and on
top of the 0.771 team's out-of-fold mix (exp150e), and on the stack, exam and fresh passages alone.

    NGRAM_BITS=22 PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp150f_ngram_search.py <scratch dir> <views, comma> '<runs as json>'
Views: those of exp150_ngram_data.py and `open` (the first words of every sentence, with their place), `char6` (character 2-6-grams), `word3`.
A run: {"lam", "share", "style", "lr", "epochs", "seed", "scale": {"view": factor}, "save": name}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import exp150_ngram_data as N
import ngram_model as M

lsm = lambda z: z - np.logaddexp.reduce(z, 1, keepdims=True)


class Judge:
    def __init__(self, S, off, labels):
        r = pd.read_parquet(S + "/dl/e11b/e11b_oof_rows.parquet")
        self.base = lsm(r[[f"logp__{l}" for l in labels]].to_numpy(float))
        self.t = r.true_model.map({l: i for i, l in enumerate(labels)}).to_numpy()
        self.at = pd.Series(range(len(off)), index=off.id).loc[r.id.astype(str)].to_numpy()
        self.r, self.n = r[["regime", "draw", "true_model"]], np.arange(len(r))
        self.b0, self.s0 = self.nll(self.base), self.score(self.base)

    def nll(self, P):
        return min(float(-lsm(P / T)[self.n, self.t].mean()) for T in (0.9, 1.0, 1.1, 1.2, 1.35))

    def score(self, P):
        g = self.r.assign(ok=P.argmax(1) == self.t).groupby(["regime", "draw", "true_model"]).ok.mean().groupby(["regime", "draw"]).mean()
        return g.groupby("regime").mean().mean()

    def __call__(self, Z):
        X = lsm(Z)[self.at]
        X = X - X.mean(1, keepdims=True)
        cs = np.arange(0.1, 0.81, 0.1)                  # a sharper model wants a smaller weight: every model at its own best one
        n = [self.nll(self.base + c * X) - self.b0 for c in cs]
        k = int(np.argmin(n))
        near = [self.score(self.base + cs[j] * X) - self.s0 for j in range(max(0, k - 2), k + 1)]
        return cs[k], n[k], float(np.mean(near))


if __name__ == "__main__":
    M.guard(18.0)
    S, views, runs = Path(sys.argv[1]) / "ngram", sys.argv[2].split(","), json.loads(sys.argv[3])
    T0 = time.time()
    say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
    p = pd.read_parquet(S / "pool.parquet")
    sets = {n: pd.read_parquet(S / f"{n}.parquet") for n in ("official", "stack", "exam", "fresh")}
    labels = sorted(sets["official"].model.unique())
    L = {l: i for i, l in enumerate(labels)}
    judge = Judge(sys.argv[1], sets["official"], labels)
    code, names = pd.factorize(p.key)
    y, style = p.model.map(L).to_numpy(), p["style"].to_numpy(float)
    panel = np.zeros((len(names), 18), bool)
    panel[code, y] = True
    space = N.Space(views, p.text.tolist(), dict(char=8, char6=8), log=say)
    texts = p.text.tolist()
    del p
    X = space(texts, space.most)
    del texts
    XS = {n: space(d.text.tolist()) for n, d in sets.items()}
    q = {n: d.model.map(L).to_numpy() for n, d in sets.items()}
    ba = lambda y, z: float(np.mean([(z.argmax(1)[y == c] == c).mean() for c in np.unique(y)]))
    say(len(y), "passages, columns", X[3], "nonzeros", len(X[1]))
    ends = np.cumsum([int((m[0] >= 0).sum()) for m in space.maps])
    now = np.ones(len(views))
    for name, k in runs.items():
        k = dict(dict(lam=0.5, share=0.3, style=0.35, lr=0.3, epochs=8), **k)
        w = np.clip(np.exp(k.pop("style") * style), 0.15, 5)
        u = w / np.bincount(y, w, 18)[y] * len(y) / 18
        want, save = np.array([k.get("scale", {}).get(v, 1.0) for v in views]), k.pop("save", None)
        k.pop("scale", None)
        if (want != now).any():
            for A in [X] + list(XS.values()):
                M.rescale(A[1], A[2], ends, (want / now).astype(np.float32))
            now = want
        t = time.time()
        W, b = M.fit(X, y, u, panel, code, **k)
        Z = {n: M.predict(*XS[n][:3], W, b).astype(float) for n in sets}
        del W
        m = judge(Z["official"])
        say(f"{name:30s} {time.time() - t:3.0f} s | official {ba(q['official'], Z['official']):.4f} in the mix (weight {m[0]:.1f}): NLL {m[1]:+.4f} BA {m[2]:+.4f} | "
            + " | ".join(f"{n} {ba(q[n], Z[n]):.4f} {-lsm(Z[n])[np.arange(len(q[n])), q[n]].mean():.3f}" for n in ("stack", "exam", "fresh")))
        if save:
            np.savez_compressed(S / f"pred_{save}.npz", labels=np.array(labels), **{n: lsm(z).astype(np.float32) for n, z in Z.items()}, **{n + "__id": sets[n].id.to_numpy(str) for n in sets})
