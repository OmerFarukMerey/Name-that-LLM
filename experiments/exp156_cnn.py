"""exp156: a convolutional network from scratch on the whole pool, on this Mac's GPU. Is it worth a place beside the n-gram model?

Tokens: words and marks (ngram_own.TOKEN); a word is its lower-case form if frequent, else its shape (ngram_own.shape), plus its case class,
plus the mean of three hashed character n-gram embeddings (prefix, suffix, whole word). Deep pyramid network (DPCNN): region embedding, blocks
of two convolutions with a residual, halving the length each time; maximum and mean over the rest. Losses and weights as in exp150.

    PYTHONPATH=src:experiments:kaggle/bicluster python experiments/exp156_cnn.py <scratch dir> '<json>'
"""
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed

import exp150f_ngram_search as J
import ngram_own as OWN

TOK = re.compile(OWN.TOKEN)
HASH = 60000


def words(texts):
    return [TOK.findall(str(t))[:360] for t in texts]


def table(vocab):
    """Per word form of the data: number (frequent form, else shape), case class, three hashes."""
    return vocab


def encode(texts, forms, shapes):
    out = []
    for w in words(texts):
        a = np.zeros((len(w), 5), np.int32)
        for i, x in enumerate(w):
            low = x.lower()
            n = forms.get(low)
            if n is None:
                n = shapes.get(OWN.shape(x), 1)
            case = 0 if not x[0].isalpha() else 1 if x.islower() else 2 if x[1:].islower() or len(x) == 1 else 3
            a[i] = n, case, zlib(low[:3], 1), zlib(low[-3:], 2), zlib(low, 3)
        out.append(a)
    return out


def zlib(s, k):
    import zlib as z

    return z.crc32(f"{k}{s}".encode()) % HASH


class Net(nn.Module):
    def __init__(self, words, dim=192, ch=320, blocks=6, drop=0.3):
        super().__init__()
        self.word, self.case, self.sub = nn.Embedding(words, dim, padding_idx=0), nn.Embedding(4, dim), nn.Embedding(HASH, dim)
        self.region = nn.Conv1d(dim, ch, 3, padding=1)
        self.wide = nn.Conv1d(dim, ch, 5, padding=2)
        self.blocks = nn.ModuleList(nn.Sequential(nn.GroupNorm(8, ch), nn.GELU(), nn.Conv1d(ch, ch, 3, padding=1), nn.GroupNorm(8, ch), nn.GELU(), nn.Dropout(0.1), nn.Conv1d(ch, ch, 3, padding=1)) for _ in range(blocks))
        self.drop, self.out = nn.Dropout(drop), nn.Linear(4 * ch, 18)
        for e in (self.word, self.case, self.sub):
            nn.init.normal_(e.weight, 0, 0.1)

    def forward(self, x, wdrop=0.0):
        m = (x[:, :, 0] > 0).float()[:, None]
        e = self.word(x[:, :, 0])
        s = self.sub(x[:, :, 2]) + self.sub(x[:, :, 3]) + self.sub(x[:, :, 4])
        if self.training and wdrop:                                   # words hidden, their shape and case stay
            e = e * (torch.rand(e.shape[:2], device=e.device) > wdrop)[:, :, None]
            s = s * (torch.rand(e.shape[:2], device=e.device) > wdrop)[:, :, None]
        h = ((e + s / 3 + self.case(x[:, :, 1])).transpose(1, 2)) * m
        h = (self.region(self.drop(h)) + self.wide(h)) * m
        pooled = [h.masked_fill(m == 0, -1e4).amax(2), (h * m).sum(2) / m.sum(2)]
        for i, b in enumerate(self.blocks):
            h = (h + b(h)) * m
            if h.shape[2] > 4:
                h, m = F.max_pool1d(h.masked_fill(m == 0, -1e4), 3, 2, 1), F.max_pool1d(m, 3, 2, 1)
                h = h * m
        pooled += [h.masked_fill(m == 0, -1e4).amax(2), (h * m).sum(2) / m.sum(2)]
        return self.out(self.drop(torch.cat(pooled, 1)))


def batches(n, size, rng):
    o = rng.permutation(len(n))
    out = []
    for s in range(0, len(o), size * 40):
        w = o[s:s + size * 40]
        w = w[np.argsort(n[w], kind="stable")]
        out += [w[i:i + size] for i in range(0, len(w), size)]
    return [out[i] for i in rng.permutation(len(out))]


def tensor(X, idx, device):
    L = (max(len(X[i]) for i in idx) + 15) // 16 * 16
    a = np.zeros((len(idx), L, 5), np.int32)
    for r, i in enumerate(idx):
        a[r, : len(X[i])] = X[i]
    return torch.from_numpy(a).to(device)


if __name__ == "__main__":
    S, A = Path(sys.argv[1]) / "ngram", dict(dict(epochs=6, batch=256, lr=2e-3, part=1.0, panel=0.3, style=0.35, wdrop=0.1, ch=320, seed=0, name="cnn", words=40000), **json.loads(sys.argv[2]))
    T0 = time.time()
    say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
    torch.manual_seed(A["seed"])
    dev = torch.device("mps")
    p = pd.read_parquet(S / "pool.parquet")
    if A["part"] < 1:
        k = pd.factorize(p.key)[0]
        p = p[np.isin(k, np.random.default_rng(0).permutation(k.max() + 1)[: int(A["part"] * (k.max() + 1))])].reset_index(drop=True)
    sets = {n: pd.read_parquet(S / f"{n}.parquet") for n in ("official", "stack", "exam", "fresh")}
    labels = sorted(sets["official"].model.unique())
    L = {l: i for i, l in enumerate(labels)}
    judge = J.Judge(sys.argv[1], sets["official"], labels)
    texts = p.text.tolist()
    step = 8000
    chunks = [texts[i:i + step] for i in range(0, len(texts), step)]
    c = Counter()
    for r in Parallel(10)(delayed(lambda t: Counter(x.lower() for w in words(t) for x in set(w)))(t) for t in chunks):
        c.update(r)
    forms = {w: i + 2000 for i, (w, n) in enumerate(c.most_common(A["words"])) if n >= 5}
    rare = Counter()
    for r in Parallel(10)(delayed(lambda t: Counter(OWN.shape(x) for w in words(t) for x in w))(t) for t in chunks[::8]):
        rare.update(r)
    shapes = {w: i + 2 for i, (w, _) in enumerate(rare.most_common(1900))}
    X = [a for r in Parallel(10)(delayed(encode)(t, forms, shapes) for t in chunks) for a in r]
    XS = {n: encode(d.text.tolist(), forms, shapes) for n, d in sets.items()}
    n = np.array([len(a) for a in X])
    y, code = p.model.map(L).to_numpy(), pd.factorize(p.key)[0]
    seen = np.zeros((code.max() + 1, 18), bool)
    seen[code, y] = True
    w = np.clip(np.exp(A["style"] * p["style"].to_numpy(float)), 0.15, 5)
    w = (w / np.bincount(y, w, 18)[y] * len(y) / 18).astype(np.float32)
    net = Net(2000 + A["words"], ch=A["ch"]).to(dev)
    ema = Net(2000 + A["words"], ch=A["ch"]).to(dev)
    ema.load_state_dict(net.state_dict())
    say(len(X), "passages, tokens", round(float(n.mean())), "| parameters", round(sum(q.numel() for q in net.parameters()) / 1e6, 1), "million")
    opt = torch.optim.AdamW(net.parameters(), lr=A["lr"], weight_decay=0.05, betas=(0.9, 0.98))
    total, done, rng = A["epochs"] * (len(X) // A["batch"] + 1), 0, np.random.default_rng(A["seed"])
    q = {k: d.model.map(L).to_numpy() for k, d in sets.items()}
    ba = lambda t, z: float(np.mean([(z.argmax(1)[t == c] == c).mean() for c in np.unique(t)]))

    def read(model, X):
        model.eval()
        m, Z = np.array([len(a) for a in X]), np.zeros((len(X), 18), np.float32)
        o = np.argsort(m)
        with torch.no_grad():
            for i in range(0, len(o), 512):
                Z[o[i:i + 512]] = F.log_softmax(model(tensor(X, o[i:i + 512], dev)), 1).cpu().numpy()
        return Z

    for e in range(A["epochs"]):
        net.train()
        s, t = torch.zeros(2, device=dev), time.time()
        for idx in batches(n, A["batch"], rng):
            f = min(1.0, (done + 1) / 500) * max(0.0, 1 - done / total)
            for g in opt.param_groups:
                g["lr"] = A["lr"] * f
            z, t_ = net(tensor(X, idx, dev), A["wdrop"]), torch.from_numpy(y[idx]).to(dev)
            l = (1 - A["panel"]) * F.cross_entropy(z, t_, reduction="none", label_smoothing=0.05) + A["panel"] * F.cross_entropy(z.masked_fill(torch.from_numpy(~seen[code[idx]]).to(dev), -1e4), t_, reduction="none")
            (l * torch.from_numpy(w[idx]).to(dev)).mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            done += 1
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - min(0.999, done / (done + 10)))
                s += torch.stack([l.mean(), (z.argmax(1) == t_).float().mean()])
        Z = {k: read(ema, v) for k, v in XS.items()}
        m = judge(Z["official"].astype(float))
        k = len(X) // A["batch"] + 1
        say(f"pass {e + 1} ({len(X) / (time.time() - t):.0f} passages/s) loss {float(s[0]) / k:.3f} accuracy {float(s[1]) / k:.3f} | official {ba(q['official'], Z['official']):.4f} in the mix (weight {m[0]:.1f}): NLL {m[1]:+.4f} BA {m[2]:+.4f} | "
            + " | ".join(f"{k} {ba(q[k], Z[k]):.4f}" for k in ("stack", "exam", "fresh")))
    np.savez_compressed(S / f"pred_{A['name']}.npz", labels=np.array(labels), **Z, **{k + "__id": sets[k].id.to_numpy(str) for k in sets})
