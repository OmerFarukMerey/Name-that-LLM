"""exp095: member weights and the Bi-Cluster share on fresh rows (kaggle/bicluster/build_fresheval.py outputs).

terms.npz holds every member's weighted log-probabilities on the fresh test file (lp__<term>, as infer.py sums them),
the Bi-Cluster readers' plain / centred log-probabilities, and the pipeline's prompt groups; terms_native.npz the
native-q8 fold log-probabilities. This replays infer.py's blend -> Sinkhorn -> native mix, with the cluster readers
mixed into the blend at share s:

    log P' = (1 - s) log P_blend + s * sum_i w_i [plain_i / T_i + twin * centred_i / T_i]   (renormalised)

and reports balanced accuracy over the classes present (12 of 18; argmax over all 18, as the pipeline decides).

    PYTHONPATH=src python experiments/exp095_fresh_blend.py <dir with terms.npz, terms_native.npz, fresh_truth.csv> [...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BICL_W = {"bicl_phi4": (0.1184, 0.9482), "bicl_q14": (0.154, 1.0122), "bicl_mistral": (0.2987, 0.9844),
          "bicl_gemma": (0.2652, 0.9116), "bicl_olmo": (0.1637, 0.9433)}
SINKHORN, TARGET_MIX, NATIVE_SHARE = 0.30, 0.35, 0.40


def lsm(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def softmax(z):
    return np.exp(lsm(z))


def decide_scores(P, n_train_per_class=150):
    Q = P.copy()
    marg = np.clip(P.mean(0), 1e-6, None)
    marg /= marg.sum()
    prior = np.full(P.shape[1], 1.0 / P.shape[1])
    target = np.clip((1 - TARGET_MIX) * marg + TARGET_MIX * prior, 1e-6, None)
    target /= target.sum()
    for _ in range(100):
        Q *= (len(Q) * target[None, :]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
        Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    return (1 - SINKHORN) * np.log(P + 1e-12) + SINKHORN * np.log(Q + 1e-12)


class Run:
    def __init__(self, d):
        d = Path(d)
        z = np.load(d / "terms.npz", allow_pickle=False)
        t = pd.read_csv(d / "fresh_truth.csv", dtype={"id": str})
        self.labels = z["labels"].astype(str).tolist()
        assert z["ids"].astype(str).tolist() == t.id.tolist()
        self.y = t.model.map({l: i for i, l in enumerate(self.labels)}).to_numpy()
        self.cls = sorted(set(self.y.tolist()))
        self.groups = z["groups"]
        self.prompt = t.prompt_id.to_numpy()
        self.lp = {k[4:]: z[k].astype(np.float64) for k in z.files if k.startswith("lp__")}
        self.bicl, self.spec = {}, {}
        for k in z.files:
            if k.startswith("bicl__") and k.endswith("__plain"):
                n = k[6:-7]
                item = (z[k].astype(np.float64), z[f"bicl__{n}__cent"].astype(np.float64), z[f"bicl__{n}__multi"])
                if z[k].shape[1] == len(self.labels):
                    self.bicl[n] = item
                else:                       # a family specialist: its own classes, only on the rows it read
                    self.spec[n] = item + (z[f"bicl__{n}__rows"],)
        nat = d / "terms_native.npz"
        self.native = None
        if nat.exists():
            n = np.load(nat, allow_pickle=False)
            self.native = (n["lp"].astype(np.float64), n["share"].astype(np.float64))

    def ba(self, scores):
        pred = scores.argmax(1)
        return float(np.mean([(pred[self.y == c] == c).mean() for c in self.cls]))

    def blend(self, drop=(), scale=None):
        terms = {k: v * (scale or {}).get(k, 1.0) for k, v in self.lp.items() if not any(k == d or k.startswith(d + "_") for d in drop)}
        active = sum(abs(v).max() > 0 for v in terms.values())
        return softmax(sum(terms.values()) / max(1, active))

    def bicl_lp(self, names=None, twin=0.15, temps=True, weights=None):
        names = [n for n in (names or self.bicl) if n in self.bicl]
        w = np.array([(weights or {}).get(n, BICL_W.get(n, (1.0, 1.0))[0]) for n in names], float)
        w /= w.sum()
        out = 0.0
        for wi, n in zip(w, names):
            plain, cent, multi = self.bicl[n]
            T = BICL_W.get(n, (1.0, 1.0))[1] if temps else 1.0
            z = lsm(plain / T) + twin * np.where(multi[:, None], lsm(cent / T), 0.0)
            out = out + wi * lsm(z)
        return out

    def final(self, P):
        """infer.py after the blend: Sinkhorn decision scores, or the native-q8 mix when its terms were saved."""
        if self.native is None:
            return decide_scores(P)
        lp, share = self.native
        logP = np.log(np.maximum(P, 1e-15))
        probs = np.zeros_like(P)
        for i in range(len(lp)):
            probs += softmax(decide_scores(softmax((1 - share) * logP + share * lp[i]))) / len(lp)
        return np.log(np.maximum(probs, 1e-15))

    def with_specialist(self, P, name, family, lam, T=1.2598, twin=0.15):
        """Mass-preserving update inside one family: its total mass stays, the split moves towards the specialist."""
        plain, cent, multi, rows = self.spec[name]
        idx = [self.labels.index(l) for l in family]
        s = lsm(lsm(plain / T) + twin * np.where(multi[:, None], lsm(cent / T), 0.0))
        logP = np.log(np.maximum(P, 1e-15))
        fam = logP[:, idx]
        mass = np.logaddexp.reduce(fam, 1, keepdims=True)
        new = mass + lsm((1 - lam) * (fam - mass) + lam * s)
        out = logP.copy()
        out[np.ix_(rows, idx)] = new[rows]
        return softmax(out)

    def mixed(self, share, **kw):
        P = self.blend(drop=kw.pop("drop", ()))
        if share > 0 and self.bicl:
            P = softmax((1 - share) * np.log(np.maximum(P, 1e-15)) + share * self.bicl_lp(**kw))
        return P


def main():
    runs = [Run(d) for d in sys.argv[1:]]
    avg = lambda f: float(np.mean([f(r) for r in runs]))
    n = sum(len(r.y) for r in runs)
    print(f"{len(runs)} run(s), {n} fresh rows, classes present {len(runs[0].cls)}; one row = {1 / n:.4f} accuracy")
    r0 = runs[0]
    print("\n-- members alone (argmax of the weighted term) --")
    for k in r0.lp:
        print(f"  {k:18s} BA {avg(lambda r: r.ba(r.lp[k])):.4f}")
    for k in r0.bicl:
        print(f"  {k:18s} plain {avg(lambda r: r.ba(r.bicl[k][0])):.4f}  plain + 0.15 twin {avg(lambda r: r.ba(r.bicl_lp([k]))):.4f}"
              f"  centred head on rows in clusters {avg(lambda r: float((r.bicl[k][1].argmax(1) == r.y)[r.bicl[k][2]].mean())):.4f}")
    if len(r0.bicl) > 1:
        print(f"  {'bicl ensemble':18s} BA {avg(lambda r: r.ba(r.bicl_lp())):.4f}")
    print("\n-- pipeline --")
    print(f"  base blend                 BA {avg(lambda r: r.ba(r.blend())):.4f}")
    print(f"  blend + Sinkhorn           BA {avg(lambda r: r.ba(decide_scores(r.blend()))):.4f}")
    print(f"  final (blend + native q8)  BA {avg(lambda r: r.ba(r.final(r.blend()))):.4f}")
    print("\n-- cluster share s (final decision; twin 0.15) --")
    for s in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
        row = f"  s {s:.1f}: all readers {avg(lambda r: r.ba(r.final(r.mixed(s)))):.4f}"
        for k in r0.bicl:
            row += f" | {k} {avg(lambda r: r.ba(r.final(r.mixed(s, names=[k])))):.4f}"
        print(row)
    print("\n-- twin weight at s 0.4 --")
    for tw in (0.0, 0.15, 0.3, 0.5, 1.0):
        print(f"  twin {tw:.2f}: {avg(lambda r: r.ba(r.final(r.mixed(0.4, twin=tw)))):.4f}")
    fam = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"]
    if r0.spec and all(f in r0.labels for f in fam):
        name = next(iter(r0.spec))
        fi = [r0.labels.index(l) for l in fam]
        def fam_ba(r, scores):
            pred = scores.argmax(1)
            return float(np.mean([(pred[r.y == c] == c).mean() for c in fi if (r.y == c).any()]))
        print(f"\n-- {name}: within-family update at weight lam (rows read {avg(lambda r: float(r.spec[name][3].mean())):.2f}); BA all / BA of the family's classes --")
        for share in (0.0, 0.4):
            for lam in (0.0, 0.15, 0.25, 0.4, 0.6, 0.8, 1.0):
                f = lambda r: r.final(r.with_specialist(r.mixed(share), name, fam, lam))
                print(f"  s {share:.1f} lam {lam:.2f}: {avg(lambda r: r.ba(f(r))):.4f} / {avg(lambda r: fam_ba(r, f(r))):.4f}")
        print("  specialist alone inside the family (rows of the family it read):",
              round(avg(lambda r: float(np.mean((np.asarray(fi)[r.spec[name][0].argmax(1)] == r.y)[r.spec[name][3] & np.isin(r.y, fi)]))), 4))
    print("\n-- per class recall: base final vs readers at s 0.4 --")
    for c in r0.cls:
        b = avg(lambda r: float((r.final(r.blend()).argmax(1) == c)[r.y == c].mean()) if (r.y == c).any() else np.nan)
        m = avg(lambda r: float((r.final(r.mixed(0.4)).argmax(1) == c)[r.y == c].mean()) if (r.y == c).any() else np.nan)
        print(f"  {r0.labels[c]:24s} {b:.3f} -> {m:.3f}")
    print("\n-- sharpness: mean max probability / entropy of the blend, the readers, the mix at s 0.4 --")
    ent = lambda P: float(-(P * np.log(np.maximum(P, 1e-15))).sum(1).mean())
    for nm, f in (("blend", lambda r: r.blend()), ("readers", lambda r: softmax(r.bicl_lp())), ("mix 0.4", lambda r: r.mixed(0.4))):
        if nm == "blend" or r0.bicl:
            print(f"  {nm:8s} max p {avg(lambda r: float(f(r).max(1).mean())):.3f}  entropy {avg(lambda r: ent(f(r))):.3f}")
    print("\n-- leave one base member out (final decision), without and with the readers at s 0.4 --")
    members = sorted({k.replace("_twin", "").replace("_gauss", "") for k in r0.lp})
    for m in members:
        print(f"  without {m:12s} s 0: {avg(lambda r: r.ba(r.final(r.mixed(0.0, drop=(m,))))):.4f}   s 0.4: {avg(lambda r: r.ba(r.final(r.mixed(0.4, drop=(m,))))):.4f}")


if __name__ == "__main__":
    main()
