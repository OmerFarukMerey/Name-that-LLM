"""exp127: what do new public datasets add to the trainer's pool (oporstone/ntl-clean-pool-v1)? A private CPU kernel; nothing is downloaded.

    python kaggle/bicluster/build_dspeek.py <kernel name> <owner/dataset> [<owner/dataset> ...] [--brief]

--brief: one block per table with the counts of new rows only (many datasets in one run), and the heads of code and text files.

For every table of the given datasets: columns, labels, sources, prompts, the share of its texts the pool already has (and whether the
labels agree), and the overlap with the official passages, the exam (jamesweatherhead, evaluation only) and the fresh rows (kirderf).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POOL, VAULT, FRESH = "oporstone/ntl-clean-pool-v1", "jamesweatherhead/name-that-llm-18-model-verified-corpus", "kirderf/ntl-proxy-gens"

RUN = r'''import glob, os, re, time
import numpy as np, pandas as pd
T0 = time.time()
say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()
files = [p for p in glob.glob("/kaggle/input/**/*", recursive=True) if os.path.isfile(p)]
root = lambda ref: [p for p in files if "/" + ref.split("/")[1] + "/" in p]
read = lambda p: pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p, low_memory=False)
pool = read(next(p for p in root("__POOL__") if p.endswith("clean_pool_v1.parquet")))
say("pool", pool.shape, list(pool.columns))
LABELS = set(pd.read_csv(next(p for p in files if p.endswith("name-that-llm/train.csv"))).model)
have = {}
for t, m in zip(pool.text.map(norm), pool[next(c for c in ("model", "label") if c in pool)]):
    have.setdefault(t, m)
known = {"official": {norm(t) for t in pd.read_csv(next(p for p in files if p.endswith("name-that-llm/train.csv"))).text}}
for name, ref in (("exam", "__VAULT__"), ("fresh", "__FRESH__")):
    got = set()
    for p in root(ref):
        if p.endswith((".parquet", ".csv")):
            try:
                d = read(p)
            except Exception as e:
                say(name, os.path.basename(p), repr(e)[:100]); continue
            for c in d.columns:
                if d[c].dtype == object and d[c].astype(str).str.split().str.len().median() > 35:
                    got |= {norm(t) for t in d[c]}
    known[name] = got
say("texts known", {k: len(v) for k, v in known.items()}, "| pool texts", len(have))
BRIEF = __BRIEF__
import collections
taken = {}                 # new texts already counted for an earlier dataset
summary = []
def brief(ref):
    for p in sorted(root(ref), key=os.path.getsize, reverse=True)[:40]:
        size, name = os.path.getsize(p) / 2**20, p.split("/" + ref.split("/")[1] + "/")[-1]
        if p.endswith((".md", ".txt", ".py", ".json", ".yaml", ".yml", ".sh", ".ipynb")):
            say("--", ref, name, f"{size:.2f} MiB")
            if size < 1:
                print(open(p, encoding="utf-8", errors="replace").read()[:1500 if p.endswith((".md", ".txt")) else 500])
            continue
        if not p.endswith((".parquet", ".csv", ".jsonl")) or size > 900:
            say("--", ref, name, f"{size:.2f} MiB (not read)"); continue
        try:
            d = pd.read_json(p, lines=True) if p.endswith(".jsonl") else read(p)
        except Exception as e:
            say("--", ref, name, "cannot be read", repr(e)[:150]); continue
        d.columns = [str(c) for c in d.columns]
        cols = [c for c in d.columns if d[c].dtype == object]
        words = {c: d[c].astype(str).str.split().str.len() for c in cols}
        text = next((c for c in cols if c.lower() in ("text", "passage", "response", "content", "output", "completion", "generated_text", "answer")), None) \
            or next((c for c in cols if 30 < words[c].median() < 400), None)
        label = max(cols, key=lambda c: d[c].astype(str).isin(LABELS).mean(), default=None)
        if text is None or label is None or d[label].astype(str).isin(LABELS).mean() < 0.2:
            say("--", ref, name, f"{size:.1f} MiB", d.shape, "no passages with labels; columns", list(d.columns)[:14]); continue
        t = d[text].map(norm)
        ok = d[label].astype(str).isin(LABELS) & words[text].between(36, 275) & ~t.duplicated()
        ev = t.isin(known["official"] | known["exam"] | known["fresh"])
        inpool = t.isin(have.keys())
        fresh_ = ok & ~inpool & ~ev & ~t.isin(taken.keys())
        same = [have[a] == b for a, b in zip(t[ok & inpool], d[label][ok & inpool].astype(str))]
        one = d[text].astype(str).str.count("\n\n") == 0
        say("--", ref, name, f"{size:.1f} MiB", d.shape, "text", text, "label", label, f"| usable {int(ok.sum())}, in the pool {int((ok & inpool).sum())} (labels agree {np.mean(same) if same else float('nan'):.3f}), in evaluation sets {int((ok & ev).sum())}, NEW {int(fresh_.sum())}, one paragraph {one[fresh_].mean():.2f}")
        if fresh_.sum() >= 20:
            n = d[fresh_]
            print("   new per label", n[label].astype(str).value_counts().to_dict())
            print("   columns", {c: int(d[c].nunique()) if d[c].dtype == object else str(d[c].dtype) for c in d.columns if c != text})
            for c in d.columns:
                if any(w in c.lower() for w in ("prompt_id", "prompt", "topic", "group", "cluster", "qid")) and d[c].nunique() > 5:
                    k = n.groupby(n[c].astype(str))[label].agg(["size", "nunique"])
                    print(f"   by {c}: {len(k)} groups, passages per group {k['size'].mean():.1f}, models per group {k['nunique'].mean():.1f}, e.g. {n[c].astype(str).iloc[0][:150]!r}")
            for x in n.sample(min(2, len(n)), random_state=0)[[label, text]].values.tolist():
                print("   e.g.", x[0], "|", str(x[1])[:220].replace("\n", " / "))
            for v in t[fresh_]:
                taken[v] = ref
            summary.append((int(fresh_.sum()), ref, name))
if BRIEF:
    for ref in __REFS__:
        try:
            brief(ref)
        except Exception as e:
            say("FAILED", ref, repr(e)[:200])
    say("SUMMARY (new usable passages, each counted once)")
    for x in sorted(summary, reverse=True):
        print("  ", *x)
for ref in ([] if BRIEF else __REFS__):
    for p in sorted(root(ref)):
        say("=====", ref, os.path.basename(p), f"{os.path.getsize(p) / 2**20:.1f} MiB")
        if p.endswith((".md", ".json", ".txt")):
            print(open(p, encoding="utf-8", errors="replace").read()[:3000]); continue
        if not p.endswith((".parquet", ".csv")):
            continue
        try:
            d = read(p)
        except Exception as e:
            say("cannot be read", repr(e)[:200]); continue
        say(d.shape, {c: str(t) for c, t in d.dtypes.items()})
        for c in d.columns:
            n = d[c].nunique(dropna=False)
            v = d[c].astype(str)
            if n <= 60:
                print(f"  {c}: {n} values", v.value_counts().head(60).to_dict())
            else:
                print(f"  {c}: {n} values, words median {v.str.split().str.len().median():.0f}, e.g.", [x[:140] for x in v.head(3)])
        text = next((c for c in d.columns if c.lower() in ("text", "passage", "response", "content")), None)
        if text is None:
            continue
        label = next((c for c in d.columns if len(LABELS & set(d[c].dropna().astype(str).unique()[:5000])) >= 2), None)
        t = d[text].map(norm)
        words = d[text].astype(str).str.split().str.len()
        inpool = t.isin(have.keys())
        print(f"  texts {len(t)}, distinct {t.nunique()}, words 5/50/95% {np.quantile(words, [0.05, 0.5, 0.95]).tolist()}, in 40-250 words {words.between(40, 250).mean():.3f}")
        print(f"  already in the pool: {inpool.mean():.4f}; in", {k: int(t.isin(v).sum()) for k, v in known.items()})
        if label:
            same = [have[a] == b for a, b in zip(t[inpool], d[label][inpool].astype(str))]
            print(f"  label column {label}: agreement with the pool {np.mean(same) if same else float('nan'):.4f}; labels outside the 18:", sorted(set(d[label].astype(str)) - LABELS)[:20])
            new = d[~inpool & ~t.duplicated() & words.between(40, 250)]
            print(f"  NEW rows of 40-250 words: {len(new)}; per label", new[label].astype(str).value_counts().to_dict())
            for c in d.columns:
                if c not in (text, label) and 1 < d[c].nunique(dropna=False) <= 400:
                    print(f"    new rows by {c}:", new[c].astype(str).value_counts().head(40).to_dict())
            for c in d.columns:
                if "prompt" in c.lower() or "group" in c.lower():
                    k = new.groupby(new[c].astype(str))[label].agg(["size", "nunique"])
                    print(f"    new rows by {c}: {len(k)} groups, passages per group", k["size"].describe().round(1).to_dict(), "models per group median", k["nunique"].median())
            for x in new.sample(min(4, len(new)), random_state=0).to_dict("records"):
                print("    e.g.", {a: str(b)[:160] for a, b in x.items()})
say("DONE")
'''


def build(name, refs, brief=False):
    run = RUN.replace("__POOL__", POOL).replace("__VAULT__", VAULT).replace("__FRESH__", FRESH).replace("__REFS__", repr(refs)).replace("__BRIEF__", repr(brief))
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": f"# {name}\n\nexp127: what new public datasets add to the pool. Private."},
                    {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": run}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{name}", "title": name, "code_file": f"{name}.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
            "enable_gpu": False, "enable_tpu": False, "enable_internet": False, "keywords": [], "dataset_sources": [POOL, VAULT, FRESH, *refs],
            "competition_sources": ["name-that-llm"], "kernel_sources": [], "model_sources": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("built", name, refs)


if __name__ == "__main__":
    build(sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("--")], "--brief" in sys.argv)
