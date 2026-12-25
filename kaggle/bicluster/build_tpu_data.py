"""Extra inputs of the TPU trainer that travel with its code (private dataset ntl-tpu-code, see build_tpu_launch.py).

    PYTHONPATH=src:kaggle/bicluster:experiments python kaggle/bicluster/build_tpu_data.py <scratch dir> [rows] [folds] [style] [refs]

more_rows.parquet     kirderf's generations through Kaggle's model proxy on prompts outside the evaluation. The trainer leaves
                      this author's sources out of the pool because 623 of his prompts are the `fresh` evaluation set; everything
                      on other prompts can be learned from (CC0; both sources are public datasets). Plus exp136's new sets.
official_folds.json   plausible definitions of "5 prompt-grouped folds" of the official passages, to find the fold that
                      tarunnn123's run6a_closest never saw (its card names fold 0 but not the rule).
style.npz             exp133 / exp133c: for every passage the trainer may draw, the log-odds that its style (topic words masked) is
                      official rather than the pool's (three fits, averaged) plus the log-ratio of the official to the pool's rate
                      of its dash, quotes, semicolon, colon and length for its author. Key: 8-byte blake2b of the text.
eval_refs.npz         exp135: the labelled topic twins of the judged passages (hashes of passages the trainer holds).
"""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold

OUT = Path(__file__).resolve().parent / "ntl-tpu-code"
norm = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()


def more_rows(S):
    fresh = pd.read_csv(S + "/fe_s3/fresh_truth.csv", dtype={"id": str})
    judged = set(fresh.prompt_id)
    g = pd.read_csv(S + "/dl/kgen/ntl_kgen_all.csv", low_memory=False).dropna(subset=["text"])
    g["n"] = g.text.map(norm)
    a = g[(g.passed_filter == True) & (g.finish.fillna("stop") == "stop") & ~g.prompt_id.isin(judged)]  # noqa: E712
    a = a.assign(source_dataset="kirderf/ntl-proxy-gens", prompt_key="K:" + a.prompt_id.astype(str))
    p = pd.read_parquet(S + "/dl/oporstone/clean_pool_v1.parquet", columns=["text", "model", "source_dataset"])
    b = p[p.source_dataset == "kirderf/ntl-stage1-proxy"].copy()
    b["n"] = b.text.map(norm)
    q = pd.concat([pd.read_parquet(S + "/dl/kproxy/" + f) for f in ("stage1_proxy.parquet", "stage1_proxy_fill.parquet")])
    ids = dict(zip(q.text.map(norm), q.prompt_id.astype(str)))
    ids.update(zip(g.n, g.prompt_id.astype(str)))
    b["prompt_id"] = b.n.map(ids)
    print("stage-1 proxy rows of the pool with a prompt id:", round(float(b.prompt_id.notna().mean()), 3))
    b = b[b.prompt_id.notna() & ~b.prompt_id.isin(judged)]
    b["prompt_key"] = "K:" + b.prompt_id
    m = pd.concat([a[["text", "model", "source_dataset", "prompt_key", "n"]], b[["text", "model", "source_dataset", "prompt_key", "n"]]]).drop_duplicates("n")
    # exp136 (build_extra2.py): r0cking's harvest of 12-25 and what jnliang's pool adds
    e = pd.read_parquet(S + "/extraout2/extra2.parquet").rename(columns={"fidelity": "checked"})
    e["n"] = e.text.map(norm)
    m = pd.concat([m, e[~e.n.isin(set(m.n))]], ignore_index=True)
    m = m[m.text.str.split().str.len().between(36, 280)].reset_index(drop=True)
    # nothing on the subject of an evaluation prompt, whatever its id: the prompt's passages together against each judged passage
    texts = {"fresh": g[g.prompt_id.isin(judged)].drop_duplicates("n").text.tolist(), "exam": pd.read_parquet(S + "/dl/vault/validation_vault_2700.parquet").text.tolist(),
             "stack": pd.read_parquet(S + "/extraout/stack_rows.parquet").text.tolist(),
             "official": pd.read_csv(Path(__file__).resolve().parents[2] / "data/raw/train.csv").text.tolist()}
    v = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_df=0.05, dtype=np.float32).fit(pd.concat([m.text, pd.Series(sum(texts.values(), []))]))
    X = v.transform(m.text)
    worst = {}
    for k, t in texts.items():
        s = np.asarray((X @ v.transform(t).T.tocsr()).max(1).todense()).ravel()
        worst[k] = pd.Series(s).groupby(m.prompt_key).transform("max").to_numpy()
    near = np.max(list(worst.values()), 0)
    print("prompts:", m.prompt_key.nunique(), "| closest judged passage above 0.35:", {k: int(pd.Series(w > 0.35).groupby(m.prompt_key).first().sum()) for k, w in worst.items()})
    m = m[near <= 0.35].reset_index(drop=True)
    chk = pd.read_csv(S + "/dl/oporstone/clean_pool_label_check.csv")
    fid = {(s, l): (x + 0.02) / (y + 0.02) for s, l, x, y in zip(chk.source_dataset, chk.model, chk["mean"], chk["usual"])}
    m["fidelity"] = np.where(m.checked.notna(), m.checked, [fid.get(k, 1.0) for k in zip(m.source_dataset, m.model)])
    print(len(m), "passages of", m.prompt_key.nunique(), "prompts;", m.groupby(["source_dataset", "model"]).agg(n=("text", "size"), fidelity=("fidelity", "first")).round(2).unstack(0).to_string())
    m[["text", "model", "source_dataset", "prompt_key", "fidelity"]].to_parquet(OUT / "more_rows.parquet", index=False)


def near_official(S, above=0.35):
    """exp129's extra passages on prompts with an answer that close to an official passage."""
    e = pd.read_parquet(S + "/extraout/extra_pool.parquet")
    tr = pd.read_csv(Path(__file__).resolve().parents[2] / "data/raw/train.csv")
    v = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_df=0.05, dtype=np.float32).fit(pd.concat([e.text, tr.text]))
    s = np.asarray((v.transform(e.text) @ v.transform(tr.text).T.tocsr()).max(1).todense()).ravel()
    bad = pd.Series(s).groupby(e.prompt_key).transform("max").to_numpy() > above
    np.save(OUT / "near_official.npy", np.array(sorted({int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in e.text[bad]}), np.uint64))
    print("extra passages on official topics:", int(bad.sum()), "on", e.prompt_key[bad].nunique(), "prompts")


def folds():
    t = pd.read_csv(Path(__file__).resolve().parents[2] / "data/raw/train.csv", dtype={"id": str})
    g = t.prompt_id.to_numpy()
    c = {}

    def add(name, parts):
        parts = [sorted(set(map(str, f))) for f in parts]
        assert sum(map(len, parts)) == 150, name
        c[name] = parts

    add("GroupKFold", [g[v] for _, v in GroupKFold(5).split(t, groups=g)])
    add("StratifiedGroupKFold", [g[v] for _, v in StratifiedGroupKFold(5).split(t, t.model, g)])
    orders = {"sorted": np.array(sorted(set(g))), "file": np.array(list(dict.fromkeys(g)))}
    for n, u in orders.items():
        add(f"split_{n}", np.array_split(u, 5))
        add(f"mod_{n}", [u[i::5] for i in range(5)])
    for s in (0, 42, 1, 7, 13, 123, 2024, 2025, 2026, 3407):
        add(f"GroupKFold_{s}", [g[v] for _, v in GroupKFold(5, shuffle=True, random_state=s).split(t, groups=g)])
        add(f"StratifiedGroupKFold_{s}", [g[v] for _, v in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(t, t.model, g)])
        for n, u in orders.items():
            add(f"KFold_{n}_{s}", [u[v] for _, v in KFold(5, shuffle=True, random_state=s).split(u)])
            q = list(u)
            random.Random(s).shuffle(q)
            for m, r in (("rng", np.random.default_rng(s).permutation(u)), ("rs", np.random.RandomState(s).permutation(u)), ("py", np.array(q))):
                add(f"{m}_{n}_{s}_split", np.array_split(r, 5))
                add(f"{m}_{n}_{s}_mod", [r[i::5] for i in range(5)])
    (OUT / "official_folds.json").write_text(json.dumps(c), encoding="utf-8")
    print(len(c), "fold definitions")


def refs(S, prompts=6, least=0.10):
    """exp135: for every judged passage the answers to the closest prompts among the passages the trainer has (none for the fresh rows
    whose own prompt is in the pool)."""
    import twins

    tr = pd.read_csv(Path(__file__).resolve().parents[2] / "data/raw/train.csv", dtype={"id": str})
    labels = sorted(tr.model.unique())
    import exp134b_pairs as E

    pool, key, sets = E.load(S)                                             # the pool without kirderf, the extra sets, prompts with 3+ models
    m = pd.read_parquet(OUT / "more_rows.parquet")
    p = pd.concat([pd.DataFrame(dict(text=pool.text, model=pool.model, source=pool.source_dataset, key=key)), pd.DataFrame(dict(text=m.text, model=m.model, source=m.source_dataset, key=m.prompt_key))], ignore_index=True)
    x = twins.Index.build(p, labels, (), log=lambda *a: None)
    h = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in p.text], np.uint64)
    known, out = np.load(S + "/fresh_known.npy"), {}
    for name, d in sets.items():
        P = x.pairs(d.text, top=prompts, least=least)
        f = pd.DataFrame(dict(q=P["q"], rank=P["rank"], row=P["row"], label=P["label"], close=P["close"], off=np.abs(np.log(x.words[P["row"]]) - np.log(d.text.str.split().str.len().to_numpy()[P["q"]]))))
        f = f.sort_values("off").drop_duplicates(["q", "rank", "label"]).sort_values(["q", "rank", "label"])      # one answer per model and prompt, the length nearest
        if name == "fresh":
            f = f[~known[f.q.to_numpy()]]
        out.update({f"{name}__q": f.q.to_numpy().astype(np.int32), f"{name}__rank": f["rank"].to_numpy().astype(np.int8), f"{name}__h": h[f.row.to_numpy()], f"{name}__n": np.int64(len(d)),
                    f"{name}__close": f.close.to_numpy().astype(np.float16)})
        print(name, len(d), "passages,", f.q.nunique(), "with twins,", round(len(f) / max(1, f.q.nunique()), 1), "answers each; closest", round(float(f.groupby("q").close.max().median()), 2))
    np.savez_compressed(OUT / "eval_refs.npz", **out)


def style(S):
    import exp133_official_style as X
    import exp133c_typography as T

    tr = pd.read_csv(Path(__file__).resolve().parents[2] / "data/raw/train.csv", dtype={"id": str})
    p = pd.concat([pd.read_parquet(S + "/dl/oporstone/clean_pool_v1.parquet", columns=["text", "model"]), pd.read_parquet(S + "/extraout/extra_pool.parquet", columns=["text", "model"]),
                   pd.read_parquet(OUT / "more_rows.parquet", columns=["text", "model"])]).drop_duplicates("text")
    p = p[p.text.str.split().str.len().between(30, 300)].reset_index(drop=True)
    # exp133c: the common style is read without dashes, curly quotes and semicolons, whose official rates depend on the author (no
    # official Gemini passage has a dash, a fifth of the pool's do); these, colons and the length are matched author by author
    kinds, kinds_off = T.kinds(p.text), T.kinds(tr.text)
    typo = T.ratio(kinds, p.model.to_numpy(), kinds_off, tr.model.to_numpy())
    a, b = X.prepare(tr.assign(text=tr.text.map(T.plain))), X.prepare(p.assign(text=p.text.map(T.plain)))
    print("passages", len(p), flush=True)
    d = [X.Domain().fit(a, b, seed)(b) for seed in range(3)]
    print("agreement of the fits", np.corrcoef(d).round(3).tolist(), flush=True)
    by = lambda v: v - pd.Series(v).groupby(p.model.to_numpy()).transform("mean").to_numpy()
    s = by(np.mean(d, 0)) + by(typo)
    g = p.model.str.startswith("gemini").to_numpy() & (kinds[:, 0] > 0)
    print(f"Gemini passages with a dash: {g.sum()}, mean score {s[g].mean():.2f}; all others {s[~g].mean():.2f}")
    h = np.array([int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little") for t in p.text], np.uint64)
    o = np.argsort(h)
    assert len(np.unique(h)) == len(h)
    np.savez_compressed(OUT / "style.npz", h=h[o], s=s[o].astype(np.float16))
    q = pd.Series(s).groupby(p.model)
    print(pd.DataFrame(dict(n=q.size(), mean=q.mean(), sd=q.std())).round(2).to_string())


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    what = sys.argv[2:] or ["rows", "folds", "near", "style", "refs"]
    if "rows" in what:
        more_rows(sys.argv[1])
    if "folds" in what:
        folds()
    if "near" in what:
        near_official(sys.argv[1])
    if "style" in what:
        style(sys.argv[1])
    if "refs" in what:
        refs(sys.argv[1])
