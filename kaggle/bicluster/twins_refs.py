"""Labelled topic twins for the 27B reader (exp135): for the passages it will read, the answers of the siblings its group goes by so
far to the closest prompts of the index, in the form r27_context.py --refs takes. The rule is build_tpu_data.py's `refs`.

    python twins_refs.py --query q.csv --groups g.npy --guess guess.npz --index <folder of ntl-twins-index> --out refs.npz

guess.npz: rows (which passages of the query), guess (a label per passage of the query)
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import twins

T0 = time.time()
log = lambda *a: print(f"[refs {time.time() - T0:5.0f}s]", *a, flush=True)


def references(x, texts, rows, groups, guess, top=6, least=0.10):
    """-> table: q (row of the query), rank of the prompt, row of the index; one answer per model and prompt, the length nearest."""
    fam = twins.families(x.labels)
    of = {l: i for i, l in enumerate(x.labels)}
    P = x.pairs([texts[i] for i in rows], top=top, least=least)
    q = np.asarray(rows)[P["q"]]
    words = np.array([len(str(t).split()) for t in texts], float)
    d = pd.DataFrame(dict(q=q, rank=P["rank"], row=P["row"], label=P["label"], off=np.abs(np.log(x.words[P["row"]]) - np.log(np.maximum(words[q], 1)))))
    going_by = {(g, fam[of[l]]) for g, l in zip(np.asarray(groups)[rows], np.asarray(guess)[rows])}
    d = d[[(g, f) in going_by for g, f in zip(np.asarray(groups)[d.q], fam[d.label])]]
    return d.sort_values("off").drop_duplicates(["q", "rank", "label"]).sort_values(["q", "rank", "label"]).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser()
    for k in ("query", "groups", "guess", "index", "out"):
        p.add_argument("--" + k, required=True)
    a = p.parse_args()
    q = pd.read_csv(a.query, dtype={"id": str})
    with np.load(a.guess, allow_pickle=False) as z:
        rows, guess = z["rows"], z["guess"].astype(str)
    x = twins.Index.load(a.index + "/index", views=())
    text = pd.read_parquet(a.index + "/passages.parquet", columns=["text", "model"])
    assert len(text) == len(x.label) and (text.model.to_numpy() == np.array(x.labels)[x.label]).all()
    d = references(x, q.text.fillna("").astype(str).tolist(), rows, np.load(a.groups), guess)
    use, ref = np.unique(d.row, return_inverse=True)
    data = [t.encode() for t in text.text.iloc[use]]
    np.savez(a.out + ".tmp.npz", q=d.q.to_numpy(), rank=d["rank"].to_numpy(), ref=ref, label=text.model.iloc[use].to_numpy().astype("U"), guess=guess,
             text_bytes=np.frombuffer(b"".join(data), np.uint8), text_at=np.cumsum([0] + [len(b) for b in data]))
    os.replace(a.out + ".tmp.npz", a.out)
    log(f"{len(rows)} passages, {d.q.nunique()} with labelled twins, {len(d) / max(1, d.q.nunique()):.1f} answers each, {len(use)} texts")


if __name__ == "__main__":
    main()
