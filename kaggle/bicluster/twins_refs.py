"""Labelled topic twins for the 27B reader (exp135): for the passages it will read, the answers of the siblings its group goes by so
far to the closest prompts of the index, in the form r27_context.py --refs takes. The rule is build_tpu_data.py's `refs`.

    python twins_refs.py --query q.csv --groups g.npy --guess guess.npz --index <folder of ntl-twins-index> --out refs.npz

guess.npz: rows (which passages of the query), guess (a label per passage of the query)
The first call looks up every passage of the query and keeps the answers of all models beside --out (twins_refs_cache.npz); the calls of the
readers that follow only pick from it by their own guess.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

import twins

T0 = time.time()
log = lambda *a: print(f"[refs {time.time() - T0:5.0f}s]", *a, flush=True)


def look_up(x, texts, top=6, least=0.10):
    """-> table: q (row of the query), rank of the prompt, row of the index, label; one answer per model and prompt, the length nearest."""
    P = x.pairs(texts, top=top, least=least)
    words = np.array([len(str(t).split()) for t in texts], float)
    d = pd.DataFrame(dict(q=P["q"], rank=P["rank"], row=P["row"], label=P["label"], off=np.abs(np.log(x.words[P["row"]]) - np.log(np.maximum(words[P["q"]], 1)))))
    return d.sort_values("off", kind="stable").drop_duplicates(["q", "rank", "label"]).sort_values(["q", "rank", "label"]).reset_index(drop=True).drop(columns="off")


def pick(d, labels, rows, groups, guess):
    """The answers by the families that the passage's prompt group goes by, for the passages that will be read."""
    fam, of = twins.families(labels), {l: i for i, l in enumerate(labels)}
    going_by = {(g, fam[of[l]]) for g, l in zip(np.asarray(groups)[rows], np.asarray(guess)[rows])}
    d = d[np.isin(d.q, rows)]
    return d[[(g, f) in going_by for g, f in zip(np.asarray(groups)[d.q], fam[d.label])]].reset_index(drop=True)


def references(x, texts, rows, groups, guess, top=6, least=0.10):
    return pick(look_up(x, texts, top, least), x.labels, rows, groups, guess)


def main():
    p = argparse.ArgumentParser()
    for k in ("query", "groups", "guess", "index", "out"):
        p.add_argument("--" + k, required=True)
    a = p.parse_args()
    q = pd.read_csv(a.query, dtype={"id": str})
    with np.load(a.guess, allow_pickle=False) as z:
        rows, guess = z["rows"], z["guess"].astype(str)
    cache = os.path.join(os.path.dirname(os.path.abspath(a.out)), "twins_refs_cache.npz")
    ids = q.id.to_numpy().astype("U")
    have = None
    if os.path.isfile(cache):
        with np.load(cache, allow_pickle=False) as z:
            if np.array_equal(z["ids"], ids):
                have = {k: z[k] for k in z.files}
    if have is None:
        x = twins.Index.load(a.index + "/index", views=())
        text = pd.read_parquet(a.index + "/passages.parquet", columns=["text", "model"])
        assert len(text) == len(x.label) and (text.model.to_numpy() == np.array(x.labels)[x.label]).all()
        d = look_up(x, q.text.fillna("").astype(str).tolist())
        use, ref = np.unique(d.row, return_inverse=True)
        data = [t.encode() for t in text.text.iloc[use]]
        have = dict(ids=ids, q=d.q.to_numpy(), rank=d["rank"].to_numpy(), ref=ref, label=d.label.to_numpy(), labels=np.array(x.labels), text_bytes=np.frombuffer(b"".join(data), np.uint8), text_at=np.cumsum([0] + [len(b) for b in data]))
        np.savez(cache + ".tmp.npz", **have)
        os.replace(cache + ".tmp.npz", cache)
        log(f"looked up {len(q)} passages: {len(use)} answers kept")
    labels = have["labels"].astype(str).tolist()
    d = pick(pd.DataFrame({k: have[k] for k in ("q", "rank", "ref", "label")}), labels, rows, np.load(a.groups), guess)
    use, ref = np.unique(d.ref, return_inverse=True)
    raw, at = have["text_bytes"].tobytes(), have["text_at"]
    data = [raw[at[i]:at[i + 1]] for i in use]
    label = np.zeros(len(use), np.int64)
    label[ref] = d.label.to_numpy()
    np.savez(a.out + ".tmp.npz", q=d.q.to_numpy(), rank=d["rank"].to_numpy(), ref=ref, label=np.array(labels)[label].astype("U"), guess=guess,
             text_bytes=np.frombuffer(b"".join(data), np.uint8), text_at=np.cumsum([0] + [len(b) for b in data]))
    os.replace(a.out + ".tmp.npz", a.out)
    log(f"{len(rows)} passages, {d.q.nunique()} with labelled twins, {len(d) / max(1, d.q.nunique()):.1f} answers each, {len(use)} texts")


if __name__ == "__main__":
    main()
