"""The Qwen3.8-27B reader with the other answers to the prompt in view (tpu_hybrid.py's sequences), on the NF4 base and two T4s.

Same command line and output as bicl_worker.py, so infer.py runs it like any Bi-Cluster reader (spec["worker"]):

    python r27_context.py --query q.csv --groups g.npy --spec '<json>' --out out.npz [--rows rows.npy | --plan plan.npz] [--refs refs.npz]

Every group is read twice, in order and in reverse: "passage <sep> passage ...", each passage judged at its own last token, so
that together each one has seen all the others; the two log-probabilities are averaged. spec: ckpt (adapter folder), labels,
temp, max_k, max_cluster_tokens, and the inputs of r27_stage.py (reference, shards, wheels_assets, work).

An adapter trained with labelled twins (exp135: "names" and "unknown" in its config) has a marker after every passage but the last.
--refs then adds a reading with labelled answers on the same subject in front (tpu_hybrid.predict_shown): arrays q (row of --query),
rank (0 = closest prompt), ref (number of the answer), text and label (per answer) and guess (per row of --query: the label it goes
by so far; its family is looked up). Where there are such answers, `plain` becomes (1 - w) * without + w * with them, w = spec
"shown_w" (1.0); with spec "shown_only" those passages are not read without them.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import r27_stage as R

T0 = time.time()
lsm = lambda z: (lambda y: y - np.log(np.exp(y).sum(1, keepdims=True)))(z - z.max(1, keepdims=True))


def log(*a):
    print(f"[r27c {time.time() - T0:6.0f}s]", *a, flush=True)


FAMILY = lambda label: "glm" if label.split("-")[0] in ("kimi", "qwen3.8") else label.split("-")[0]     # tpu_run.py's families


def clusters_of(groups, n_tok, max_k, max_tokens, over=1):
    """tpu_cluster.make_clusters: every group in clusters of at most max_k passages and max_tokens tokens (`over` more per passage)."""
    out = []
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g).tolist()
        parts = max(1, -(-len(idx) // max_k))
        for i in range(parts):
            cur, tok = [], 0
            for j in idx[i::parts]:
                t = n_tok[j] + over
                if cur and tok + t > max_tokens:
                    out.append(cur)
                    cur, tok = [], 0
                cur.append(j)
                tok += t
            if cur:
                out.append(cur)
    return out


def sequences(clusters, toks, sep, unknown=None):
    """[(token ids, [(passage, position of its last token)])]: every cluster forwards, those with company backwards too."""
    out, gap = [], [sep] if unknown is None else [unknown, sep]
    for order in (1, -1):
        for c in clusters:
            if order == -1 and len(c) == 1:
                continue
            ids, ends = [], []
            for m, i in enumerate(c[::order]):
                ids += (gap if m else []) + list(toks[i])
                ends.append((i, len(ids) - 1))
            out.append((ids, ends))
    return out


def twins_in_front(groups, toks, refs, ref_toks, ref_label, guess, names, unknown, sep, max_k=4, most=7, length=1408):
    """tpu_hybrid.predict_shown's sequences. refs: per passage [(rank of the prompt, number of the answer)]; guess: per passage a label."""
    n_tok, out = [len(t) for t in toks], []
    for c in clusters_of(groups, n_tok, max_k, length // 2, 2):
        fams, room, seen, got = {FAMILY(guess[i]) for i in c}, length - sum(n_tok[i] + 2 for i in c), set(), []
        for rank, r in sorted((x for i in c for x in refs[i]), key=lambda x: x[0]):
            if len(got) >= most:
                break
            key = (rank, ref_label[r])
            if r in seen or key in seen or FAMILY(ref_label[r]) not in fams or room < len(ref_toks[r]) + 2:
                continue
            seen.update((r, key))
            got.append(r)
            room -= len(ref_toks[r]) + 2
        if not got:
            continue
        ids, ends = [], []
        for r in got[::-1]:                                  # the closest prompt stands next to the passages
            ids += list(ref_toks[r]) + [names[ref_label[r]], sep]
        for m, i in enumerate(c):
            ids += ([unknown, sep] if m else []) + list(toks[i])
            ends.append((i, len(ids) - 1))
        out.append((ids, ends))
    return out


def read(model, head, seqs, n, pad, budget=1536, batch=12, log=print):
    """Mean log-probabilities of the readings of every passage: (n, 18) and how often it was read."""
    import torch
    import torch.nn.functional as F

    order = np.argsort([-len(s) for s, _ in seqs], kind="stable")
    total, seen, i, t, shown = np.zeros((n, 18)), np.zeros(n), 0, time.time(), time.time()
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    first = next(lm.embed_tokens.parameters()).device
    while i < len(order):
        L = -(-len(seqs[order[i]][0]) // 64) * 64
        idx = order[i:i + min(batch, max(1, budget // L))]
        try:
            with torch.inference_mode():
                x = torch.full((len(idx), len(seqs[idx[0]][0])), pad, dtype=torch.long)
                keep = torch.zeros_like(x)
                for r, j in enumerate(idx):
                    s = seqs[j][0]
                    x[r, :len(s)], keep[r, :len(s)] = torch.tensor(s), 1
                h = lm(input_ids=x.to(first), attention_mask=keep.to(first), use_cache=False).last_hidden_state
                at = [(r, e, p) for r, j in enumerate(idx) for p, e in seqs[j][1]]
                z = h[torch.tensor([a[0] for a in at], device=h.device), torch.tensor([a[1] for a in at], device=h.device)]
                z = F.linear(z.to(head.device, torch.float32), head).cpu().numpy().astype(np.float64)
        except torch.cuda.OutOfMemoryError:
            if len(idx) == 1:
                raise
            torch.cuda.empty_cache()
            batch = max(1, len(idx) // 2)
            log("out of memory, batch size now", batch)
            continue
        assert np.isfinite(z).all()
        np.add.at(total, [a[2] for a in at], lsm(z))
        np.add.at(seen, [a[2] for a in at], 1)
        i += len(idx)
        if time.time() - shown > 120:
            shown = time.time()
            log(f"{i} / {len(order)} sequences, {(time.time() - t) / i * (len(order) - i) / 60:.0f} min left")
    return total / np.maximum(seen, 1)[:, None], seen


def predict(model, tok, head, order, spec, texts, groups, log=log, refs=None):
    """plain / cent / multi for bicl_worker's output; order: the column of every label in the adapter's head.
    refs: dict(lists, text, label, guess) for the reading with labelled twins."""
    cfg = json.loads((Path(spec["ckpt"]) / "adapter_config.json").read_text())
    names, unknown, sep = cfg.get("names"), cfg.get("unknown"), int(cfg["separator"])
    cut = lambda t: [x or [tok.eos_token_id] for x in tok(list(t), add_special_tokens=False, truncation=True, max_length=int(spec.get("max_pass_len", 448)))["input_ids"]]
    ids, groups, n, pad = cut(texts), np.asarray(groups), len(texts), tok.pad_token_id if tok.pad_token_id is not None else 0
    shown, has = np.zeros((n, 18)), np.zeros(n, bool)
    temp = float(spec.get("temp", 1.0))
    if refs is not None and names:
        seqs = twins_in_front(groups, ids, refs["lists"], cut(refs["text"]), refs["label"], refs["guess"], names, unknown, sep, int(spec.get("max_k_shown", 4)), int(spec.get("most", 7)), int(spec.get("length", 1408)))
        log(f"labelled twins in front: {len(seqs)} sequences, {sum(len(s) for s, _ in seqs)} tokens")
        if seqs:
            lp, seen = read(model, head, seqs, n, pad, log=log)
            has = seen > 0
            shown[has] = lsm(lp[has][:, order] / temp)
    cl = clusters_of(groups, [len(x) for x in ids], int(spec.get("max_k", 6)), int(spec.get("max_cluster_tokens", 1400)), 2 if names else 1)
    todo = [c for c in cl if not (spec.get("shown_only") and has[c].all())]
    seqs = sequences(todo, ids, sep, unknown if names else None)
    log(f"{n} passages in {len(cl)} clusters, {len(seqs)} sequences, {sum(len(s) for s, _ in seqs)} tokens")
    plain, seen = np.zeros((n, 18)), np.zeros(n)
    if seqs:
        lp, seen = read(model, head, seqs, n, pad, log=log)
        plain[seen > 0] = lsm(lp[seen > 0][:, order] / temp)
    assert ((seen > 0) | has).all()
    multi = np.zeros(n, bool)
    for c in cl:
        multi[c] = len(c) > 1
    w = np.where(has, np.where(seen > 0, float(spec.get("shown_w", 1.0)), 1.0), 0.0)[:, None]
    both = lsm((1 - w) * plain + w * shown)
    return dict(plain=both, cent=np.zeros_like(both), multi=multi, without=plain, shown=shown, has=has)


def main():
    ap = argparse.ArgumentParser()
    for k in ("query", "groups", "spec", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--rows", default="")
    ap.add_argument("--plan", default="")
    ap.add_argument("--refs", default="")
    a = ap.parse_args()
    spec = json.loads(a.spec)
    if spec.get("wheels_assets") and not os.environ.get("_NTL_R27_REEXEC"):
        target = R.install_wheels(Path(spec["wheels_assets"]), Path("/kaggle/temp/py38"))
        env = dict(os.environ, PYTHONPATH=str(target) + ((":" + os.environ["PYTHONPATH"]) if os.environ.get("PYTHONPATH") else ""),
                   _NTL_R27_REEXEC="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        os.execve(sys.executable, [sys.executable, "-u", os.path.abspath(__file__)] + sys.argv[1:], env)
    from transformers import AutoTokenizer

    q = pd.read_csv(a.query, dtype={"id": str})
    texts, groups = q.text.fillna("").astype(str).tolist(), np.load(a.groups)
    entry, cluster, main_ = (np.load(a.rows) if a.rows else np.arange(len(texts))), None, None
    if a.plan:
        with np.load(a.plan) as p:
            entry, cluster, main_ = p["rows"], p["groups"], p["main"]
    cluster = groups[entry] if cluster is None else cluster
    main_ = np.ones(len(entry), bool) if main_ is None else main_
    reference = Path(spec["reference"])
    reference = reference / "base" if (reference / "base" / "config.json").is_file() else reference
    work = Path(spec.get("work", "/kaggle/temp/r27/base"))
    work.mkdir(parents=True, exist_ok=True)
    shards = R.stage_shards([Path(p) for p in spec["shards"]], work / "staged")
    model = R.load_backbone(R.build_base(work / "qwen38-27b-nf4-text", shards, reference))
    tok = AutoTokenizer.from_pretrained(reference, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    have = json.loads((Path(spec["ckpt"]) / "adapter_config.json").read_text())["labels"]
    head, n = R.attach_adapter(model, Path(spec["ckpt"]), have)
    log(f"ready: {n} LoRA layers")
    t = time.time()
    refs = None
    if a.refs:
        with np.load(a.refs, allow_pickle=False) as z:
            of = [[] for _ in range(len(texts))]
            for i, k, j in zip(z["q"], z["rank"], z["ref"]):
                of[i].append((int(k), int(j)))
            guess = z["guess"].astype(str)
            refs = dict(lists=[of[i] for i in entry], text=z["text"].astype(str).tolist(), label=z["label"].astype(str).tolist(), guess=[guess[i] for i in entry])
    r = predict(model, tok, head, [have.index(l) for l in spec["labels"]], spec, [texts[i] for i in entry], cluster, refs=refs)
    keep = np.flatnonzero(main_)
    rows = entry[keep]
    np.savez(a.out + ".tmp.npz", ids=q.id.values[rows].astype("U"), rows=rows, plain=r["plain"][keep].astype(np.float32), cent=r["cent"][keep].astype(np.float32),
             multi=r["multi"][keep], without=r["without"][keep].astype(np.float32), shown=r["shown"][keep].astype(np.float32), has=r["has"][keep], seconds=time.time() - t)
    os.replace(a.out + ".tmp.npz", a.out)
    log("saved", a.out, len(rows))


if __name__ == "__main__":
    main()
