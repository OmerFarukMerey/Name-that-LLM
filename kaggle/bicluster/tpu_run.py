"""exp106 driver: one TPU v5e-8 session that continues a published Bi-Cluster reader on the newest public pool.

    python tpu_run.py '<json>'     (written and started by the notebook of build_tpu_reader.py)

1. read the base ahead into the page cache while the data is tokenised;
2. check: the published reader, read here in bf16, must reproduce its known accuracy on the fresh rows (or the run stops
   before it spends the session);
3. stage 1: the pool (clusters of 1-6 answers per prompt) with the official passages mixed in, cosine schedule fitted to
   the time left; optional "close" stage: the pool passages that look most official (exp133); stage 2: a few passes over
   the official passages at a low rate; EMA weights throughout;
4. balanced accuracy and NLL on sets no reader has seen: 1,460 rows of kirderf's generations (12 classes, the
   pipeline's own prompt groups), jamesweatherhead's 2,700-passage exam (18 classes, used for evaluation only), and, for a
   published reader that left a fold of the official passages out ("folds"), that fold: it is recognised by the reader's
   own accuracy, stays out of the training, and only the last checkpoint ("all") learns it.
Checkpoints go to <out>/<tag> in the published layout, evaluation log-probabilities to <out>/eval_<tag>.npz.
"""
import hashlib
import json
import os
import sys
import threading
import time
import traceback

import numpy as np
import pandas as pd

A = json.loads(sys.argv[1])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
import jax  # noqa: E402

import tpu_cluster as C  # noqa: E402
from pool_keys import norm, prompt_keys  # noqa: E402

C.T0 = A["t0"]
log = C.log
OUT = A["out"]
os.makedirs(OUT, exist_ok=True)
left = lambda: A["deadline_s"] - (time.time() - A["t0"])
RNG = np.random.default_rng(A.get("seed", 0))
report = {"args": A, "evals": {}, "steps": []}


def save_report():
    json.dump(report, open(os.path.join(OUT, "report.json"), "w"), indent=1, default=float)


def memory():
    try:
        s = [d.memory_stats() for d in jax.local_devices()]
        return {"peak_gib": round(max(x.get("peak_bytes_in_use", 0) for x in s) / 2**30, 2),
                "limit_gib": round(min(x.get("bytes_limit", 0) for x in s) / 2**30, 2)}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:80]}


# ------------------------------------------------------------------------------------------------------------------ data
PAIRS = None


def hash64(texts):
    return np.array([int.from_bytes(hashlib.blake2b(str(t).encode(), digest_size=8).digest(), "little") for t in texts], np.uint64)


def official_style(texts, y):
    """exp133: log-odds that a passage is official rather than from the pool (topic words masked), centred per label; 0 without one."""
    if not (A.get("style_file") and os.path.isfile(A["style_file"])):
        return None
    with np.load(A["style_file"], allow_pickle=False) as z:
        names, value = z["h"], z["s"].astype(np.float64)
    h = hash64(texts)
    at = np.minimum(np.searchsorted(names, h), len(names) - 1)
    ok = names[at] == h
    s = pd.Series(np.where(ok, value[at], np.nan))
    s = (s - s.groupby(y).transform("mean")).fillna(0.0).to_numpy()
    log(f"official style known for {ok.mean():.3f} of the passages; quantiles", np.quantile(s, [0.05, 0.25, 0.5, 0.75, 0.95]).round(2).tolist())
    return s


def likeness(s, y, power, lo, hi):
    """Importance of a passage by its style, 1 on average within its label."""
    v = pd.Series(np.exp(np.clip(power * s, -8, 8)))
    return np.clip((v / v.groupby(y).transform("mean")).to_numpy(), lo, hi)


def test_groups(prompt, seed):
    """Every prompt's answers in groups of 1-4, the sizes of the hidden test."""
    g, k, out = np.random.default_rng(seed), 0, np.zeros(len(prompt), np.int64)
    for _, idx in sorted(pd.Series(prompt).groupby(np.asarray(prompt)).indices.items()):
        idx = g.permutation(idx)
        while len(idx):
            n = int(g.choice([1, 2, 3, 4], p=[0.30, 0.30, 0.25, 0.15]))
            out[idx[:n]] = k
            idx, k = idx[n:], k + 1
    return out


REFS, NEAR_OFFICIAL = {}, {}


def look_up(pool, toks, y, tr, key):
    """exp135: for every judged passage the pool's answers to the prompts closest to its subject (build_tpu_data.py), as
    {set: (per passage [(rank of the prompt, number)], tokens, classes)}; the closest prompt comes first.
    NEAR_OFFICIAL (exp148): per official prompt the groups of the pool that its passages found, the most often found first: official
    passages are trained beside labelled answers too, as the hidden ones are read."""
    if not (A.get("eval_refs") and os.path.isfile(A["eval_refs"]) and A.get("show_p")):
        return
    h = hash64(pool.text)
    o = np.argsort(h)
    with np.load(A["eval_refs"], allow_pickle=False) as z:
        for name in sorted({k.split("__")[0] for k in z.files}):
            q, rank, want, n = (z[f"{name}__{k}"] for k in ("q", "rank", "h", "n"))
            at = o[np.minimum(np.searchsorted(h[o], want), len(o) - 1)]
            ok = h[at] == want
            use, number = np.unique(at[ok], return_inverse=True)
            lists = [[] for _ in range(int(n))]
            for i, r, j in zip(q[ok], rank[ok], number):
                lists[i].append((int(r), int(j)))
            REFS[name] = ([sorted(v) for v in lists], [toks[i] for i in use], y[use])
            log(f"labelled twins for {name}: {ok.mean():.3f} of {len(q)} found in the pool, {np.mean([len(v) for v in lists]):.1f} answers per passage")
            if name == "official" and A.get("show_official", True):
                near = z[f"{name}__close"][ok] if f"{name}__close" in z.files and z[f"{name}__close"].any() else np.ones(ok.sum())
                f = pd.DataFrame(dict(q=q[ok], group=np.unique(key, return_inverse=True)[1][at[ok]], worth=1 / (1.0 + rank[ok]), near=near))
                f = f[f.near >= A.get("show_min", 0.0)].drop_duplicates(["q", "group"])
                f["prompt"] = tr.prompt_id.astype(str).to_numpy()[f.q]
                for p, d in f.groupby("prompt"):
                    NEAR_OFFICIAL["T:" + p] = [int(g) for g in d.groupby("group").worth.sum().sort_values(ascending=False).index[:10]]
                log(f"official prompts with pool prompts on their subject: {len(NEAR_OFFICIAL)} of {tr.prompt_id.nunique()}, {np.mean([len(v) for v in NEAR_OFFICIAL.values()]) if NEAR_OFFICIAL else 0:.1f} each")


def load_data(labels, tok, max_len):
    ix = {l: i for i, l in enumerate(labels)}
    enc = lambda s: [e.ids[:max_len] for e in tok.encode_batch([str(t) for t in s], add_special_tokens=False)]
    tr = pd.read_csv(A["train_csv"], dtype={"id": str})
    vault = pd.read_parquet(A["vault"])
    fresh = pd.read_csv(A["fresh_test"], dtype={"id": str}).merge(pd.read_csv(A["fresh_truth"], dtype={"id": str}).drop(columns=["text"], errors="ignore"), on="id")
    z = np.load(A["fresh_terms"], allow_pickle=False)
    assert z["ids"].astype(str).tolist() == fresh.id.tolist(), "the fresh rows differ from the earlier evaluation"
    vg = test_groups(vault.cluster.to_numpy(), 7)
    small = tr[tr.prompt_id.isin(sorted(tr.prompt_id.unique())[:8])]
    evals = {"fresh": (enc(fresh.text), z["groups"], fresh.model.map(ix).to_numpy(), fresh.id.astype(str).to_numpy()),
             "exam": (enc(vault.text), vg, vault.model.map(ix).to_numpy(), vault.id.astype(str).to_numpy()),
             "train8": (enc(small.text), np.unique(small.prompt_id, return_inverse=True)[1], small.model.map(ix).to_numpy(), small.id.to_numpy())}
    if A.get("folds") and os.path.isfile(A["folds"]):       # cut down to the fold this reader never saw once it is known
        evals["official"] = (enc(tr.text), test_groups(tr.prompt_id.to_numpy(), 11), tr.model.map(ix).to_numpy(), tr.id.to_numpy())
    if A.get("pairs") and os.path.isfile(A["pairs"]):       # exp114: the same passage alone, with a mate of its own author, with another author's
        global PAIRS
        PAIRS = pd.read_csv(A["pairs"], dtype={"id": str})
        evals["pairs"] = (enc(PAIRS.text), PAIRS.group.to_numpy(), PAIRS.model.map(ix).to_numpy(), PAIRS.id.to_numpy())
    if A.get("stack_rows") and os.path.isfile(A["stack_rows"]):     # exp129: fresh passages of all 18 classes, for the ensemble's weights
        st = pd.read_parquet(A["stack_rows"])
        evals["stack"] = (enc(st.text), st.group.to_numpy(), st.model.map(ix).to_numpy(), st.id.to_numpy())
    pool = pd.read_parquet(A["pool"])
    n0 = len(pool)
    pool = pool[~pool.source_dataset.str.startswith(tuple(A["exclude_sources"]))]
    words = pool.text.str.split().str.len()
    pool = pool[words.between(30, 300) & pool.model.isin(labels)]
    held = set(map(norm, fresh.text)) | set(map(norm, vault.text)) | set(map(norm, tr.text)) | set(map(norm, PAIRS.text if PAIRS is not None else []))
    held |= set(map(norm, st.text)) | set(map(norm, st.text_raw)) if "stack" in evals else set()
    pool = pool[~pool.text.map(norm).isin(held)].reset_index(drop=True)
    key, single = prompt_keys(pool, A["regroup"], log)
    n_old = len(pool)
    # exp129: sets the pool lacks ("C:" keys complete the pool's own panels); exp133: kirderf's passages on prompts outside the evaluation
    # near_official: hashes of extra passages on official train topics; the pool itself has none, and the held-out fold must stay unseen
    close = np.load(A["near_official"]) if A.get("near_official") and os.path.isfile(A["near_official"]) else np.zeros(0, np.uint64)
    for path in [A[k] for k in ("extra_pool", "more_rows") if A.get(k) and os.path.isfile(A[k])]:
        more = pd.read_parquet(path)
        more = more[(more.fidelity >= A["extra_min"]) & more.model.isin(labels) & more.text.str.split().str.len().between(30, 300)]
        more = more[~more.text.map(norm).isin(held | set(pool.text.map(norm))) & ~np.isin(hash64(more.text), close)].reset_index(drop=True)
        log(f"extra passages {len(more)} of {more.prompt_key.nunique()} prompts ({np.isin(more.prompt_key, key).mean():.2f} joined to a prompt of the pool):",
            more.source_dataset.value_counts().to_dict())
        pool = pd.concat([pool, more.drop(columns=["prompt_key"])], ignore_index=True)
        key, single = np.concatenate([key, more.prompt_key.to_numpy().astype(str)]), np.concatenate([single, np.zeros(len(more), bool)])
    if A.get("limit_pool"):
        keep = np.sort(np.random.default_rng(1).permutation(len(pool))[: A["limit_pool"]])
        pool, key = pool.iloc[keep].reset_index(drop=True), key[keep]
    y = pool.model.map(ix).to_numpy()
    n_c = np.bincount(y, minlength=18)
    w = np.clip((n_c.mean() / np.maximum(n_c, 1)) ** A["class_power"], 0.5, 3.0)[y]
    # fidelity: how often a classifier fitted on the official passages alone recognises a source's text for a label,
    # against the usual rate for that label (the pool author's own check)
    chk = pd.read_csv(A["label_check"])
    fid = {(s, m): (a + 0.02) / (b + 0.02) for s, m, a, b in zip(chk.source_dataset, chk.model, chk["mean"], chk["usual"])}
    f = np.array([fid.get(k, 1.0) for k in zip(pool.source_dataset, pool.model)])
    if "fidelity" in pool:
        f = np.where(pool.fidelity.notna(), pool.fidelity, f)
    f = np.clip(f, *A["fidelity_clip"])
    style = official_style(pool.text, y)
    worth = f * (likeness(style, y, A["style_power"], *A["style_clip"]) if style is not None else 1.0)
    # sources published after the readers' own pool are read in every pass, the older ones in a part of the passes
    new = pool.source_dataset.str.startswith(tuple(A["new_sources"])).to_numpy() | (pool.fidelity.notna().to_numpy() if "fidelity" in pool else False)
    # a prompt's chance in a pass is its passages' mean worth (at most 1); what the chance cannot express goes into the loss
    want = np.where(new, 1.0, A["old_keep"]) * worth
    keep = np.clip(pd.Series(want).groupby(key).transform("mean").to_numpy(), A.get("least_chance", 0.05), 1.0) if style is not None else np.where(new, 1.0, A["old_keep"])
    w = w * np.clip(want / keep, 0.25, 4.0)
    toks = enc(pool.text)
    log(f"pool {n0} -> {len(pool)} passages, {len(np.unique(key))} groups, {int(single.sum())} without a prompt; {int(new.sum())} from newer "
        f"sources, {keep.sum():.0f} per pass; mean tokens "
        f"{np.mean([len(t) for t in toks]):.0f}; classes {dict(zip(labels, n_c.tolist()))}")
    off = dict(toks=enc(tr.text), y=tr.model.map(ix).to_numpy(), key=("T:" + tr.prompt_id.astype(str)).to_numpy(), prompt=tr.prompt_id.astype(str).to_numpy())
    data = dict(toks=toks, y=y, w=w.astype(np.float32), key=key, keep=keep, near=near_groups(key), source=pd.factorize(pool.source_dataset)[0])
    if A.get("show_p"):                                      # labelled twins may be more distant: the reader learns when they are of little use
        data["show"] = near_groups(key, A.get("show_min"))
    look_up(pool, toks, y, tr, key)
    if style is not None and A.get("close_passages"):       # the late stage: prompts by how official their passages look
        v = pd.Series(f * likeness(style, y, A["close_power"], 0.02, 20.0)).groupby(key).transform("mean").to_numpy()
        lo, hi = 0.0, 1e3
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.minimum(mid * v, 1.0).sum() < A["close_passages"] else (lo, mid)
        chance = np.minimum(hi * v, 1.0)
        cw = np.clip((n_c.mean() / np.maximum(n_c, 1)) ** A["class_power"], 0.5, 3.0)[y] * f
        data["close"] = dict(data, keep=chance, w=cw.astype(np.float32))
        log(f"close stage: {chance.sum():.0f} passages per pass; mean style {np.average(style, weights=chance):.2f} against {np.average(style, weights=keep):.2f} in stage 1; by source",
            pd.Series(chance).groupby(pool.source_dataset.to_numpy()).sum().sort_values(ascending=False).head(8).round().astype(int).to_dict())
    return evals, data, off


def groups_of(key, offset=0):
    u, inv = np.unique(key, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    cuts = np.flatnonzero(np.diff(inv[order])) + 1
    return [g + offset for g in np.split(order, cuts)]


# ----------------------------------------------------------------------------------------------------------- evaluation
LAST = {}


def evaluate(tag, train, sets, save=True):
    res, dump = {}, {}
    for name in [s for s in sets if s in EVALS]:
        toks, groups, y, ids = EVALS[name]
        t = time.time()
        plain, cent, multi = M.predict(EVAL, train, BASE, PACK, toks, groups)
        lsm = lambda v: v - np.logaddexp.reduce(v, 1, keepdims=True)
        # the hybrid reader has no centred head: `cent` / `twin` are its readings of every passage on its own
        twin = cent if HYBRID else lsm(plain + 0.15 * np.where(multi[:, None], cent, 0.0))
        cls = sorted(set(y.tolist()))
        ba = lambda s: float(np.mean([(s[y == c].argmax(1) == c).mean() for c in cls]))
        nll = lambda s: float(-s[np.arange(len(y)), y].mean())
        res[name] = dict(plain=ba(plain), twin=ba(twin), nll=nll(plain), nll_twin=nll(twin), rows=len(y), seconds=round(time.time() - t, 1))
        LAST[name] = plain
        dump.update({f"{name}__{k}": v for k, v in getattr(M.predict, "extra", {}).items()})
        dump.update({f"{name}__plain": plain.astype(np.float32), f"{name}__cent": cent.astype(np.float32), f"{name}__multi": multi,
                     f"{name}__ids": ids.astype("U"), f"{name}__y": y, f"{name}__groups": groups})
        if name in A.get("shown_sets", {}).get(tag, A.get("shown_sets", {}).get("mid", []) if tag.startswith("s1_") else []) and name in REFS:
            t = time.time()
            lists, ref_toks, ref_y = REFS[name]
            shown, has = M.predict_shown(EVAL, train, BASE, PACK, toks, groups, lists, ref_toks, ref_y, plain.argmax(1), FAMILY)
            both = np.where(has[:, None], shown, plain)
            dump.update({f"{name}__shown": shown.astype(np.float32), f"{name}__has": has})
            i = np.flatnonzero(has)
            res[name].update(shown=ba(both), nll_shown=nll(both), has=float(has.mean()), acc_has=float((plain[i].argmax(1) == y[i]).mean()), acc_has_shown=float((shown[i].argmax(1) == y[i]).mean()),
                             nll_has=float(-plain[i, y[i]].mean()), nll_has_shown=float(-shown[i, y[i]].mean()), seconds_shown=round(time.time() - t, 1))
        assert np.isfinite(plain).all()
        if name == "pairs":
            hit = PAIRS.assign(hit=plain.argmax(1) == y)[PAIRS.role == "x"].groupby(["source", "setting"]).hit.mean()
            res[name]["x"] = {"/".join(k): round(float(v), 4) for k, v in hit.items()}
            log(f"PAIRS {tag}", json.dumps(res[name]["x"]))
    log(f"EVAL {tag}", json.dumps({k: {a: round(b, 4) for a, b in v.items() if a != "x"} for k, v in res.items()}))
    report["evals"][tag] = res
    if save:
        np.savez_compressed(os.path.join(OUT, f"eval_{tag}.npz"), **dump)
    save_report()
    return res


def checkpoint(tag, train):
    meta = json.loads(json.dumps(META))
    meta["cfg"]["max_pass_len"] = A["max_pass_len"]
    meta["origin"] = dict(init=os.path.basename(A["ckpt"].rstrip("/")), pool=os.path.basename(A["pool"]), tag=tag, args={k: A[k] for k in ("lr", "head_lr", "official_copies", "stage2_passes")})
    t = time.time()
    # the checkpoints on the way in half precision: four readers with five checkpoints each would fill 15 of the 20 GB a notebook may write
    M.export(train, ARCH, meta, os.path.join(OUT, tag), np.float16 if tag in ("latest", "stage1", "close") else np.float32)
    log(f"checkpoint {tag} written in {time.time() - t:.0f} s")


# ------------------------------------------------------------------------------------------------------------- training
def run_stage(tag, state, step_fn, batches, n_steps, stop_left, lr, head_lr, warm, floor, ema, key, on_time=None):
    """Runs up to n_steps (cosine from lr to floor * lr), ends early when only stop_left seconds remain."""
    t0, tok, done, last, acc = time.time(), 0, 0, time.time(), []
    feed = C.Feeder(batches)
    try:
        for b, n in feed:
            if done >= n_steps or left() < stop_left:
                break
            f = min(1.0, (done + 1) / max(warm, 1)) * (floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * min(1.0, done / max(n_steps, 1)))))
            key, k = jax.random.split(key)
            state, aux = step_fn(state, BASE, b, k, np.float32(lr * f), np.float32(head_lr * f), np.float32(ema))
            done += 1
            tok += n
            acc.append(aux)
            if done in (1, 5, 20) or done % 200 == 0:
                a = {k_: float(np.mean([float(x[k_]) for x in acc[-200:]])) for k_ in ("loss", "plain", "acc", "norm", "good")}
                sec = time.time() - t0
                log(f"{tag} step {done}/{n_steps} loss {a['loss']:.3f} plain {a['plain']:.3f} acc {a['acc']:.3f} norm {a['norm']:.2f} good {a['good']:.3f} "
                    f"lr {lr * f:.2e} | {tok / sec:.0f} tok/s, {(time.time() - last) / max(1, len(acc)):.2f} s/step, {left() / 60:.0f} min left {memory()}")
                report["steps"].append(dict(stage=tag, step=done, lr=lr * f, tok_s=tok / sec, **a))
                if a["good"] < 0.5:
                    raise RuntimeError("most steps are non-finite")
                acc, last = [], time.time()
            if on_time is not None:
                on_time(done, state)
    finally:
        feed.close()
    jax.block_until_ready(state["t"])
    log(f"{tag}: {done} steps, {tok} tokens in {time.time() - t0:.0f} s")
    return state, done, key


def near_groups(key, least=None):
    """Per group (in groups_of's order) the groups of the most similar other prompts (build_near.py), the closest first."""
    least = A.get("near_min", 0.3) if least is None else least
    if not A.get("near_file"):
        return None
    with np.load(A["near_file"], allow_pickle=False) as z:
        names, idx, sim = z["keys"].astype(str), z["neighbours"], z["sim"]
    u = np.unique(key)
    at = np.searchsorted(u, names)
    here = np.where((at < len(u)) & (u[np.minimum(at, len(u) - 1)] == names), at, -1)        # the file's row -> our group
    out = [[] for _ in u]
    for i, g in enumerate(here):
        if g >= 0:
            out[g] = [int(here[j]) for j, s in zip(idx[i], sim[i]) if j >= 0 and here[j] >= 0 and s >= least]
    log(f"near prompts (similarity {least} or more): {np.mean([len(v) > 0 for v in out]):.3f} of {len(u)} groups have some, {np.mean([len(v) for v in out if v]):.1f} each")
    return out


def repeats(rows, model):
    """The prompt of every passage and how many answers its model gave to that prompt."""
    n = sum(len(g) for g in rows)
    prompt, copies = np.zeros(n, np.int64), np.zeros(n, np.int64)
    for k, g in enumerate(rows):
        prompt[g] = k
        copies[g] = np.bincount(model[g], minlength=18)[model[g]]
    return prompt, copies


def batch_stream(data, passes, copies_of=None, bank=None):
    """Batches over `data` for a number of passes; copies_of: (data2, n) mixes n passes of a second set into each pass. bank: the pool,
    for the labelled answers that stand beside `data` when that is the official set (they are read, not learned from)."""
    toks, y, w, model, rows = list(data["toks"]), data["y"], data["w"], data["y"], groups_of(data["key"])
    rows2 = []
    if copies_of is not None:
        d2, n2 = copies_of
        rows2 = groups_of(d2["key"], len(toks))
        toks += list(d2["toks"])
        y, w = np.concatenate([y, d2["y"]]), np.concatenate([w, np.ones(len(d2["y"]), np.float32)])
        model = y
    rows3, pool_at = [], 0 if A.get("show_p") and data.get("show") else None        # where the pool's groups start among all groups
    if A.get("show_p") and pool_at is None and bank is not None and NEAR_OFFICIAL:
        rows3, pool_at = groups_of(bank["key"], len(toks)), len(rows) + len(rows2)
        toks += list(bank["toks"])
        y, w = np.concatenate([y, bank["y"]]), np.concatenate([w, np.zeros(len(bank["y"]), np.float32)])
        model = y
    every = rows + rows2 + rows3
    n_tok = [len(t) for t in toks]
    prompt, copies = repeats(every, model)
    distinct = bool(A.get("distinct"))
    rules = None if distinct else lambda c: C.excluded(c, model, prompt, copies)
    if A.get("panel"):          # exp147: a share of the loss compares a passage only with the models that answered its prompt too
        assert distinct
        there = np.zeros((int(prompt.max()) + 1, 18), bool)
        there[prompt, model] = True
        rules = lambda c: ~there[prompt[[i if i >= 0 else ~i for i in c]]]
        log(f"panel loss at {A['panel']}: models with an answer per passage's prompt", np.quantile(there[prompt].sum(1), [0.1, 0.25, 0.5, 0.75, 0.9]).tolist())
    chance = np.array([data["keep"][g].max() for g in rows]) if "keep" in data else np.ones(len(rows))
    show = pool_at is not None
    if show:
        found = lambda d: [[pool_at + t for t in NEAR_OFFICIAL.get(str(d["key"][g[0]]), [])] for g in groups_of(d["key"])]
        near_all = (list(data["show"]) if data.get("show") else found(data)) + (found(d2) if rows2 else []) + [[]] * len(rows3)
        nowhere = lambda n: np.full(n, -1)
        source = np.concatenate([data["source"] if "source" in data else nowhere(len(data["toks"])), nowhere(len(d2["toks"]) if rows2 else 0), bank["source"] if rows3 else nowhere(0)])
        assert len(near_all) == len(every) and len(source) == len(toks)
    told = False
    for _ in range(passes):
        now = np.flatnonzero(RNG.random(len(rows)) < chance)
        cl = C.training_clusters(RNG, [rows[i] for i in now], model, n_tok, PACK, impostor=A["impostor"], n_all=len(data["toks"]),
                                 near=[[rows[j] for j in data["near"][i]] for i in now] if data.get("near") else None, near_p=A.get("near_p", 0.0), distinct=distinct)
        for _ in range(copies_of[1] if copies_of is not None else 0):
            cl += C.training_clusters(RNG, rows2, model, n_tok, PACK, impostor=0.0, distinct=distinct)
        cl = [cl[i] for i in RNG.permutation(len(cl))]
        for k in range(0, len(cl), 600):                     # the packer's own window; labelled twins are looked up as they are needed
            part_ = cl[k:k + 600]
            if show:
                home = [max(h, key=h.count) for h in ([int(prompt[i]) for i in c] for c in part_)]
                part_ = M.show_twins(RNG, part_, home, near_all, every, model, FAMILY, source, n_tok, PACK, A["show_p"], A.get("show_most", 7))
                if not told:
                    o = np.array([len(data["toks"]) <= min(i for i in c if i >= 0) if data.get("show") else True for c in part_])
                    s = np.array([min(c) < 0 for c in part_])
                    log(f"labelled answers stand beside {s.mean():.2f} of the clusters, {s[o].mean() if o.any() else 0:.2f} of the official ones ({int(o.sum())} in this window)")
                    told = True
            for r in PACK.batches(part_, n_tok):
                b, which = PACK.build(r, toks, y, w, rules)
                yield b, int((b["seg"] > 0).sum())


log("jax", jax.__version__, "devices", jax.devices(), memory())
assert A.get("cpu_test") or (jax.default_backend() == "tpu" and jax.device_count() == 8), jax.devices()
_conf = json.load(open(os.path.join(A["base"], "config.json")))
HYBRID = (_conf.get("text_config") or _conf)["model_type"].startswith("qwen3_5")
if HYBRID:                      # the Qwen3.8-27B reader: another decoder, causal, one head on every passage's last token
    import tpu_hybrid as M
else:
    M = C
shards = C.Shards(A["base"])
ahead = threading.Thread(target=shards.read_ahead, daemon=True)
ahead.start()
from tokenizers import Tokenizer  # noqa: E402

tokenizer = Tokenizer.from_file(os.path.join(A["base"], "tokenizer.json"))
tokenizer.no_padding()
tokenizer.no_truncation()
if HYBRID:
    # exp135: a passage whose author is known is followed by a letter for its class, any other by a question mark
    marks = [tokenizer.token_to_id(t) for t in A.get("marks", ["\u0120" + c for c in "ABCDEFGHIJKLMNOPQR?"])] if A.get("show_p") else None
    assert marks is None or (None not in marks and len(set(marks)) == 19), marks
    META = M.make_meta(A["ckpt"], tokenizer.token_to_id("<|im_start|>"), A["max_pass_len"], *((marks[:18], marks[18]) if marks else ()))
else:
    META = json.load(open(os.path.join(A["ckpt"], "meta.json")))
    if A.get("show_p"):         # exp141: a labelled answer ends with a tag that names its author; the T4 reader takes the ids from meta.json
        META["cfg"]["label_ids"] = [tokenizer.encode(t, add_special_tokens=False).ids for t in A.get("tags") or [f" [author: {l}]" for l in META["labels"]]]
        log("author tags:", max(map(len, META["cfg"]["label_ids"])), "tokens at most;", len({tuple(t) for t in META["cfg"]["label_ids"]}), "different ones")
CFG = META["cfg"]
LABELS = META["labels"]
assert LABELS == sorted(LABELS) and len(LABELS) == 18
_f = ["glm" if l.split("-")[0] in ("kimi", "qwen3.8") else l.split("-")[0] for l in LABELS]     # Kimi and Qwen join GLM, their usual confusion
FAMILY = np.array(A["families"]) if A.get("families") else np.unique(_f, return_inverse=True)[1]
EVALS, POOL, OFFICIAL = load_data(LABELS, tokenizer, A["max_pass_len"])
ahead.join()
MESH, ARCH = C.devices_mesh(), M.Arch(A["base"], CFG["layers"])
BESSEL, SCALE = bool(CFG.get("bessel_center")), CFG["alpha"] / CFG["r"]
PACK = M.Packer(CFG, A["rows"], A["length"], A["slots"])
_all = ["train8", "fresh", "exam", "pairs", "stack", "official"]
SETS = dict(dict(init=_all, mid=["fresh", "exam"], stage1=_all[:4] + ["official"], close=["fresh", "official"], final=_all, all=_all[:5], soup=_all[:5]), **A.get("sets", {}))
HP = dict(dropout=A["dropout"], smoothing=A["smoothing"], center_w=0.5, wd=A["wd"], clip=1.0, **({"panel": float(A["panel"])} if A.get("panel") else {}))
dtype = jax.numpy.float32 if A.get("cpu_test") else C.bf16


def unseen_fold(plain, y, prompt):
    """The prompts of the official fold that the published reader never saw: it reads the others from memory."""
    hit = plain.argmax(1) == y
    logp = pd.Series(plain[np.arange(len(y)), y]).groupby(prompt).mean().sort_values()
    best = max(((hit[~np.isin(prompt, f)].mean() - hit[np.isin(prompt, f)].mean(), name, k, f) for name, parts in json.load(open(A["folds"])).items() for k, f in enumerate(parts)), key=lambda z: z[0])
    gap, name, k, f = best
    low = set(logp.index[: len(f)])
    log(f"official fold: {name}[{k}] reads {hit[np.isin(prompt, f)].mean():.4f} against {hit[~np.isin(prompt, f)].mean():.4f} of the rest; {len(low & set(f))} of its {len(f)} prompts are among the {len(f)} it is least sure of")
    report["official_fold"] = dict(rule=name, fold=k, gap=gap, among_lowest=len(low & set(f)), prompts=sorted(f))
    return set(f) if gap >= A.get("fold_gap", 0.10) else None


def part(d, rows):
    return {k: [v[i] for i in rows] if isinstance(v, list) else v[rows] for k, v in d.items()}


with jax.set_mesh(MESH):
    t = time.time()
    BASE = M.load_base(shards, ARCH, MESH, dtype)
    TRAIN = M.load_trainable(A["ckpt"], ARCH, MESH)
    log(f"loaded {ARCH.NL} layers on {jax.device_count()} devices in {time.time() - t:.0f} s", memory())
    STEP, EVAL = M.make_steps(ARCH, MESH, SCALE, CFG["block_scale"], BESSEL, HP, dtype)
    t = time.time()
    first = evaluate("init", TRAIN, SETS["init"])
    size = lambda tag: sum(len(EVALS[n][0]) for n in SETS[tag] if n in EVALS)
    per_row = (time.time() - t) / max(1, size("init"))
    need = A.get("init_fresh_min")
    if need and first["fresh"]["twin" if HYBRID else "plain"] < need:
        log(f"STOP: the published reader reads {first['fresh']['twin' if HYBRID else 'plain']:.4f} here, at least {need} expected")
        sys.exit(3)
    LEARN, HELD = OFFICIAL, None                             # the official passages of the training
    if "official" in EVALS:
        toks_, groups_, y_, ids_ = EVALS["official"]
        HELD = unseen_fold(LAST["official"], y_, OFFICIAL["prompt"])
        if HELD:
            inside = np.isin(OFFICIAL["prompt"], sorted(HELD))
            pick = np.flatnonzero(inside)
            EVALS["official"] = ([toks_[i] for i in pick], groups_[pick], y_[pick], ids_[pick])
            if "official" in REFS:
                REFS["official"] = ([REFS["official"][0][i] for i in pick], *REFS["official"][1:])
            LEARN = part(OFFICIAL, np.flatnonzero(~inside))
            ho = LAST["official"][pick]
            log(f"held out: {len(pick)} official passages; the published reader reads {np.mean([(ho[y_[pick] == c].argmax(1) == c).mean() for c in sorted(set(y_[pick]))]):.4f} of them (balanced), "
                f"NLL {-ho[np.arange(len(pick)), y_[pick]].mean():.4f}")
        else:
            log("no fold stands out: nothing is held out")
            EVALS.pop("official")
            REFS.pop("official", None)
    soup = float(A.get("soup", 0.0))                        # the share of the new weights in their average with the published ones
    PUBLISHED = jax.device_get(TRAIN) if soup else None
    state, key = C.init_state(TRAIN), jax.random.PRNGKey(A.get("seed", 0))
    del TRAIN
    mean_tok = float(np.mean([len(t) for t in POOL["toks"]])) + PACK.over + PACK.head / 2.4
    steps_of = lambda passages: passages * mean_tok / (PACK.B * PACK.L * 0.93)
    whole = lambda d: dict(d, w=np.ones(len(d["toks"]), np.float32))
    CLOSE = POOL.pop("close", None)
    try:
        # speed: a few real steps, then the cosine is fitted to the time that is left
        # (a batch that does not fit the chips' memory fails while it compiles: smaller batches are tried then)
        for rows in sorted({A["rows"], 4, 3, 2} & set(range(1, A["rows"] + 1)), reverse=True):
            PACK.B = rows
            probe = batch_stream(POOL, 1, (LEARN, A["official_copies"]))
            t = time.time()
            b, _ = next(probe)
            try:
                s_, aux = STEP(state, BASE, b, key, np.float32(0), np.float32(0), np.float32(1.0))
                float(aux["loss"])
                break
            except Exception as e:  # noqa: BLE001
                if "RESOURCE_EXHAUSTED" not in repr(e) or rows <= 2:
                    raise
                log(f"{rows} rows of {PACK.L} tokens do not fit: {repr(e)[:300]}")
                state = C.init_state(M.load_trainable(A["ckpt"], ARCH, MESH))
        compile_s, t, n = time.time() - t, time.time(), 12
        for _ in range(n):
            b, _ = next(probe)
            s_, aux = STEP(s_, BASE, b, key, np.float32(0), np.float32(0), np.float32(1.0))
            float(aux["loss"])
        sec = (time.time() - t) / n
        state = C.init_state(s_["p"])
        del s_, probe
        per_pass = steps_of(float(POOL["keep"].sum()) + A["official_copies"] * len(LEARN["toks"]))
        # the labelled answers beside half of the official clusters take room: the number of passes over the official passages stays
        beside = 1 + A["show_p"] * (A.get("show_most", 7) + 2) / 2 / 3.0 if A.get("show_p") and NEAR_OFFICIAL else 1.0
        steps2 = int(beside * steps_of(A["stage2_passes"] * len(LEARN["toks"])))
        steps3 = int(beside * steps_of(A["stage2_passes"] * len(OFFICIAL["toks"]))) if HELD else 0
        close = int(steps_of(float(CLOSE["keep"].sum()))) if CLOSE else 0
        # a reading with labelled twins costs about 1.2 of the three readings without (27B reader), 2.5 of the one reading (cluster readers)
        read = lambda tag: 1.05 * per_row * (size(tag) + (1.2 if HYBRID else 2.5) * sum(len(EVALS[n][0]) for n in A.get("shown_sets", {}).get(tag, []) if n in REFS and n in EVALS))
        # what has to happen after each stage, from the end backwards
        after3 = 120 + (read("soup") + 40 if soup else 0)
        after2 = after3 + (steps3 * sec * 1.1 + read("all") + 40 if steps3 else 0)
        after_close = after2 + steps2 * sec * 1.1 + read("final") + 40
        after1 = after_close + (close * sec * 1.1 + read("close") + 40 if close else 0) + 60
        fit = int((left() - after1 - read("stage1") - 40 - (read("mid") + 40) * len(A["eval_at"])) / (sec * 1.03))
        n1 = int(min(A["max_passes"] * per_pass, fit))
        log(f"compiled in {compile_s:.0f} s, {sec:.2f} s/step, {per_row * 1000:.0f} ms per judged passage; one pass = {per_pass:.0f} steps; stage 1: {n1} steps ({n1 / per_pass:.2f} passes), "
            f"close: {close}, stage 2: {steps2}, with the held-out fold: {steps3} steps; {after1 / 60:.0f} min are kept for what follows stage 1", memory())
        marks = [int(n1 * q) for q in A["eval_at"]]

        def on_time(done, st):
            if done in marks:
                evaluate(f"s1_{done}", st["e"], SETS["mid"], save=False)
                checkpoint("latest", st["e"])

        if n1 > 0:
            state, d1, key = run_stage("stage1", state, STEP, batch_stream(POOL, 1 + int(np.ceil(A["max_passes"])), (LEARN, A["official_copies"])),
                                       n1, after1 + read("stage1"), A["lr"], A["head_lr"], min(200, n1 // 10 + 1), 0.05, A["ema"], key, on_time)
            evaluate("stage1", state["e"], SETS["stage1"])
            checkpoint("stage1", state["e"])
        again = lambda weights: C.init_state(jax.tree.map(lambda x: x + 0.0, weights))
        if close > 0:
            state, d1, key = run_stage("close", again(state["e"]), STEP, batch_stream(CLOSE, 2, (LEARN, A.get("close_official", 1))), close, after_close + read("close"),
                                       A["close_lr"], A["close_head_lr"], max(1, close // 10), 0.1, 0.99, key)
            evaluate("close", state["e"], SETS["close"])
            checkpoint("close", state["e"])
        before = jax.device_get(state["e"]) if HELD else None
        if steps2 > 0:
            state, d2, key = run_stage("stage2", again(state["e"]), STEP, batch_stream(whole(LEARN), 2 + int(np.ceil(A["stage2_passes"])), bank=POOL), steps2, after2 + read("final"),
                                       A["lr2"], A["head_lr2"], max(1, steps2 // 10), 0.1, 0.98, key)
            evaluate("final", state["e"], SETS["final"])
            checkpoint("final", state["e"])
        if HELD and steps3 > 0:                              # the same last stage once more, now with the held-out fold
            back = jax.tree.map(lambda x, like: jax.device_put(np.asarray(x), like.sharding), before, state["e"])
            del state
            state, d3, key = run_stage("all", again(back), STEP, batch_stream(whole(OFFICIAL), 2 + int(np.ceil(A["stage2_passes"])), bank=POOL), steps3, after3 + read("all"),
                                       A["lr2"], A["head_lr2"], max(1, steps3 // 10), 0.1, 0.98, key)
            evaluate("all", state["e"], SETS["all"])
            checkpoint("all", state["e"])
        if soup:                                             # the published weights and the new ones, averaged tensor by tensor
            mixed = jax.tree.map(lambda a, b: jax.device_put(((1 - soup) * np.asarray(a) + soup * np.asarray(jax.device_get(b))).astype(a.dtype), b.sharding), PUBLISHED, state["e"])
            evaluate("soup", mixed, SETS["soup"])
            checkpoint("soup", mixed)
        report["done"] = True
    except Exception:
        log("TRAINING FAILED")
        traceback.print_exc()
        try:
            checkpoint("rescued", state["e"])
        except Exception as e:  # noqa: BLE001
            log("no weights could be rescued:", repr(e)[:200])
        save_report()
        sys.exit(4)
save_report()
log("DONE", json.dumps({k: {n: round(v["twin"], 4) for n, v in e.items()} for k, e in report["evals"].items()}))
