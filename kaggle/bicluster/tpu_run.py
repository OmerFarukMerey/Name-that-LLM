"""exp106 driver: one TPU v5e-8 session that continues a published Bi-Cluster reader on the newest public pool.

    python tpu_run.py '<json>'     (written and started by the notebook of build_tpu_reader.py)

1. read the base ahead into the page cache while the data is tokenised;
2. check: the published reader, read here in bf16, must reproduce its known accuracy on the fresh rows (or the run stops
   before it spends the session);
3. stage 1: the pool (clusters of 1-4 answers per prompt) with the official passages mixed in, cosine schedule fitted to
   the time left; stage 2: a few passes over the official passages at a low rate; EMA weights throughout;
4. balanced accuracy and NLL on two sets no reader has seen: 1,460 rows of kirderf's generations (12 classes, the
   pipeline's own prompt groups) and jamesweatherhead's 2,700-passage exam (18 classes, used for evaluation only).
Checkpoints go to <out>/<tag> in the published layout, evaluation log-probabilities to <out>/eval_<tag>.npz.
"""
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


def load_data(labels, tok, max_len):
    ix = {l: i for i, l in enumerate(labels)}
    enc = lambda s: [e.ids[:max_len] for e in tok.encode_batch([str(t) for t in s], add_special_tokens=False)]
    tr = pd.read_csv(A["train_csv"], dtype={"id": str})
    vault = pd.read_parquet(A["vault"])
    fresh = pd.read_csv(A["fresh_test"], dtype={"id": str}).merge(pd.read_csv(A["fresh_truth"], dtype={"id": str}).drop(columns=["text"], errors="ignore"), on="id")
    z = np.load(A["fresh_terms"], allow_pickle=False)
    assert z["ids"].astype(str).tolist() == fresh.id.tolist(), "the fresh rows differ from the earlier evaluation"
    # exam: every prompt's 18 answers in groups of 1-4, the sizes of the hidden test
    g, k, vg = np.random.default_rng(7), 0, np.zeros(len(vault), np.int64)
    for _, idx in sorted(vault.groupby("cluster").indices.items()):
        idx = g.permutation(idx)
        while len(idx):
            n = int(g.choice([1, 2, 3, 4], p=[0.30, 0.30, 0.25, 0.15]))
            vg[idx[:n]] = k
            idx, k = idx[n:], k + 1
    small = tr[tr.prompt_id.isin(sorted(tr.prompt_id.unique())[:8])]
    evals = {"fresh": (enc(fresh.text), z["groups"], fresh.model.map(ix).to_numpy(), fresh.id.astype(str).to_numpy()),
             "exam": (enc(vault.text), vg, vault.model.map(ix).to_numpy(), vault.id.astype(str).to_numpy()),
             "train8": (enc(small.text), np.unique(small.prompt_id, return_inverse=True)[1], small.model.map(ix).to_numpy(), small.id.to_numpy())}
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
    if A.get("extra_pool") and os.path.isfile(A["extra_pool"]):     # exp129: sets the pool lacks; "C:" keys complete the pool's own panels
        more = pd.read_parquet(A["extra_pool"])
        more = more[(more.fidelity >= A["extra_min"]) & more.model.isin(labels) & more.text.str.split().str.len().between(30, 300)]
        more = more[~more.text.map(norm).isin(held | set(pool.text.map(norm)))].reset_index(drop=True)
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
    w = w * np.clip(f, *A["fidelity_clip"])
    # sources published after the readers' own pool are read in every pass, the older ones in a part of the passes
    new = pool.source_dataset.str.startswith(tuple(A["new_sources"])).to_numpy() | (pool.fidelity.notna().to_numpy() if "fidelity" in pool else False)
    keep = np.where(new, 1.0, A["old_keep"])
    toks = enc(pool.text)
    log(f"pool {n0} -> {len(pool)} passages, {len(np.unique(key))} groups, {int(single.sum())} without a prompt; {int(new.sum())} from newer "
        f"sources, {keep.sum():.0f} per pass; mean tokens "
        f"{np.mean([len(t) for t in toks]):.0f}; classes {dict(zip(labels, n_c.tolist()))}")
    off = dict(toks=enc(tr.text), y=tr.model.map(ix).to_numpy(), key=("T:" + tr.prompt_id.astype(str)).to_numpy())
    return evals, dict(toks=toks, y=y, w=w.astype(np.float32), key=key, keep=keep, near=near_groups(key)), off


def groups_of(key, offset=0):
    u, inv = np.unique(key, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    cuts = np.flatnonzero(np.diff(inv[order])) + 1
    return [g + offset for g in np.split(order, cuts)]


# ----------------------------------------------------------------------------------------------------------- evaluation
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
        dump.update({f"{name}__plain": plain.astype(np.float32), f"{name}__cent": cent.astype(np.float32), f"{name}__multi": multi,
                     f"{name}__ids": ids.astype("U"), f"{name}__y": y, f"{name}__groups": groups})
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
    M.export(train, ARCH, meta, os.path.join(OUT, tag))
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


def near_groups(key):
    """Per group (in groups_of's order) the groups of the most similar other prompts (build_near.py)."""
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
            out[g] = [int(here[j]) for j, s in zip(idx[i], sim[i]) if j >= 0 and here[j] >= 0 and s >= A["near_min"]]
    log(f"near prompts: {np.mean([len(v) > 0 for v in out]):.3f} of {len(u)} groups have some, {np.mean([len(v) for v in out if v]):.1f} each")
    return out


def repeats(rows, model):
    """The prompt of every passage and how many answers its model gave to that prompt."""
    n = sum(len(g) for g in rows)
    prompt, copies = np.zeros(n, np.int64), np.zeros(n, np.int64)
    for k, g in enumerate(rows):
        prompt[g] = k
        copies[g] = np.bincount(model[g], minlength=18)[model[g]]
    return prompt, copies


def batch_stream(data, passes, copies_of=None):
    """Batches over `data` for a number of passes; copies_of: (data2, n) mixes n passes of a second set into each pass."""
    toks, y, w, model, rows = list(data["toks"]), data["y"], data["w"], data["y"], groups_of(data["key"])
    rows2 = []
    if copies_of is not None:
        d2, n2 = copies_of
        rows2 = groups_of(d2["key"], len(toks))
        toks += list(d2["toks"])
        y, w = np.concatenate([y, d2["y"]]), np.concatenate([w, np.ones(len(d2["y"]), np.float32)])
        model = y
    n_tok = [len(t) for t in toks]
    prompt, copies = repeats(rows + rows2, model)
    rules = lambda c: C.excluded(c, model, prompt, copies)
    chance = np.array([data["keep"][g].max() for g in rows]) if "keep" in data else np.ones(len(rows))
    for _ in range(passes):
        now = np.flatnonzero(RNG.random(len(rows)) < chance)
        cl = C.training_clusters(RNG, [rows[i] for i in now], model, n_tok, PACK, impostor=A["impostor"], n_all=len(data["toks"]),
                                 near=[[rows[j] for j in data["near"][i]] for i in now] if data.get("near") else None, near_p=A.get("near_p", 0.0))
        for _ in range(copies_of[1] if copies_of is not None else 0):
            cl += C.training_clusters(RNG, rows2, model, n_tok, PACK, impostor=0.0)
        cl = [cl[i] for i in RNG.permutation(len(cl))]
        for r in PACK.batches(cl, n_tok):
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
META = M.make_meta(A["ckpt"], tokenizer.token_to_id("<|im_start|>"), A["max_pass_len"]) if HYBRID else json.load(open(os.path.join(A["ckpt"], "meta.json")))
CFG = META["cfg"]
LABELS = META["labels"]
assert LABELS == sorted(LABELS) and len(LABELS) == 18
EVALS, POOL, OFFICIAL = load_data(LABELS, tokenizer, A["max_pass_len"])
ahead.join()
MESH, ARCH = C.devices_mesh(), M.Arch(A["base"], CFG["layers"])
BESSEL, SCALE = bool(CFG.get("bessel_center")), CFG["alpha"] / CFG["r"]
PACK = M.Packer(CFG, A["rows"], A["length"], A["slots"])
_all = ["train8", "fresh", "exam", "pairs", "stack"]
SETS = dict(dict(init=_all, mid=["fresh", "exam"], stage1=_all[:4], final=_all, soup=_all), **A.get("sets", {}))
HP = dict(dropout=A["dropout"], smoothing=A["smoothing"], center_w=0.5, wd=A["wd"], clip=1.0)
dtype = jax.numpy.float32 if A.get("cpu_test") else C.bf16
with jax.set_mesh(MESH):
    t = time.time()
    BASE = M.load_base(shards, ARCH, MESH, dtype)
    TRAIN = M.load_trainable(A["ckpt"], ARCH, MESH)
    log(f"loaded {ARCH.NL} layers on {jax.device_count()} devices in {time.time() - t:.0f} s", memory())
    STEP, EVAL = M.make_steps(ARCH, MESH, SCALE, CFG["block_scale"], BESSEL, HP, dtype)
    t = time.time()
    first = evaluate("init", TRAIN, SETS["init"])
    eval_s = time.time() - t                                # two more of these follow (after each stage)
    need = A.get("init_fresh_min")
    if need and first["fresh"]["twin" if HYBRID else "plain"] < need:
        log(f"STOP: the published reader reads {first['fresh']['twin' if HYBRID else 'plain']:.4f} here, at least {need} expected")
        sys.exit(3)
    soup = float(A.get("soup", 0.0))                        # the share of the new weights in their average with the published ones
    PUBLISHED = jax.device_get(TRAIN) if soup else None
    state, key = C.init_state(TRAIN), jax.random.PRNGKey(A.get("seed", 0))
    del TRAIN
    n_pool, n_off = float(POOL["keep"].sum()), len(OFFICIAL["toks"])
    mean_tok = float(np.mean([len(t) for t in POOL["toks"]])) + PACK.over + PACK.head / 2.4
    per_pass = (n_pool + A["official_copies"] * n_off) * mean_tok / (PACK.B * PACK.L * 0.93)
    # stage 2: the official passages, stage2_passes times
    off2 = dict(OFFICIAL, w=np.ones(n_off, np.float32))
    steps2 = int(A["stage2_passes"] * n_off * mean_tok / (PACK.B * PACK.L * 0.93))
    try:
        # speed: a few real steps, then the cosine is fitted to the time that is left
        # (a batch that does not fit the chips' memory fails while it compiles: smaller batches are tried then)
        for rows in sorted({A["rows"], 4, 3, 2} & set(range(1, A["rows"] + 1)), reverse=True):
            PACK.B = rows
            probe = batch_stream(POOL, 1, (OFFICIAL, A["official_copies"]))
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
        per_pass, steps2 = per_pass * A["rows"] / PACK.B, int(steps2 * A["rows"] / PACK.B)
        compile_s, t, n = time.time() - t, time.time(), 12
        for _ in range(n):
            b, _ = next(probe)
            s_, aux = STEP(s_, BASE, b, key, np.float32(0), np.float32(0), np.float32(1.0))
            float(aux["loss"])
        sec = (time.time() - t) / n
        state = C.init_state(s_["p"])
        del s_
        last_s = (2.15 if soup else 1.05) * eval_s          # the evaluations after stage 2
        reserve = 240 + 1.05 * eval_s + last_s + steps2 * sec * 1.1
        fit = int((left() - reserve - 0.7 * eval_s * len(A["eval_at"])) / (sec * 1.03))
        n1 = int(min(A["max_passes"] * per_pass, fit))
        log(f"compiled in {compile_s:.0f} s, {sec:.2f} s/step, {eval_s:.0f} s per evaluation; one pass = {per_pass:.0f} steps; stage 1: {n1} steps ({n1 / per_pass:.2f} passes), "
            f"stage 2: {steps2} steps", memory())
        marks = [int(n1 * q) for q in A["eval_at"]]

        def on_time(done, st):
            if done in marks:
                evaluate(f"s1_{done}", st["e"], SETS["mid"], save=False)
                checkpoint("latest", st["e"])

        if n1 > 0:
            state, d1, key = run_stage("stage1", state, STEP, batch_stream(POOL, 1 + int(np.ceil(A["max_passes"])), (OFFICIAL, A["official_copies"])),
                                       n1, reserve, A["lr"], A["head_lr"], min(200, n1 // 10 + 1), 0.05, A["ema"], key, on_time)
            evaluate("stage1", state["e"], SETS["stage1"])
            checkpoint("stage1", state["e"])
        if steps2 > 0:
            state = C.init_state(jax.tree.map(lambda x: x + 0.0, state["e"]))
            state, d2, key = run_stage("stage2", state, STEP, batch_stream(off2, 1 + int(np.ceil(A["stage2_passes"]))), steps2, 120 + last_s, A["lr2"], A["head_lr2"],
                                       max(1, steps2 // 10), 0.1, 0.98, key)
            evaluate("final", state["e"], SETS["final"])
            checkpoint("final", state["e"])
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
