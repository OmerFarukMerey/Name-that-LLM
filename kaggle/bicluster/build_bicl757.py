"""Submission forks: the public 0.757 line (kaggle/nlm/build_fg757.py) + Bi-Cluster readers in its base blend.

The readers (kaggle/bicluster/bicl_reader.py; public checkpoints of stupidxie/ntl-v24-assets, CC0) run inside infer.py
after the upstream members, on the pipeline's own prompt groups. Their calibrated log-probabilities are averaged with
the published weights and temperatures of the checkpoints' own pipeline spec (stupidxie/ntl-e11b-audit-oofs) and mixed
into the base blend in log space before the native-q8 step:

    log P' = (1 - share) log P_blend + share * sum_i w_i log softmax(plain_i / T_i + twin * centred_i / T_i)

so every later stage (GLM / Kimi likelihood, class-tag reader, ATLAS, reviews, Flash gate) reads the mixed blend.
Fail-safe: a reader that cannot load, runs out of memory or would start after the time guard is skipped and logged;
with no reader the notebook is the upstream. The commit run (3 public rows) loads every reader and checks it on train
rows it saw, so mounts, weights and the forward are exercised on the scoring image before a submission.

    PYTHONPATH=src:kaggle/nlm python kaggle/bicluster/build_bicl757.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
from build_fg757 import META, fork, one, swap  # noqa: E402
from build_ntl40 import meta, write  # noqa: E402,F401

HERE = Path(__file__).resolve().parent
PHI4 = "jagatkiran/microsoft-phi-4/Transformers/nyxkrage-uploaded/1"
# name -> (checkpoint folder, published weight, published temperature, base model)
READERS = {
    "bicl_phi4": ("cluster_phi4_soup3_v22_v18r12_final", 0.1184, 0.9482, "phi4"),
    "bicl_q14": ("cluster_q14_soup_v20_v18r_final", 0.1540, 1.0122, "q14"),
    # Mistral-Small-24B in NF4 with a run-time LoRA; its base is read from our private NF4 copy (build_nf4.py, the
    # output of the kernel ntl-mistral-nf4): 51 s to load instead of 2,030 s from the Kaggle model
    "bicl_mistral": ("cluster_mistral24b_soup_v20_v18r_final", 0.2987, 0.9844, "mistral"),
    # Gemma-4 31B, the same way: its text model alone in NF4 (kernel ntl-gemma-nf4, exp101); passages up to 448 tokens,
    # so whole clusters of four need a higher cluster cap than the other readers' 1,280 tokens
    "bicl_gemma": ("cluster_gemma4_31b_soup3_v21r_final", 0.2652, 0.9116, "gemma"),
    # OLMo-3.1 32B Instruct, the same way (kernel ntl-olmo-nf4, exp102): a plain decoder, so its copy is the base model
    # as AutoModel loads it; passages up to 448 tokens as for Gemma
    "bicl_olmo": ("cluster_olmo32b_v22clean_448_final", 0.1637, 0.9433, "olmo"),
    # Qwen3-32B, from the team's earlier dataset stupidxie/ntl-v20-models (kernel ntl-qwen32-nf4). No weight or temperature
    # of it is published: exp104 reads it on the fresh rows (0.756 alone, the best of the readers; the mix is flat from
    # 0.2 to 0.4), and its best temperature there against the others' gives 0.98 on the published scale
    "bicl_qwen32": ("cluster_qwen32b_v23_soup_final", 0.3000, 0.9800, "qwen32"),
}
# the first copy kernel (ntl-mistral-nf4, made public with the 0.769 notebook on 12-23) was deleted an hour later;
# this is the same build as a second, private kernel (build_nf4.py mistral -p)
NF4_KERNEL = "omerfarukmerey/ntl-mistral-nf4-p"
GEMMA_KERNEL = "omerfarukmerey/ntl-gemma-nf4"
GEMMA_SPEC = {"quant_4bit": True, "max_cluster_tokens": 1900, "precopy": True, "gpu0_layers": 26}
OLMO_KERNEL = "omerfarukmerey/ntl-olmo-nf4"
OLMO_SPEC = {"quant_4bit": True, "max_cluster_tokens": 1900, "precopy": True}
QWEN32_KERNEL = "omerfarukmerey/ntl-qwen32-nf4"
QWEN32_SPEC = {"quant_4bit": True, "max_cluster_tokens": 1900, "precopy": True}
# The Gemini-Flash specialist of the same team (stupidxie/ntl-v20-models): published lam 0.25, temperature 1.2598,
# rows with family mass >= 0.06.
GEMFLASH = dict(ckpt="cluster_gemflash_phi4_soup3_v22_v18r_final", temp=1.2598, min_fam_mass=0.06,
                family=["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"])

ARGS = '''p.add_argument("--bicl_share", type=float, default=0.0)
p.add_argument("--bicl_twin", type=float, default=0.15)
p.add_argument("--bicl_latest_start_h", type=float, default=5.6)
p.add_argument("--bicl_distinct", type=float, default=0.0)
'''

RUNNER = '''

BICL = {}


def run_bicl(spec):
    # Each reader runs in its own process (bicl_worker.py): its GPU memory is fully returned when it exits.
    import subprocess

    _t0 = float(os.environ.get("NTL_NB_T0", T0))
    if (time.time() - _t0) / 3600 > spec.get("latest_start_h", a.bicl_latest_start_h):
        log(f"BICL SKIPPED {spec['name']}: {(time.time() - _t0) / 3600:.2f} h since the notebook started")
        return
    log("bicl", spec["name"])
    work = "/kaggle/temp/bicl"
    os.makedirs(work, exist_ok=True)
    qpath, gpath, out = f"{work}/query.csv", f"{work}/groups.npy", f"{work}/{spec['name']}.npz"
    pd.DataFrame({"id": test.id.astype(str).values, "text": test.text.fillna("").values}).to_csv(qpath, index=False)
    np.save(gpath, np.asarray(Gte))
    cmd = [sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bicl_worker.py"),
           "--query", qpath, "--groups", gpath, "--out", out]
    if spec.get("family"):
        # A family specialist reads only the rows whose blend so far gives its family some mass.
        _z = sum(LP.values()) / max(1, sum(abs(v).max() > 0 for v in LP.values()))
        _p = np.exp(_z - _z.max(1, keepdims=True))
        _p /= _p.sum(1, keepdims=True)
        _rows = np.flatnonzero(_p[:, [L2I[l] for l in spec["family"]]].sum(1) >= spec.get("min_fam_mass", 0.06))
        log(f"  specialist {spec['name']}: {len(_rows)} / {len(test)} rows with family mass >= {spec.get('min_fam_mass', 0.06)}")
        if not len(_rows):
            return
        np.save(f"{work}/{spec['name']}_rows.npy", _rows)
        cmd += ["--rows", f"{work}/{spec['name']}_rows.npy", "--spec", json.dumps(dict(spec, own_labels=True))]
    else:
        cmd += ["--spec", json.dumps(dict(spec, labels=LABELS))]
    if os.path.exists(out):
        os.remove(out)
    gc.collect()
    torch.cuda.empty_cache()
    code = subprocess.run(
        cmd, env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    ).returncode
    if code != 0 or not os.path.exists(out):
        raise RuntimeError(f"bicl worker exit {code}")
    z = np.load(out, allow_pickle=False)
    rows = z["rows"]
    assert z["plain"].shape[0] == len(rows) and np.isfinite(z["plain"]).all() and np.isfinite(z["cent"]).all()
    assert z["ids"].astype(str).tolist() == test.id.astype(str).values[rows].tolist(), "bicl row order differs"
    if not spec.get("family"):
        assert len(rows) == len(test) and z["plain"].shape == (len(test), 18)

    def full(v):
        o = np.zeros((len(test),) + v.shape[1:], v.dtype)
        o[rows] = v
        return o

    BICL[spec["name"]] = dict(plain=full(z["plain"].astype(np.float64)), cent=full(z["cent"].astype(np.float64)),
                              multi=full(z["multi"]), rows=full(np.ones(len(rows), bool)))
    log(f"  bicl {spec['name']}: {len(rows)} rows read in {float(z['seconds']):.0f} s")


RUNNERS["bicl"] = run_bicl
'''

MIX = '''

def bicl_mix(P):
    """Mix the Bi-Cluster readers into the base blend in log space; the base blend alone when none of them ran."""
    used = [s for s in specs if s["name"] in BICL and not s.get("family")]
    if not used or a.bicl_share <= 0:
        return P
    wsum = sum(float(s.get("w", 1.0)) for s in used)
    lpc = 0.0
    for s in used:
        r = BICL[s["name"]]
        z = r["plain"] + a.bicl_twin * np.where(r["multi"][:, None], r["cent"], 0.0)
        z = z - z.max(1, keepdims=True)
        lpc = lpc + float(s.get("w", 1.0)) / wsum * (z - np.log(np.exp(z).sum(1, keepdims=True)))
    assert np.isfinite(lpc).all() and lpc.shape == P.shape
    mixed = rowsoftmax((1.0 - a.bicl_share) * np.log(np.maximum(P, 1e-15)) + a.bicl_share * lpc)
    log(
        f"bicl mix: readers {[s['name'] for s in used]} share {a.bicl_share} twin {a.bicl_twin}:",
        int((mixed.argmax(1) != P.argmax(1)).sum()),
        f"/ {len(P)} blend decisions change",
    )
    return mixed


def bicl_family(P):
    """Family specialists: the family's total mass stays, its split moves towards the specialist (weight lam)."""
    for s in specs:
        if s["name"] not in BICL or not s.get("family") or float(s.get("lam", 0)) <= 0:
            continue
        r, lam = BICL[s["name"]], float(s["lam"])
        idx = [L2I[l] for l in s["family"]]
        z = r["plain"] + a.bicl_twin * np.where(r["multi"][:, None], r["cent"], 0.0)
        z = z - z.max(1, keepdims=True)
        z = z - np.log(np.exp(z).sum(1, keepdims=True))
        logP = np.log(np.maximum(P, 1e-15))
        fam = logP[:, idx]
        mass = np.log(np.exp(fam).sum(1, keepdims=True))
        new = (1.0 - lam) * (fam - mass) + lam * z
        new = new - new.max(1, keepdims=True)
        new = mass + new - np.log(np.exp(new).sum(1, keepdims=True))
        out = logP.copy()
        rows = np.flatnonzero(r["rows"])
        out[np.ix_(rows, idx)] = new[rows]
        assert np.isfinite(out).all()
        Q = rowsoftmax(out)
        log(f"bicl family {s['name']} lam {lam}: {len(rows)} rows read,", int((Q.argmax(1) != P.argmax(1)).sum()), "blend decisions change")
        P = Q
    return P


def bicl_distinct(P):
    """One author per prompt: inside every prompt group of 2+ passages, move the blend towards the exact marginals
    of "all authors distinct" (prompt_dp.distinct_marginals), with weight --bicl_distinct. Any problem keeps P."""
    g = float(a.bicl_distinct)
    if g <= 0:
        return P
    try:
        from prompt_dp import distinct_marginals

        logP = np.log(np.maximum(P, 1e-15))
        out = logP.copy()
        groups = np.asarray(Gte)
        n_groups = 0
        for gid in np.unique(groups):
            ii = np.flatnonzero(groups == gid)
            if 2 <= len(ii) <= 18:
                q = distinct_marginals(logP[ii])
                out[ii] = (1.0 - g) * logP[ii] + g * np.log(np.maximum(q, 1e-15))
                n_groups += 1
        assert np.isfinite(out).all()
        Q = rowsoftmax(out)
        log(f"bicl distinct authors at {g}: {n_groups} groups,", int((Q.argmax(1) != P.argmax(1)).sum()), "blend decisions change")
        return Q
    except Exception as _e:  # noqa: BLE001
        log("BICL DISTINCT SKIPPED:", repr(_e))
        return P


def rowsoftmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


P = bicl_distinct(bicl_family(bicl_mix(blend(LP))))
write(P, "base blend")
'''

# open_below (exp107): a slow reader reads only the prompt clusters in which some passage is still open, i.e. whose largest
# probability in the mix so far is below the threshold. On the fresh rows 0.8 leaves 54-59% of the tokens to read and one
# decision in 1,460 changes. A passage's readers are then averaged over those that read it.
OPEN_RUNNER = [('''BICL = {}
''', '''BICL = {}


def bicl_average():
    """Per passage: the weighted mean of the log-probabilities of the readers that read it, and whether any did."""
    num, den = np.zeros((len(test), 18)), np.zeros(len(test))
    for s in specs:
        if s["name"] not in BICL or s.get("family"):
            continue
        r = BICL[s["name"]]
        z = r["plain"] + a.bicl_twin * np.where(r["multi"][:, None], r["cent"], 0.0)
        z = z - z.max(1, keepdims=True)
        w = float(s.get("w", 1.0)) * r["rows"]
        num += w[:, None] * (z - np.log(np.exp(z).sum(1, keepdims=True)))
        den += w
    return num / np.maximum(den, 1e-12)[:, None], den > 0


def bicl_open_rows(tau):
    """The passages of the prompt groups in which the mix so far leaves a passage below probability tau."""
    lp, read = bicl_average()
    z = sum(LP.values())
    z = z / max(1, sum(abs(v).max() > 0 for v in LP.values())) if a.sk_div else z
    z = z - z.max(1, keepdims=True)
    z = z - np.log(np.exp(z).sum(1, keepdims=True))
    z = np.where(read[:, None], (1.0 - a.bicl_share) * np.maximum(z, np.log(1e-15)) + a.bicl_share * lp, z)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    groups = np.asarray(Gte)
    return np.flatnonzero(np.isin(groups, np.unique(groups[p.max(1) < tau])))
'''), ('''    else:
        cmd += ["--spec", json.dumps(dict(spec, labels=LABELS))]
''', '''    else:
        cmd += ["--spec", json.dumps(dict(spec, labels=LABELS))]
        if spec.get("open_below") and BICL:
            _rows = bicl_open_rows(float(spec["open_below"]))
            log(f"  {spec['name']}: {len(_rows)} / {len(test)} passages in groups with a passage below {spec['open_below']}")
            if not len(_rows):
                return
            np.save(f"{work}/{spec['name']}_rows.npy", _rows)
            cmd += ["--rows", f"{work}/{spec['name']}_rows.npy"]
'''), ('''        assert len(rows) == len(test) and z["plain"].shape == (len(test), 18)
''', '''        assert (spec.get("open_below") or len(rows) == len(test)) and z["plain"].shape == (len(rows), 18)
''')]
# second_look (exp110c, exp111, exp120): the passages whose GLM decision is least certain after the likelihood stage are read by
# Kimi-K3 as well (before its usual queue, in the same pass), and their update is computed again with a head that sees
# Kimi's likelihoods (glm_second.py), fitted on the official passages of ntl-kimi-train. Any problem keeps the decisions.
KIMI_TRAIN_KERNEL = "omerfarukmerey/ntl-kimi-train"
KIMI_EXTRA_POSITIONS = 46_000
SECOND_STAGE = ('''    assert np.isfinite(zl_post).all()

    before = zl.argmax(1)
''', '''    assert np.isfinite(zl_post).all()
    np.savez(
        Path(a.work) / "stage_internals.npz", ids=np.asarray(ids, dtype=str), labels=np.asarray(labels, dtype=str), sel=np.asarray(sel),
        ll=ll, base=zl, w18=cal_info["w18"], w3=cal_info["w3"], alpha=a.hybrid_alpha, ramp=ramp,
    )

    before = zl.argmax(1)
''')
SECOND_FEATURES = ('''        XT = paired_matrix(flash, main[:kept], texts[:kept], spec)
''', '''        XT = paired_matrix(flash, main[:kept], texts[:kept], spec)
        np.savez(Path(a.work) / "glm_features.npz", rows=np.asarray(order[:kept]), X=XT, columns=np.array(spec["features_54"] + spec["features_61"]))
''')
SECOND_QUEUE = ('''    rows, seqs, splits = prepare_pass(frame, queue, tokenizer, prefix, devices, plan.KIMI_POSITIONS)
    compare = can_compare[rows]
    full = int(compare.sum()) >= 24
''', '''    first = np.load(os.environ["NTL_KIMI_FIRST"]) if os.environ.get("NTL_KIMI_FIRST") else np.zeros(0, np.int64)
    both = np.concatenate([first, queue[~np.isin(queue, first)]])
    limit = plan.KIMI_POSITIONS + (KIMI_EXTRA_POSITIONS if len(first) else 0)
    rows, seqs, splits = prepare_pass(frame, both, tokenizer, prefix, devices, limit)
    compare = can_compare[rows]
    full = len(first) > 0 or int(compare.sum()) >= 24
''')
SECOND_VALUES = ('''    states, lp = restore(values, len(rows), seqs, splits, cfg.H, full)
''', '''    states, lp = restore(values, len(rows), seqs, splits, cfg.H, full)
    if len(first):
        logp = [None] * len(rows)
        for group, (_, block) in zip(values, splits, strict=True):
            for j, i in enumerate(block):
                logp[i] = np.asarray(group["logp"][j], np.float64)
        np.savez(os.environ["NTL_KIMI_FIRST"] + ".read.npz", rows=rows, logp=np.concatenate(logp), offsets=np.concatenate([[0], np.cumsum([len(v) for v in logp])]))
        keep = np.isin(rows, queue)
        if not keep.any():
            raise ValueError("Only second-look passages were read")
        rows, states, lp, compare = rows[keep], states[keep], lp[keep], compare[keep]
''')
SECOND_BEFORE = r'''# The passages whose GLM decision is least certain: Kimi reads them first, for a second look.
if not FAST_COMMIT and USE_KIMI and _report.get("status") == "applied":
    try:
        import glm_second
        _first = glm_second.uncertain(_post, _v1_sel_mask, labels, __SHARE__)
        np.save("/kaggle/temp/kimi_first.npy", _first.astype(np.int64))
        os.environ["NTL_KIMI_FIRST"] = "/kaggle/temp/kimi_first.npy"
        print("second look:", len(_first), "passages for Kimi", flush=True)
    except Exception as _e:
        print("no second look:", repr(_e)[:200], flush=True)
'''
SECOND_AFTER = r'''# Second look at the least certain GLM decisions, with Kimi's likelihoods.
import glob
import glm_second


def second_look(train_csv, features, kimi_train, work, kimi_read, base, post, refined, decisions, texts, labels, ids):
    '''+"'''"+r'''(rows, new posterior rows, new labels) for the passages whose stage decision changes.'''+"'''"+r'''
    from kimi_plan import can_write
    with np.load(work + "/stage_internals.npz", allow_pickle=False) as z:
        s = {k: z[k] for k in z.files}
    with np.load(work + "/glm_features.npz", allow_pickle=False) as z:
        X, xrows, columns = z["X"], z["rows"], z["columns"].tolist()
    assert s["ids"].tolist() == ids and np.array_equal(xrows, s["sel"])
    order = [s["labels"].tolist().index(c) for c in labels]
    ll, zl = s["ll"][:, order], s["base"][:, order]
    at = np.full(len(ids), -1)
    at[s["sel"]] = np.arange(len(s["sel"]))
    with np.load(kimi_read, allow_pickle=False) as z:
        read, means = z["rows"], glm_second.kimi_means(z["logp"], z["offsets"])
    use = (at[read] >= 0) & (np.diff(np.load(kimi_read, allow_pickle=False)["offsets"]) > 16)
    rows, means = read[use], means[use]
    with np.load(kimi_train, allow_pickle=False) as z:
        tid, tmeans = z["ids"].astype(str), glm_second.kimi_means(z["logp"], z["offsets"])
    tr = pd.read_csv(train_csv, dtype={"id": str}).set_index("id")
    F = pd.read_parquet(features).set_index("id")
    lp3 = glm_second.head(glm_second.design(F.loc[tid][columns].to_numpy(np.float64), columns, tmeans), tr.model.loc[tid].to_numpy(),
                          glm_second.design(X[at[rows]], columns, means))
    # the stage's own update first: it has to come out as the posterior it wrote
    new = glm_second.update(zl[rows], ll[at[rows]], lp3, labels, float(s["w18"]), float(s["w3"]), float(s["alpha"]), s["ramp"][at[rows]])
    from v1_stage import marginal_logodds
    a = (float(s["alpha"]) + 0.10 * s["ramp"][at[rows]])[:, None]
    old = zl[rows] + (1 - a) * float(s["w18"]) * ll[at[rows]] + a * float(s["w3"]) * marginal_logodds(ll[at[rows]], labels)
    assert np.abs(old - post[rows]).max() < 1e-6, "the stage's update could not be reproduced"
    glm = np.array([c in glm_second.GLM for c in labels])
    out = []
    for i, z0, z1 in zip(rows, old, new):
        if z0.argmax() == z1.argmax():
            continue
        allowed = [j for j in np.argsort(-z1, kind="stable") if can_write(labels[j], texts[i])]
        j = int(allowed[0]) if allowed else int(z1.argmax())
        if not glm[j] and not glm[base[i].argmax()]:         # the pipeline's own choice among the other models
            k = labels.index(refined[i])
            j = k if not glm[k] and can_write(labels[k], texts[i]) else j
        out.append((i, labels[j]))
    return rows, new, out


if FAST_COMMIT:
    print("second look: train rows", len(np.load(glob.glob("/kaggle/input/**/kimi_int3_train_tokens.npz", recursive=True)[0])["ids"]), flush=True)
elif os.path.exists("/kaggle/temp/kimi_first.npy.read.npz"):
    try:
        _t0 = time.time()
        _now = validate_submission(OUT)
        _rows, _new, _out = second_look(
            os.path.join(DATA, "train.csv"), glob.glob("/kaggle/input/**/pb_train_int4_d9.parquet", recursive=True)[0],
            glob.glob("/kaggle/input/**/kimi_int3_train_tokens.npz", recursive=True)[0], "/kaggle/temp/v1-work", "/kaggle/temp/kimi_first.npy.read.npz",
            base_lp, _post, refined_preds, _now.model.to_numpy(), query_df.text.fillna("").astype(str).tolist(), labels, query_df.id.astype(str).tolist())
        assert len(_out) <= 0.05 * len(_now), f"{len(_out)} changes are too many"
        _names = _now.model.to_numpy(dtype=object, copy=True)
        for _i, _c in _out:
            _names[_i] = _c
        _now["model"] = _names
        _now.to_parquet("/kaggle/working/.second.parquet", index=False)
        assert validate_submission("/kaggle/working/.second.parquet").model.tolist() == _names.tolist()
        os.replace("/kaggle/working/.second.parquet", OUT)
        _post[_rows] = _new
        with np.load("/kaggle/temp/prefix-votes.npz", allow_pickle=False) as _v:
            _v = {k: _v[k] for k in _v.files}
        _v["logits"] = _post[:, [labels.index(c) for c in _v["labels"].tolist()]]
        np.savez_compressed("/kaggle/temp/prefix-votes.npz", **_v)
        print(f"second look: {len(_rows)} passages, {len(_out)} decisions changed, {time.time() - _t0:.0f} s", flush=True)
    except Exception as _e:
        print("second look left out:", repr(_e)[:300], flush=True)
if not FAST_COMMIT:
    _unchanged &= _base_ids == validate_submission(OUT).model.to_numpy()
'''

# split_above (exp114): the readers were trained on groups with one answer per model, and a mate of the same author costs them
# 0.187 of accuracy; the hidden test repeats authors (exp113). Passages that the mix so far gives to one author with a
# probability above the threshold are read in different clusters. On top of OPEN_RUNNER.
SPLIT_RUNNER = [('''def bicl_open_rows(tau):
''', '''def bicl_plan(P, groups, rows, max_k, above):
    \"\"\"What to read together: (passage, cluster, main) per entry. A prompt group stays as it is unless two of its passages share
    their author with probability sum_c P_i(c) P_j(c) > above: then no such pair is read together, and a passage that is left
    alone gets one other passage of the group as context (an entry with main = False, whose own output is dropped).\"\"\"
    rows, groups = np.sort(np.asarray(rows)), np.asarray(groups)
    entry, cluster, main, n, split, extra = [], [], [], 0, 0, 0
    for g in np.unique(groups[rows]):
        idx = rows[groups[rows] == g]
        S = P[idx] @ P[idx].T
        np.fill_diagonal(S, 0.0)
        bad = S > above
        parts = max(1, -(-len(idx) // max_k))
        if not bad.any():
            sets = [(list(range(i, len(idx), parts)), []) for i in range(parts)]
        else:
            split += 1
            sets = [([], []) for _ in range(parts)]
            for i in np.argsort(-bad.sum(1), kind="stable").tolist():
                fit = [c for c, _ in sets if len(c) < max_k and not bad[i, c].any()]
                if fit:
                    min(fit, key=len).append(i)
                else:
                    sets.append(([i], []))
            sets = [c for c in sets if c[0]]
            for c, context in sets:
                if len(c) == 1:
                    free = [j for j in range(len(idx)) if j != c[0] and not bad[c[0], j]]
                    if free:
                        context.append(min(free, key=lambda j: S[c[0], j]))
                        extra += 1
        for c, context in sets:
            for j, keep in [(j, True) for j in sorted(c)] + [(j, False) for j in context]:
                entry.append(int(idx[j]))
                cluster.append(n)
                main.append(keep)
            n += 1
    entry, main = np.array(entry), np.array(main)
    assert np.array_equal(np.sort(entry[main]), rows)
    log(f"  bicl plan: {len(rows)} passages in {n} clusters, {split} prompt groups split, {extra} context readings")
    return entry, np.array(cluster), main


def bicl_so_far():
    \"\"\"The mix of the base blend and the readers so far, as calibrated probabilities (temperatures from the fresh rows).\"\"\"
    lp, read = bicl_average()
    z = sum(LP.values())
    z = z / max(1, sum(abs(v).max() > 0 for v in LP.values())) if a.sk_div else z
    z = z - z.max(1, keepdims=True)
    z = z - np.log(np.exp(z).sum(1, keepdims=True))
    z = np.where(read[:, None], ((1.0 - a.bicl_share) * np.maximum(z, np.log(1e-15)) + a.bicl_share * lp) / 1.15, z / 1.6)
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def bicl_open_rows(tau):
'''), ('''            np.save(f"{work}/{spec['name']}_rows.npy", _rows)
            cmd += ["--rows", f"{work}/{spec['name']}_rows.npy"]
''', '''            np.save(f"{work}/{spec['name']}_rows.npy", _rows)
            cmd += ["--rows", f"{work}/{spec['name']}_rows.npy"]
        if spec.get("split_above"):
            try:
                _todo = _rows if spec.get("open_below") and BICL else np.arange(len(test))
                _e, _c, _m = bicl_plan(bicl_so_far(), Gte, _todo, int(spec.get("max_k", 4)), float(spec["split_above"]))
                np.savez(f"{work}/{spec['name']}_plan.npz", rows=_e, groups=_c, main=_m)
                cmd += ["--plan", f"{work}/{spec['name']}_plan.npz"]
            except Exception as _e:  # noqa: BLE001
                log("BICL PLAN SKIPPED, the prompt groups are read as they are:", repr(_e)[:200])
''')]
OPEN_MIX = [('''    wsum = sum(float(s.get("w", 1.0)) for s in used)
    lpc = 0.0
    for s in used:
        r = BICL[s["name"]]
        z = r["plain"] + a.bicl_twin * np.where(r["multi"][:, None], r["cent"], 0.0)
        z = z - z.max(1, keepdims=True)
        lpc = lpc + float(s.get("w", 1.0)) / wsum * (z - np.log(np.exp(z).sum(1, keepdims=True)))
    assert np.isfinite(lpc).all() and lpc.shape == P.shape
    mixed = rowsoftmax((1.0 - a.bicl_share) * np.log(np.maximum(P, 1e-15)) + a.bicl_share * lpc)
''', '''    lpc, read = bicl_average()
    assert np.isfinite(lpc).all() and lpc.shape == P.shape
    mixed = np.where(read[:, None], rowsoftmax((1.0 - a.bicl_share) * np.log(np.maximum(P, 1e-15)) + a.bicl_share * lpc), P)
    log("bicl passages read:", {s["name"]: int(BICL[s["name"]]["rows"].sum()) for s in used})
''')]

# fast27: the public 27B stage reads with r27_context.py's loop, two batches at once on the two GPUs, when a check on a few passages
# finds the same scores; else, or after any error, its own loop runs as before.
FAST27 = '''    try:
        import r27_context as X

        seqs = [(x, [(k, len(x) - 1)]) for k, x in enumerate(ids)]
        if X.two_at_once(model, HEAD, seqs, len(ids), tok.pad_token_id, log) == 2:
            lp, seen = X.read(model, HEAD, seqs, len(ids), tok.pad_token_id, batch=capacity, log=log, streams=2)
            assert (seen == 1).all() and np.isfinite(lp).all()
            logits[:], scored[:], i = lp, True, len(order)
    except Exception as e:  # noqa: BLE001
        log("two batches at once failed, the plain loop reads:", repr(e)[:300])
'''

# q38 with twins (exp135), own readers with twins (exp141): a reader that was trained with them sees labelled answers on the same subject
# beside the passages it reads; they are looked up in the index of ntl-twins-index for the family each prompt group goes by in the mix so
# far. Without them it reads as before.
REFS_RUNNER = '''        if spec.get("twins_refs"):
            try:
                import glob

                lp, read = bicl_average()
                z = sum(LP.values())
                z = z / max(1, sum(abs(v).max() > 0 for v in LP.values())) if a.sk_div else z
                z = z - z.max(1, keepdims=True)
                z = z - np.log(np.exp(z).sum(1, keepdims=True))
                z = np.where(read[:, None], (1.0 - a.bicl_share) * np.maximum(z, np.log(1e-15)) + a.bicl_share * lp, z)
                _todo = _rows if spec.get("open_below") and BICL else np.arange(len(test))
                np.savez(f"{work}/{spec['name']}_guess.npz", rows=_todo, guess=np.array(LABELS)[z.argmax(1)])
                _index = os.path.dirname(os.path.dirname(sorted(glob.glob("/kaggle/input/**/ntl-twins-index/index/index.json", recursive=True))[0]))
                subprocess.run([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "twins_refs.py"), "--query", qpath, "--groups", gpath,
                                "--guess", f"{work}/{spec['name']}_guess.npz", "--index", _index, "--out", f"{work}/{spec['name']}_refs.npz"], check=True, timeout=1500)
                cmd += ["--refs", f"{work}/{spec['name']}_refs.npz"]
            except Exception as _e:  # noqa: BLE001
                log("LABELLED TWINS SKIPPED, the reader goes without:", repr(_e)[:300])
'''

# stack (exp131): weights fitted on fresh passages of all 18 classes (stack_mix.py) in place of the hand-set ones. Which groups the
# large readers read and how they are split is still decided by the hand-set mix; any problem keeps that mix.
LEARNED = '''def learned_mix(P):
    try:
        import stack_mix

        return stack_mix.apply(P, LABELS, {**LP, **globals().get("OWN", {})}, BICL, json.loads(STACK), log)
    except Exception as _e:  # noqa: BLE001
        log("LEARNED MIX SKIPPED, the hand-set weights stay:", repr(_e)[:200])
        return P


P = bicl_distinct(bicl_family(learned_mix(bicl_mix(blend(LP)))))
'''

# twins (exp134): labelled answers of the public pool to prompts on a passage's subject vote for its author; the votes (log-odds from
# twins_worker.py, index and model from our kernel ntl-twins-index) are added to the finished mix with weight b. Any problem keeps the mix.
TWINS = '''def twins_scores(which):
    """The votes of the test passages, [passages, 18], or None."""
    try:
        import glob
        import subprocess

        work = "/kaggle/temp/twins"
        os.makedirs(work, exist_ok=True)
        pd.DataFrame({"id": test.id.astype(str).values, "text": test.text.fillna("").values}).to_csv(f"{work}/query.csv", index=False)
        folder = os.path.dirname(os.path.dirname(sorted(glob.glob("/kaggle/input/**/ntl-twins-index/index/index.json", recursive=True))[0]))
        gc.collect()
        cmd = [sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "twins_worker.py"), "--query", f"{work}/query.csv",
               "--index", folder, "--out", f"{work}/twins.npz", "--which"]
        if which == "family":           # the model of a kernel of its own (ntl-twins-model); without it the index's own model votes
            try:
                own = os.path.dirname(sorted(glob.glob("/kaggle/input/**/ntl-twins-model/trees_family.txt", recursive=True))[0])
                subprocess.run(cmd + ["family", "--model", own], check=True, timeout=2400)
            except Exception as _e:  # noqa: BLE001
                log("the family model failed, the index's own model votes:", repr(_e)[:200])
                which = "both"
        if which != "family":
            subprocess.run(cmd + [which], check=True, timeout=2400)
        z = np.load(f"{work}/twins.npz", allow_pickle=False)
        assert z["ids"].astype(str).tolist() == test.id.astype(str).tolist() and z["labels"].astype(str).tolist() == list(LABELS)
        assert z["z"].shape == (len(test), 18) and np.isfinite(z["z"]).all()
        log(f"topic twins ({which}); closest prompt, median {np.median(z['closest']):.2f}")
        return z["z"].astype(np.float64)
    except Exception as _e:  # noqa: BLE001
        log("TOPIC TWINS SKIPPED, the mix stays:", repr(_e)[:300])
        return None


def twins_vote(P, b, which):
    v = twins_scores(which)
    if v is None:
        return P
    Q = rowsoftmax(np.log(np.maximum(P, 1e-15)) + b * v)
    log(f"topic twins at {b}:", int((Q.argmax(1) != P.argmax(1)).sum()), f"/ {len(P)} decisions change")
    return Q


'''

# the votes as a member of the learned mix (exp131 --votes) instead of an addition behind it
VOTES_INSIDE = '''_votes = twins_scores(__WHICH__)
if _votes is not None:
    OWN["votes"] = _votes


'''

# ngram (exp150): the own n-gram model (ngram_own.py, weights in our private dataset ntl-ngram-own), added to the finished mix with weight
# w, with `instead` in place of the public n-gram core; a learned mix takes it as a member of its own ("ngram"). Any problem keeps the mix.
NGRAM = '''OWN = {}


def own_ngram():
    try:
        import glob
        import subprocess

        work = "/kaggle/temp/ngram"
        os.makedirs(work, exist_ok=True)
        pd.DataFrame({"id": test.id.astype(str).values, "text": test.text.fillna("").values}).to_csv(f"{work}/query.csv", index=False)
        folder = os.path.dirname(sorted(glob.glob("/kaggle/input/**/ngram_own.npz", recursive=True))[0])
        gc.collect()
        subprocess.run([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ngram_own.py"), "--query", f"{work}/query.csv",
                        "--model", folder, "--out", f"{work}/ngram.npz"], check=True, timeout=1800)
        z = np.load(f"{work}/ngram.npz", allow_pickle=False)
        assert z["ids"].astype(str).tolist() == test.id.astype(str).tolist() and z["labels"].astype(str).tolist() == list(LABELS)
        assert z["lp"].shape == (len(test), 18) and np.isfinite(z["lp"]).all()
        OWN["ngram"] = z["lp"].astype(np.float64)
    except Exception as _e:  # noqa: BLE001
        log("OWN N-GRAM MODEL SKIPPED:", repr(_e)[:300])


def own_encoder(name, kernel):
    """An encoder trained on the whole pool (enc_pool.py, exp153), read by a process of its own from a training kernel's output."""
    try:
        import glob
        import subprocess

        work = f"/kaggle/temp/{name}"
        os.makedirs(work, exist_ok=True)
        pd.DataFrame({"id": test.id.astype(str).values, "text": test.text.fillna("").values}).to_csv(f"{work}/query.csv", index=False)
        folder = os.path.dirname(sorted(glob.glob(f"/kaggle/input/**/{kernel}/**/head.npz", recursive=True))[0])
        gc.collect()
        torch.cuda.empty_cache()
        subprocess.run([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "enc_read.py"), f"{work}/query.csv", folder, f"{work}/out.npz"],
                       check=True, timeout=1800, env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"))
        z = np.load(f"{work}/out.npz", allow_pickle=False)
        assert z["ids"].astype(str).tolist() == test.id.astype(str).tolist() and z["labels"].astype(str).tolist() == list(LABELS)
        assert z["lp"].shape == (len(test), 18) and np.isfinite(z["lp"]).all()
        OWN[name] = z["lp"].astype(np.float64)
        log(f"own encoder {name}: {len(test)} passages")
    except Exception as _e:  # noqa: BLE001
        log(f"OWN ENCODER {name} SKIPPED:", repr(_e)[:300])


def add_own(P, name, w):
    if name not in OWN or not w:
        return P
    Q = rowsoftmax(np.log(np.maximum(P, 1e-15)) + w * OWN[name])
    log(f"own {name} at {w}:", int((Q.argmax(1) != P.argmax(1)).sum()), f"/ {len(P)} decisions change")
    return Q


def add_ngram(P, w, instead):
    if "ngram" not in OWN or not w:
        return P
    s = w * OWN["ngram"]
    if instead:                     # the public n-gram core leaves the base blend with the weight it has there
        n = max(1, sum(abs(v).max() > 0 for v in LP.values())) if a.sk_div else 1
        s = s - (1.0 - a.bicl_share) / n * sum(LP[k] for k in ("svc4", "tfidf", "distort") if k in LP)
    Q = rowsoftmax(np.log(np.maximum(P, 1e-15)) + s)
    log(f"own n-gram model at {w}{' instead of the public core' if instead else ''}:", int((Q.argmax(1) != P.argmax(1)).sum()), f"/ {len(P)} decisions change")
    return Q


own_ngram()
'''

ENC_READ = '''%%writefile enc_read.py
"""Log-probabilities of an encoder trained by enc_pool.py: query.csv (id, text), model folder, out.npz."""
import sys
import time

import numpy as np
import pandas as pd
import torch

import enc_pool

t = time.time()
q = pd.read_csv(sys.argv[1], dtype={"id": str})
r = enc_pool.Reader(sys.argv[2], "cuda:0" if torch.cuda.is_available() else "cpu")
lp = r(q.text.fillna("").astype(str).tolist())
assert lp.shape == (len(q), 18) and np.isfinite(lp).all()
np.savez(sys.argv[3], ids=q.id.to_numpy(dtype="U"), labels=np.array(r.labels), lp=lp.astype(np.float32))
print(f"own encoder: {len(q)} passages in {time.time() - t:.0f} s", flush=True)
'''

SMOKE_ENC = r'''# Commit-run check of the own encoder on the scoring image (these passages are in its training).
if FAST_COMMIT:
    import glob, os, subprocess, sys
    import numpy as np, pandas as pd
    _tr = pd.read_csv(Path(DATA) / "train.csv", dtype={"id": str}).groupby("model").sample(12, random_state=2).reset_index(drop=True)
    os.makedirs("/kaggle/temp/enc-smoke", exist_ok=True)
    _tr[["id", "text"]].to_csv("/kaggle/temp/enc-smoke/query.csv", index=False)
    subprocess.run([sys.executable, "-u", "enc_read.py", "/kaggle/temp/enc-smoke/query.csv", os.path.dirname(sorted(glob.glob("/kaggle/input/**/__KERNEL__/**/head.npz", recursive=True))[0]), "/kaggle/temp/enc-smoke/out.npz"], check=True)
    _z = np.load("/kaggle/temp/enc-smoke/out.npz", allow_pickle=False)
    _acc = float((_z["labels"].astype(str)[_z["lp"].argmax(1)] == _tr.model.to_numpy()).mean())
    assert _z["ids"].astype(str).tolist() == _tr.id.tolist() and _acc > __LEAST__, _acc
    print(f"own encoder smoke ok: {_acc:.3f} of {len(_tr)} train rows", flush=True)
'''

SMOKE_NGRAM = r'''# Commit-run check of the own n-gram model on the scoring image (these passages are in its training: nearly all must be right).
if FAST_COMMIT:
    import glob, os, subprocess, sys, time
    import numpy as np, pandas as pd
    _tr = pd.read_csv(Path(DATA) / "train.csv", dtype={"id": str}).groupby("model").sample(20, random_state=1).reset_index(drop=True)
    os.makedirs("/kaggle/temp/ngram-smoke", exist_ok=True)
    _tr[["id", "text"]].to_csv("/kaggle/temp/ngram-smoke/query.csv", index=False)
    subprocess.run([sys.executable, "-u", "ngram_own.py", "--query", "/kaggle/temp/ngram-smoke/query.csv", "--model", os.path.dirname(sorted(glob.glob("/kaggle/input/**/ngram_own.npz", recursive=True))[0]),
                    "--out", "/kaggle/temp/ngram-smoke/out.npz"], check=True)
    _z = np.load("/kaggle/temp/ngram-smoke/out.npz", allow_pickle=False)
    _acc = float((_z["labels"].astype(str)[_z["lp"].argmax(1)] == _tr.model.to_numpy()).mean())
    assert _z["ids"].astype(str).tolist() == _tr.id.tolist() and _acc > 0.95, _acc
    print(f"own n-gram model smoke ok: {_acc:.3f} of {len(_tr)} train rows", flush=True)
'''

SMOKE_TWINS = r'''# Commit-run check of the topic twins on the scoring image: mount, index, model, time.
if FAST_COMMIT:
    import glob, os, subprocess, sys, time
    import numpy as np, pandas as pd
    _t = time.time()
    _tr = pd.read_csv(Path(DATA) / "train.csv", dtype={"id": str}).groupby("model").sample(12, random_state=0).reset_index(drop=True)
    os.makedirs("/kaggle/temp/twins-smoke", exist_ok=True)
    _tr[["id", "text"]].to_csv("/kaggle/temp/twins-smoke/query.csv", index=False)
    _f = os.path.dirname(os.path.dirname(sorted(glob.glob("/kaggle/input/**/ntl-twins-index/index/index.json", recursive=True))[0]))
    _own = ["--model", os.path.dirname(sorted(glob.glob("/kaggle/input/**/ntl-twins-model/trees_family.txt", recursive=True))[0])] if "__WHICH__" == "family" else []
    subprocess.run([sys.executable, "-u", "twins_worker.py", "--query", "/kaggle/temp/twins-smoke/query.csv", "--index", _f, "--out", "/kaggle/temp/twins-smoke/out.npz", "--which", "__WHICH__"] + _own, check=True)
    _z = np.load("/kaggle/temp/twins-smoke/out.npz", allow_pickle=False)
    _lab = _z["labels"].astype(str)
    _acc = float((_lab[_z["z"].argmax(1)] == _tr.model.to_numpy()).mean())
    assert _z["ids"].astype(str).tolist() == _tr.id.tolist() and np.isfinite(_z["z"]).all() and _acc > 0.10, _acc       # chance 0.056, official passages 0.2
    print(f"twins smoke ok: accuracy {_acc:.3f} of the votes alone on {len(_tr)} train rows, {time.time() - _t:.0f} s", flush=True)
'''

SMOKE = r'''# Commit-run check of the Bi-Cluster readers on the scoring image: mounts, weights, forward, heads.
if FAST_COMMIT:
    import os, time
    import numpy as np, pandas as pd
    _tr = pd.read_csv(Path(DATA) / "train.csv", dtype={"id": str})
    _tr = _tr[_tr.prompt_id.isin(sorted(_tr.prompt_id.unique())[:3])].reset_index(drop=True)
    _lab = sorted(_tr.model.unique())
    _y = _tr.model.map({l: i for i, l in enumerate(_lab)}).to_numpy()
    for _spec in BICL_SPECS:
        if _spec.get("family"):
            continue        # a specialist is exercised by the scored run only; its files were checked above
        _t = time.time()
        # through the worker, as in the scored run
        import json, subprocess, sys
        os.makedirs("/kaggle/temp/bicl-smoke", exist_ok=True)
        _tr[["id", "text"]].to_csv("/kaggle/temp/bicl-smoke/query.csv", index=False)
        np.save("/kaggle/temp/bicl-smoke/groups.npy", np.unique(_tr.prompt_id, return_inverse=True)[1])
        _out = f"/kaggle/temp/bicl-smoke/{_spec['name']}.npz"
        subprocess.run([sys.executable, "-u", "bicl_worker.py", "--query", "/kaggle/temp/bicl-smoke/query.csv",
                        "--groups", "/kaggle/temp/bicl-smoke/groups.npy", "--spec", json.dumps(dict(_spec, labels=_lab)),
                        "--out", _out], check=True)
        _r = np.load(_out)
        _acc = float((_r["plain"].argmax(1) == _y).mean())
        assert np.isfinite(_r["plain"]).all() and np.isfinite(_r["cent"]).all() and _r["multi"].all()
        assert _r["ids"].astype(str).tolist() == _tr.id.astype(str).tolist()
        assert _acc >= 0.6, (_spec["name"], _acc)       # rows the "final" checkpoints saw: 0.8+ when the forward is right
        print(f"bicl smoke ok: {_spec['name']} accuracy {_acc:.3f} on {len(_tr)} train rows, {time.time() - _t:.0f} s", flush=True)
'''

SPECS = '''# Bi-Cluster readers: checkpoints of stupidxie/ntl-v24-assets, weights and temperatures from the team's published spec.
import os
_v24 = next(p for p in ("/kaggle/input/datasets/stupidxie/ntl-v24-assets", "/kaggle/input/ntl-v24-assets") if os.path.isdir(p))
_bases = {
    "phi4": next(p for p in ("/kaggle/input/models/jagatkiran/microsoft-phi-4/transformers/nyxkrage-uploaded/1",
                             "/kaggle/input/microsoft-phi-4/transformers/nyxkrage-uploaded/1") if os.path.isdir(p)),
    "q14": str(MOUNTS["qwen-3/14b-base"]),
}
if any(b == "mistral" for (_c, _w, _t, b) in __READERS__.values()):
    import glob
    _bases["mistral"] = os.path.dirname(sorted(glob.glob("/kaggle/input/**/mistral-nf4/config.json", recursive=True))[0])
BICL_SPECS = [
    dict({"name": n, "type": "bicl", "path": _bases[b], "ckpt": f"{_v24}/{c}/{c}", "w": w, "temp": t},
         **({"quant_4bit": True} if b == "mistral" else {}))
    for n, (c, w, t, b) in __READERS__.items()
]
_gem = __GEMFLASH__
if _gem:
    _v20 = next(p for p in ("/kaggle/input/datasets/stupidxie/ntl-v20-models", "/kaggle/input/ntl-v20-models") if os.path.isdir(p))
    BICL_SPECS.append(dict(_gem, name="bicl_gemflash", type="bicl", path=_bases["phi4"], ckpt=f"{_v20}/{_gem['ckpt']}"))
for _s in BICL_SPECS:
    assert os.path.isfile(_s["ckpt"] + "/heads.safetensors") and os.path.isfile(_s["ckpt"] + "/adapter/adapter_model.safetensors"), _s
    assert os.path.isfile(_s["path"] + "/config.json"), _s
print("Bi-Cluster readers:", [(s["name"], s.get("w"), s.get("temp"), s.get("lam")) for s in BICL_SPECS])
'''


OWN = '''# readers trained further by us (private kernels, exp106)
import glob
for _s in BICL_SPECS:
    if _s["name"] in __OWN__:
        _k, _d, _more = __OWN__[_s["name"]]
        _s["ckpt"] = os.path.dirname(sorted(glob.glob(f"/kaggle/input/**/{_k}/{_d}/meta.json", recursive=True))[0])
        _s.update(_more)
'''

# Time limits of the stages after the base ensemble (hours since the notebook started). The public line has none: a slow
# session (mounts at 40 MB/s instead of 200) runs past 9 hours and scores nothing (#149, #150, #160, #163). Every stage
# already keeps the last checked file when its worker fails, so stopping the worker is enough.
WATCHDOG = r'''# Time limits: a slow session keeps the last checked file instead of running past the 9 hours.
import os, signal, subprocess, sys, threading, time

STAGE_LIMITS = [      # names in the command line, latest start, hard stop (hours since the notebook started)
    (("v1_stage.py", "stream_author.py", "run_pipeline.py", "ntl-segrun"), 8.20, 8.55),
    (("kimi_worker.py",), 7.90, 8.62),
    (("clm_member.py", "duel_worker.py"), 8.72, 8.80),
]


def late_processes(limits, t0, seen, now=None):
    """Processes of a stage that started too late or run past their stop: [(pid, stage, hours)]."""
    now, out = time.time() if now is None else now, []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                cmd = fh.read().decode(errors="replace")
        except OSError:
            continue
        if not cmd or int(pid) == os.getpid():
            continue
        for names, latest, stop in limits:
            if any(n in cmd for n in names):
                first = seen.setdefault((pid, cmd), now)
                if (first - t0) / 3600 > latest or (now - t0) / 3600 > stop:
                    out.append((int(pid), names[0], (now - t0) / 3600))
    return out


def watch(limits, t0, every=5.0, stop_event=None):
    seen = {}
    while not (stop_event and stop_event.is_set()):
        try:
            for pid, stage, h in late_processes(limits, t0, seen):
                print(f"TIME LIMIT: stopping {stage} (pid {pid}) at {h:.2f} h", flush=True)
                os.kill(pid, signal.SIGKILL)
        except Exception as error:
            print("time limits:", repr(error)[:160], flush=True)
        time.sleep(every)


if FAST_COMMIT:       # the commit run checks that a late worker is stopped and one in time is not
    _ev, _t = threading.Event(), time.time()
    _late, _fine = (subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", n]) for n in ("late_worker.py", "fine_worker.py"))
    threading.Thread(target=watch, args=([(("late_worker.py",), 9.0, 2 / 3600), (("fine_worker.py",), 9.0, 9.0)], _t, 0.5, _ev), daemon=True).start()
    _code = _late.wait(timeout=30)
    assert _code == -signal.SIGKILL and _fine.poll() is None, (_code, _fine.poll())
    _ev.set(); _fine.kill(); _fine.wait()
    print("time limits: self-test ok", flush=True)
else:
    threading.Thread(target=watch, args=(STAGE_LIMITS, NB_T0), daemon=True).start()
    print("time limits:", [(n[0], a, b) for n, a, b in STAGE_LIMITS], flush=True)
'''


def build(name, share, readers=("bicl_phi4", "bicl_q14"), twin=0.15, drop=(), gemflash=0.0, smoke=True, config=None,
          args=None, distinct=0.0, weights=None, smoke_only=None, gemma_spec=None, reader_from=None, olmo_spec=None,
          qwen32_spec=None, max_k=None, watchdog=False, glm=None, open_below=None, split_above=None, second_look=None, cheap_distinct=False, cross=None, content=False, stack=None, own=None, temps=None, q38=None, twins=None, fast27=False, r27_from=None, ngram=None, encoder=None, late=None, **knobs):
    """smoke=False skips the commit-run reader check (5 min of GPU): for knob-only variants of a build whose commit
    already passed it on the same image and inputs."""
    nb = fork(name, **knobs)
    cells = [dict(c) for c in nb["cells"]]
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    inf = one(cells, "%%writefile infer.py")
    swap(cells, inf, 'p.add_argument("--mix_from", type=int, default=10)\n',
         'p.add_argument("--mix_from", type=int, default=10)\n' + ARGS)
    runner, mix = RUNNER, MIX
    if open_below:
        for old, new in OPEN_RUNNER:
            assert runner.count(old) == 1, old
            runner = runner.replace(old, new)
        for old, new in OPEN_MIX:
            assert mix.count(old) == 1, old
            mix = mix.replace(old, new)
    if split_above:
        assert open_below and max_k
        for old, new in SPLIT_RUNNER:
            assert runner.count(old) == 1, old
            runner = runner.replace(old, new)
    if q38:         # exp132: the retrained Qwen3.8-27B reader reads whole prompt groups, as one more reader with its own worker
        a = '"bicl_worker.py"),'
        assert runner.count(a) == 1
        runner = runner.replace(a, 'spec.get("worker", "bicl_worker.py")),')
    # own: {"bicl_mistral": "<kernel>:<folder>"} or {"bicl_mistral": {"from": "<kernel>:<folder>", "twins": true, "shown_w": .., "shown_only": .., "most": ..}}
    own = {k: dict(v) if isinstance(v, dict) else {"from": v} for k, v in (own or {}).items()}
    looked_up = bool(q38 and q38.get("twins")) or any(v.get("twins") for v in own.values())
    if looked_up:
        assert open_below and not split_above and '["--plan"' not in runner
        a = """            cmd += ["--rows", f"{work}/{spec['name']}_rows.npy"]\n    if os.path.exists(out):\n"""
        assert runner.count(a) == 1
        runner = runner.replace(a, a[:a.index("    if os.path.exists")] + REFS_RUNNER + a[a.index("    if os.path.exists"):])
    if stack:
        a = "P = bicl_distinct(bicl_family(bicl_mix(blend(LP))))\n"
        fitted = json.dumps(json.loads(Path(stack).read_text(encoding="utf-8")), separators=(",", ":"))
        assert mix.count(a) == 1 and "'" not in fitted and "\\" not in fitted
        mix = mix.replace(a, f"STACK = '{fitted}'\n\n\n" + LEARNED)
    if twins or ngram:  # twins: {"b": weight, "which": "trees" | "linear" | "both"}; ngram: {"w": weight, "instead": true}
        i, j = mix.index("P = bicl_distinct("), mix.index('write(P, "base blend")\n')
        line = mix[i:j].rstrip("\n")
        assert line.count("\n") == 0 and line.startswith("P = ")
        line = line[4:]
        if ngram:
            line = f"add_ngram({line}, {float(ngram.get('w', 0.0))}, {bool(ngram.get('instead'))})"
        if encoder:     # {"from": "<training kernel>", "w": weight}
            assert ngram, "the encoder's code comes with the n-gram option"
            line = f"add_own({line}, 'mbert', {float(encoder.get('w', 0.0))})"
        inside = bool(twins and twins.get("inside"))                            # the learned mix holds the votes
        assert not inside or (stack and ngram), "votes inside the learned mix come with `stack` and `ngram`"
        if twins and not inside:
            line = f"twins_vote({line}, {float(twins['b'])}, {twins.get('which', 'trees')!r})"
        mix = mix[:i] + (NGRAM + "\n\n" if ngram else "") + (f"own_encoder('mbert', {encoder['from']!r})\n\n\n" if encoder else "") + (TWINS if twins else "") + (VOTES_INSIDE.replace("__WHICH__", repr(twins.get("which", "trees"))) if inside else "") + f"P = {line}\n" + mix[j:]
    swap(cells, inf, 'RUNNERS = {"l24": run_l24, "enc": run_enc, "r27": run_r27}\n',
         'RUNNERS = {"l24": run_l24, "enc": run_enc, "r27": run_r27}\n' + runner)
    old = cells[inf]["source"]
    a, b = old.index('P = blend(LP)\nwrite(P, "base blend")\n'), old.index("def native_stage(P):")
    assert old[a:b].count("def rowsoftmax(z):") == 1
    cells[inf] = dict(cells[inf], source=old[:a] + mix.lstrip("\n") + "\n\n" + old[b:])
    run = one(cells, "if not FAST_COMMIT:\n    LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]")
    swap(cells, run, '        {"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0},\n    ]\n',
         '        {"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0},\n    ] + BICL_SPECS\n'
         + (f"    MODELS = [m for m in MODELS if m[\"name\"] not in {sorted(drop)!r}]\n" if drop else ""))
    if q38:         # {"from": "<kernel>:<folder>", "w": weight, "temp": temperature}
        kernel, folder = q38["from"].split(":")
        extra = dict(name="bicl_q38", type="bicl", worker="r27_context.py", w=float(q38.get("w", 0.3)), temp=float(q38.get("temp", 1.0)), max_k=int(max_k or 6),
                     **({"open_below": float(q38.get("open", open_below))} if open_below else {}), **({"split_above": float(split_above)} if split_above else {}),
                     **({"twins_refs": True, "shown_w": float(q38.get("shown_w", 1.0)), "shown_only": bool(q38.get("shown_only", False)), "most": int(q38.get("most", 7)), **({"by_family": True} if q38.get("by_family") else {})} if q38.get("twins") else {}))
        swap(cells, run, '        {"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0},\n    ] + BICL_SPECS\n',
             '        {"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0},\n    ] + BICL_SPECS\n'
             f'    MODELS.append(dict({extra!r}, reference=R27_REFERENCE, shards=R27_SHARDS, wheels_assets=R27_WHEEL_ASSETS, work="/kaggle/temp/r27/base",\n'
             f'                       ckpt=os.path.dirname(sorted(__import__("glob").glob("/kaggle/input/**/{kernel}/{folder}/adapter_config.json", recursive=True))[0])))\n')
    if r27_from:        # "<kernel>:<folder>": the retrained 27B adapter in the public stage that reads every passage alone (same format as e162)
        kernel, folder = r27_from.split(":")
        swap(cells, run, '"adapter_dir": R27_ADAPTER', f'"adapter_dir": os.path.dirname(sorted(__import__("glob").glob("/kaggle/input/**/{kernel}/{folder}/adapter_config.json", recursive=True))[0])')
    if "ll8v5" in drop:
        # the 16 GB Llama copy to /tmp only serves ll8v5 (186 s on a fast session, ~1,500 s on a slow one)
        setup = one(cells, "if not FAST_COMMIT:\n    import glob\n    import json\n    import os")
        swap(cells, setup, '    if not FAST_COMMIT:\n        shutil.copytree(BL, "/tmp/llama-3.1/8b", dirs_exist_ok=True)\n'
             '        BL = "/tmp/llama-3.1/8b"\n', "")
    swap(cells, run, '        "--save_final_logits",\n        FINAL_LOGITS,\n    ]\n',
         '        "--save_final_logits",\n        FINAL_LOGITS,\n'
         f'        "--bicl_share",\n        "{share}",\n        "--bicl_twin",\n        "{twin}",\n'
         + (f'        "--bicl_distinct",\n        "{distinct}",\n' if distinct > 0 else "") + "    ]\n")
    swap(cells, run, '    status = run(cmd, env=dict(os.environ, NTL_PIPE_WORKERS="1"))\n',
         '    status = run(cmd, env=dict(os.environ, NTL_PIPE_WORKERS="1", NTL_NB_T0=str(NB_T0)))\n')
    # config: constants of the first code cell, e.g. {"USE_ATLAS": "False", "CLM_W": "0.30"};
    # args: infer.py arguments of the run cell, e.g. {"--native_share": "0.20"}
    cfg = one(cells, "MIX_FROM = 6")
    for k, v in (config or {}).items():
        src = cells[cfg]["source"]
        line = next(l for l in src.split("\n") if l.startswith(k + " = "))
        swap(cells, cfg, line + "\n", f"{k} = {v}\n")
    for k, v in (args or {}).items():
        src = cells[run]["source"]
        i = src.index(f'        "{k}",\n')
        j = src.index("\n", i + len(f'        "{k}",\n'))
        old = src[i:j + 1]
        assert src.count(old) == 1 and old.count("\n") == 2, old
        cells[run] = dict(cells[run], source=src.replace(old, f'        "{k}",\n        "{v}",\n'))
    # weights: reader name -> weight in the readers' average instead of the published one
    chosen = {n: (READERS[n][0], (weights or {}).get(n, READERS[n][1]), (temps or {}).get(n, READERS[n][2]), READERS[n][3]) for n in readers}
    assert set(weights or {}) | set(temps or {}) <= set(readers)
    specs = SPECS.replace("__READERS__", repr(chosen)) \
        .replace("__GEMFLASH__", repr(dict(GEMFLASH, lam=gemflash)) if gemflash > 0 else "None")
    # max_k: passages of one prompt read together (4 in the checkpoints' metadata; artkoo's public A/B: 6 is +0.001-0.002)
    if max_k:
        a = '"w": w, "temp": t},\n'
        assert specs.count(a) == 1
        specs = specs.replace(a, f'"w": w, "temp": t, "max_k": {int(max_k)}}},\n')
    if open_below:          # every reader but the two fast ones
        a = f'"w": w, "temp": t{f", {chr(34)}max_k{chr(34)}: {int(max_k)}" if max_k else ""}}},\n'
        assert specs.count(a) == 1, a
        specs = specs.replace(a, a[:-3] + f', **({{}} if b in ("phi4", "q14") else {{"open_below": {float(open_below)}}})}},\n')
    if split_above:         # every reader
        a = f'"w": w, "temp": t, "max_k": {int(max_k)}, **('
        assert specs.count(a) == 1, a
        specs = specs.replace(a, f'"w": w, "temp": t, "max_k": {int(max_k)}, "split_above": {float(split_above)}, **(')
    if cross is not None or content:        # exp118: the passages of a cluster see each other in the first part of the layers / their text only
        a = f'"w": w, "temp": t, "max_k": {int(max_k)}, '
        assert specs.count(a) == 1, a
        specs = specs.replace(a, a + (f'"cross": {float(cross)}, ' if cross is not None else "") + ('"content": True, ' if content else ""))
    if any(READERS[n][3] == "qwen32" for n in readers):
        a, b = "_bases = {\n", '"ckpt": f"{_v24}/{c}/{c}"'
        assert specs.count(a) == 1 and specs.count(b) == 1
        specs = specs.replace(a, '_v20r = next(p for p in ("/kaggle/input/datasets/stupidxie/ntl-v20-models", "/kaggle/input/ntl-v20-models") if os.path.isdir(p))\n' + a) \
            .replace(b, '"ckpt": f"{_v20r}/{c}" if b == "qwen32" else f"{_v24}/{c}/{c}"')
    big = [x for x in ("gemma", "olmo", "qwen32") if any(READERS[n][3] == x for n in readers)]
    if big:             # only then: builds without these readers keep their cell text (and Gemma-only builds theirs)
        a = "BICL_SPECS = [\n"
        b = '         **({"quant_4bit": True} if b == "mistral" else {}))\n'
        assert specs.count(a) == 1 and specs.count(b) == 1
        sp = {"gemma": dict(GEMMA_SPEC, **(gemma_spec or {})), "olmo": dict(OLMO_SPEC, **(olmo_spec or {})),
              "qwen32": dict(QWEN32_SPEC, **(qwen32_spec or {}))}
        specs = specs.replace(a, "import glob\n" + "".join(
            f'_bases["{x}"] = os.path.dirname(sorted(glob.glob("/kaggle/input/**/{x}-nf4/config.json", recursive=True))[0])\n'
            for x in big) + a) \
            .replace(b, '         **({"quant_4bit": True} if b == "mistral" else '
                     + "".join(f'{sp[x]!r} if b == "{x}" else ' for x in big) + "{}))\n")
    # own (exp106): readers whose checkpoint comes from one of our training kernels, {"bicl_mistral": "ntl-tpu-mistral-qwen32:mistral/soup"};
    # temps: their temperature on fresh passages in place of the published one
    if own:
        assert set(own) <= set(readers)
        a = "for _s in BICL_SPECS:\n    assert os.path.isfile("
        assert specs.count(a) == 1
        more = lambda v: dict(twins_refs=True, **{k: v[k] for k in ("shown_w", "shown_only", "most", "by_family") if k in v}) if v.get("twins") else {}
        specs = specs.replace(a, OWN.replace("__OWN__", repr({k: (*v["from"].split(":"), more(v)) for k, v in own.items()})) + a)
    smoke_cell = SMOKE
    if smoke_only:      # the commit run exercises these readers only (the others ran in earlier commits)
        a = '        if _spec.get("family"):\n'
        assert smoke_cell.count(a) == 1 and set(smoke_only) <= set(readers)
        smoke_cell = smoke_cell.replace(a, f'        if _spec.get("family") or _spec["name"] not in {sorted(smoke_only)!r}:\n')
    reader = "%%writefile bicl_reader.py\n" + (HERE / "bicl_reader.py").read_text(encoding="utf-8")
    worker = "%%writefile bicl_worker.py\n" + (HERE / "bicl_worker.py").read_text(encoding="utf-8")
    if reader_from:     # the reader module and worker of an earlier build, byte for byte (a scored notebook's)
        old = json.loads((HERE / reader_from / f"{reader_from}.ipynb").read_text(encoding="utf-8"))["cells"]
        reader, worker = (next(c["source"] for c in old if c["cell_type"] == "code" and c["source"].startswith(h))
                          for h in ("%%writefile bicl_reader.py\n", "%%writefile bicl_worker.py\n"))
    mounts = one(cells, "# File lists and sizes were checked against this set of 41 Kaggle inputs on CPU.")
    assert mounts < inf < run
    # glm: arguments of the GLM stage, e.g. {"--marg-w": "0.72", "--max-cover": "0.42"} (GLM_ALPHA is a config constant)
    stage = one(cells, "if not FAST_COMMIT:\n    if V1_ENABLED and not FAST_COMMIT:")
    for k, v in (glm or {}).items():
        src = cells[stage]["source"]
        if f'            "{k}",\n' in src:
            i = src.index(f'            "{k}",\n')
            old = src[i:src.index("\n", i + len(f'            "{k}",\n')) + 1]
            assert src.count(old) == 1 and old.count("\n") == 2, old
            cells[stage] = dict(cells[stage], source=src.replace(old, f'            "{k}",\n            "{v}",\n'))
        else:
            swap(cells, stage, '            "--max-cover",\n', f'            "{k}",\n            "{v}",\n            "--max-cover",\n')
    after_run = ([code(smoke_cell)] if smoke else []) + ([code(WATCHDOG)] if watchdog else [])
    after_run += [code(SMOKE_TWINS.replace("__WHICH__", twins.get("which", "trees")))] if twins else []
    after_run += [code(SMOKE_NGRAM)] if ngram else []
    after_run += [code(SMOKE_ENC.replace("__KERNEL__", encoder["from"]).replace("__LEAST__", str(encoder.get("least", 0.7))))] if encoder else []
    learned = [code("%%writefile stack_mix.py\n" + (HERE / "stack_mix.py").read_text(encoding="utf-8"))] if stack else []
    learned += [code(f"%%writefile {f}\n" + (HERE / f).read_text(encoding="utf-8")) for f in ("twins.py", "twins_worker.py", "twins_refs.py")] if twins or looked_up else []
    learned += [code("%%writefile enc_pool.py\n" + (HERE / "enc_pool.py").read_text(encoding="utf-8")), code(ENC_READ)] if encoder else []
    learned += [code("%%writefile ngram_own.py\n" + (HERE / "ngram_own.py").read_text(encoding="utf-8"))] if ngram else []
    learned += [code("%%writefile r27_context.py\n" + (HERE / "r27_context.py").read_text(encoding="utf-8"))] if q38 or fast27 else []
    inserts = [(run + 1, after_run), (inf, [code(reader), code(worker)] + learned), (mounts + 1, [code(specs)])]
    if fast27:
        a = "    while i < len(order):\n        bs = packs(len(ids[order[i]]),capacity)\n"
        swap(cells, one(cells, "%%writefile r27_stage.py"), a, FAST27 + a)
    if second_look:
        swap(cells, one(cells, "%%writefile v1_stage.py"), *SECOND_STAGE)
        swap(cells, one(cells, "%%writefile paired_reader.py"), *SECOND_FEATURES)
        work = one(cells, "%%writefile kimi_worker.py")
        swap(cells, work, SECOND_QUEUE[0], SECOND_QUEUE[1].replace("KIMI_EXTRA_POSITIONS", str(KIMI_EXTRA_POSITIONS)))
        swap(cells, work, *SECOND_VALUES)
        vote = one(cells, "if not FAST_COMMIT:\n    kimi_report")
        inserts += [(vote, [code("%%writefile glm_second.py\n" + (HERE / "glm_second.py").read_text(encoding="utf-8")), code(SECOND_BEFORE.replace("__SHARE__", str(second_look)))]),
                    (vote + 1, [code(SECOND_AFTER)])]
    if late:                    # exp149: {"residual": 0.1, "odds": 0.55, "atlas": 0.44, "cross": 0.3, "gate": true, "glm": true}: a stage's weight, 0 / false: without it
        unknown = set(late) - {"residual", "odds", "atlas", "cross", "gate", "glm"}
        assert not unknown, unknown
        if "residual" in late:
            swap(cells, one(cells, "%%writefile pngy_residual.py"), "strength=0.10", f"strength={float(late['residual']):.3f}")
        if "odds" in late:
            both = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "adjusted[:, group] += 0.55 * np.clip(" in c["source"]]
            assert len(both) == 2, both                                       # the step itself and the plan of the Kimi pass
            for i in both:
                swap(cells, i, "adjusted[:, group] += 0.55 * np.clip(", f"adjusted[:, group] += {float(late['odds']):.3f} * np.clip(")
        if "atlas" in late:
            swap(cells, one(cells, "%%writefile atlas_rules.py"), "WEIGHT = 0.44\n", f"WEIGHT = {float(late['atlas']):.3f}\n")
        if "cross" in late:
            swap(cells, one(cells, "%%writefile cross_review.py"), "WEIGHT = 0.30\n", f"WEIGHT = {float(late['cross']):.3f}\n")
        if not late.get("gate", True):
            swap(cells, one(cells, "import numpy as np\nimport re\nfrom sklearn.feature_extraction.text import ENGLISH_STOP_WORDS"),
                 "if not FAST_COMMIT:\n    import numpy as np,pandas as pd,os\n    _orig=validate_submission(OUT)\n", "if False:                   # exp149: without the Flash gate\n    import numpy as np,pandas as pd,os\n    _orig=validate_submission(OUT)\n")
        if not late.get("glm", True):
            swap(cells, one(cells, "if not FAST_COMMIT:\n    from pathlib import Path\n\n    V1_ENABLED = True"), "    V1_ENABLED = True\n", "    V1_ENABLED = False      # exp149: without the GLM-5.3 likelihood stage\n    report = dict(status='off')\n")
    if cheap_distinct:          # exp123: Roman Tamrazov's last step (public), before the final audit cells
        swap(cells, inf, "LP = {}\nif a.prefit_core:\n", 'np.savez("/kaggle/temp/whoami_groups.npz", ids=test.id.astype(str).to_numpy(dtype="U"), groups=Gte)\nLP = {}\nif a.prefit_core:\n')
        inserts.append((one(cells, "from IPython.display import display\nresult = validate_submission(OUT)"), [code((HERE / "cheap_distinct_cell.py").read_text(encoding="utf-8"))]))
    for at, new in sorted(inserts, key=lambda v: v[0], reverse=True):
        cells[at:at] = new
    head = cells[0]
    assert head["cell_type"] == "markdown"
    cells[0] = dict(head, source=head["source"].replace(
        " Every other cell unchanged. Private.",
        f"; plus Bi-Cluster readers {list(readers)} (stupidxie/ntl-v24-assets) mixed into the base blend at share {share}"
        + (f", the Gemini-Flash specialist at lam {gemflash}" if gemflash > 0 else "")
        + (f", distinct authors per prompt group at {distinct}" if distinct > 0 else "")
        + (f", reader weights {weights}" if weights else "")
        + (f", without the members {sorted(drop)}" if drop else "")
        + (f"; {config}" if config else "") + (f"; {args}" if args else "")
        + (f"; up to {max_k} passages of a prompt read together" if max_k else "") + (f"; GLM stage {glm}" if glm else "")
        + (f"; the large readers read only prompt groups with a passage below {open_below}" if open_below else "")
        + (f"; passages that share their author with probability above {split_above} are read in different clusters" if split_above else "")
        + (f"; the passages of a cluster see each other in the first {cross:.0%} of the layers only" if cross is not None else "")
        + ("; they see each other's text only, not the markers" if content else "") + (f"; centred head at {twin}" if twin != 0.15 else "")
        + ("; repeated labels of a family inside a prompt group are separated when it is cheap (Roman Tamrazov's step)" if cheap_distinct else "")
        + (f"; the {second_look:.0%} least certain GLM decisions are taken again with Kimi-K3's likelihoods" if second_look else "")
        + (f"; checkpoints trained further by us: {own}" if own else "")
        + (f"; the 27B stage reads with our retrained adapter {r27_from}" if r27_from else "")
        + (f"; the Qwen3.8-27B reader retrained by us reads whole prompt groups: {q38}" if q38 else "")
        + ("; the base ensemble's weights fitted on fresh passages of all 18 classes" if stack else "")
        + (f"; labelled answers on the same subject vote with weight {twins['b']}" if twins else "")
        + ("; time limits on the later stages" if watchdog else "") + ". Private."))
    assert "Bi-Cluster readers" in cells[0]["source"]
    out = dict(nb, cells=cells)
    m = meta(name, json.loads(META.read_text(encoding="utf-8")), True)
    m["dataset_sources"] = m["dataset_sources"] + ["stupidxie/ntl-v24-assets"] + (["stupidxie/ntl-v20-models"] if gemflash > 0 else [])
    if any(READERS[n][3] == "mistral" for n in readers):
        m["kernel_sources"] = m["kernel_sources"] + [NF4_KERNEL]
    if any(READERS[n][3] == "gemma" for n in readers):
        m["kernel_sources"] = m["kernel_sources"] + [GEMMA_KERNEL]
    if any(READERS[n][3] == "olmo" for n in readers):
        m["kernel_sources"] = m["kernel_sources"] + [OLMO_KERNEL]
    if any(READERS[n][3] == "qwen32" for n in readers):
        m["kernel_sources"] = m["kernel_sources"] + [QWEN32_KERNEL]
        m["dataset_sources"] = m["dataset_sources"] + ["stupidxie/ntl-v20-models"]
    if second_look:
        m["kernel_sources"] = m["kernel_sources"] + [KIMI_TRAIN_KERNEL]
    if q38:
        m["kernel_sources"] = m["kernel_sources"] + ["omerfarukmerey/" + q38["from"].split(":")[0]]
    if twins or looked_up:
        m["kernel_sources"] = m["kernel_sources"] + ["omerfarukmerey/ntl-twins-index"] + (["omerfarukmerey/ntl-twins-model"] if twins and twins.get("which") == "family" else [])
    if encoder:
        m["kernel_sources"] = m["kernel_sources"] + ["omerfarukmerey/" + encoder["from"]]
    if ngram:
        m["dataset_sources"] = m["dataset_sources"] + ["omerfarukmerey/" + ngram.get("data", "ntl-ngram-own2")]      # version 1: ntl-ngram-own
    if r27_from:
        m["kernel_sources"] = m["kernel_sources"] + ["omerfarukmerey/" + r27_from.split(":")[0]]
    if own:
        m["kernel_sources"] = m["kernel_sources"] + sorted({"omerfarukmerey/" + (v["from"] if isinstance(v, dict) else v).split(":")[0] for v in own.values()})
    if any(READERS[n][3] == "phi4" for n in readers) or gemflash > 0:
        m["model_sources"] = m["model_sources"] + [PHI4]
    m["kernel_sources"] = list(dict.fromkeys(m["kernel_sources"]))              # several options may name one kernel
    d = HERE / name
    d.mkdir(exist_ok=True)
    (d / f"{name}.ipynb").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({k: v for k, v in m.items() if v is not None}, indent=2) + "\n",
                                            encoding="utf-8")
    import hashlib
    sha = hashlib.sha256("".join(c["source"] for c in cells if c["cell_type"] == "code").encode()).hexdigest()[:8]
    print(f"built {name}: {len(cells)} cells, code sha {sha}")
    return out


if __name__ == "__main__":
    for _name, _kw in json.loads(sys.argv[1]).items():
        build(_name, **_kw)
