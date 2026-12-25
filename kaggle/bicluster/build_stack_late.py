"""exp149: what the late stages do to the current mix, on the 18-class stack passages (ntl-stack-a / -b).

The submission notebook (the options of ntl-bicl-m5q-tf40-cd) runs end to end on the 4,721 passages, but no member reads again:
infer.py takes their terms from the outputs of ntl-stack-a and -b and the twin votes from ntl-twins-model (votes.npz, made without the
passages' own author-prompt answers). The answer file is scored after every later cell, and the numbers behind the decisions are kept
in /kaggle/working/late: base, refined and post-GLM log-probabilities, the GLM member's 18 classes, Kimi's reply, the GPT tag reader's
probabilities, the ATLAS pair likelihoods. All of these stages were tuned on a much weaker mix.

    ntl-stack-late   without the GLM-5.3 and Kimi-K3 passes (about 20 minutes of GPU)
    ntl-stack-glm    with both (about three hours)

    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_stack_late.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
import build_bicl757  # noqa: E402
from build_fg757 import one, swap  # noqa: E402
from build_stack import ROWS  # noqa: E402

HERE = Path(__file__).resolve().parent
AS = "ntl-bicl-m5q-tf40-cd"                             # the submission whose cells must come out unchanged
OPTIONS = dict(share=0.7, args={"--native_share": "0.0"}, weights={"bicl_phi4": 0.14982, "bicl_q14": 0.12258}, probe=0.08, max_k=6, watchdog=True, open_below=0.8,
               smoke=False, reader_from="ntl-bicl-m6q-k6-g72-o8", cheap_distinct=True, readers=["bicl_phi4", "bicl_q14", "bicl_mistral", "bicl_gemma", "bicl_qwen32"],
               glm={"--marg-w": "0.72", "--max-cover": "0.42"}, drop=["ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean", "deb"], twins={"b": 0.4, "which": "family"})

SETUP = r'''
# exp149: the members' terms and the votes come from finished runs; every answer file is kept and scored
import json as _json
os.makedirs("/kaggle/working/late", exist_ok=True)
_terms = sorted(p for k in ("ntl-stack-a", "ntl-stack-b") for p in glob.glob(f"/kaggle/input/**/{k}/terms.npz", recursive=True))
_votes = sorted(glob.glob("/kaggle/input/**/ntl-twins-model/votes.npz", recursive=True))
assert len(_terms) == 2 and len(_votes) == 1, (_terms, _votes)
os.environ.pop("NTL_SAVE_TERMS", None)
os.environ.update(NTL_LOAD_TERMS=",".join(_terms), NTL_LOAD_VOTES=_votes[0])
np.savez("/kaggle/temp/given_groups.npz", groups=np.load("/kaggle/temp/freshdata/groups.npy"))
LATE = []


def late_snapshot(what):
    t = pd.read_csv("/kaggle/working/fresh_truth.csv", dtype={"id": str})
    cur = pd.read_parquet("/kaggle/working/submission.parquet")
    assert cur.id.astype(str).tolist() == t.id.tolist()
    now, true = cur.model.to_numpy(str), t.model.to_numpy(str)
    ba = float(np.mean([(now[true == c] == c).mean() for c in sorted(set(true))]))
    was = LATE[-1][1] if LATE else now
    ch, fix, brk = int((now != was).sum()), int(((now == true) & (was != true)).sum()), int(((now != true) & (was == true)).sum())
    print(f"LATE {len(LATE)} {what}: BA {ba:.4f} accuracy {(now == true).mean():.4f} | changed {ch}, fixed {fix}, broken {brk}", flush=True)
    cur.to_parquet(f"/kaggle/working/late/stage_{len(LATE)}.parquet", index=False)
    LATE.append((what, now, ba))
    open("/kaggle/working/late/stages.json", "w").write(_json.dumps([(w, b) for w, _, b in LATE]))
'''

LOADER = r'''
if os.environ.get("NTL_LOAD_TERMS"):                    # exp149: what the members said is read from the stack runs
    _saved = {}
    for _p in os.environ["NTL_LOAD_TERMS"].split(","):
        with np.load(_p, allow_pickle=False) as _z:
            assert _z["ids"].astype(str).tolist() == test.id.astype(str).tolist() and _z["labels"].astype(str).tolist() == LABELS
            assert np.array_equal(_z["groups"], Gte), "other prompt groups"
            for _k in _z.files:
                if _k.startswith(("lp__", "bicl__")):
                    _saved.setdefault(_k, _z[_k])
    for _k in ("svc4", "tfidf", "distort"):
        _s = _saved["lp__" + _k].astype(np.float64)
        if _k in LP:
            log("core term", _k, "against the stack run: largest difference", float(np.abs(LP[_k] - _s).max()))
        LP[_k] = _s

    def _take_term(spec):
        LP[spec["name"]] = _saved["lp__" + spec["name"]].astype(np.float64)

    def _take_reader(spec):
        n, rows = spec["name"], np.ones(len(test), bool)
        if spec.get("open_below") and BICL:
            rows = np.zeros(len(test), bool)
            rows[bicl_open_rows(float(spec["open_below"]))] = True
        assert _saved[f"bicl__{n}__rows"].all()
        BICL[n] = dict(plain=_saved[f"bicl__{n}__plain"].astype(np.float64), cent=_saved[f"bicl__{n}__cent"].astype(np.float64), multi=_saved[f"bicl__{n}__multi"].astype(bool), rows=rows)
        log(f"  bicl {n}: {int(rows.sum())} rows taken from the stack run")

    RUNNERS.update(r27=_take_term, enc=_take_term, bicl=_take_reader)
'''

VOTES = r'''def twins_vote(P, b, which):                               # exp149: the votes made without the passages' own answers
    import twins

    with np.load(os.environ["NTL_LOAD_VOTES"], allow_pickle=False) as z:
        assert z["labels"].astype(str).tolist() == list(LABELS)
        at = pd.Series(range(len(z["stack__ids"])), index=z["stack__ids"].astype(str)).loc[test.id.astype(str)].to_numpy()
        v = twins.combine(*(z[f"stack__{k}"][at].astype(float) for k in ("linear", "trees", "trees_family")), LABELS)
    assert v.shape == P.shape and np.isfinite(v).all()
    Q = rowsoftmax(np.log(np.maximum(P, 1e-15)) + b * v)
    log(f"topic twins at {b} (saved):", int((Q.argmax(1) != P.argmax(1)).sum()), f"/ {len(P)} decisions change")
    return Q


'''

BEFORE_KIMI = r'''import kimi_apply as _ka
_apply_vote = _ka.apply_vote


def _kept_vote(path, *a, **k):
    shutil.copy(path, "/kaggle/working/late/kimi.npz")
    return _apply_vote(path, *a, **k)


_ka.apply_vote = _kept_vote
'''

BEFORE_ATLAS = r'''import duel_apply as _da
_run_both = _da.run_both


def _kept_pairs(request, base, adapter, scratch):
    v = _run_both(request, base, adapter, scratch)
    n = len(glob.glob("/kaggle/working/late/duels_*.parquet"))
    request.drop(columns="text").assign(ll_first=v[:, 0], ll_second=v[:, 1]).to_parquet(f"/kaggle/working/late/duels_{n}.parquet", index=False)
    return v


_da.run_both = _kept_pairs
import atlas_rules as _ar
_compare = _ar.compare


def _kept_compare(moments, pairs, lengths, values):
    d = _compare(moments, pairs, lengths, values)
    n = len(glob.glob("/kaggle/working/late/compare_*.npz"))
    np.savez(f"/kaggle/working/late/compare_{n}.npz", pairs=np.asarray(pairs), lengths=np.asarray(lengths), values=np.asarray(values), delta=np.asarray(d))
    return d


_ar.compare = _kept_compare
'''

AFTER_GLM = r'''late_snapshot("GLM-5.3 likelihood stage")
for _f in sorted(glob.glob("/kaggle/temp/v1-work/**/*", recursive=True)) + ["/kaggle/temp/prefix-votes.npz"]:
    if os.path.isfile(_f) and _f.endswith((".npz", ".csv", ".parquet", ".json")) and os.path.getsize(_f) < 300e6:
        os.makedirs("/kaggle/working/late/v1", exist_ok=True)
        shutil.copy(_f, "/kaggle/working/late/v1/" + os.path.basename(_f))
print("kept:", {os.path.basename(p): os.path.getsize(p) for p in glob.glob("/kaggle/working/late/v1/*")}, flush=True)
'''

AFTER_SIBLINGS = r'''late_snapshot("sibling residual, sibling odds, typography rules")
np.savez_compressed("/kaggle/working/late/scores.npz", ids=query_df.id.to_numpy(str), labels=np.array(labels), base=base_lp, refined=refined_lp, before_odds=globals().get("_before_sib", refined_preds).astype(str),
                    refined_answers=refined_preds.astype(str), post=_post if _report.get("status") == "applied" else base_lp, applied=_report.get("status") == "applied", protect=_protect)
'''


def build(name, glm):
    config = {"GLM_ALPHA": "0.60"} if glm else {"GLM_ALPHA": "0.60", "USE_KIMI": "False"}
    nb = build_bicl757.build(name, config=config, **OPTIONS)
    cells = [dict(c) for c in nb["cells"]]
    ref = json.loads((HERE / AS / f"{AS}.ipynb").read_text(encoding="utf-8"))["cells"]
    # twins_worker.py has a new option since then (the votes are not computed here); the last cell names the notebook
    same = lambda a, b: a["source"].replace(name, AS) == "".join(b["source"]) or a["source"].startswith("%%writefile twins_worker.py")
    differ = [i for i, (a, b) in enumerate(zip(cells, ref, strict=True)) if a["cell_type"] == "code" and not same(a, b)]
    assert differ == ([] if glm else [one(cells, "MIX_FROM = 6")]), differ
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    cfg = one(cells, "MIX_FROM = 6")
    swap(cells, cfg, '            Path("/kaggle/input/competitions/name-that-llm"),\n',
         '            Path("/kaggle/temp/freshdata"),\n            Path("/kaggle/input/competitions/name-that-llm"),\n')
    inf = one(cells, "%%writefile infer.py")
    swap(cells, inf, "LP = {}\nif a.prefit_core:\n",
         'Gte = np.load("/kaggle/temp/given_groups.npz")["groups"]\nassert Gte.shape == (len(test),)\n'
         'np.savez("/kaggle/temp/whoami_groups.npz", ids=test.id.astype(str).to_numpy(dtype="U"), groups=Gte)\n'
         "LP = {}\nif a.prefit_core:\n")
    swap(cells, inf, 'RUNNERS["bicl"] = run_bicl\n', 'RUNNERS["bicl"] = run_bicl\n' + LOADER)
    src = cells[inf]["source"]
    i, j = src.index("def twins_vote(P, b, which):"), src.index("P = twins_vote(")
    cells[inf] = dict(cells[inf], source=src[:i] + VOTES + src[j:])
    run = one(cells, "if not FAST_COMMIT:\n    LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]")
    swap(cells, run, '        "--group_embed_base",\n        NATIVE_BASE,\n', '        "--group_embed_base",\n        "",\n')
    v1 = one(cells, "%%writefile v1_stage.py")
    key = "    sel, ll, times = paired_read(a, frame, order, labels, save, predict_pb115, base_logits=z)\n"
    swap(cells, v1, key, key + '    np.savez_compressed("/kaggle/working/late/glm_member.npz", ids=np.asarray(ids, dtype=str), labels=np.asarray(labels, dtype=str), sel=np.asarray(sel), ll=ll)\n')
    if not glm:
        swap(cells, one(cells, "if not FAST_COMMIT:\n    from pathlib import Path\n\n    V1_ENABLED = True"), "    V1_ENABLED = True\n", "    V1_ENABLED = False\n    report = dict(status='off')\n")
    after = {"if not FAST_COMMIT:\n    LAYERS": 'late_snapshot("base mix with votes, Sinkhorn")\n',
             "if not FAST_COMMIT:\n    if V1_ENABLED and not FAST_COMMIT": AFTER_GLM if glm else None,
             'if not FAST_COMMIT:\n    print("Checking sibling models and typography"': AFTER_SIBLINGS,
             "if not FAST_COMMIT:\n    kimi_report": 'late_snapshot("Kimi-K3")\n' if glm else None,
             "if not FAST_COMMIT:\n    import glob, hashlib, json, os, subprocess, sys, time": 'late_snapshot("GPT class-tag reader")\n',
             "if not FAST_COMMIT:\n    _unchanged &= _base_ids == validate_submission(OUT).model.to_numpy()\n    _cross = None": 'late_snapshot("ATLAS pairs and cross-family review")\n',
             "import numpy as np\nimport re\nfrom sklearn.feature_extraction.text import ENGLISH_STOP_WORDS": 'late_snapshot("Flash gate")\n',
             "# Last step of Roman Tamrazov's public notebook": 'late_snapshot("duplicate authors inside a prompt group")\n'}
    before = {"if not FAST_COMMIT:\n    kimi_report": BEFORE_KIMI if glm else None,
              "if not FAST_COMMIT:\n    _unchanged &= _base_ids == validate_submission(OUT).model.to_numpy()\n    _cross = None": BEFORE_ATLAS}
    out, seen = [], set()
    for c in cells:
        hit = next((k for k in after if c["cell_type"] == "code" and c["source"].startswith(k)), None)
        if hit in before and before[hit]:
            out.append(code(before[hit]))
        out.append(c)
        if hit:
            seen.add(hit)
            if after[hit]:
                out.append(code(after[hit]))
    assert seen == set(after), set(after) - seen
    first = next(i for i, c in enumerate(out) if c["cell_type"] == "code")
    rows = ROWS.replace('os.environ.update(NTL_GROUPS_FILE="/kaggle/temp/freshdata/groups.npy", NTL_SAVE_TERMS="/kaggle/working/terms.npz")\n', "")
    assert rows != ROWS
    out = out[:first] + [code(rows + SETUP)] + out[first:]
    out[0] = dict(out[0], source=f"# {name}\n\nexp149: the late stages of {AS} on the 18-class stack passages, the members' terms taken from ntl-stack-a and ntl-stack-b"
                                 f"{'' if glm else '; GLM-5.3 and Kimi-K3 off'}. Private experiment.")
    d = HERE / name
    (d / f"{name}.ipynb").write_text(json.dumps(dict(nb, cells=out), indent=1, ensure_ascii=False), encoding="utf-8")
    m = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    m["kernel_sources"] = m["kernel_sources"] + ["omerfarukmerey/ntl-extra-prep", "omerfarukmerey/ntl-stack-a", "omerfarukmerey/ntl-stack-b"]
    assert m["is_private"]
    (d / "kernel-metadata.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}: {len(out)} cells, kernels {m['kernel_sources'][-5:]}")


if __name__ == "__main__":
    build("ntl-stack-late", False)
    build("ntl-stack-glm", True)
