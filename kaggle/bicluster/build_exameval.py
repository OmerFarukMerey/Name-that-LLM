"""exp117: the complete submission notebook on an exam with all 18 classes.

jamesweatherhead's 2,700 passages (150 unseen prompts x 18 models, published after every reader was trained; CC BY-NC-SA, used
for evaluation only) go through the notebook of a submission, every stage switched on. The groups are test-like: 1-6
answers to one prompt, and an author repeats with the chance of independent draws (exp113): such a passage is swapped with
the same author's answer to the most similar other prompt. The submission is scored after every stage, and everything the
stages compute is kept, so weights and thresholds can be set offline afterwards:

    terms.npz            every member's and reader's log-probabilities, the groups
    glm_features.npz     the 115 likelihood features and per-token scores of the passages the GLM stage read
    kimi_raw.npz         Kimi-K3's per-token scores and layer-69 states: its usual queue, and before it the passages whose
                         GLM decision is least certain (exp110c: they would feed a second GLM head)
    stage_<k>.parquet    the submission after each stage

    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_exameval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
import build_bicl757  # noqa: E402
from build_fg757 import one, swap  # noqa: E402
from build_fresheval import GROUPS, SAVE_DEF  # noqa: E402

HERE = Path(__file__).resolve().parent
NAME, SEED = "ntl-exam-full", 11
LEAN = ["ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean"]
READERS = ["bicl_phi4", "bicl_q14", "bicl_mistral", "bicl_gemma", "bicl_qwen32", "bicl_olmo"]
UNSURE = 0.12              # share of the passages whose GLM decision Kimi reads as well
POSITIONS = 140_000        # of the Kimi pass (104,000 in the submissions)

EXAM = r'''# The exam as the test file: 2,700 passages, all 18 models, in groups of 1-6 with independently drawn authors.
import glob, os, shutil
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
SEED = __SEED__
_comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
_v = pd.read_parquet(glob.glob("/kaggle/input/**/validation_vault_2700.parquet", recursive=True)[0]).reset_index(drop=True)
_rng = np.random.default_rng(SEED)
_group, _k = np.zeros(len(_v), np.int64), 0
for _pid, _idx in sorted(_v.groupby("cluster").indices.items()):
    _idx = _rng.permutation(_idx)
    while len(_idx):
        _n = int(_rng.choice([1, 2, 3, 4, 5, 6], p=[0.20, 0.30, 0.22, 0.14, 0.08, 0.06]))
        _group[_idx[:_n]] = _k
        _idx, _k = _idx[_n:], _k + 1
_pr = _v.drop_duplicates("cluster")
_X = TfidfVectorizer(stop_words="english").fit_transform(_pr.prompt)
_S = (_X @ _X.T).toarray()
_ids, _at = _pr.cluster.tolist(), {(c, m): i for i, (c, m) in enumerate(zip(_v.cluster, _v.model))}
_pos, _moved = {p: i for i, p in enumerate(_ids)}, set()
for _g in _rng.permutation(_k):
    _mem = np.flatnonzero(_group == _g)
    for _n, _j in enumerate(_mem):
        _seen = [i for i in _mem[:_n] if i not in _moved]
        if _j in _moved or not _seen or _rng.random() >= len(_seen) / 18:
            continue
        _i = int(_rng.choice(_seen))
        for _q in np.argsort(-_S[_pos[_v.cluster[_i]]], kind="stable"):
            _o = _at.get((_ids[_q], _v.model[_i]))
            if _ids[_q] != _v.cluster[_i] and _o is not None and _o not in _moved and _group[_o] != _g:
                _group[_j], _group[_o] = _group[_o], _g
                _moved |= {_i, _j, _o}
                break
_order = _rng.permutation(len(_v))
_f = _v.iloc[_order].reset_index(drop=True)
_group = np.unique(_group[_order], return_inverse=True)[1]
_f["src_id"], _f["id"] = _f.id, ["e%05d" % i for i in range(len(_f))]
_f["prompt_id"], _f["words"], _f["group"] = _f.cluster, _f.n_words, _group
_pairs = [(a, b) for v in _f.groupby("group").indices.values() for x, a in enumerate(v) for b in v[x + 1:]]
print("exam rows", len(_f), "groups", len(set(_group)), "sizes", np.bincount(np.bincount(_group)).tolist(), "| pairs", len(_pairs),
      "of one author", sum(_f.model[a] == _f.model[b] for a, b in _pairs), "of one prompt", sum(_f.cluster[a] == _f.cluster[b] for a, b in _pairs))
os.makedirs("/kaggle/temp/freshdata", exist_ok=True)
shutil.copy(_comp + "/train.csv", "/kaggle/temp/freshdata/train.csv")
_f[["id", "text"]].to_csv("/kaggle/temp/freshdata/test.csv", index=False)
_f[["id", "prompt_id", "model", "group", "band", "words", "src_id"]].to_csv("/kaggle/working/fresh_truth.csv", index=False)
np.save("/kaggle/temp/freshdata/groups.npy", _group)
os.environ.update(NTL_GROUPS_FILE="/kaggle/temp/freshdata/groups.npy", NTL_SAVE_TERMS="/kaggle/working/terms.npz", NTL_SAVE_DIR="/kaggle/working")
'''

SNAP = r'''# exam snapshot __K__: score the current submission
if not FAST_COMMIT:
    import numpy as _np, pandas as _pd
    _tr = _pd.read_csv("/kaggle/working/fresh_truth.csv", dtype={"id": str})
    _cur = _pd.read_parquet(OUT)
    assert _cur.id.astype(str).tolist() == _tr.id.tolist()
    _recall = {c: float((_cur.model.values[_tr.model.values == c] == c).mean()) for c in sorted(_tr.model.unique())}
    _prev = globals().get("_snap_prev")
    _new, _old, _y = _cur.model.values, _prev if _prev is not None else _cur.model.values, _tr.model.values
    print(f"STAGE __K__ (__WHAT__): BA {_np.mean(list(_recall.values())):.4f} | changed {int((_new != _old).sum())} fixed {int(((_new == _y) & (_old != _y)).sum())}"
          f" broken {int(((_new != _y) & (_old == _y)).sum())} | {(time.time() - NB_T0) / 3600:.2f} h | recall", {k: round(v, 2) for k, v in _recall.items()}, flush=True)
    _snap_prev = _new.copy()
    _cur.to_parquet("/kaggle/working/stage___K__.parquet", index=False)
'''

FEATURES = '''        XT = paired_matrix(flash, main[:kept], texts[:kept], spec)
'''
SAVE_FEATURES = FEATURES + '''        if os.environ.get("NTL_SAVE_DIR"):
            np.savez(os.path.join(os.environ["NTL_SAVE_DIR"], "glm_features.npz"), rows=np.asarray(order[:kept]), ids=np.asarray(ids[:kept], dtype=str), X=XT,
                     flash=np.concatenate(flash).astype(np.float32), glm=np.concatenate(main[:kept]).astype(np.float32),
                     offsets=np.concatenate([[0], np.cumsum([len(v) for v in main[:kept]])]))
'''

KIMI_QUEUE = '''    rows, seqs, splits = prepare_pass(frame, queue, tokenizer, prefix, devices, plan.KIMI_POSITIONS)
    compare = can_compare[rows]
    full = int(compare.sum()) >= 24
'''
KIMI_QUEUE_NEW = '''    first = np.load(os.environ["NTL_KIMI_FIRST"]) if os.environ.get("NTL_KIMI_FIRST") else np.zeros(0, np.int64)
    both = np.concatenate([first, queue[~np.isin(queue, first)]])
    rows, seqs, splits = prepare_pass(frame, both, tokenizer, prefix, devices, plan.KIMI_POSITIONS)
    compare = can_compare[rows]
    full = len(first) > 0 or int(compare.sum()) >= 24
'''
KIMI_VALUES = '''    states, lp = restore(values, len(rows), seqs, splits, cfg.H, full)
'''
KIMI_VALUES_NEW = KIMI_VALUES + '''    if os.environ.get("NTL_SAVE_DIR"):
        tokens = {k: [None] * len(rows) for k in ("logp", "ent", "m2", "top1")}
        for group, (_, block) in zip(values, splits, strict=True):
            for j, i in enumerate(block):
                for k in tokens:
                    tokens[k][i] = np.asarray(group[k][j], np.float32)
        np.savez(os.path.join(os.environ["NTL_SAVE_DIR"], "kimi_raw.npz"), rows=rows, ids=np.asarray([ids[i] for i in rows], dtype=str), first=first, states=states, means=lp,
                 offsets=np.concatenate([[0], np.cumsum([len(v) for v in tokens["logp"]])]), **{k: np.concatenate(v) for k, v in tokens.items()})
    keep = np.isin(rows, queue)
    rows, states, lp, compare = rows[keep], states[keep], lp[keep], compare[keep]
'''

FIRST = r'''# The passages whose GLM decision is least certain after the likelihood stage: Kimi reads them first (exp110c).
if not FAST_COMMIT and _report.get("status") == "applied":
    _q = np.exp(_post - _post.max(1, keepdims=True)); _q /= _q.sum(1, keepdims=True)
    _g = np.clip(_q[:, [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]].sum(1), 1e-6, 1 - 1e-6)
    _odds = np.abs(np.log(_g / (1 - _g)))
    _odds[~_v1_sel_mask] = np.inf
    _first = np.argsort(_odds, kind="stable")[: int(__UNSURE__ * len(_post))]
    _first = _first[np.isfinite(_odds[_first])]
    np.save("/kaggle/temp/kimi_first.npy", _first.astype(np.int64))
    os.environ["NTL_KIMI_FIRST"] = "/kaggle/temp/kimi_first.npy"
    np.savez("/kaggle/working/posteriors.npz", labels=np.array(labels), base=base_lp, post=_post, refined=refined_lp, selected=_v1_sel_mask, first=_first)
    print("Kimi reads first:", len(_first), "passages, largest |log odds|", round(float(_odds[_first].max()), 2), flush=True)
'''

KEEP = r'''# Keep every small intermediate file.
import glob, os, shutil
os.makedirs("/kaggle/working/keep", exist_ok=True)
_n = 0
for _p in glob.glob("/kaggle/temp/**/*", recursive=True):
    if os.path.isfile(_p) and not os.path.islink(_p) and _p.endswith((".npz", ".npy", ".parquet", ".json", ".csv")) and os.path.getsize(_p) < 20 << 20 and "/freshdata/train" not in _p:
        try:
            shutil.copy(_p, "/kaggle/working/keep/" + os.path.relpath(_p, "/kaggle/temp").replace("/", "__")); _n += 1
        except OSError as _e:
            print(_p, repr(_e)[:100])
print("kept", _n, "files;", {k: round(os.path.getsize("/kaggle/working/" + k) / 2**20, 1) for k in sorted(os.listdir("/kaggle/working")) if os.path.isfile("/kaggle/working/" + k)})
'''

STAGES = [("if not FAST_COMMIT:\n    LAYERS", "base blend with the readers"),
          ("if not FAST_COMMIT:\n    if V1_ENABLED and not FAST_COMMIT:", "GLM likelihood stage"),
          ("if not FAST_COMMIT:\n    print(\"Checking sibling models and typography\"", "sibling residual + typography rules"),
          ("if not FAST_COMMIT:\n    kimi_report", "Kimi vote"),
          ("if not FAST_COMMIT:\n    import glob, hashlib, json, os, subprocess, sys, time", "GPT class-tag reader"),
          ("if not FAST_COMMIT:\n    _unchanged &= _base_ids == validate_submission(OUT).model.to_numpy()\n    _cross = None", "ATLAS and cross review"),
          ("import numpy as np\nimport re\nfrom sklearn.feature_extraction.text import ENGLISH_STOP_WORDS", "Flash gate")]


def build(name=NAME, split=0.35):
    nb = build_bicl757.build(name, share=0.7, readers=READERS, probe=0.08, drop=LEAN, smoke=False, max_k=6, watchdog=True, open_below=0.8, split_above=split,
                             weights={"bicl_phi4": 0.14982, "bicl_q14": 0.12258}, args={"--native_share": "0.0"})
    cells = [dict(c) for c in nb["cells"]]
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    cfg = one(cells, "MIX_FROM = 6")
    swap(cells, cfg, '            Path("/kaggle/input/competitions/name-that-llm"),\n',
         '            Path("/kaggle/temp/freshdata"),\n            Path("/kaggle/input/competitions/name-that-llm"),\n')
    inf = one(cells, "%%writefile infer.py")
    swap(cells, inf, "LP = {}\nif a.prefit_core:\n", GROUPS + "LP = {}\nif a.prefit_core:\n")
    swap(cells, inf, 'RUNNERS["bicl"] = run_bicl\n', 'RUNNERS["bicl"] = run_bicl\n' + SAVE_DEF)
    swap(cells, inf, '    log(spec["name"], "done", gpu_mem())\n', '    log(spec["name"], "done", gpu_mem())\n    _save_terms()\n')
    swap(cells, one(cells, "%%writefile paired_reader.py"), FEATURES, SAVE_FEATURES)
    work = one(cells, "%%writefile kimi_worker.py")
    swap(cells, work, KIMI_QUEUE, KIMI_QUEUE_NEW)
    swap(cells, work, KIMI_VALUES, KIMI_VALUES_NEW)
    swap(cells, one(cells, "%%writefile kimi_plan.py"), "KIMI_POSITIONS = 104_000\n", f"KIMI_POSITIONS = {POSITIONS}\n")
    out, k = [], 0
    for c in cells:
        if c["cell_type"] == "code" and c["source"].startswith(STAGES[3][0]):
            out.append(code(FIRST.replace("__UNSURE__", str(UNSURE))))
        out.append(c)
        what = next((v for s, v in STAGES if c["cell_type"] == "code" and c["source"].startswith(s)), None)
        if what:
            assert what == STAGES[k][1], (what, k)
            out.append(code(SNAP.replace("__K__", str(k)).replace("__WHAT__", what)))
            k += 1
    assert k == len(STAGES), k
    first = next(i for i, c in enumerate(out) if c["cell_type"] == "code")
    out = out[:first] + [code(EXAM.replace("__SEED__", str(SEED)))] + out[first:] + [code(KEEP)]
    out[0] = dict(out[0], source=f"# {name}\n\nexp117: a complete submission notebook on an 18-class exam (evaluation only), scored after every stage. Private experiment.")
    d = HERE / name
    (d / f"{name}.ipynb").write_text(json.dumps(dict(nb, cells=out), indent=1, ensure_ascii=False), encoding="utf-8")
    m = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    m["dataset_sources"] = m["dataset_sources"] + ["jamesweatherhead/name-that-llm-18-model-verified-corpus"]
    assert m["is_private"]
    (d / "kernel-metadata.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}: {len(out)} cells, {k} snapshots")


if __name__ == "__main__":
    build()
