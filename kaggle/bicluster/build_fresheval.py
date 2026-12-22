"""exp095: the public 0.757 line's base ensemble and the Bi-Cluster readers on the same fresh rows.

The base ensemble of maratsaratov's version 11 (= lightningv08's 0.756 code: L24 readers, Qwen3.8-27B e162, DeBERTa, the
prefit n-gram core, native q8) runs unchanged on a test file built from kirderf's exact proxy generations of 12-12..21
(623 prompts no public member was trained on; 12 of the 18 classes), 1-4 answers per prompt as in the hidden test. The
Bi-Cluster readers (kaggle/bicluster/bicl_reader.py) read the same rows with the pipeline's own prompt groups. Every
member's log-probabilities are saved, so member weights and the cluster share can be set on rows nobody trained on.
Only the cells up to the base-ensemble run are kept (no GLM / Kimi / ATLAS stages: the fresh rows have none of those
classes).

    PYTHONPATH=src:kaggle/nlm python kaggle/bicluster/build_fresheval.py [seed]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
from build_bicl757 import ARGS, RUNNER  # noqa: E402
from build_fg757 import META, load, one, swap  # noqa: E402
from build_ntl40 import meta  # noqa: E402

HERE = Path(__file__).resolve().parent
PHI4 = "jagatkiran/microsoft-phi-4/Transformers/nyxkrage-uploaded/1"

FRESH = r'''# Fresh test file: kirderf's exact proxy generations made after every public reader was trained.
import glob, os, shutil
import numpy as np, pandas as pd
SEED, LATE = __SEED__, ["20261212", "20261217", "20261219", "20261220", "20261221"]
_comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
_g = pd.read_csv(glob.glob("/kaggle/input/**/ntl_kgen_all.csv", recursive=True)[0], low_memory=False)
_g["day"] = _g.day.astype(object).map(lambda v: "nan" if pd.isna(v) else str(v).replace(".0", "").replace("-", ""))
_ok = _g[_g.day.isin(LATE) & _g.passed_filter & (_g.finish == "stop") & _g.error.isna() & _g.words.between(36, 280)].reset_index(drop=True)
_rng = np.random.default_rng(SEED)
_rows = []
for _pid, _idx in sorted(_ok.groupby("prompt_id").indices.items()):
    _seen, _pick = set(), []
    for _i in _rng.permutation(_idx):
        if _ok.model.iloc[_i] not in _seen:
            _seen.add(_ok.model.iloc[_i]); _pick.append(int(_i))
    _rows += _pick[: int(_rng.choice([1, 2, 3, 4], p=[0.20, 0.35, 0.30, 0.15]))]
_f = _ok.iloc[_rng.permutation(_rows)].reset_index(drop=True)
_f["id"] = ["f%05d" % i for i in range(len(_f))]
os.makedirs("/kaggle/temp/freshdata", exist_ok=True)
shutil.copy(_comp + "/train.csv", "/kaggle/temp/freshdata/train.csv")
_f[["id", "text"]].to_csv("/kaggle/temp/freshdata/test.csv", index=False)
_f[["id", "prompt_id", "model", "day", "words"]].to_csv("/kaggle/working/fresh_truth.csv", index=False)
print("fresh rows", len(_f), "prompts", _f.prompt_id.nunique(), "answers per prompt", _f.groupby("prompt_id").size().value_counts().sort_index().to_dict())
print(_f.model.value_counts().to_dict())
'''

FRESH_COLTON = r'''# Fresh test file: coltondowning's passages of 12-17 (12 non-Claude classes, 90 prompts, every class per prompt).
# All rows are used; each prompt's answers are split into groups of 1-4 (the hidden test's sizes), and infer.py reads
# those groups instead of inferring them (all twelve answers of a prompt would otherwise form one group).
import glob, os, shutil
import numpy as np, pandas as pd
SEED = __SEED__
_comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
_src = next(p for p in glob.glob("/kaggle/input/**/passages.csv", recursive=True) if "non-claude" in p)
_ok = pd.read_csv(_src, dtype={"id": str})
_ok = _ok[_ok.n_words.between(36, 280)].reset_index(drop=True)
_rng = np.random.default_rng(SEED)
_f = _ok.iloc[_rng.permutation(len(_ok))].reset_index(drop=True)
_grp, _next = np.zeros(len(_f), np.int64), 0
for _pid, _idx in sorted(_f.groupby("prompt_id").indices.items()):
    _idx = _rng.permutation(_idx)
    while len(_idx):
        _k = int(_rng.choice([1, 2, 3, 4], p=[0.20, 0.35, 0.30, 0.15]))
        _grp[_idx[:_k]] = _next
        _next += 1
        _idx = _idx[_k:]
_f["src_id"] = _f.id
_f["id"] = ["c%05d" % i for i in range(len(_f))]
_f["day"], _f["words"] = "colton", _f.n_words
os.makedirs("/kaggle/temp/freshdata", exist_ok=True)
shutil.copy(_comp + "/train.csv", "/kaggle/temp/freshdata/train.csv")
_f[["id", "text"]].to_csv("/kaggle/temp/freshdata/test.csv", index=False)
_f[["id", "prompt_id", "model", "day", "words", "src_id"]].to_csv("/kaggle/working/fresh_truth.csv", index=False)
np.save("/kaggle/temp/freshdata/groups.npy", _grp)
os.environ["NTL_GROUPS_FILE"] = "/kaggle/temp/freshdata/groups.npy"
print("fresh rows", len(_f), "prompts", _f.prompt_id.nunique(), "group sizes", np.bincount(np.bincount(_grp)).tolist())
print(_f.model.value_counts().to_dict())
'''

GROUPS = '''if os.environ.get("NTL_GROUPS_FILE"):
    Gte = np.load(os.environ["NTL_GROUPS_FILE"])
    assert Gte.shape == (len(test),)
    log("groups read from", os.environ["NTL_GROUPS_FILE"], "sizes", np.bincount(np.bincount(Gte)).tolist())
'''

SAVE_DEF = '''

def _save_terms():
    # after every member, so a later failure keeps what was read (a failed kernel session leaves no output files,
    # hence the notebook itself must finish)
    _terms = os.environ.get("NTL_SAVE_TERMS")
    if not _terms:
        return
    np.savez(
        _terms + ".tmp.npz",
        ids=test.id.astype(str).values.astype("U"),
        labels=np.array(LABELS),
        groups=np.asarray(Gte),
        **{"lp__" + k: np.asarray(v, np.float32) for k, v in LP.items()},
        **{f"bicl__{k}__{f}": np.asarray(v[f], np.float32) for k, v in BICL.items() for f in ("plain", "cent")},
        **{f"bicl__{k}__multi": v["multi"] for k, v in BICL.items()},
        **{f"bicl__{k}__rows": v["rows"] for k, v in BICL.items()},
    )
    os.replace(_terms + ".tmp.npz", _terms)
    log("saved member terms", sorted(LP), sorted(BICL))


'''

NATIVE_SAVE = '''    if os.environ.get("NTL_SAVE_TERMS"):
        np.savez(os.environ["NTL_SAVE_TERMS"].replace(".npz", "_native.npz"), lp=lp.astype(np.float32),
                 share=share, P=P, finite=z["finite"])
'''

SCORE = r'''# Accuracy on the fresh rows: every member alone, the base blend, the blend after native q8.
import numpy as np, pandas as pd, shutil
_t = pd.read_csv("/kaggle/working/fresh_truth.csv", dtype={"id": str})
_z = np.load("/kaggle/temp/terms.npz", allow_pickle=False)
_lab = _z["labels"].astype(str).tolist()
assert _z["ids"].astype(str).tolist() == _t.id.tolist()
_y = _t.model.map({l: i for i, l in enumerate(_lab)}).to_numpy()
_cls = sorted(set(_y.tolist()))
def _ba(pred):
    return float(np.mean([(pred[_y == c] == c).mean() for c in _cls]))
def _show(name, lp):
    sub = np.asarray(_cls)[lp[:, _cls].argmax(1)]
    print(f"{name:22s} acc {float((lp.argmax(1) == _y).mean()):.4f}  BA(12) {_ba(lp.argmax(1)):.4f}  BA within the 12 classes {_ba(sub):.4f}")
for _k in _z.files:
    if _k.startswith("lp__"):
        _show(_k[4:], _z[_k])
    elif _k.endswith("__plain") and _z[_k].shape[1] == len(_lab):
        _show(_k[6:], _z[_k])
_show("sum of LP terms", sum(_z[k] for k in _z.files if k.startswith("lp__")))
import os
if os.path.exists(FINAL_LOGITS):
    with np.load(FINAL_LOGITS, allow_pickle=False) as _f:
        assert _f["ids"].astype(str).tolist() == _t.id.tolist()
        _show("final (after native)", _f["logits"][:, [_f["labels"].astype(str).tolist().index(l) for l in _lab]])
for _n in ("terms.npz", "terms_native.npz", "final-logits.npz"):
    if os.path.exists("/kaggle/temp/" + _n):
        shutil.copy("/kaggle/temp/" + _n, "/kaggle/working/" + _n)
print("groups: sizes", np.bincount(np.bincount(_z["groups"])).tolist())
'''


def build(seed=1, source="kirderf"):
    name = f"ntl-fresheval-{'s' if source == 'kirderf' else 'c'}{seed}"
    nb = load("fg")
    cells = [dict(c) for c in nb["cells"]]
    run = one(cells, "if not FAST_COMMIT:\n    LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]")
    cells = cells[: run + 1]
    cfg = one(cells, "MIX_FROM = 6")
    swap(cells, cfg, '            Path("/kaggle/input/competitions/name-that-llm"),\n',
         '            Path("/kaggle/temp/freshdata"),\n            Path("/kaggle/input/competitions/name-that-llm"),\n')
    inf = one(cells, "%%writefile infer.py")
    swap(cells, inf, "LP = {}\nif a.prefit_core:\n", GROUPS + "LP = {}\nif a.prefit_core:\n")
    swap(cells, inf, 'p.add_argument("--mix_from", type=int, default=10)\n',
         'p.add_argument("--mix_from", type=int, default=10)\n' + ARGS)
    swap(cells, inf, 'RUNNERS = {"l24": run_l24, "enc": run_enc, "r27": run_r27}\n',
         'RUNNERS = {"l24": run_l24, "enc": run_enc, "r27": run_r27}\n' + RUNNER)
    swap(cells, inf, 'RUNNERS["bicl"] = run_bicl\n', 'RUNNERS["bicl"] = run_bicl\n' + SAVE_DEF)
    swap(cells, inf, '    log(spec["name"], "done", gpu_mem())\n', '    log(spec["name"], "done", gpu_mem())\n    _save_terms()\n')
    # a failing 27B reader is not fatal here: the other members' terms are still worth having
    swap(cells, inf, '        if spec["type"]=="r27":\n            raise\n', '')
    swap(cells, inf, '    share = (a.native_share * z["finite"])[:, None]\n',
         '    share = (a.native_share * z["finite"])[:, None]\n' + NATIVE_SAVE)
    swap(cells, run, "    MODELS = [\n        {\n            \"name\": \"q14v5\",",
         "    _v24 = next(p for p in (\"/kaggle/input/datasets/stupidxie/ntl-v24-assets\", \"/kaggle/input/ntl-v24-assets\") if os.path.isdir(p))\n"
         "    _phi4 = next(p for p in (\"/kaggle/input/models/jagatkiran/microsoft-phi-4/transformers/nyxkrage-uploaded/1\", \"/kaggle/input/microsoft-phi-4/transformers/nyxkrage-uploaded/1\") if os.path.isdir(p))\n"
         "    MODELS = [\n        {\n            \"name\": \"q14v5\",")
    extra = ('        {"name": "bicl_phi4", "type": "bicl", "path": _phi4, "ckpt": f"{_v24}/cluster_phi4_soup3_v22_v18r12_final/cluster_phi4_soup3_v22_v18r12_final", "w": 0.1184},\n'
             '        {"name": "bicl_q14", "type": "bicl", "path": B14, "ckpt": f"{_v24}/cluster_q14_soup_v20_v18r_final/cluster_q14_soup_v20_v18r_final", "w": 0.154},\n')
    if source != "kirderf":
        extra += ('        {"name": "bicl_gemflash", "type": "bicl", "path": _phi4, "w": 1.0, "min_fam_mass": 0.06,\n'
                  '         "family": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],\n'
                  '         "ckpt": next(p for p in ("/kaggle/input/datasets/stupidxie/ntl-v20-models", "/kaggle/input/ntl-v20-models") if os.path.isdir(p)) + "/cluster_gemflash_phi4_soup3_v22_v18r_final"},\n')
    swap(cells, run, '        {"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0},\n    ]\n',
         '        {"name": "deb", "type": "enc", "ckpt": DEB, "w": 1.0},\n' + extra + '    ]\n')
    src = cells[run]["source"]
    key = '    status = run(cmd, env=dict(os.environ, NTL_PIPE_WORKERS="1"))\n'
    assert src.count(key) == 1
    before, after = src.split(key)
    guarded = "    try:\n" + "".join("    " + l if l.strip() else l for l in after.splitlines(True)) \
        + "\n    except Exception as _e:\n        print('BASE ENSEMBLE CHECKS FAILED:', repr(_e), flush=True)\n"
    cells[run] = dict(cells[run], source=before + key.replace('NTL_PIPE_WORKERS="1"', 'NTL_PIPE_WORKERS="1", NTL_SAVE_TERMS="/kaggle/temp/terms.npz"') + guarded)
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    reader = "%%writefile bicl_reader.py\n" + (HERE / "bicl_reader.py").read_text(encoding="utf-8")
    worker = "%%writefile bicl_worker.py\n" + (HERE / "bicl_worker.py").read_text(encoding="utf-8")
    first = next(i for i, c in enumerate(cells) if c["cell_type"] == "code")
    head = {"cell_type": "markdown", "metadata": {}, "source":
            f"# {name}\n\nexp095: the base ensemble of the public 0.757 line (maratsaratov version 11, cells up to the "
            "base-ensemble run, unchanged) and two Bi-Cluster readers (stupidxie/ntl-v24-assets) on fresh rows from "
            "kirderf/ntl-proxy-gens. Private experiment."}
    fresh = (FRESH if source == "kirderf" else FRESH_COLTON).replace("__SEED__", str(seed))
    out_cells = [head] + cells[:first] + [code(fresh)] + cells[first:inf] + [code(reader), code(worker)] \
        + cells[inf:] + [code(SCORE)]
    out = dict(nb, cells=out_cells)
    m = meta(name, json.loads(META.read_text(encoding="utf-8")), True)
    m["dataset_sources"] = m["dataset_sources"] + ["stupidxie/ntl-v24-assets", "kirderf/ntl-proxy-gens" if source == "kirderf"
                                                   else "coltondowning/ntl-passages-non-claude-classes"]
    m["model_sources"] = m["model_sources"] + [PHI4]
    if source != "kirderf":
        m["dataset_sources"] = m["dataset_sources"] + ["stupidxie/ntl-v20-models"]
    d = HERE / name
    d.mkdir(exist_ok=True)
    (d / f"{name}.ipynb").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({k: v for k, v in m.items() if v is not None}, indent=2) + "\n",
                                            encoding="utf-8")
    print(f"built {name}: {len(out_cells)} cells")


if __name__ == "__main__":
    build(int(sys.argv[1]) if len(sys.argv) > 1 else 1, sys.argv[2] if len(sys.argv) > 2 else "kirderf")
