"""exp131: every member of the submissions' base blend on fresh passages of all 18 classes, to fit the ensemble's weights on.

The rows are ntl-extra-prep's stack_rows.parquet (jessieyang22's passages, CC0, cut to about 100 words, 265 prompts x 18 models in
test-like groups of 1-6). The submission notebook runs up to its base ensemble, every reader on every passage (no skipping, no
splitting); infer.py saves each member's log-probabilities after it has read. Two private GPU runs that fit side by side:

    ntl-stack-a   n-gram core, Qwen3.8-27B reader, DeBERTa, readers Phi-4, Qwen3-14B, Mistral-24B
    ntl-stack-b   readers Gemma-4 31B, Qwen3-32B, OLMo-3.1 32B (the n-gram core runs again; it is cheap)

    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_stack.py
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
LEAN = ["ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean"]
PARTS = {"ntl-stack-a": (["bicl_phi4", "bicl_q14", "bicl_mistral"], []), "ntl-stack-b": (["bicl_gemma", "bicl_qwen32", "bicl_olmo"], ["r27", "deb"])}

ROWS = r'''# The test file: fresh passages of all 18 models in test-like groups (ntl-extra-prep).
import glob, os, shutil
import numpy as np, pandas as pd
_comp = next(p for p in ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm") if os.path.isfile(p + "/train.csv"))
_f = pd.read_parquet(sorted(glob.glob("/kaggle/input/**/stack_rows.parquet", recursive=True))[0]).reset_index(drop=True)
assert _f.model.nunique() == 18 and _f.id.is_unique and _f.near_official.max() <= 0.4, "not the final rows"
os.makedirs("/kaggle/temp/freshdata", exist_ok=True)
shutil.copy(_comp + "/train.csv", "/kaggle/temp/freshdata/train.csv")
_f[["id", "text"]].to_csv("/kaggle/temp/freshdata/test.csv", index=False)
_f.rename(columns={"cluster": "prompt_id"})[["id", "prompt_id", "model", "group", "words"]].to_csv("/kaggle/working/fresh_truth.csv", index=False)
np.save("/kaggle/temp/freshdata/groups.npy", np.unique(_f.group, return_inverse=True)[1])
os.environ.update(NTL_GROUPS_FILE="/kaggle/temp/freshdata/groups.npy", NTL_SAVE_TERMS="/kaggle/working/terms.npz")
print("rows", len(_f), "groups", _f.group.nunique(), "sizes", np.bincount(np.bincount(_f.group)).tolist(), "prompts", _f.cluster.nunique(), "| per class", _f.model.value_counts().agg(["min", "max"]).tolist())
'''

SCORE = r'''# Every member alone on the 18 classes.
import numpy as np, pandas as pd
_t = pd.read_csv("/kaggle/working/fresh_truth.csv", dtype={"id": str})
_z = np.load("/kaggle/working/terms.npz", allow_pickle=False)
_lab = _z["labels"].astype(str).tolist()
assert _z["ids"].astype(str).tolist() == _t.id.tolist()
_y = _t.model.map({l: i for i, l in enumerate(_lab)}).to_numpy()
for _k in _z.files:
    if _k.startswith("lp__") or _k.endswith("__plain"):
        _p = _z[_k].argmax(1)
        _r = [float((_p[_y == c] == c).mean()) for c in range(18)]
        print(f"{_k:26s} BA {np.mean(_r):.4f} | " + " ".join(f"{l}:{v:.2f}" for l, v in zip(_lab, _r)))
print("DONE")
'''


def build(name, readers, extra_drop):
    w = {k: v for k, v in {"bicl_phi4": 0.14982, "bicl_q14": 0.12258}.items() if k in readers}
    nb = build_bicl757.build(name, share=0.7, readers=readers, probe=0.08, drop=LEAN + extra_drop, smoke=False, max_k=6, weights=w or None, args={"--native_share": "0.0"})
    cells = [dict(c) for c in nb["cells"]]
    run = one(cells, "if not FAST_COMMIT:\n    LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]")
    cells = cells[: run + 1]
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    cfg = one(cells, "MIX_FROM = 6")
    swap(cells, cfg, '            Path("/kaggle/input/competitions/name-that-llm"),\n',
         '            Path("/kaggle/temp/freshdata"),\n            Path("/kaggle/input/competitions/name-that-llm"),\n')
    inf = one(cells, "%%writefile infer.py")
    swap(cells, inf, "LP = {}\nif a.prefit_core:\n", GROUPS + "LP = {}\nif a.prefit_core:\n")
    swap(cells, inf, 'RUNNERS["bicl"] = run_bicl\n', 'RUNNERS["bicl"] = run_bicl\n' + SAVE_DEF)
    swap(cells, inf, '    log(spec["name"], "done", gpu_mem())\n', '    log(spec["name"], "done", gpu_mem())\n    _save_terms()\n')
    # whatever the public line checks after the ensemble must not lose the saved terms
    src, key = cells[run]["source"], '    status = run(cmd, env=dict(os.environ, NTL_PIPE_WORKERS="1", NTL_NB_T0=str(NB_T0)))\n'
    assert src.count(key) == 1
    before, after = src.split(key)
    cells[run] = dict(cells[run], source=before + key + "    try:\n" + "".join("    " + l if l.strip() else l for l in after.splitlines(True))
                      + "\n    except Exception as _e:\n        print('CHECKS AFTER THE ENSEMBLE:', repr(_e)[:400], flush=True)\n")
    first = next(i for i, c in enumerate(cells) if c["cell_type"] == "code")
    cells = cells[:first] + [code(ROWS)] + cells[first:] + [code(SCORE)]
    cells[0] = dict(cells[0], source=f"# {name}\n\nexp131: base members {'(all)' if not extra_drop else '(n-gram core only)'} and readers {readers} on fresh passages of all 18 classes. Private experiment.")
    d = HERE / name
    (d / f"{name}.ipynb").write_text(json.dumps(dict(nb, cells=cells), indent=1, ensure_ascii=False), encoding="utf-8")
    m = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    m["kernel_sources"] = m["kernel_sources"] + ["omerfarukmerey/ntl-extra-prep"]
    assert m["is_private"]
    (d / "kernel-metadata.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print(f"built {name}: {len(cells)} cells, {len(m['dataset_sources'])} datasets, kernels {m['kernel_sources']}")


if __name__ == "__main__":
    for n, (r, x) in PARTS.items():
        build(n, r, x)
