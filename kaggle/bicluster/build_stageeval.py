"""exp097: do the pipeline's later stages still help once the readers are in the blend?

The lean submission notebook (#151: r27 + DeBERTa + n-gram core + two Bi-Cluster readers at share 0.5, then native q8)
runs end to end on the fresh rows of ntl-fresheval-s3 (kirderf 12-12..21, 1,460 rows, 12 closed classes), with the two
streamed-likelihood stages switched off (GLM-5.3 and Kimi-K3: none of their classes are in these rows, and they are
the expensive ones). After every later cell the current submission is scored against the truth and printed: base +
native -> sibling residual + typography rules -> GPT class-tag reader -> paired ATLAS -> Flash gate. (The cross-family
review needs the GLM stage's output and does not run here.) It is also the first end-to-end run of the lean notebook's
later cells on a GPU session.

    PYTHONPATH=src:kaggle/nlm:kaggle/bicluster python kaggle/bicluster/build_stageeval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nlm"))
import build_bicl757  # noqa: E402
from build_fg757 import one, swap  # noqa: E402
from build_fresheval import FRESH  # noqa: E402

HERE = Path(__file__).resolve().parent
NAME, SEED = "ntl-stageeval-s3", 3
LEAN = ["ll8v5", "q25_14", "q14v5", "q8v5", "n14b_clean"]

SNAP = r'''# exp097 snapshot __K__: score the current submission on the fresh rows
if not FAST_COMMIT:
    import numpy as _np, pandas as _pd
    _tr = _pd.read_csv("/kaggle/working/fresh_truth.csv", dtype={"id": str})
    _cur = _pd.read_parquet(OUT)
    assert _cur.id.astype(str).tolist() == _tr.id.tolist()
    _cls = sorted(_tr.model.unique())
    _ba = float(_np.mean([(_cur.model.values[_tr.model.values == c] == c).mean() for c in _cls]))
    _prev = globals().get("_snap_prev")
    _chg = int((_cur.model.values != _prev).sum()) if _prev is not None else 0
    _fix = int(((_cur.model.values == _tr.model.values) & (_prev != _tr.model.values)).sum()) if _prev is not None else 0
    _brk = int(((_cur.model.values != _tr.model.values) & (_prev == _tr.model.values)).sum()) if _prev is not None else 0
    print(f"STAGE __K__ (__WHAT__): BA {_ba:.4f} acc {float((_cur.model.values == _tr.model.values).mean()):.4f} | changed {_chg} fixed {_fix} broken {_brk}"
          f" | answers outside the 12 classes {int((~_cur.model.isin(_cls)).sum())}", flush=True)
    _snap_prev = _cur.model.values.copy()
    _cur.to_parquet("/kaggle/working/stage___K__.parquet", index=False)
'''


def build():
    nb = build_bicl757.build(NAME, share=0.5, probe=0.08, drop=LEAN, smoke=False, config={"USE_KIMI": "False"})
    cells = [dict(c) for c in nb["cells"]]
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    cfg = one(cells, "MIX_FROM = 6")
    swap(cells, cfg, '            Path("/kaggle/input/competitions/name-that-llm"),\n',
         '            Path("/kaggle/temp/freshdata"),\n            Path("/kaggle/input/competitions/name-that-llm"),\n')
    v1 = one(cells, "if not FAST_COMMIT:\n    from pathlib import Path\n\n    V1_ENABLED = True")
    swap(cells, v1, "    V1_ENABLED = True\n", "    V1_ENABLED = False\n    report = dict(status='off for exp097')\n")
    run = one(cells, "if not FAST_COMMIT:\n    LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]")
    names = {"if not FAST_COMMIT:\n    LAYERS": "base blend with readers + native q8",
             "if not FAST_COMMIT:\n    print(\"Checking sibling models and typography\"": "sibling residual + typography rules",
             "if not FAST_COMMIT:\n    kimi_report": "Kimi stage (off)",
             "if not FAST_COMMIT:\n    import glob, hashlib, json, os, subprocess, sys, time": "GPT class-tag reader",
             "if not FAST_COMMIT:\n    _unchanged &= _base_ids == validate_submission(OUT).model.to_numpy()\n    _cross = None": "paired ATLAS",
             "import numpy as np\nimport re\nfrom sklearn.feature_extraction.text import ENGLISH_STOP_WORDS": "Flash gate"}
    out, k = [], 0
    for i, c in enumerate(cells):
        out.append(c)
        if c["cell_type"] != "code" or i < run:
            continue
        what = next((v for s, v in names.items() if c["source"].startswith(s)), None)
        if what:
            out.append(code(SNAP.replace("__K__", str(k)).replace("__WHAT__", what)))
            k += 1
    assert k == len(names), k
    first = next(i for i, c in enumerate(out) if c["cell_type"] == "code")
    out = out[:first] + [code(FRESH.replace("__SEED__", str(SEED)))] + out[first:]
    out[0] = dict(out[0], source=f"# {NAME}\n\nexp097: the lean reader notebook (#151) end to end on the fresh rows of "
                                 "ntl-fresheval-s3, GLM and Kimi stages off, the submission scored after every later stage. "
                                 "Private experiment.")
    d = HERE / NAME
    (d / f"{NAME}.ipynb").write_text(json.dumps(dict(nb, cells=out), indent=1, ensure_ascii=False), encoding="utf-8")
    m = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    m["dataset_sources"] = m["dataset_sources"] + ["kirderf/ntl-proxy-gens"]
    (d / "kernel-metadata.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    print(f"built {NAME}: {len(out)} cells, {k} snapshots")


if __name__ == "__main__":
    build()
