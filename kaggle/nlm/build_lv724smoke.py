"""ntl-lv724smoke: CPU check of build_lv724's patched V1 stage on Kaggle, with lumibee's real PB-115 train features. The
0.724's commit takes the FAST_COMMIT path and never imports the stage, and a failure inside fit_and_predict_pb115 falls
back to the legacy head silently, so the patch is exercised here: the 0.724's own token-feature module and stage file,
the patched stage next to it, and the 0.724's PB-115 smoke inputs (5 train ids, synthetic token scores) through both.
Checks: the patched fit drops lumibee's 42 corrupted train rows (exp079), its skip threshold, finite outputs, and that
the patched head differs from the unpatched one. CPU, internet off, private.

    PYTHONPATH=src:kaggle/nlm python kaggle/nlm/build_lv724smoke.py [variant]   # default ntl-lv724cs; ntl-lv727cs too
"""
import json
import sys
from pathlib import Path

from build_l681 import text

HERE = Path(__file__).resolve().parent
NAME = "ntl-lv724smoke"
STAGE = "%%writefile /kaggle/temp/v1/v1_stage.py\n"
TOK = "%%writefile /kaggle/temp/v1/v1_token_features.py\n"
# the 0.727 writes its stage here and its token module as base64 (the same module as the 0.724's cell, checked 11-26)
STAGE727 = "%%writefile /kaggle/working/prefix_variant_stage.py\n"

TEST = r'''import glob, importlib.util, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/kaggle/temp/v1')
DATA = next(p for p in ['/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm'] if os.path.exists(p + '/train.csv'))
PB115_DIR = os.path.dirname(glob.glob('/kaggle/input/**/paired_token_features.parquet', recursive=True)[0])
labels = sorted(pd.read_csv(os.path.join(DATA, 'train.csv')).model.unique())


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def smoke(v):
    """The 0.724's FAST_COMMIT PB-115 smoke inputs (seed 7: 5 train ids, synthetic token scores)."""
    from pathlib import Path
    rng = np.random.default_rng(7)
    tmp = Path('/kaggle/temp/v1-pb115-smoke'); tmp.mkdir(parents=True, exist_ok=True)
    pf = pd.read_csv(os.path.join(PB115_DIR, 'flash_features.csv'), dtype={'id': str}).head(5)
    pg = pd.read_csv(os.path.join(PB115_DIR, 'glm53_features.csv'), dtype={'id': str}).head(5)
    sids = pf['id'].tolist()
    sc = np.column_stack([-np.abs(rng.normal(size=100)), np.abs(rng.normal(size=100)) + 1.0, np.abs(rng.normal(size=100)) + 5.0, rng.integers(0, 20, size=100).astype(np.float32)]).astype(np.float32)
    off = np.array([0, 20, 40, 60, 80, 100], dtype=np.int64)
    np.savez(tmp / 'flash_scores.npz', ids=np.asarray(sids, dtype='U'), offsets=off, scores=sc)
    np.savez(tmp / 'glm53_scores.npz', ids=np.asarray(sids, dtype='U'), offsets=off, scores=sc * 0.95)
    return v.fit_and_predict_pb115(PB115_DIR, os.path.join(DATA, 'train.csv'), {'flash': pf.set_index('id'), 'glm53': pg.set_index('id')}, sids, tmp / 'flash_scores.npz', tmp / 'glm53_scores.npz', labels)


v = load('v1_stage', '/kaggle/temp/v1/v1_stage.py')
u = load('v1_stage_up', '/kaggle/temp/v1/v1_stage_up.py')
ll, m3 = smoke(v)
ll_u, m3_u = smoke(u)
print('CORRUPT', v.CORRUPT, 'SKIP_CORRUPT', v.SKIP_CORRUPT, flush=True)
print('max |ll - ll_up|', float(np.abs(ll - ll_u).max()), 'max |m3 - m3_up|', float(np.abs(m3 - m3_u).max()), flush=True)
assert ll.shape == (5, 18) and m3.shape == (5, 18) and np.isfinite(ll).all() and np.isfinite(m3).all()
assert v.CORRUPT['train_k4'] == 42 and abs(v.CORRUPT['skip_d_lp_mean'] - (0.1461 + 6 * 0.1764)) < 0.002, v.CORRUPT
assert (np.abs(ll - ll_u).max() > 1e-6) == CLEAN, 'the clean fit is not what the variant says'
assert not hasattr(u, 'CORRUPT')
print('lv724 patch smoke ok', flush=True)
'''


def build(variant="ntl-lv724cs"):
    nb = json.loads((HERE / variant / f"{variant}.ipynb").read_text(encoding="utf-8"))
    up = json.loads((HERE / "upstream_lightning_724.ipynb").read_text(encoding="utf-8"))
    pick = lambda book, head: [text(c) for c in book["cells"] if c["cell_type"] == "code" and text(c).startswith(head)]
    (tok,) = pick(up, TOK)
    if variant.startswith("ntl-lv727"):
        up727 = json.loads((HERE / "upstream_lightning_727.ipynb").read_text(encoding="utf-8"))
        (stage,), (stage_up,) = pick(nb, STAGE727), pick(up727, STAGE727)
        stage, stage_up = STAGE + stage[len(STAGE727):], STAGE + stage_up[len(STAGE727):]
    else:
        (stage,), (stage_up,) = pick(nb, STAGE), pick(up, STAGE)
    assert stage != stage_up
    clean = "X_tr, y, y3 = X_tr[_keep], y[_keep], y3[_keep]" in stage
    code = lambda s: {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": s}
    cells = [{"cell_type": "markdown", "metadata": {}, "source": f"# {NAME}\n\nCPU check of {variant}'s patched V1 stage "
              "(build_lv724.py) on lumibee's PB-115 train features. Private."},
             code("import os\nos.makedirs('/kaggle/temp/v1', exist_ok=True)"),
             code(tok), code(stage), code(stage_up.replace(STAGE, "%%writefile /kaggle/temp/v1/v1_stage_up.py\n", 1)),
             code(f"CLEAN = {clean}\n" + TEST)]
    out = HERE / NAME
    out.mkdir(exist_ok=True)
    book = {"cells": cells, "metadata": up["metadata"], "nbformat": 4, "nbformat_minor": 4}
    (out / f"{NAME}.ipynb").write_text(json.dumps(book, indent=1, ensure_ascii=False), encoding="utf-8")
    meta = {"id": f"omerfarukmerey/{NAME}", "title": NAME, "code_file": f"{NAME}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": ["lumibee/ntl-prefixb-full-115"],
            "competition_sources": ["name-that-llm"], "kernel_sources": [], "model_sources": [], "keywords": []}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"built {NAME} for {variant} (clean {clean})")


if __name__ == "__main__":
    build(*sys.argv[1:])
