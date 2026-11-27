"""Forks of lightningv08's public 0.724 ("0.724 | GLM PB115 + Sibling Odds + Qwen3.8-27B", 11-25: lumibee's v66 + ranjeet258's
sibling odds + 25% of the legacy 54-feature head pooled into PB-115) with our handling of GLM-5.3's slot corruption
(exp073: the segment runner corrupts ~1% of GLM-5.3 texts per run, mostly the first slot of an 8-text decode batch; Flash
minus GLM-5.3 mean log p at the cut far above the rest), in the V1 stage file only:

  clean  PB-115 is fitted without the train rows of lumibee's run above median + 4 MAD-sd of d:lp_mean (the legacy
         head stays ll_model.json as shipped);
  skip   a selected test text above median + 6 MAD-sd (constants from the same train run) keeps the stack's log-probs,
         so neither the stage nor the sibling odds move it.

exp079 (the 0.724's recipe replayed, heads fitted on lumibee's run and scored on our independent run, and fitted on one
old-prefix run, scored on another): see experiments/README.md. Every other cell is the 0.724's, byte for byte.

    PYTHONPATH=src:kaggle/nlm python kaggle/nlm/build_lv724.py
"""
import hashlib
import json
from pathlib import Path

from build_l681 import text
from build_ntl40 import meta, write

HERE = Path(__file__).resolve().parent
UPSTREAM, UPSTREAM_SHA = HERE / "upstream_lightning_724.ipynb", "a5f6addedffab0d7"
META = HERE / "upstream_lightning_724.meta.json"
URL = "https://www.kaggle.com/code/lightningv08/0-724-glm-pb115-sibling-odds-qwen3-8-27b"
STAGE_CELL = "%%writefile /kaggle/temp/v1/v1_stage.py\n"

MODULE = ("def entropy(z):\n",
          "# ours (exp073 / exp079): GLM-5.3's segment runner corrupts ~1% of texts; filled by fit_and_predict_pb115\n"
          "CORRUPT = {}\n")
FIT = ("    assert np.isfinite(X_tr).all() and X_tr.shape == (len(tr_ids), 115)\n",
       "    # ours (exp073 / exp079): Flash minus GLM-5.3 mean log p far above the rest marks a corrupted GLM-5.3 run\n"
       "    _d = X_tr_54[:, spec['features_54'].index('d:lp_mean')]\n"
       "    _med = float(np.median(_d))\n"
       "    _sd = float(np.median(np.abs(_d - _med)) * 1.4826)\n"
       "    CORRUPT.update(median=_med, mad_sd=_sd, skip_d_lp_mean=_med + 6 * _sd, train_k4=int((_d > _med + 4 * _sd).sum()))\n")
CLEAN = ("    _keep = _d <= _med + 4 * _sd   # ours (exp079): fit without the corrupted train rows\n"
         "    X_tr, y, y3 = X_tr[_keep], y[_keep], y3[_keep]\n")
SKIP = ("    zl_post = zl.copy()\n",
        "    # ours (exp073 / exp079): a selected text whose GLM-5.3 scores are corrupted keeps the stack's log-probs\n"
        "    if SKIP_CORRUPT and 'skip_d_lp_mean' in CORRUPT:\n"
        "        _bad = (feats['flash']['lp_mean'] - feats['glm53']['lp_mean']).to_numpy() > CORRUPT['skip_d_lp_mean']\n"
        "        delta[_bad] = 0.0\n"
        "        save(skipped_corrupt=int(_bad.sum()), corrupt=dict(CORRUPT))\n")


def replace_once(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new)


def patch_stage(src, clean, skip):
    """src: the v1_stage.py source (without the %%writefile line)."""
    src = replace_once(src, MODULE[0], MODULE[1] + f"SKIP_CORRUPT = {skip}   # ours: skip corrupted test texts\n\n\n" + MODULE[0], "module")
    src = replace_once(src, FIT[0], FIT[0] + FIT[1] + (CLEAN if clean else ""), "fit")
    return replace_once(src, SKIP[0], SKIP[1] + SKIP[0], "skip")


def fork(nb, name, clean, skip):
    cells = [dict(c) for c in nb["cells"]]
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and c["source"].startswith(STAGE_CELL)]
    assert len(hits) == 1, hits
    i = hits[0]
    cells[i] = dict(cells[i], source=STAGE_CELL + patch_stage(cells[i]["source"][len(STAGE_CELL):], clean, skip))
    what = " and ".join(w for w, on in (("PB-115 fitted without the corrupted GLM-5.3 train rows", clean),
                                        ("corrupted test texts left at the stack's call", skip)) if on)
    head = {"cell_type": "markdown", "metadata": {}, "source":
            f"# {name}\n\nlightningv08's public [0.724 | GLM PB115 + Sibling Odds + Qwen3.8-27B]({URL}) with {what} "
            "(exp079); everything else unchanged. Private."}
    return dict(nb, cells=[head] + cells)


def load():
    raw = UPSTREAM.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:16] == UPSTREAM_SHA, "upstream changed"
    nb = json.loads(raw)
    for c in nb["cells"]:
        c["source"] = text(c)
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    return nb


def build(name, clean, skip):
    m = meta(name, json.loads(META.read_text(encoding="utf-8")), True)
    write(name, fork(load(), name, clean, skip), m)


if __name__ == "__main__":
    build("ntl-lv724cs", True, True)
