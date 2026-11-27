"""Forks of lightningv08's public 0.727 ("0.727 | Qwen3.8-27B + PB115 Hybrid + Sibling Odds", 11-26: mathleteutd's V12, i.e.
lumibee's PB-115 hybrid at 40% GLM cover + ranjeet258's sibling odds, with GSQ at 3.5% and hybrid alpha 0.40; the 0.724's
legacy pool and direct 3-class head are gone) with our handling of GLM-5.3's slot corruption in the V1 stage file only.
The patch is build_lv724's (clean: PB-115 fitted without lumibee's K 4 train rows; skip: K 6 test texts keep the stack's
log-probs); exp079 measured it on the 0.724's replay (lumi->ours +0.0011, draws +0.0008 / +0.0015). cover: the V1 stage's
--max-cover in the stage-run cell (the 0.727: 0.40; exp081, the 0.727 replayed with clean + skip: 0.30 -0.0006 / -0.0005,
0.50 +0.0008 / +0.0002, 0.60 +0.0010 / +0.0002; its planner still caps the cover at what fits the time left). Every other
cell is the 0.727's, byte for byte.

    PYTHONPATH=src:kaggle/nlm python kaggle/nlm/build_lv727.py
"""
import hashlib
import json
from pathlib import Path

from build_l681 import text
from build_lv724 import patch_stage
from build_ntl40 import meta, write

HERE = Path(__file__).resolve().parent
UPSTREAM, UPSTREAM_SHA = HERE / "upstream_lightning_727.ipynb", "e059eb07d1b5eadc"
META = HERE / "upstream_lightning_727.meta.json"
URL = "https://www.kaggle.com/code/lightningv08/0-727-qwen3-8-27b-pb115-hybrid-sibling-odds"
STAGE_CELL = "%%writefile /kaggle/working/prefix_variant_stage.py\n"
COVER = "'--max-cover', '0.40'"


def fork(nb, name, clean, skip, cover=0.40):
    cells = [dict(c) for c in nb["cells"]]
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and c["source"].startswith(STAGE_CELL)]
    assert len(hits) == 1, hits
    i = hits[0]
    cells[i] = dict(cells[i], source=STAGE_CELL + patch_stage(cells[i]["source"][len(STAGE_CELL):], clean, skip))
    if cover != 0.40:
        hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and COVER in c["source"]]
        assert len(hits) == 1 and cells[hits[0]]["source"].count(COVER) == 1, hits
        cells[hits[0]] = dict(cells[hits[0]], source=cells[hits[0]]["source"].replace(COVER, f"'--max-cover', '{cover:.2f}'"))
    what = " and ".join(w for w, on in (("PB-115 fitted without the corrupted GLM-5.3 train rows", clean),
                                        ("corrupted test texts left at the stack's call", skip),
                                        (f"the GLM stage's cover cap at {cover:.0%} (was 40%)", cover != 0.40)) if on)
    head = {"cell_type": "markdown", "metadata": {}, "source":
            f"# {name}\n\nlightningv08's public [0.727 | Qwen3.8-27B + PB115 Hybrid + Sibling Odds]({URL}) with {what} "
            "(exp073 / exp079); everything else unchanged. Private."}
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


def build(name, clean, skip, cover=0.40):
    m = meta(name, json.loads(META.read_text(encoding="utf-8")), True)
    write(name, fork(load(), name, clean, skip, cover), m)


if __name__ == "__main__":
    build("ntl-lv727cs", True, True)
    build("ntl-lv727cs-c50", True, True, 0.50)
