"""Forks of the Code-tab top on 11-27, mathleteutd's "Name That LLM | GLM Queue Ramp from Alpha 0.50" (lightningv08's 0.727
pipeline with dennis6886's queue calibration: hybrid alpha 0.50 on the first 30% of the GLM likelihood queue, +0.10 ramped
in over queue positions 30-40%; GSQ 3.25%), with the V1 stage's --max-cover raised from 0.40. The ramp's clip keeps the
+0.10 past 40%, so the extra cover runs at alpha 0.60. Why cover: exp081 (0.50 vs 0.40, +0.0008 / +0.0002 over 4 splits),
the board pair #139 / #140 (+0.001) and exp083 (this pipeline replayed). The stage's planner still caps the cover at what
fits before its deadline. No corruption fix (#139 / #140). Every other cell is the upstream's, byte for byte.

    PYTHONPATH=src:kaggle/nlm python kaggle/nlm/build_qr730.py
"""
import hashlib
import json
from pathlib import Path

from build_l681 import text
from build_ntl40 import meta, write

HERE = Path(__file__).resolve().parent
UPSTREAM, UPSTREAM_SHA = HERE / "upstream_mathleteutd_qramp.ipynb", "9f87e0a9461d7329"
META = HERE / "upstream_mathleteutd_qramp.meta.json"
URL = "https://www.kaggle.com/code/mathleteutd/name-that-llm-glm-queue-ramp-from-alpha-0-50"
COVER = "'--max-cover', '0.40'"


def fork(nb, name, cover):
    cells = [dict(c) for c in nb["cells"]]
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and COVER in c["source"]]
    assert len(hits) == 1 and cells[hits[0]]["source"].count(COVER) == 1, hits
    cells[hits[0]] = dict(cells[hits[0]], source=cells[hits[0]]["source"].replace(COVER, f"'--max-cover', '{cover:.2f}'"))
    head = {"cell_type": "markdown", "metadata": {}, "source":
            f"# {name}\n\nmathleteutd's public [GLM Queue Ramp from Alpha 0.50]({URL}) with the GLM stage's cover cap at "
            f"{cover:.0%} (was 40%; exp081 / exp083); everything else unchanged. Private."}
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


def build(name, cover):
    m = meta(name, json.loads(META.read_text(encoding="utf-8")), True)
    write(name, fork(load(), name, cover), m)


if __name__ == "__main__":
    build("ntl-qr-c50", 0.50)
