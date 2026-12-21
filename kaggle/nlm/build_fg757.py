"""Forks of the 0.757 line (2026-12-21): maratsaratov's public "0.756 line - Qwen3.8-27B + Flash Morphology Gate" (version
11, Best Score 0.757 = lightningv08's 0.756 code, version 26, + evereschen's Flash Morphology Gate) combined with the
other public 0.757 lever, a lower Kimi-K3 probe weight in kimi_plan.py (banany338 V32: 0.10 -> 0.07 on the same code =
0.757; kozykappa V45 / wellkilo V1: 0.08 with lightningv08's V22 cross review = 0.757). The two act on different rows
(Gemini 3.7 / 3.8 Flash duplicates vs Kimi votes and the paired ATLAS margin), and the board reads this line
deterministically at three decimals (the 0.756 code: lightningv08 V22, forka, ozertuu V48; the gate: ten copies at
0.757), so each lever is about one public row. Knobs:
  probe     PROBE_WEIGHT in kimi_plan.py
  contrast  kozykappa V45's cross_review.py (lightningv08's V22: one weight 0.32, no 0.20 for new Claude / GLM
            challengers; areebbb V55 and lightningv08 V22 read 0.756 with it, so neutral on its own)
  peer      kozykappa V49's prompt-peer review (unscored): infer.py also saves the Qwen and lexical prompt groups, and a
            cell after the cross review moves at most 8 Claude / Gemini duplicates to an unclaimed sibling
Every other cell is maratsaratov's version 11, byte for byte.

    PYTHONPATH=src:kaggle/nlm python kaggle/nlm/build_fg757.py
"""
import hashlib
import json
from pathlib import Path

from build_l681 import text
from build_ntl40 import meta, write

HERE = Path(__file__).resolve().parent
UP = {"fg": (HERE / "upstream_maratsaratov_fg757_v11.ipynb", "ec4a987d05660ca2"),
      "k45": (HERE / "upstream_kozykappa_757_v45.ipynb", "b670926f29fa9c7c"),
      "k49": (HERE / "upstream_kozykappa_peer_v49.ipynb", "933fbd9408e6f477")}
META = HERE / "upstream_maratsaratov_fg757_v11.meta.json"
URL = "https://www.kaggle.com/code/maratsaratov/0-756-line-qwen3-8-27b-flash-morphology-gate"
PROBE = "PROBE_WEIGHT = 0.10\n"
PROOF = "variant='support-flashgate'"


def load(key):
    path, sha = UP[key]
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:16] == sha, f"{path.name} changed"
    nb = json.loads(raw)
    for c in nb["cells"]:
        c["source"] = text(c)
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    return nb


def code(nb):
    return [c for c in nb["cells"] if c["cell_type"] == "code"]


def one(cells, starts):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and c["source"].startswith(starts)]
    assert len(hits) == 1, (starts, hits)
    return hits[0]


def swap(cells, i, old, new):
    assert cells[i]["source"].count(old) == 1, old
    cells[i] = dict(cells[i], source=cells[i]["source"].replace(old, new))


def fork(name, probe=0.10, contrast=False, peer=False):
    nb, k45, k49 = load("fg"), load("k45"), load("k49")
    cells = [dict(c) for c in nb["cells"]]
    if probe != 0.10:
        swap(cells, one(cells, "%%writefile kimi_plan.py"), PROBE, f"PROBE_WEIGHT = {probe:.2f}\n")
    if contrast:
        i, j = one(cells, "%%writefile cross_review.py"), one(k45["cells"], "%%writefile cross_review.py")
        assert cells[i]["source"] != k45["cells"][j]["source"]
        cells[i] = dict(cells[i], source=k45["cells"][j]["source"])
    if peer:
        # V49's infer.py = V45's (the base's) + the saved prompt groups; its peer cell follows the cross review.
        i, j = one(cells, "%%writefile infer.py"), one(k49["cells"], "%%writefile infer.py")
        assert cells[i]["source"] == k45["cells"][one(k45["cells"], "%%writefile infer.py")]["source"]
        cells[i] = dict(cells[i], source=k49["cells"][j]["source"])
        p = one(k49["cells"], "# Revisit residual duplicates only where both prompt estimates support the peer.")
        g = one(cells, "import numpy as np\nimport re\nfrom sklearn.feature_extraction.text import ENGLISH_STOP_WORDS")
        cells.insert(g, dict(k49["cells"][p]))
    swap(cells, one(cells, "# Audit the ID order and the artifact that Kaggle scores."), PROOF, f"variant='{name}'")
    parts = [f"Kimi-K3 probe weight {probe:.2f} (was 0.10)" if probe != 0.10 else None,
             "kozykappa V45's cross-review weight (0.32, no 0.20 challenger weight)" if contrast else None,
             "kozykappa V49's prompt-peer review (at most 8 Claude / Gemini rows)" if peer else None]
    head = {"cell_type": "markdown", "metadata": {}, "source":
            f"# {name}\n\nmaratsaratov's public [0.756 line + Flash Morphology Gate]({URL}) (version 11, 0.757) with "
            + "; ".join(p for p in parts if p) + ". Every other cell unchanged. Private."}
    out = dict(nb, cells=[head] + cells)
    n_up, n_out = len(code(nb)), len(code(out))
    assert n_out == n_up + int(peer), (n_up, n_out)
    return out


def build(name, **kw):
    m = meta(name, json.loads(META.read_text(encoding="utf-8")), True)
    write(name, fork(name, **kw), m)


if __name__ == "__main__":
    build("ntl-fg-p07", probe=0.07)
    build("ntl-fg-p08c", probe=0.08, contrast=True)
    build("ntl-fg-p08", probe=0.08)
    build("ntl-fg-p07-peer", probe=0.07, peer=True)
    build("ntl-fg-p05", probe=0.05)
