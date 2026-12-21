"""Publication page for a scored build_fg757.py fork (the 0.756 line + Flash Morphology Gate + a lower Kimi-K3 probe
weight). Our header, a note before each changed cell, the upstream's own cells (its text and credits included) and the
scored code cells byte for byte. Published only if the fork's LB score beats the Code tab's top (user, 2026-11-19).

    python kaggle/nlm/publish_fg757.py <variant> <score> <scored.ipynb> [--title "..."]

Writes kaggle/nlm/publish/<variant>/ (notebook + kernel-metadata.json: same kernel, public, new title) for
kaggle/tools/quick_save.py; the scored version keeps its score.
"""
import json
import re
import sys
from pathlib import Path

from build_fg757 import URL
from build_l681 import text

HERE = Path(__file__).resolve().parent
K = "https://www.kaggle.com"
LV756 = f"{K}/code/lightningv08/0-756-qwen3-8-27b-kimi-cross-family-atlas"
FLASH = f"{K}/code/evereschen/ntl-flash-morphology-gate"
BANANY = f"{K}/code/banany338/name-that-llm-0-754-explained-readers-glm-kimi"
KOZY = f"{K}/code/kozykappa/lb-0-757-ntl-probe-calibration-family-atlas"
WELL = f"{K}/code/wellkilo/lb-0-757-name-that-llm-kimi-0-08-atlas"
OURS_706 = f"{K}/code/omerfarukmerey/0-706-glm-fable-routing-256-token-likelihood"


def probe_of(codes):
    found = [m for s in codes for m in re.findall(r"^PROBE_WEIGHT = ([0-9.]+)$", s, re.M)]
    assert len(found) == 1, found
    return found[0]


def head_md(score, title, probe, contrast, peer):
    extra = []
    if contrast:
        extra.append("* kozykappa's cross-family review weight (one weight 0.32 for every challenger, as lightningv08's "
                     "V22); on its own this reads 0.756 on the board, so it is a neutral passenger here.")
    if peer:
        extra.append("* kozykappa's prompt-peer review: after the cross-family review, at most 8 Claude / Gemini answers "
                     "that duplicate a confident same-prompt answer move to their unclaimed sibling.")
    extra = ("\n\n**Also in this version**\n\n" + "\n".join(extra)) if extra else ""
    return f"""# {title}

**Public LB {score}** · lightningv08's 0.756 pipeline with the **two public changes that each scored 0.757, combined for
the first time**: evereschen's **Flash Morphology Gate** and a **lower Kimi-K3 probe weight ({probe})** · T4 ×2 ·
internet off · every input is public

## In short

On lightningv08's [0.756]({LV756}) line, two different one-step changes each moved the public score to 0.757:

| change | where it acts | public LB |
|---|---|---:|
| lightningv08's [0.756]({LV756}), unchanged (V22, V26 and three independent copies) | – | 0.756 |
| + evereschen's [Flash Morphology Gate]({FLASH}) (maratsaratov's [V11]({URL}) and about ten identical copies) | Gemini 3.7 Flash vs 3.8 Flash duplicates within a prompt | 0.757 |
| + Kimi-K3 probe weight 0.10 → 0.07 (banany338's [V32]({BANANY})) | the Kimi vote and the paired ATLAS margin | 0.757 |
| + Kimi-K3 probe weight 0.10 → 0.08 (kozykappa's [V45]({KOZY}), wellkilo's [V1]({WELL})) | same | 0.757 |
| **this notebook: both** | both | **{score}** |

The two changes act on different rows. The gate only revisits a pair of same-prompt answers that both say Gemini 3.7
Flash or both say 3.8 Flash. The probe weight changes how strongly the layer-69 Kimi-K3 probe pushes Kimi decisions
and the ATLAS pair margins. So their fixes should add up, and on the board they did.{extra}

## Why we trusted the combination

* **This line scores deterministically.** Identical code gives identical public scores here: the 0.756 code read 0.756
  five times (lightningv08 V22, his V26 as bigbag1983's fork and ozertuu's V48, areebbb's V55, ztyz11's copy), and the
  gate read 0.757 in about ten copies and in three knob variants. A one-step change of 0.001 is about one public row, not noise.
* **The probe weight moved the score twice, from two authors, at 0.07 and 0.08.** The settings around it are tuned. In
  banany338's history, ATLAS weight 0.48, `n_exact` 7, family window 0.30, `CLM_W` 0.50 and `GLM_ALPHA` 0.50 all
  scored lower, and ztyz11's sibling odds 0.45 scored 0.755. The probe weight is the one knob that has moved up so far.
* **The rows don't overlap.** The gate needs Gemini Flash duplicates whose answer still equals the base ranking. The
  probe touches Kimi votes and ATLAS margins upstream of it.

## Changes, exactly

* `kimi_plan.py`: `PROBE_WEIGHT = {probe}` (was 0.10).
* One cell after the cross-family review: evereschen's Flash Morphology Gate, byte for byte as in maratsaratov's V11.
* The last cell's proof label names this variant.
* Everything else is lightningv08's 0.756 (version 26) byte for byte.

## Credits

* **Vladislav Lavrentev (lightningv08)**: the [0.756 pipeline]({LV756}) and its artifacts, and the long lineage behind it.
* **evereschen**: the [Flash Morphology Gate]({FLASH}) and its fixed pair models (pair data from c0nn1e, davidpiln,
  alperen5252525 and lxdlxlxd; Open Pool by crtproduction, CC BY-SA 4.0). **maratsaratov**: the [gate on the 0.756 line]({URL}).
* **banany338** ([probe 0.07]({BANANY})), **Kydyrbek Kozykorpesh (kozykappa)** ([probe 0.08, peer review]({KOZY})) and
  **wellkilo** ([probe 0.08]({WELL}), cross-family ATLAS): the probe weight reads and much of this line.
* Everyone credited in lightningv08's credits below: paysis, nischaydnk and tbn12321 (27B NF4 e162), Kirill Tymchishin,
  CHEN Han, Saner Turhaner, Harshita Kumari (ATLAS), dennis6886, estopadilla, lumibee, siddhantrajhans, andy2709 (Kimi-K3
  INT3) and more. Each input keeps its own licence. **Built with Llama.** Llama 3.1 is licensed under the
  [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/) (Copyright © Meta Platforms, Inc.) and its
  [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).
* Ours: finding the scored version of each 0.757 (Best Score Vn), diffing them cell by cell, the combination and the board
  check (we published the [0.706]({OURS_706}) earlier in this competition).

## Running it

Attach the inputs below, choose **GPU T4 ×2** and Internet **off**, then *Save Version → Save & Run All* and submit that
version. The three visible test rows only write a format preview. Kaggle's rerun on the hidden rows runs everything
(close to the 9-hour limit).

**From the next cell on, the text is maratsaratov's, lightningv08's and the earlier authors'. "I", "we" and "our" there mean them.**
"""


NOTES = {
    "%%writefile kimi_plan.py": "**Changed (ours):** `PROBE_WEIGHT = {probe}` (was 0.10) in this cell.",
    "import numpy as np\nimport re\nfrom sklearn.feature_extraction.text import ENGLISH_STOP_WORDS":
        "**Added (evereschen's Flash Morphology Gate, as in maratsaratov's V11):** this cell.",
    "%%writefile cross_review.py": "**Changed (kozykappa's V45):** one cross-review weight 0.32 in this cell.",
    "# Revisit residual duplicates only where both prompt estimates support the peer.":
        "**Added (kozykappa's V49):** the prompt-peer review in this cell.",
    "%%writefile infer.py": "**Changed (kozykappa's V49):** this cell also saves the prompt groups for the peer review.",
}


def build(variant, score, scored, title=None):
    nb = json.loads(Path(scored).read_text(encoding="utf-8"))
    built = json.loads((HERE / variant / f"{variant}.ipynb").read_text(encoding="utf-8"))
    codes = [text(c) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes == [text(c) for c in built["cells"] if c["cell_type"] == "code"], "scored code differs from the build"
    probe = probe_of(codes)
    contrast = any(s.startswith("%%writefile cross_review.py") and re.search(r"^WEIGHT = 0.32$", s, re.M) for s in codes)
    peer = any(s.startswith("# Revisit residual duplicates") for s in codes)
    title = title or f"{score} | 0.756 + Flash Gate + Kimi Probe {probe}"
    assert 5 <= len(title) <= 50, (title, len(title))
    cells = list(built["cells"])
    assert text(cells[0]).startswith(f"# {variant}")
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    out, used = [md(head_md(score, title, probe, contrast, peer))], set()
    for c in cells[1:]:
        if c["cell_type"] == "code":
            for start, note in NOTES.items():
                if text(c).startswith(start) and (start != "%%writefile infer.py" or peer) \
                        and (start != "%%writefile cross_review.py" or contrast):
                    out.append(md(note.format(probe=probe)))
                    used.add(start)
        out.append(c)
    assert {"%%writefile kimi_plan.py"} <= used and len(used) == 2 + 2 * peer + contrast, used
    nb_out = dict(nb, cells=out)
    assert [text(c) for c in nb_out["cells"] if c["cell_type"] == "code"] == codes
    size = len(json.dumps(nb_out, ensure_ascii=False).encode())
    assert size < 1_500_000, size
    meta = json.loads((HERE / variant / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update(title=title, is_private=False)
    dest = HERE / "publish" / variant
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{variant}.ipynb").write_text(json.dumps(nb_out, indent=1, ensure_ascii=False), encoding="utf-8")
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"publish/{variant}: {meta['id']}, title {title!r}, {len(out)} cells, {size} bytes, "
          f"{len(meta['dataset_sources'])} datasets")


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {}
    if "--title" in args:
        i = args.index("--title")
        opts["title"] = args[i + 1]
        del args[i:i + 2]
    build(args[0], args[1], args[2], opts.get("title"))
