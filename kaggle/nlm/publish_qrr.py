"""Publication page for a scored build_qrr.py fork of mathleteutd's "GLM Queue Ramp from Alpha 0.50" (ntl-qrr20c25): the
top of the GLM queue read a second time after a request Qwen3-8B reconstructs from each passage, and a head on both
readings. Our header, notes before the two changed cells, the upstream's own cells (its text and credits included) and
the scored code cells byte for byte. Published only if the fork's LB score beats the Code tab's top (user, 2026-11-19).
The notebook reads its train features from omerfarukmerey/ntl-rr-train, which has to be public before the page is.

    python kaggle/nlm/publish_qrr.py <variant> <score> <scored.ipynb> [--title "..."] [--lb "top=0.730"]

Writes kaggle/nlm/publish/<variant>/ (notebook + kernel-metadata.json: same kernel, public, new title) for
kaggle/tools/quick_save.py; the scored version keeps its score.
"""
import json
import sys
from pathlib import Path

from build_l681 import text
from build_qr730 import URL
from publish_qr730 import DENNIS, ESTO, LV727, MATH_V12, OURS_706, PB115_DS, SIB, V66

HERE = Path(__file__).resolve().parent
K = "https://www.kaggle.com"
RR_DS = f"{K}/datasets/omerfarukmerey/ntl-rr-train"
STAGE = "%%writefile /kaggle/working/prefix_variant_stage.py\n"
SETUP = "# ---- ours (exp090)"


def head_md(score, title, lb):
    top = lb.get("top", "0.730")
    return f"""# {title}

**Public LB {score}** · mathleteutd's [GLM Queue Ramp from Alpha 0.50]({URL}) ({top}) with **one new step in the GLM
stage: the passages at the top of its queue are read a second time, after the request they most likely answered** · T4 ×2 ·
internet off · every input is public

## In short

The pipeline ranks the 18 models with an ensemble of readers, then runs a **GLM likelihood stage**: GLM-5.3-Flash and
GLM-5.3 read the passages that look most GLM-like, lumibee's PB-115 head turns their token log-probs into an update, and
ranjeet258's sibling odds use it to settle close calls. Each passage is read after the same generic user turn: *"Write a
single paragraph of about N words, with no title or headings."* (estopadilla's prefix).

But every passage was written to answer a **specific request**. The model that wrote it gave it high probability *given
that request*. Read after a generic turn, part of the passage's surprise is only the missing topic, the same for every
author. So this notebook adds one step:

1. **Reconstruct the request.** Qwen3-8B (already attached to the base notebook) reads each passage at the top of the
   queue and writes one line: the request it most likely answered (greedy, thinking off, ≤ 48 new tokens).
2. **Read again with it.** GLM-5.3-Flash and GLM-5.3 read those passages a second time with the user turn
   *"<request> Write a single paragraph of about N words, with no title or headings."* These rows ride in the same
   passes as the normal rows, so each model still loads once.
3. **Use both readings.** Passages read both ways get a head on **230 columns**: PB-115's 115 under the generic turn plus
   the same 115 under the request (same recipe: 55% LR + 45% 3-seed LightGBM). It's fitted on lumibee's public train
   features plus our own train run under the request prefix ([ntl-rr-train]({RR_DS})), and its sharpness is matched to
   PB-115 on those rows. Every other passage keeps PB-115 exactly as before.

## Time, and what happens when it does not fit

The second reading costs a Qwen3-8B pass plus a second Flash and GLM-5.3 read of each passage, so it only covers the
**top of the queue** (the passages with the most GLM mass). The stage's own cost model plans it: reread up to the top
**20%** of the test while the normal cover stays at least **25%**, then grow the normal cover to 40% as time allows.
The upstream planner and its 8.8-hour deadline are unchanged. If there isn't time for at least 50 rereads, if the request
pass fails, if the runner drops the rereads to make the deadline, or if a train file is missing or changed (sha256
pinned), the stage falls back to the upstream path.

## Evidence

Replays of the whole stage and post-processing, out of fold (prompt-grouped folds, our stack predictions), the queue
ramp's settings. **Cross-run** means the heads are fitted on one GLM run and scored on another, as the notebook uses them:
fitted on lumibee's train run + our first request run, scored on our own run + a second request run with every passage
in a new batch (new decode neighbours), and the reverse.

| check | vs the queue ramp (cover 40%, no reread) |
|---|---:|
| reread the top 20%, same run, 4 fold splits | +0.0058 (4 of 4) |
| reread the top 20%, cross-run, forward / reverse | **+0.0060 / +0.0063** (4 of 4 each) |
| the same with the normal cover at 25% | +0.0050 / +0.0052 (4 of 4 each) |
| test-like draws (1–3 passages per prompt), cross-run | +0.005 to +0.007 (better in 69–82% of draws) |
| end to end through the patched stage (fake GLM runner serving our runs) | +0.0063 over 5 folds |
| on Kaggle's GPU image: requests vs our train-time requests | 46 of 48 identical |
| on Kaggle's GPU image: rereads vs our train run, per token | as close as the normal rows |

What did **not** work: giving the request to only one of the two GLM models (−0.004), using the reread *instead of* the
normal reading (+0.0026, less than half), cutting rereads shorter to cover more passages (no better at equal time), and
adding another Flash view on top (no gain). The gain comes from **both** models reading the request, as **extra** columns.

Identical code moves about 0.001–0.003 between runs on this line, and so far stage changes have reached the board at about
half their replay size.

## Leaderboard

| notebook | public LB |
|---|---:|
| mathleteutd's [GLM Queue Ramp from Alpha 0.50]({URL}) (this notebook's base) | {top} |
| our fork with the cover cap at 50% | 0.729 |
| **this notebook** (+ request-aware reread of the top of the queue) | **{score}** |

## Credits

* **mathleteutd**: [the queue ramp notebook]({URL}) this one runs, [V12]({MATH_V12}) and the three-way share steps.
  **dennis6886**: the queue calibration and the [guarded Fable return]({DENNIS}).
* **lightningv08 (Vladislav Lavrentev)**: the [0.727]({LV727}) pipeline, the Qwen3.8-27B GSQ3 reader and its artifacts.
* **lumibee**: the PB-115 features, head and hybrid calibration ([v66]({V66}), [features]({PB115_DS})).
  **goodpjw** measured the GLM timings that the planner uses.
* **RanJeet Gupta (ranjeet258)**: [Sibling Odds]({SIB}). **Areeb Ali (areebbb)**: the guarded-Fable implementation.
* **José Padilla (estopadilla)**: the [GLM likelihood stage]({ESTO}), `ntl-segrun`, the user-turn prefix and the likelihood
  head training. **prvsiyan**: the prompt-shaped user turn. **jamesliebel**: the GLM-5.3 / GLM-5.3-Flash GGUF segment mirrors.
  **Z.ai** for the open GLM-5.3 weights; **Qwen team** for Qwen3-8B (Apache 2.0); llama.cpp / ggml (MIT).
* Everyone credited in the credits section at the end. Each input keeps its own licence. **Built with Llama.** Llama 3.1 is
  licensed under the [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/) (Copyright © Meta Platforms,
  Inc.) and its [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).
* Ours: the request-aware reread (request pass, merged rows, the 230-column head, the planner change, the replays) and
  the request train runs ([ntl-rr-train]({RR_DS})); we published the [0.706]({OURS_706}) earlier on this line.

## Running it

Attach the inputs below (including [ntl-rr-train]({RR_DS})), choose **GPU T4 ×2** and Internet **off**, then *Save
Version → Save & Run All* and submit that version. The three visible test rows only write a format preview. Kaggle's
rerun on the hidden rows runs everything (about 8.8 hours). The stage writes what it did into
`/kaggle/working/v1/report.json`: `rr` (`applied`, `off` or why it fell back), the number of rereads, the cover.

**From the next cell on, the text is mathleteutd's, lightningv08's and the earlier authors' (except our two notes). "I",
"we" and "our" there mean them.**
"""


NOTE_SETUP = ("**New cell (ours):** finds our train features for the reread head ([ntl-rr-train]"
              f"({RR_DS}), checked by sha256), patches the runner so a row can carry its own request in the user turn "
              "(inert unless the stage asks for it), writes the Qwen3-8B request script, and passes the settings "
              "(reread at most 20% of the test, normal cover at least 25%) to the stage. Missing pieces switch the "
              "reread off.")
NOTE_STAGE = ("**Changed (ours):** this stage cell gets the reread: the planner reserves time for it, the Qwen3-8B "
              "request pass, the reread rows after the normal rows in the same Flash and GLM-5.3 passes, and the "
              "230-column head on the passages read both ways. Search for `exp090` to see each change; every other "
              "line is the upstream's.")


def build(variant, score, scored, title=None, lb=None):
    nb = json.loads(Path(scored).read_text(encoding="utf-8"))
    built = json.loads((HERE / variant / f"{variant}.ipynb").read_text(encoding="utf-8"))
    codes = [text(c) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes == [text(c) for c in built["cells"] if c["cell_type"] == "code"], "scored code differs from the build"
    title = title or f"{score} | Queue Ramp + Request-Aware GLM Reread"
    assert 5 <= len(title) <= 50, (title, len(title))
    cells = list(built["cells"])
    assert text(cells[0]).startswith(f"# {variant}")
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    out, used = [md(head_md(score, title, lb or {}))], []
    for c in cells[1:]:
        if c["cell_type"] == "code" and text(c).startswith(SETUP):
            out.append(md(NOTE_SETUP))
            used.append("setup")
        if c["cell_type"] == "code" and text(c).startswith(STAGE):
            out.append(md(NOTE_STAGE))
            used.append("stage")
        out.append(c)
    assert sorted(used) == ["setup", "stage"], used
    nb_out = dict(nb, cells=out)
    assert [text(c) for c in nb_out["cells"] if c["cell_type"] == "code"] == codes
    size = len(json.dumps(nb_out, ensure_ascii=False).encode())
    assert size < 1_000_000, size
    meta = json.loads((HERE / variant / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert "omerfarukmerey/ntl-rr-train" in meta["dataset_sources"]
    meta.update(title=title, is_private=False)
    dest = HERE / "publish" / variant
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{variant}.ipynb").write_text(json.dumps(nb_out, indent=1, ensure_ascii=False), encoding="utf-8")
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"publish/{variant}: {meta['id']}, title {title!r}, {len(out)} cells, {size} bytes, "
          f"{len(meta['dataset_sources'])} datasets; make omerfarukmerey/ntl-rr-train public first")


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {}
    for flag in ("--title", "--lb"):
        if flag in args:
            i = args.index(flag)
            opts[flag] = args[i + 1]
            del args[i:i + 2]
    lb = dict(p.split("=") for p in opts["--lb"].split(",")) if "--lb" in opts else None
    build(args[0], args[1], args[2], opts.get("--title"), lb)
