"""Publication page for a scored build_qr730.py fork of mathleteutd's "GLM Queue Ramp from Alpha 0.50" (ntl-qr-c50): the
GLM likelihood stage's cover cap at 50% instead of 40%. Our header, a note before the changed cell, the upstream's own cells
(its text and credits included) and the scored code cells byte for byte. Published only if the fork's LB score beats the
Code tab's top (user, 2026-11-19).

    python kaggle/nlm/publish_qr730.py <variant> <score> <scored.ipynb> [--title "..."] [--lb "top=0.730,qr=0.730"]

Writes kaggle/nlm/publish/<variant>/ (notebook + kernel-metadata.json: same kernel, public, new title) for
kaggle/tools/quick_save.py; the scored version keeps its score.
"""
import json
import sys
from pathlib import Path

from build_l681 import text
from build_qr730 import COVER, URL

HERE = Path(__file__).resolve().parent
K = "https://www.kaggle.com"
LV727 = f"{K}/code/lightningv08/0-727-qwen3-8-27b-pb115-hybrid-sibling-odds"
MATH_V12 = f"{K}/code/mathleteutd/name-that-llm-pb115-coverage-sibling-odds?scriptVersionId=373953199"
MATH_A50 = f"{K}/code/mathleteutd/name-that-llm-pb115-stronger-glm-marginal-odds"
V66 = f"{K}/code/lumibee/ntl-kiro-v66-pb115-hybrid-apex?scriptVersionId=373265187"
PB115_DS = f"{K}/datasets/lumibee/ntl-prefixb-full-115"
SIB = f"{K}/code/ranjeet258/name-that-llm-sibling-odds?scriptVersionId=372780350"
ESTO = f"{K}/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix"
DENNIS = f"{K}/code/dennis6886/glm-user-prefix-guarded-fable-return"
OURS_706 = f"{K}/code/omerfarukmerey/0-706-glm-fable-routing-256-token-likelihood"


def head_md(score, title, lb):
    rows = [f"| mathleteutd's [V12]({MATH_V12}): PB-115 hybrid, cover cap 30% → 40%, sibling odds | 0.725 |",
            f"| lightningv08's [0.727]({LV727}): V12 + Qwen3.8-27B GSQ reader, three-way share 0.40 | {lb.get('lv727', '0.726')} |",
            f"| mathleteutd's [three-way share 0.50]({MATH_A50}) | 0.728 |",
            f"| mathleteutd's [GLM Queue Ramp from Alpha 0.50]({URL}) (this notebook's base, cover cap 40%) | {lb.get('qr', lb.get('top', '0.730'))} |",
            "| our 0.727 fork with a different change, cover cap 40% → 50% | 0.720 → **0.721** |",
            f"| **this notebook** (the queue ramp with the cover cap at 50%) | **{score}** |"]
    table = "\n".join(rows)
    return f"""# {title}

**Public LB {score}** · mathleteutd's [GLM Queue Ramp from Alpha 0.50]({URL}) with **one change: the GLM stage's cover cap
at 50% (was 40%)** · T4 ×2 · internet off · every input is public

## In short

The pipeline ranks the 18 models with an ensemble of readers, then runs a **GLM likelihood stage**: GLM-5.3-Flash and
GLM-5.3 read the test passages that look most GLM-like, and lumibee's PB-115 head turns their token log-probs into an
update. Finally, ranjeet258's **sibling odds** use that update to settle close calls inside the Claude, GPT and Gemini families.

The stage can only read so many passages in the time limit, so it works down a queue sorted by the stack's GLM mass and
stops at a **cover cap**, the share of the test it may read. The cap has been raised once on this line (30% → 40% in
mathleteutd's V12), and that step helped. This notebook raises it to 50%.

## Why more cover helps

* With sibling odds, the stage's log-probs do more than confirm or reject GLM. They also break ties between siblings, so
  every extra passage read is one more chance to fix a Claude / GPT / Gemini mix-up.
* The cap is only an upper bound. The stage's planner estimates the time each passage costs and reads no more than fit
  before its 8.8-hour deadline (`n = min(what fits, cap × N)`), then shrinks the queue if a model runs slow. A higher
  cap cannot overrun the time limit. It only lets the stage use time that would otherwise sit idle.
* dennis6886's queue ramp raises the three-way GLM share by +0.10 across queue positions 30–40%, and its clip holds that
  +0.10 beyond 40%. So the extra 40–50% slice runs at share 0.60, the setting the ramp uses for the queue tail.

## Evidence

We replay the whole stage and post-processing out of fold (prompt-grouped folds, our own stack predictions): heads fitted
on lumibee's public train run and scored on our own independent GLM run of the same prefix, the way the notebook uses them.

| check | 40% → 50% |
|---|---:|
| lightningv08's 0.727, 4 fold splits | **+0.0008** (4 of 4 splits > 0) |
| the same on two older-prefix runs | +0.0002 (3 of 4) |
| this notebook's queue ramp, 4 fold splits | **+0.0008** / −0.0001 (older-prefix runs) |
| this notebook's queue ramp, test-like draws (1–3 passages per prompt) | +0.0001 to +0.0005 |
| the board: our 0.727 fork at 40% vs 50%, everything else equal | 0.720 → **0.721** |

That's a small gain, consistent in direction and never clearly negative. Identical code moves about 0.001–0.003 from run to run
on this line (each GLM-5.3 run is noisy, and the planner depends on the scoring machine's speed), so read single
steps with care.

## Leaderboard

{table}

## Credits

* **mathleteutd**: [the queue ramp notebook]({URL}) this one runs, [V12]({MATH_V12}) (the 40% cover with sibling odds) and
  the three-way share steps. **dennis6886**: the queue calibration and the [guarded Fable return]({DENNIS}).
* **lightningv08 (Vladislav Lavrentev)**: the [0.727]({LV727}) pipeline, the Qwen3.8-27B GSQ3 reader and its artifacts.
* **lumibee**: the PB-115 features, head and hybrid calibration ([v66]({V66}), [features]({PB115_DS})).
  **goodpjw** measured the GLM timings that the planner uses.
* **RanJeet Gupta (ranjeet258)**: [Sibling Odds]({SIB}). **Areeb Ali (areebbb)**: the guarded-Fable implementation.
* **José Padilla (estopadilla)**: the [GLM likelihood stage]({ESTO}), `ntl-segrun`, the user-turn prefix and the likelihood
  head training. **prvsiyan**: the prompt-shaped user turn. **jamesliebel**: the GLM-5.3 / GLM-5.3-Flash GGUF segment mirrors.
  **Z.ai** for the open GLM-5.3 weights; llama.cpp / ggml (MIT).
* Everyone credited in the credits section at the end. Each input keeps its own licence. **Built with Llama.** Llama 3.1 is
  licensed under the [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/) (Copyright © Meta Platforms,
  Inc.) and its [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).
* Ours: the cover replay and the board check, this fork (we published the [0.706]({OURS_706}) earlier on this line).

## Running it

Attach the inputs below, choose **GPU T4 ×2** and Internet **off**, then *Save Version → Save & Run All* and submit that
version. The three visible test rows only write a format preview. Kaggle's rerun on the hidden rows runs everything (about
8.8 hours). The stage writes its cover (`n_selected`, `cover`) into `/kaggle/working/v1/report.json`.

**From the next cell on, the text is mathleteutd's, lightningv08's and the earlier authors'. "I", "we" and "our" there mean them.**
"""


NOTE = ("**Changed (ours):** `--max-cover 0.50` (was 0.40) in this cell. The planner still caps the cover at what fits "
        "before the deadline.")


def build(variant, score, scored, title=None, lb=None):
    nb = json.loads(Path(scored).read_text(encoding="utf-8"))
    built = json.loads((HERE / variant / f"{variant}.ipynb").read_text(encoding="utf-8"))
    codes = [text(c) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes == [text(c) for c in built["cells"] if c["cell_type"] == "code"], "scored code differs from the build"
    assert COVER not in "".join(codes) and sum("'--max-cover', '0.50'" in s for s in codes) == 1
    title = title or f"{score} | GLM Queue Ramp + 50% GLM Cover"
    assert 5 <= len(title) <= 50, (title, len(title))
    cells = list(built["cells"])
    assert text(cells[0]).startswith(f"# {variant}")
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    out, used = [md(head_md(score, title, lb or {}))], 0
    for c in cells[1:]:
        if c["cell_type"] == "code" and "'--max-cover', '0.50'" in text(c):
            out.append(md(NOTE))
            used += 1
        out.append(c)
    assert used == 1, used
    nb_out = dict(nb, cells=out)
    assert [text(c) for c in nb_out["cells"] if c["cell_type"] == "code"] == codes
    size = len(json.dumps(nb_out, ensure_ascii=False).encode())
    assert size < 1_000_000, size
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
    for flag in ("--title", "--lb"):
        if flag in args:
            i = args.index(flag)
            opts[flag] = args[i + 1]
            del args[i:i + 2]
    lb = dict(p.split("=") for p in opts["--lb"].split(",")) if "--lb" in opts else None
    build(args[0], args[1], args[2], opts.get("--title"), lb)
