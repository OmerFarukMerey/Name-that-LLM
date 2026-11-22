"""Publication page for ntl-f716-p160c03-fr (build_f716.py): estopadilla's public 0.716 with our 160-token refit of his
prefix member at C 0.3 (exp068) and the Fable return in lumibee's post-processing; or, with --variant
ntl-f716-p160c03-fr-t, the same plus our refit of the stage's time planner (exp070). Our header, a note before each of
our cells, the 0.716's own section texts and credits, the scored code cells byte for byte. Published only if the LB
score beats the Code tab's top (user, 2026-11-19).

    python kaggle/nlm/publish_f716c.py <score> <scored.ipynb> [--variant V] [--lb 130=0.71x,...] [--title "..."]

Writes kaggle/nlm/publish/<variant>/ (notebook + kernel-metadata.json, public) for kaggle/tools/quick_save.py.
"""
import json
import sys
from pathlib import Path

from build_f716 import FR, URL
from build_l681 import text
from build_ntl40 import P716, P716_KERNEL
from publish_f716 import ALEX701, MZISHRAN, NUM, PREFIX_AB, WHAT
from publish_lv704 import ESTO_TRAIN
from publish_prefix import AREEB

HERE = Path(__file__).resolve().parent
VARIANT = "ntl-f716-p160c03-fr"
PLANNED = "ntl-f716-p160c03-fr-t"
DENNIS = "https://www.kaggle.com/code/dennis6886/glm-user-prefix-guarded-fable-return"
NUM = dict(NUM, **{VARIANT: 134, PLANNED: None})   # PLANNED: its submission number once submitted
WHAT = dict(WHAT, **{VARIANT: "the 0.716 + our 160-token member refit at C 0.3 + Fable return",
                     PLANNED: "the 0.716 + our C 0.3 member + Fable return + our refit of the stage's time planner"})
PLAN_MD = """## Why the stage can score more texts

The 0.716 scores only the top of the test by GLM mass, as many texts as its time model says fit before 8.8 h (at most
30 %), and never adds texts later. Its model (`V1_COST`, kept from the 0.689) charges a fixed 1,350 s for Flash and
1,820 s for GLM-5.3, plus 0.0113 / 0.0199 s per token row. Two measurements under this notebook's settings (the
user-turn prefix, segments read from the inputs, no prefetch) say the fixed parts are far smaller:

| run | rows | Flash (estimate) | GLM-5.3 (estimate) |
|---|---:|---:|---:|
| estopadilla's rehearsal (360 texts, from his notes above) | ~55k | 908 s (1,952) | 2,057 s (2,878) |
| our run of all 2,699 train texts under his prefix | 474,046 | 6,264 s (6,711) | 10,915 s (11,247) |

The rehearsal ran both passes in less time than the model's fixed parts alone. A line through both points gives
Flash 199 s + 0.0128 s/row and GLM-5.3 884 s + 0.0212 s/row; at the stage's sizes the 0.716's model is 10 to 18 %
above it in total, so it plans fewer texts than fit and the rest of its time goes unused.

This notebook plans with that line, +15 % on the fixed parts and +25 % per row, and adds one rule: after Flash,
GLM-5.3 plans with its estimate multiplied by Flash's measured / estimated time (at least 1), so a slow session sizes
GLM-5.3 for the speed it has. The 0.716's shrink-on-overrun pipeline stays as the safety net.

We simulated the planner and the shrink on 4,000 texts of train lengths, for sessions 0.8 to 1.6 times our measured
speed, and read the cover through an out-of-fold curve (the gain saturates near 20 % cover):

| time left for the stage | 0.716's cover (x0.8-1.3) | ours (x0.8-1.15 / x1.3) | ours at x1.45 vs the 0.716's |
|---|---:|---:|---:|
| 1.6 h | 9.7 % | 14.5 / 13.9 % | 10.7 vs 9.7 % |
| 1.8 h | 13.2 % | 17.1 / 16.4 % | 12.9 vs 13.2 % |
| 2.1 h | 18.4 % | 20.8 / 20.2 % | 16.1 vs 14.4 % |
| 2.4 h | 23.4 % | 24.5 / 23.9 % | 19.3 vs 14.7 % |
| 2.7 h | 28.6 % | 28.3 / 27.6 % | 22.4 vs 14.6 % |

Out of fold, that is +0.004 at 1.6 to 1.8 h left and +0.0015 at 2.1 h, and nothing to lose from 2.4 h. The hidden
rerun leaves no log, so we do not know how much time the stage gets there; the stack's own gates (its last expert
starts before 6.6 h) put it near 1.8 to 2.3 h. After the stage only lumibee's post-processing runs (a minute or
two), so ending the stage nearer 8.8 h keeps the 9 h limit clear.
"""


def build(score, scored, lb=None, title=None, variant=VARIANT):
    planned = variant == PLANNED
    assert variant in (VARIANT, PLANNED), variant
    nb = json.loads(Path(scored).read_text(encoding="utf-8"))
    built = json.loads((HERE / variant / f"{variant}.ipynb").read_text(encoding="utf-8"))
    codes = [text(c) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes == [text(c) for c in built["cells"] if c["cell_type"] == "code"], "scored code differs from the build"
    head_i = next(i for i, c in enumerate(built["cells"]) if text(c).startswith("# ours: our 160-token refit"))
    head_cell = text(built["cells"][head_i])
    assert '"max_text_tokens": 160' in head_cell and '"W": 1.5' in head_cell and '"C": 0.3' in head_cell
    assert any(FR[1] in c for c in codes)
    plan_i = [i for i, c in enumerate(built["cells"]) if text(c).startswith("# ours (exp070)")]
    assert len(plan_i) == (1 if planned else 0) and (not planned or plan_i[0] == head_i + 1)
    title = title or (f"{score} | GLM Stage Planner Refit + Prefix Member" if planned
                      else f"{score} | Prefix GLM Member Refit + Fable Return")
    assert 5 <= len(title) <= 50, (title, len(title))
    rows = [f"| alexchilton's [0.701]({ALEX701}) (lumibee's Kiro v44, the 0.716's base) | 0.701 |",
            f"| estopadilla's [0.716]({URL}): + the robust stage, the user-turn prefix, its 160-token member | "
            "0.716, 0.715 |",
            f"| dennis6886's [guarded Fable return]({DENNIS}) on the 0.716 | 0.719 |"]
    for k, v in sorted((lb or {}).items()):
        name = next((n for n, i in NUM.items() if i == k), None)
        if name and name != variant:
            rows.append(f"| ours: {WHAT[name]} | {v} |")
    rows.append(f"| **this notebook**: {WHAT[variant]} | **{score}** |")
    table = "\n".join(rows)
    head = f"""# {title}

**Public LB {score}** · estopadilla's [0.716 | Robust GLM-5.3 Likelihood + User Prefix]({URL}) with its GLM member
refitted, less regularised, on our own run of the train passages, and its GLM → Fable moves kept · T4 ×2 · internet
off · every input is public

**In short.** estopadilla's 0.716 reads each passage under GLM-5.3-Flash and GLM-5.3 as the answer to a request like
the one that produced it:

```
{P716['prefix'].replace('{user}', P716['user_template'])}
```

and turns 54 likelihood statistics of the first 160 tokens into an 18-class member (multinomial logistic
regression, C = 0.05), blended into the stack on the most GLM-like passages. This notebook changes {"three" if planned
 else "two"} small things and nothing else:

1. **The member**: refitted on our own run of all 2,699 train passages under his exact prefix and binary, at
   **C = 0.3**. Same 160-token cut, same features, prefix and blend weight, so the stage scores exactly as many
   passages in the same time as the 0.716.
2. **GLM → Fable moves are kept** after the stage (as in Areeb Ali's rule and dennis6886's 0.719).
{"3. **The stage plans with a measured time model**, so in the same hours it scores more passages (see below)." + chr(10)
 if planned else ""}
Every other code cell and every input is the 0.716's (version 5, whose code equals the scored version 3), apart from
one input the 0.716 lists as a deleted notebook, which can no longer be attached (dhananjayk2609's copy of the 0.716
without it scored 0.717).

## Why C = 0.3

Out of fold (5 folds grouped by prompt) on a stand-in ensemble of our own members, the member alone is flat across C
(balanced accuracy 0.208 at C 0.05, 0.209 at 0.3), but **after the stage** the less regularised member is better at
every cover the stage can reach:

| cover (top by GLM mass) | 13% | 18% | 24% | 30% |
|---|---:|---:|---:|---:|
| C 0.2 vs 0.05 | +0.0015 | +0.0026 | +0.0030 | +0.0030 |
| **C 0.3 vs 0.05** | **+0.0019** | **+0.0030** | **+0.0030** | **+0.0030** |
| C 0.5 vs 0.05 | +0.0026 | +0.0033 | +0.0033 | +0.0033 |
| C 1 vs 0.05 | +0.0022 | +0.0026 | +0.0026 | +0.0026 |

(1.5x blend, GLM → Fable moves kept, paired bootstrap by prompt for C 0.3 at 18 to 30%: [+0.0000, +0.0059].) It is not only a sharper member
in disguise: with each member at its own best blend weight, C 0.3 still leads by +0.0019 (18%) and +0.0030 (30%). Our
reading: the member only has to rank the 18 classes on passages the stack already finds GLM-like; a stiffer member flattens exactly
the differences between near neighbours that it is there to resolve. We kept the cut at 160 tokens on purpose: a
320-token member is better on its own (0.239 vs 0.208) but costs about a fifth more GLM positions per passage, and
the 0.716's planner fits the stage into the time left, so it only pays if the stage has about 2.3 h or more.

Our refit agrees with his published member on 70% of train argmaxes (78% at his C), and the test features come from
the same pipeline and binary ([`{P716_KERNEL}`]({PREFIX_AB})) as both train runs.

## Keeping GLM → Fable moves

lumibee's post-processing (the last code cell) refits a sibling residual on the stack's log-probs from *before* the
GLM stage and lets its answer replace the stage's on every passage the stage did not label GLM-5.3 or GLM-5.3-Flash.
When the stage moves a passage the stack called GLM to claude-fable-5, the model the stacks most often confuse with
the GLM pair, the residual overwrites that move with an answer that never saw the likelihoods. Areeb Ali
([his 0.716]({AREEB}), with margin thresholds), [mzishran]({MZISHRAN}) and [dennis6886]({DENNIS}) keep such moves;
this notebook keeps all of them (a few lines in the last cell, marked `# ours`, which also print how many it kept).
Out of fold: +0.0011 to +0.0015 at every cover.

Together, out of fold against the 0.716's own setting: +0.0030 (13% cover), +0.0045 (18 to 30%).
{chr(10) + PLAN_MD + chr(10) + "All three, out of fold against the 0.716's setting with its planner: +0.007 at 1.6 to 1.8 h left, +0.004 "
 "from 2.1 h on (mean over sessions 0.8 to 1.45x)." + chr(10) if planned else ""}
## Leaderboard A/B

| Notebook | Public LB |
|---|---:|
{table}

One public score of the same code with this stage moves by up to ±0.006, so treat single steps with care.

## Credits

* **José Padilla (estopadilla)**: the [0.716]({URL}) this notebook runs: the robust likelihood stage, the user-turn
  prefix measured and its member, `ntl-segrun`, the features and the [head recipe]({ESTO_TRAIN}). His text follows in
  the next cell.
* **prvsiyan**: the idea of reading each passage after a prompt-shaped user turn.
* **lumibee, alexchilton, feiyu26, lightningv08, lbjyang, ozertuu, CHEN Han, nuridudak, Nishant Dahal,
  dhruvtibarewal, Lucas Boesen** and everyone credited in the cells below, for the stack the stage runs on.
* **Areeb Ali (areebbb)**, **mzishran** and **dennis6886**: keeping the stage's GLM → Fable moves.
* **jamesliebel**: the public GLM-5.3 / GLM-5.3-Flash GGUF segment mirrors; **Z.ai** for the open GLM-5.3 weights;
  llama.cpp / ggml (MIT).
* Each input keeps its own licence. **Built with Llama.** Llama 3.1 is licensed under the
  [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/) (Copyright © Meta Platforms, Inc.) and its
  [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).

## Running it

Attach the inputs below, choose **GPU T4 ×2** and Internet **off**, then *Save Version → Save & Run All* and submit
that version. The three visible test rows only run a fast format preview and the input checks; Kaggle's rerun on the
hidden rows runs everything (about 8.8 hours).

**From the next cell on, the text is estopadilla's (and, after it, alexchilton's), unchanged; "we" and "our" there
mean those authors.**
"""
    head_md = ("## Our member (160 tokens, C 0.3)\n\nThe next cell is ours: it writes our refit of estopadilla's prefix "
               "member over the payload's `ll_model.json`, before his stage reads it.\n")
    cells = list(built["cells"])
    assert text(cells[0]).startswith(f"# {variant}")
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    plan_md = ("## Our time model\n\nThe next cell is ours: it sets `V1_COST` to the refitted time model and edits one "
               "line of the payload's `v1_stage.py`, so GLM-5.3 plans at Flash's measured rate.\n")
    tail = cells[head_i:head_i + 1] + ([md(plan_md)] + cells[head_i + 1:] if planned else cells[head_i + 1:])
    out = [md(head)] + cells[1:head_i] + [md(head_md)] + tail
    nb_out = dict(nb, cells=out)
    assert [text(c) for c in nb_out["cells"] if c["cell_type"] == "code"] == codes
    meta = json.loads((HERE / variant / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update(title=title, is_private=False)
    dest = HERE / "publish" / variant
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{VARIANT}.ipynb").write_text(json.dumps(nb_out, indent=1, ensure_ascii=False), encoding="utf-8")
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"publish/{variant}: title {title!r}, {len(out)} cells, head {len(head)} chars, "
          f"{len(meta['dataset_sources'])} datasets")


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {}
    for flag in ("--title", "--lb", "--variant"):
        if flag in args:
            i = args.index(flag); opts[flag] = args[i + 1]; del args[i:i + 2]
    lb = {int(k): v for k, v in (p.split("=") for p in opts["--lb"].split(","))} if "--lb" in opts else None
    build(args[0], args[1], lb, opts.get("--title"), opts.get("--variant", VARIANT))
