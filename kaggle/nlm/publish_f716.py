"""Publication page for a scored build_f716.py fork (ntl-f716-p320-fr, ntl-f716-p320, ntl-f716-p320cl-fr): estopadilla's
public 0.716 with
our 320-token refit of his prefix member (exp065 prefix_new320, W 1.5) and with -fr the Fable return in lumibee's
post-processing; -p320cl-fr refits it without the GLM-5.3 rows the segment runner corrupts and skips such test rows
(exp073). Our header, a note before our head cell, the 0.716's own section texts and credits, the scored code
cells byte for byte. Published only if the LB score beats the Code tab's top (user, 2026-11-19).

    python kaggle/nlm/publish_f716.py <variant> <score> <scored.ipynb> [--lb 130=0.71x,131=...] [--title "..."]

--lb: our LB reads of this round (submission number = score), added to the A/B table.
Writes kaggle/nlm/publish/<variant>/ (notebook + kernel-metadata.json, public) for kaggle/tools/quick_save.py.
"""
import json
import sys
from pathlib import Path

from build_f716 import FR, URL
from build_l681 import text
from build_ntl40 import P716, P716_KERNEL
from publish_lv704 import ESTO_TRAIN
from publish_prefix import AREEB, NUM as NUM_PREFIX, OURS706, WHAT as WHAT_PREFIX

HERE = Path(__file__).resolve().parent
K = "https://www.kaggle.com"
MZISHRAN = f"{K}/code/mzishran/name-that-llm-glm-and-claude-fable"
DENNIS = f"{K}/code/dennis6886/glm-user-prefix-guarded-fable-return"
SIBODDS = f"{K}/code/ranjeet258/name-that-llm-sibling-odds"
PREFIX_AB = f"{K}/code/{P716_KERNEL}"
ALEX701 = f"{K}/code/alexchilton/name-that-llm-0-701-all-public-what-failed"
# variant: (fable_return, default title)
VARIANTS = {"ntl-f716-p320-fr": (True, "{s} | 320-Token User-Prefix GLM + Fable Return"),
            "ntl-f716-p320": (False, "{s} | Robust GLM Stage, 320-Token Prefix Head"),
            "ntl-f716-p320cl-fr": (True, "{s} | GLM-5.3 Corrupted-Rows Fix + 320 Tokens")}
CLEAN = {"ntl-f716-p320cl-fr"}
# submission numbers (filled in from submissions/INDEX.md once submitted)
# publish_prefix.py numbered its unsubmitted 15% hedges 134/135; the real #134/#135 are these
NUM = dict({n: i for n, i in NUM_PREFIX.items() if i not in (134, 135)},
           **{"ntl-f716-p160c03-fr": 134, "ntl-f716-p320-fr": 135, "ntl-f716-p320": None, "ntl-f716-p320cl-fr": 136})
WHAT = dict(WHAT_PREFIX, **{"ntl-f716-p160c03-fr": "the 0.716 + our 160-token refit at C 0.3 + Fable return",
                            "ntl-f716-p320-fr": "the 0.716 + our 320-token prefix head + Fable return",
                            "ntl-f716-p320": "the 0.716 + our 320-token prefix head",
                            "ntl-f716-p320cl-fr": "the 0.716 + our 320-token prefix head without corrupted GLM-5.3 rows + "
                                                  "Fable return"})


CLEAN_SHORT = """
**New here: GLM-5.3's corrupted rows.** About 1% of the passages GLM-5.3 reads come back with log-probabilities far
below Flash's, mostly the first passage of an 8-passage decode batch. This happens in every GLM-5.3 run of the
segment runner we checked, estopadilla's own prefix run included, so it also happens on the hidden rerun. This
notebook fits the member without the corrupted train rows and leaves test passages with that signature at the stack's
answer (details below).
"""
CLEAN_CHANGED = """3. **A second new cell** patches one line of the payload's `v1_stage.py` (the line is asserted to occur once): a
   selected passage whose Flash − GLM-5.3 mean log-probability exceeds 1.142 nats keeps the stack's answer, and the
   stage reports how many it skipped (`skipped_corrupt`).
"""
CLEAN_SECTION = """
## GLM-5.3's corrupted rows

Comparing our train features with the scaler stored in estopadilla's member (`ll_model.json` keeps his train means
and standard deviations), the means agree to within 0.08 sd and the Flash spreads agree, but every GLM-5.3 spread is
10-50% wider in our run (Flash − GLM-5.3 mean log p: sd 0.350 vs his 0.245). The cause is a small set of passages
whose GLM-5.3 scores are broken: a mean log p of −5 to −8.5 per token where Flash reads −1.5 to −3. We flag a passage
when the difference is more than 6 robust standard deviations (median + 6 × MAD) above the median. Its decode slot is
its position mod 8: `run_pipeline.py` decodes passages in input order, 8 per batch.

| GLM-5.3 run (`ntl-segrun`) | passages | flagged | slot 0 / 1 / 2 / 3-7 |
|---|---:|---:|---|
| old prefix, 512 tokens | 2,699 | 26 | 19 / 3 / 4 / 0 |
| old prefix, 160 tokens | 2,699 | 8 | 6 / 1 / 1 / 0 |
| the same, passages shuffled | 2,699 | 6 | 5 / 0 / 1 / 0 |
| user-turn prefix, 512 tokens (ours) | 2,699 | 27 | 20 / 4 / 3 / 0 |
| user-turn prefix, 160 tokens ([estopadilla's run]({PREFIX_AB})) | 1,899 | 12 | 10 / 1 / 1 / 0 |

Flash never shows it. Two runs in the same order flag the same passages (23 of 26), and the shuffled run flags others
at its own slot-0 positions, so it follows the batch, not the passage. On the hidden rerun the stage decodes about 1,200
selected passages, so roughly 10 of them are hit.

What it costs is mostly in the member: a few dozen rows sitting 6 to 33 robust sd from the median stretch the scaler
and pull the coefficients. Out of fold by prompt (5 folds), the member fitted without them is better in every setting we
tried, and skipping such passages in the test adds a little more. The training rule drops passages above 4 robust sd
(37 of 2,699 at 320 tokens) and the stage skips above 6 (threshold 1.142 nats at 320 tokens). Lower thresholds, and
slot-aware ones, did no better.
"""
CLEAN_EVIDENCE = """
## The evidence before submitting

Out of fold (5 folds grouped by prompt) on a stand-in ensemble of our own members: the stage scores its top 30% by GLM
mass, blends at 1.5x and keeps the GLM → Fable moves. The reference is the 0.716's member as it was most likely fitted.
That is his recipe at 160 tokens on rows with his run's level of corruption: we keep only the 16 mildest of our 27
flagged rows, which brings the Flash − GLM-5.3 spread to the 0.2446 in his scaler.

| member (C 0.05) | fold split 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| 320 tokens, all rows | −0.0004 | +0.0000 | −0.0007 | −0.0030 |
| 160 tokens, corrupted rows dropped + skipped | +0.0041 | +0.0037 | +0.0026 | +0.0019 |
| **320 tokens, corrupted rows dropped + skipped (this notebook)** | **+0.0048** | **+0.0037** | **+0.0037** | **+0.0019** |

Paired bootstrap by prompt on split 1: +0.0047 [+0.0007, +0.0086]. We also drew test-like sets from train, 1-3
answers per prompt with unequal model mixes, and re-ran the stage and the Sinkhorn step on each draw. Over those
draws this notebook's member gains +0.005 to +0.006 on the reference, ahead in ~78% of draws. The stand-in is not his
stack (that has no out-of-fold predictions), and one public score of the same code with this stage moves by about
±0.001-0.002, so these are honest estimates, not a guarantee.

We then replayed the whole post-processing out of fold as well: lumibee's sibling residual refitted on the other
folds, the Fable rule and the three typography rules. Against the 0.719's setting (the reference member with
dennis6886's guard), this notebook gains +0.0063 [+0.0023, +0.0101] on split 1 and +0.0037 to +0.0052 on the other
three. On this member the guard costs 0.0004-0.0011 compared with the plain return, and ranjeet258's
[sibling odds]({SIBODDS}) (the 0.720) moves it by −0.0011 to +0.0004, so neither is used here.
"""


def build(variant, score, scored, lb=None, title=None):
    fr, default = VARIANTS[variant]
    clean = variant in CLEAN
    nb = json.loads(Path(scored).read_text(encoding="utf-8"))
    built = json.loads((HERE / variant / f"{variant}.ipynb").read_text(encoding="utf-8"))
    codes = [text(c) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes == [text(c) for c in built["cells"] if c["cell_type"] == "code"], "scored code differs from the build"
    head_i = next(i for i, c in enumerate(built["cells"]) if text(c).startswith("# ours: our 320-token refit"))
    head_cell = text(built["cells"][head_i])
    assert '"max_text_tokens": 320' in head_cell and '"W": 1.5' in head_cell
    assert any(FR[1] in c for c in codes) == fr
    title = title or default.format(s=score)
    assert 5 <= len(title) <= 50, (title, len(title))
    rows = [f"| alexchilton's [0.701]({ALEX701}) (lumibee's Kiro v44, the 0.716's base) | 0.701 |",
            f"| estopadilla's [0.716]({URL}): + the robust stage, the user-turn prefix, its 160-token member | "
            "0.716, 0.715 |",
            f"| dennis6886's [guarded Fable return]({DENNIS}) on the 0.716 | 0.719 |",
            f"| ranjeet258's [Sibling Odds]({SIBODDS}) on the 0.719 | 0.720 |"]
    for k, v in sorted((lb or {}).items()):
        name = next((n for n, i in NUM.items() if i == k), None)
        if name and name != variant:
            rows.append(f"| ours: {WHAT[name]} | {v} |")
    rows.append(f"| **this notebook**: {WHAT[variant]} | **{score}** |")
    table = "\n".join(rows)
    fable_section = f"""
## Keeping GLM → Fable moves

lumibee's post-processing (the last code cell) refits a sibling residual on the stack's log-probs from *before* the
GLM stage and lets its answer replace the stage's on every passage the stage did not label GLM-5.3 or GLM-5.3-Flash.
So when the stage moves a passage the stack called GLM over to claude-fable-5, the model the stacks most often confuse
with the GLM pair, the residual overwrites that move with an answer that never saw the likelihoods. Areeb Ali
([his 0.716]({AREEB}), with margin thresholds), [mzishran]({MZISHRAN}) and [dennis6886]({DENNIS}) keep such moves;
this notebook keeps every one of them (a few lines in the last cell, marked `# ours`, which also print how many it kept). Out of fold it
adds +0.0015 to +0.0025 at every cut, cover and strength we tried, and +0.0019 here (320 tokens, 30%, 1.5x).
""" if fr else ""
    head = f"""# {title}

**Public LB {score}** · estopadilla's [0.716 | Robust GLM-5.3 Likelihood + User Prefix]({URL}) with the GLM member
refitted on 320 tokens{" without corrupted GLM-5.3 rows" if clean else ""}{" and its GLM → Fable moves kept" if fr else ""} · T4 ×2 · internet off · every input is public

**In short.** estopadilla's 0.716 reads each passage under GLM-5.3-Flash and GLM-5.3 as the answer to a request like
the one that produced it:

```
{P716['prefix'].replace('{user}', P716['user_template'])}
```

and turns the likelihood statistics of the first **160** tokens into an 18-class member. On the older prefix, reading
256 to 320 tokens instead of 160 was worth +0.002 on the board for us ([our 0.706]({OURS706}) and its 320-token
sibling). This notebook brings that to the user-turn prefix: the member is our refit on **320** tokens of our own run
of all 2,699 train passages under his exact prefix{", and lumibee's post-processing keeps the stage's GLM → Fable moves"
if fr else ""}. Everything else, including every input, is the 0.716 (version 5, whose code equals the scored
version 3), apart from one input the 0.716 lists as a deleted notebook, which can no longer be attached
(dhananjayk2609's copy of the 0.716 without it scored 0.717).
{CLEAN_SHORT.format(PREFIX_AB=PREFIX_AB) if clean else ''}
## What changed (code)

1. **One new cell** right after the V1 setup cell: it overwrites the payload's `ll_model.json` with our head (marked
   `# ours`). The prefix, the user turn, the 30 prefix rows, the feature list and the blend constants are his, checked
   key by key against his member when the notebook is built; only the coefficients, the scaler and
   `max_text_tokens` = 320 differ. W stays 1.5 (his strength, against `entropy_ref` 0.569).
2. His `v1_stage.py` already reads `max_text_tokens` from the member and its time planner counts the scored positions,
   so the longer cut costs cover and never time: the stage still scores the top of the test by GLM mass, at most 30%,
   with whatever time is left before 8.8 h, and shrinks if GLM-5.3 runs slow. Train passages have a median of 130
   tokens and 38% run past 160, so with the 30 prefix rows the stage reads about a fifth more positions per passage.
{CLEAN_CHANGED if clean else ""}{("4." if clean else "3.") + " **The last cell**: the Fable return (below)." if fr else ""}

## Why there is time for 320 tokens

The stage scores the top of the test by GLM mass with the time left before 8.8 h, but never more than 30%. On the
hidden rerun it seems to reach that cap with time to spare. Our own fork of the 0.716 was scored 7 h 50 min after we
submitted it, queue included. If the time planner (and not the cap) had set the cover, the stage would have run on
to near 8.8 h. Our forks of the 0.704 line, whose stage reads a fixed ~130,000 positions, took under 6.6 h, which puts
the stack in front of the stage at about 5 h. So the stage has about 3.8 h, reads 30% at 160 tokens in about 2 h,
and leaves the rest unused. Reading 320 tokens fills part of that hour: his planner still reaches about 30%, and
the run ends near 8.2 h. If a slow session leaves less time, the planner simply scores fewer passages.

## Our 320-token refit

We recomputed the train features under his prefix with his `run_pipeline.py` and `ntl-segrun` build (the output of
[`{P716_KERNEL}`]({PREFIX_AB})) over all 2,699 train passages, under both models, cut at 512 tokens. At 160 tokens our refit agrees with his published member on 78% of argmaxes (in-sample balanced accuracy
0.258 vs his 0.262), so the runs match. The recipe is his ([training notebook]({ESTO_TRAIN})): 24 statistics per model
and six Flash − GLM-5.3 differences, StandardScaler, multinomial logistic regression, C = 0.05. Out of fold by prompt,
the member alone:

| member | 160 tokens | 256 | 320 | 512 |
|---|---:|---:|---:|---:|
| old prefix (`Reasoning Effort: Max`, empty user turn) | 0.190 | | 0.222 | |
| user-turn prefix | 0.208 | 0.231 | **0.239** | 0.240 |

Only 0.7% of passages are longer than 320 tokens, so 512 adds nothing.
{CLEAN_SECTION.format(PREFIX_AB=PREFIX_AB) if clean else ''}
## The evidence before submitting

Out of fold (5 folds grouped by prompt) on a stand-in ensemble of our own members, with the stage blended into its
top 30% at 1.5x, balanced accuracy against the 0.716's setting (his recipe at 160 tokens):

| member | post-processing | Δ |
|---|---|---:|
| 160 tokens (the 0.716) | residual overwrites non-GLM answers | 0 |
| 320 tokens | residual overwrites non-GLM answers | +0.0018 |
| 160 tokens | GLM → Fable moves kept | +0.0015 |
| 320 tokens | GLM → Fable moves kept | **+0.0037** |

The stand-in is not his stack (it has no out-of-fold predictions) and one public score of the same code with this
stage moves by up to ±0.006, so these are small, honest gains, not a guarantee.
{fable_section}
## Leaderboard A/B

| Notebook | Public LB |
|---|---:|
{table}

## Credits

* **José Padilla (estopadilla)**: the [0.716]({URL}) this notebook runs: the robust likelihood stage, the user-turn
  prefix measured and its member, `ntl-segrun`, the features and the head recipe. His text follows in the next cell.
* **prvsiyan**: the idea of reading each passage after a prompt-shaped user turn.
* **lumibee, alexchilton, feiyu26, lightningv08, lbjyang, ozertuu, CHEN Han, nuridudak, Nishant Dahal,
  dhruvtibarewal, Lucas Boesen** and everyone credited in the cells below, for the stack the stage runs on.
* **Areeb Ali (areebbb)**, **mzishran** and **dennis6886**: keeping the stage's GLM → Fable moves{"" if fr else " (not used in this version)"}.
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
    if clean:
        i0, i1 = head.index("\n## The evidence before submitting\n"), head.index("\n## Keeping GLM")
        head = head[:i0] + CLEAN_EVIDENCE.format(SIBODDS=SIBODDS) + head[i1:]
    head_md = ("## Our member (320 tokens)\n\nThe next cell is ours: it writes the 320-token refit of estopadilla's "
               "prefix member over the payload's `ll_model.json`, before his stage reads it.\n")
    if clean:
        head_md = ("## Our member (320 tokens) and the corrupted-row skip\n\nThe next two cells are ours. The first writes "
                   "the 320-token refit of estopadilla's prefix member, fitted without the corrupted GLM-5.3 train rows, over "
                   "the payload's `ll_model.json`. The second patches one line of his `v1_stage.py` so that selected "
                   "passages with corrupted GLM-5.3 scores keep the stack's answer.\n")
    cells = list(built["cells"])
    assert text(cells[0]).startswith(f"# {variant}")
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    out = [md(head)] + cells[1:head_i] + [md(head_md)] + cells[head_i:]
    nb_out = dict(nb, cells=out)
    assert [text(c) for c in nb_out["cells"] if c["cell_type"] == "code"] == codes
    meta = json.loads((HERE / variant / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update(title=title, is_private=False)
    dest = HERE / "publish" / variant
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{variant}.ipynb").write_text(json.dumps(nb_out, indent=1, ensure_ascii=False), encoding="utf-8")
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"publish/{variant}: title {title!r}, {len(out)} cells, head {len(head)} chars, "
          f"{len(meta['dataset_sources'])} datasets")


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {}
    for flag in ("--title", "--lb"):
        if flag in args:
            i = args.index(flag); opts[flag] = args[i + 1]; del args[i:i + 2]
    lb = {int(k): v for k, v in (p.split("=") for p in opts["--lb"].split(","))} if "--lb" in opts else None
    build(args[0], args[1], args[2], lb, opts.get("--title"))
