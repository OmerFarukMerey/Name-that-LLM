"""Publication page for a scored build_ntl40.py head_fork (ntl-s702-l320e, -l320s, -l320e-w05, ntl-lv704-l320e): the
GLM stage reads 320 tokens with a refitted head and sanpier's entropy_ref (a ~6x stronger blend), the -e variants with
the exact mean of our head and sanpier's. Our header, a note before the GLM stage, the base's own section texts and
credits, the scored code cells byte for byte. Published only if the LB score beats the Code tab's top (user, 2026-11-19).

    python kaggle/nlm/publish_head.py <variant> <score> <scored.ipynb> [--lb 125=0.709,126=...] [--title "..."]

--lb: our other LB reads of this round (submission number = score), added to the A/B table.
Writes kaggle/nlm/publish/<variant>/ (notebook + kernel-metadata.json, public) for kaggle/tools/quick_save.py.
"""
import json
import sys
from pathlib import Path

from build_l681 import text
from build_ntl40 import BILL_URL, FABLE_URL, SOFT_URL
from publish_lv704 import ESTO, ESTO_TRAIN

HERE = Path(__file__).resolve().parent
K = "https://www.kaggle.com"
SANPIER = f"{K}/code/sanpier/0-709-320-token-glm-likelihood-qwen-ensemble"
OURS706 = f"{K}/code/omerfarukmerey/0-706-glm-fable-routing-256-token-likelihood"
# variant: (base is the soft 0.702, the head is the mean of both, W, default title)
VARIANTS = {"ntl-s702-l320e": (True, True, 1.0, "{s} | Soft 0.702 + Two-Run 320-Token GLM Head"),
            "ntl-s702-l320s": (True, False, 1.0, "{s} | Soft 0.702 + 320-Token GLM Head, 6x Blend"),
            "ntl-s702-l320e-w05": (True, True, 0.5, "{s} | Two-Run 320-Token GLM Head, 3x Blend"),
            "ntl-lv704-l320e": (False, True, 1.0, "{s} | Fable Routing + Two-Run 320-Token GLM Head"),
            "ntl-s702-l320e-w03": (True, True, 0.3, "{s} | Two-Run 320-Token GLM Head, 2x Blend"),
            "ntl-s702-l320e-w15": (True, True, 1.5, "{s} | Two-Run 320-Token GLM Head, 10x Blend"),
            "ntl-s702-l320e-c20": (True, True, 1.0, "{s} | Two-Run 320-Token GLM Head, Wider Cover"),
            "ntl-s702-l320e-w05-c20": (True, True, 0.5, "{s} | 320-Token GLM Head, 3x Blend, Wider Cover"),
            "ntl-s702-l320e-w03-c20": (True, True, 0.3, "{s} | 320-Token GLM Head, 2x Blend, Wider Cover"),
            "ntl-s702-l320s-c20": (True, False, 1.0, "{s} | 320-Token GLM, 6x Blend, Wider Cover"),
            "ntl-s702-l320s-w05-c20": (True, False, 0.5, "{s} | 320-Token GLM, 3x Blend, Wider Cover"),
            "ntl-lv704-l320e-c20": (False, True, 1.0, "{s} | Fable Routing + 320-Token GLM, Wider Cover"),
            "ntl-lv704-l320s": (False, False, 1.0, "{s} | Fable Routing + 320-Token GLM, 6x Blend"),
            "ntl-lv704-l320s-c20": (False, False, 1.0, "{s} | Fable Routing + 320-Token GLM, Wider Cover"),
            "ntl-lv704-l320e-w15": (False, True, 1.5, "{s} | Fable Routing + 320-Token GLM, 10x Blend"),
            "ntl-lv704-l320e-w15-c20": (False, True, 1.5, "{s} | Fable Routing + 320-Token GLM, 10x, Wide")}
WIDER = {"ntl-s702-l320e-c20", "ntl-s702-l320e-w05-c20", "ntl-s702-l320e-w03-c20", "ntl-s702-l320s-c20",
         "ntl-s702-l320s-w05-c20", "ntl-lv704-l320e-c20", "ntl-lv704-l320s-c20",
         "ntl-lv704-l320e-w15-c20"}   # cover cap 0.20 (exp063)
BLEND = {1.0: "~6x (sanpier's entropy_ref)", 0.5: "~3x (W 0.5 with sanpier's entropy_ref)",
         0.3: "~2x (W 0.3 with sanpier's entropy_ref)", 1.5: "~10x (W 1.5 with sanpier's entropy_ref)"}
ROUND = {125: "the soft 0.702 + the two-run mean head, ~6x blend",
         126: "the soft 0.702 + our 320-token head, ~6x blend",
         127: "the soft 0.702 + the two-run mean head, ~3x blend (W 0.5)",
         128: "lightningv08's 0.704 (Fable routing) + the two-run mean head, ~6x blend",
         129: "lightningv08's 0.704 (Fable routing) + the two-run mean head, ~6x blend, cover up to the 130k budget "
              "(~17%)"}
NUM = {"ntl-s702-l320e": 125, "ntl-s702-l320s": 126, "ntl-s702-l320e-w05": 127, "ntl-lv704-l320e": 128,
       "ntl-s702-l320e-w03": 129, "ntl-s702-l320e-w15": 129, "ntl-s702-l320e-c20": 129, "ntl-s702-l320e-w05-c20": 129,
       "ntl-s702-l320e-w03-c20": 129, "ntl-s702-l320s-c20": 129, "ntl-s702-l320s-w05-c20": 129,
       "ntl-lv704-l320e-c20": 129,
       # 11-22 candidates: placeholder number until submitted
       "ntl-lv704-l320s": 130, "ntl-lv704-l320s-c20": 130, "ntl-lv704-l320e-w15": 130, "ntl-lv704-l320e-w15-c20": 130}
# only #129 = ntl-lv704-l320e-c20 was submitted of the 129s; the soft c20 / w03 / w15 builds were never submitted
EXTRA = {"ntl-s702-l320e-w03": "the soft 0.702 + the two-run mean head, ~2x blend (W 0.3)",
         "ntl-s702-l320e-w15": "the soft 0.702 + the two-run mean head, ~10x blend (W 1.5)",
         "ntl-s702-l320e-c20": "the soft 0.702 + the two-run mean head, ~6x blend, cover up to the 130k budget (~17%)",
         "ntl-s702-l320e-w05-c20": "the soft 0.702 + the two-run mean head, ~3x blend (W 0.5), cover up to the 130k "
                                   "budget (~17%)",
         "ntl-s702-l320e-w03-c20": "the soft 0.702 + the two-run mean head, ~2x blend (W 0.3), cover up to the 130k "
                                   "budget (~17%)",
         "ntl-s702-l320s-c20": "the soft 0.702 + our 320-token head, ~6x blend, cover up to the 130k budget (~17%)",
         "ntl-s702-l320s-w05-c20": "the soft 0.702 + our 320-token head, ~3x blend (W 0.5), cover up to the 130k budget "
                                   "(~17%)",
         "ntl-lv704-l320s": "lightningv08's 0.704 (Fable routing) + our 320-token head, ~6x blend",
         "ntl-lv704-l320s-c20": "lightningv08's 0.704 (Fable routing) + our 320-token head, ~6x blend, cover up to the "
                                "130k budget (~17%)",
         "ntl-lv704-l320e-w15": "lightningv08's 0.704 (Fable routing) + the two-run mean head, ~10x blend (W 1.5)",
         "ntl-lv704-l320e-w15-c20": "lightningv08's 0.704 (Fable routing) + the two-run mean head, ~10x blend (W 1.5), "
                                    "cover up to the 130k budget (~17%)"}
# exp063, out of fold (320 tokens, vs cover 0.15 at ~6x): cover 0.16 / 0.18 per (soft order?, W); at 1x 0.15 -> 0.22
# +0.0011; Fable routing at ~10x was not run, so those pages quote ~6x
COVER_OOF = {(True, 1.0): ("+0.0022", "+0.0045 [+0.0015, +0.0078]"), (True, 0.5): ("+0.0030", "+0.0052 [+0.0015, +0.0093]"),
             (True, 0.3): ("+0.0034", "+0.0049 [+0.0011, +0.0089]"),
             (False, 1.0): ("+0.0007", "+0.0022 [-0.0011, +0.0056] (20%: +0.0033 [-0.0011, +0.0074])"),
             (False, 1.5): ("+0.0007 (at ~6x)", "+0.0022 at ~6x (20%: +0.0033)")}


def build(variant, score, scored, lb=None, title=None):
    soft, ens, W, default = VARIANTS[variant]
    nb = json.loads(Path(scored).read_text(encoding="utf-8"))
    built = json.loads((HERE / variant / f"{variant}.ipynb").read_text(encoding="utf-8"))
    codes = [text(c) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes == [text(c) for c in built["cells"] if c["cell_type"] == "code"], "scored code differs from the build"
    head_cell = next(c for c in codes if c.startswith("# ours:"))
    assert '"max_text_tokens": 320' in head_cell and '"entropy_ref": 2.36774' in head_cell and f'"W": {W}' in head_cell
    wide = variant in WIDER
    assert any("default=0.2, help='at most this fraction" in c for c in codes) == wide
    title = title or default.format(s=score)
    assert 5 <= len(title) <= 50, (title, len(title))
    base_name = (f"lightningv08's [0.702 Soft Typography]({SOFT_URL})" if soft
                 else f"lightningv08's [0.704 GLM Fable Routing]({FABLE_URL})")
    head_what = ("the averaged 320-token head (the exact mean of our refit of estopadilla's recipe and sanpier's)" if ens
                 else "our 320-token refit of estopadilla's head")
    blend = BLEND[W]
    # a variant described in EXTRA must not borrow a scored submission's number (ROUND)
    assert variant not in EXTRA or NUM[variant] not in ROUND, (variant, NUM[variant], "renumber it once submitted")
    rnd = {**ROUND, **({NUM[variant]: EXTRA[variant]} if variant in EXTRA else {})}
    rows = [f"| lightningv08's [0.702 Soft Typography]({SOFT_URL}) | 0.702 |",
            f"| lightningv08's [0.704 GLM Fable Routing]({FABLE_URL}) | 0.704 |",
            f"| bill123987's [ntl706w]({BILL_URL}): the 0.702 + the blend at 1.25 W | 0.704 |",
            f"| ours, [0.706]({OURS706}): the 0.704 + a 256-token head, 1x blend | 0.706 |",
            "| ours: the 0.704 + a 320-token head, 1x blend | 0.706 |",
            f"| sanpier's [0.709]({SANPIER}): the 0.702 + his 320-token head, ~6x blend | 0.709 |"]
    for k, v in sorted((lb or {}).items()):
        if k in rnd and k != NUM[variant]:
            rows.append(f"| ours: {rnd[k]} | {v} |")
    rows.append(f"| **this notebook**: {rnd[NUM[variant]]} | **{score}** |")
    table = "\n".join(rows)
    ens_section = """
## Why average two heads

The head is fitted on likelihoods of the 2,699 train passages under GLM-5.3-Flash and GLM-5.3, run through the same
GGUF mixture-of-experts segments the test uses. Those runs are batch-dependent: the same text can get per-token
log-probabilities several nats apart in two runs, so every train run carries its own noise into the head. Our train run
and sanpier's give 320-token heads whose coefficients correlate only 0.91. Averaging the two heads' logits averages that
train-run noise. Both heads use the same 54 features, so each head's standardisation folds into its coefficients and the
mean is again one `ll_model.json`: the stage computes exactly (ours + sanpier's) / 2 (checked to 2e-15).

On the leaderboard the averaging itself is neutral: on the soft 0.702 with the same blend, the mean head scored 0.708,
our head alone 0.709 and sanpier's 0.709 (one submission each). The gain over those comes from the rest of the recipe.
""" if ens else ""
    cover_oof = COVER_OOF.get((soft, W), ("", ""))
    assert not wide or cover_oof[0], (soft, W)
    cover_section = f"""
## A wider cover

The stage scores the most GLM-like passages up to a cover cap (15%) and a token budget (130,000 positions here), and
keeps the ensemble elsewhere. This notebook raises the cap to 20%, so the budget binds first: about 17% of the ~4,000
test passages at full 320-token length. Out of fold (5 folds grouped by prompt, a stand-in ensemble), the cover hardly
matters at estopadilla's blend strength (15% -> 22%: +0.0011), which matches the board, where 22%-cover versions of
the 0.702 / 0.704 read the same as their bases. Under a strong blend it does matter: at this notebook's strength, 16%
scores {cover_oof[0]} and 18% {cover_oof[1]} balanced accuracy over 15%. A strong blend overturns the ensemble more
often, so the passages just below the 15% line, GLM texts the ensemble is less sure of, now gain from being scored.
The budget stays at the 130,000 positions that earlier runs of this pipeline completed within the time limit (the
stage costs ~3,200 s + ~0.031 s per position after a ~6.7 h stack); a larger budget would run too close to 9 hours.
""" if wide else ""
    share = "~17%" if wide else "~15%"
    head = f"""# {title}

**Public LB {score}** · {base_name} with a 320-token GLM likelihood stage, {head_what}, blended {blend} · T4 ×2 ·
internet off · every input is public

**In short.** The GLM likelihood stage (estopadilla's) scores the {share} most GLM-like test passages under the real
GLM-5.3-Flash and GLM-5.3 and blends a small head's class log-probabilities into the ensemble. Two things moved the
board this week: reading more of each passage (our [0.706]({OURS706}): 256 / 320 tokens instead of 160) and blending
that evidence much more strongly (sanpier's [0.709]({SANPIER}), whose head sets `entropy_ref` to 2.37). This notebook
is {base_name} with {head_what} and that stronger blend{", and a wider cover: under a strong blend, scoring more passages pays" if wide else ""}. Every other code cell is the base's, and the code cells
below are byte for byte the version that scored {score}.

## What changed (two cells)

* **The head** (the cell that writes `ll_model.json`): {head_what}, 320 tokens, `entropy_ref` = 2.368, W = {W:g}.
  `v1_stage.py` passes `max_text_tokens` = 320 to the GLM runner and asserts that the test is cut like the head's
  training features.
{"* **The token budget and cover** (`v1_stage.py`): at most 130,000 scored token positions instead of 90,000, and a cover cap of 20% instead of 15%, so the budget binds first (~17% of the test; only 1% of the stage's passages are longer than 320 tokens)." if wide else "* **The token budget** (`v1_stage.py`): at most 130,000 scored token positions instead of 90,000, so the 15% cover still binds with full-length passages (~100,000 expected; only 1% of the stage's passages are longer than 320 tokens)."}

## The blend strength (`entropy_ref`)

The stage adds `w · head_logp` to the ensemble's log-probabilities with `w = W / T'`, where `T'` is the temperature that
brings the ensemble's mean entropy to the head's `entropy_ref`. estopadilla's head sets 0.569; sanpier's 2.368, which
makes `T'` about 6x smaller and the blend about 6x stronger (on our out-of-fold stand-in ensemble: w = 2.33 instead of
0.37). Out of fold, a stronger blend helps up to ~2-4.5x and is flat beyond (+0.0014 to +0.0029 balanced accuracy at
320 tokens); on the leaderboard 1.25x was already worth +0.002 on the 0.702 (ntl706w).
{cover_section}{ens_section}
## Leaderboard A/B

| Notebook | Public LB |
|---|---:|
{table}

Each row is one submission. The public board scores part of the test set, and identical code has scored ±0.001 apart
here, so read single 0.001 steps with care.

## How the heads were fitted

estopadilla's recipe, unchanged except the cut: per model the stage's own 24 features (`features.py`, below) of the
first 320 tokens, plus six Flash − GLM-5.3 differences; StandardScaler + multinomial logistic regression, C = 0.05, on
all 2,699 train passages. Our train likelihoods come from estopadilla's `ntl-segrun` with the stage's prompt prefix and
seq-batch 8, cut at 512 tokens; at 160 tokens the same code reproduces estopadilla's published head (coefficient
correlation 0.994).{" sanpier's head is taken from his public notebook as published." if ens else ""}

## How it works

1. **The stack** (lightningv08's pipeline): multi-depth LoRA read-outs of Qwen3-14B, Qwen3-8B, Llama-3.1-8B and
   Qwen2.5-14B, the Qwen3-14B adapters of nuridudak and Nishant Dahal, CHEN Han's five-fold Qwen3-Embedding-8B expert,
   lightningv08's Qwen3.8-27B classifier, a DeBERTa reader, soft Sinkhorn balancing.
2. **The GLM stage** (estopadilla's{"" if soft else ", with the 0.704's Fable routing"}): the most GLM-like passages are
   scored under the real GLM-5.3-Flash and GLM-5.3 (jamesliebel's IQ3_XXS GGUF segments, estopadilla's `ntl-segrun`),
   first 320 tokens; the head turns the two models' likelihood statistics into class log-probabilities.
3. **Apex post-processing** (lumibee's sibling residual and typography rules, lightningv08's
   {"soft version" if soft else "version with post-stage probabilities"}): a within-family style residual, then three
   typographic habits that make some labels unlikely.

## Credits

* **sanpier**: the [0.709]({SANPIER}): the 320-token head with `entropy_ref` 2.37 whose blend strength this notebook
  uses{" and whose head is half of the mean head here" if ens else ""}.
* **lightningv08 (Vladislav Lavrentev)**: the {"[0.702]" if soft else "[0.704]"}({SOFT_URL if soft else FABLE_URL}) this
  notebook runs, and the pipeline behind it.
* **José Padilla (estopadilla)**: the [GLM likelihood stage]({ESTO}), `ntl-segrun`, the features and the
  [likelihood head recipe]({ESTO_TRAIN}). **jamesliebel**: the public GLM-5.3 / GLM-5.3-Flash GGUF segment mirrors.
* **bill123987**: [ntl706w]({BILL_URL}), the first sign that a stronger blend pays.
* Everyone credited in lightningv08's credits section below; each input keeps its own licence. **Built with Llama.**
  Llama 3.1 is licensed under the [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/)
  (Copyright © Meta Platforms, Inc.) and its [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).

## Running it

Attach the inputs below, choose **GPU T4 ×2** and Internet **off**, then *Save Version → Save & Run All* and submit
that version. The three visible test rows only run a fast format preview and the input checks; Kaggle's rerun on the
hidden rows runs everything (about 8.8 hours).
"""
    stage_md = f"""## The GLM likelihood stage, 320 tokens, {blend} blend{", wider cover" if wide else ""}

The next cells are the base's GLM stage unchanged except two: the cell writing `ll_model.json` ({head_what},
`max_text_tokens` 320, `entropy_ref` 2.368, W {W:g}) and, in `v1_stage.py`, the token budget (130,000 scored positions,
was 90,000){" and the cover cap (20%, was 15%)" if wide else ""}.
"""
    cells = list(built["cells"])
    assert text(cells[0]).startswith(f"# {variant}")
    first = next(i for i, c in enumerate(cells) if text(c).startswith("from pathlib import Path\nPath('/kaggle/temp/v1')"))
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    out = [md(head)] + cells[1:first] + [md(stage_md)] + cells[first:]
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
