"""Publication page for a scored build_ntl40.py prefix_fork (ntl-lv704-p320-fr, -p320-fr-w64, -p160-c20-fr, -p160-c20,
-p160-fr): lightningv08's 0.704 (Fable routing) with estopadilla's user-turn GLM prefix from his 0.716, a prefix head
(his 160-token member, or our 320-token refit on our own train run under the prefix), the 130,000-row budget, and with
-fr areebbb's Fable return in the apex step. Our header, a note before the GLM stage, the base's own section texts and
credits, the scored code cells byte for byte. Published only if the LB score beats the Code tab's top (user, 2026-11-19).

    python kaggle/nlm/publish_prefix.py <variant> <score> <scored.ipynb> [--lb 130=0.71x,131=...] [--title "..."]

--lb: our LB reads of this round (submission number = score), added to the A/B table.
Writes kaggle/nlm/publish/<variant>/ (notebook + kernel-metadata.json, public) for kaggle/tools/quick_save.py.
"""
import json
import sys
from pathlib import Path

from build_l681 import text
from build_ntl40 import FABLE_URL, P716, P716_KERNEL, P716_URL
from publish_lv704 import ESTO_TRAIN

HERE = Path(__file__).resolve().parent
K = "https://www.kaggle.com"
SANPIER = f"{K}/code/sanpier/0-709-320-token-glm-likelihood-qwen-ensemble"
OURS706 = f"{K}/code/omerfarukmerey/0-706-glm-fable-routing-256-token-likelihood"
AREEB = f"{K}/code/areebbb/0-716-fingerprints-sibling-specialis"
PREFIX_AB = f"{K}/code/{P716_KERNEL}"
# variant: (cut, W, cover cap, fable_return, default title); W is relative to entropy_ref 0.569 (his member: 1.5)
VARIANTS = {"ntl-lv704-p320-fr": (320, 3.0, 0.20, True, "{s} | Fable Routing + 320-Token User-Prefix GLM"),
            "ntl-lv704-p320-fr-w64": (320, 6.4, 0.20, True, "{s} | 320-Token User-Prefix GLM, 6x Blend"),
            "ntl-lv704-p160-c20-fr": (160, 1.5, 0.20, True, "{s} | User-Prefix GLM, Wider Cover, Fable Return"),
            "ntl-lv704-p160-c20": (160, 1.5, 0.20, False, "{s} | Fable Routing + the 0.716 User-Prefix GLM"),
            "ntl-lv704-p160-fr": (160, 1.5, None, True, "{s} | User-Prefix GLM, 15% Cover, Fable Return")}
# submission numbers of this round (11-22; filled in from submissions/INDEX.md once submitted)
NUM = {"ntl-lv704-p320-fr": 130, "ntl-lv704-p160-c20-fr": 131, "ntl-lv704-p320-fr-w64": 132, "ntl-lv704-p160-c20": 133,
       "ntl-lv704-p160-fr": 134}
WHAT = {"ntl-lv704-p320-fr": "the 0.704 + our 320-token prefix head, 3x blend, cover up to 20%, Fable return",
        "ntl-lv704-p320-fr-w64": "the 0.704 + our 320-token prefix head, 6.4x blend, cover up to 20%, Fable return",
        "ntl-lv704-p160-c20-fr": "the 0.704 + the 0.716's 160-token prefix member, cover up to 20%, Fable return",
        "ntl-lv704-p160-c20": "the 0.704 + the 0.716's 160-token prefix member, cover up to 20%",
        "ntl-lv704-p160-fr": "the 0.704 + the 0.716's 160-token prefix member, 15% cover, Fable return"}
# exp065, out of fold (5 folds by prompt, stand-in ensemble), vs our 0.710's stage (old prefix, 320 tokens, 15%, ~6x)
OOF = {"ntl-lv704-p320-fr": "+0.0134 at 18% cover (+0.0152 [+0.0085, +0.0212] at 20%)",
       "ntl-lv704-p320-fr-w64": "+0.0104 at 18% cover (+0.0118 [+0.0049, +0.0186] at 20%)",
       "ntl-lv704-p160-c20-fr": "+0.0111 [+0.0048, +0.0178]",
       "ntl-lv704-p160-c20": "+0.0096 [+0.0044, +0.0152]",
       "ntl-lv704-p160-fr": "+0.004 to +0.006 (15% cover)"}


def build(variant, score, scored, lb=None, title=None):
    cut, W, cover, fr, default = VARIANTS[variant]
    nb = json.loads(Path(scored).read_text(encoding="utf-8"))
    built = json.loads((HERE / variant / f"{variant}.ipynb").read_text(encoding="utf-8"))
    codes = [text(c) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes == [text(c) for c in built["cells"] if c["cell_type"] == "code"], "scored code differs from the build"
    head_cell = next(c for c in codes if c.startswith("# ours:"))
    assert f'"max_text_tokens": {cut}' in head_cell and f'"W": {W}' in head_cell and '"user_template"' in head_cell
    assert any("default=0.2, help='at most this fraction" in c for c in codes) == (cover == 0.20)
    assert any("ours (areebbb's public 0.711, exp064)" in c for c in codes) == fr
    title = title or default.format(s=score)
    assert 5 <= len(title) <= 50, (title, len(title))
    ours320 = cut == 320
    head_what = ("our 320-token refit of estopadilla's prefix member, fitted on our own run of all 2,699 train passages "
                 "under his prefix" if ours320 else "estopadilla's 160-token prefix member from the 0.716, unchanged")
    strength = {1.5: "1.5x, the 0.716's own", 3.0: "3x", 6.4: "6.4x, the strength of our 0.710's stage"}[W]
    share = "up to 20% (the 130,000-position budget binds first at ~18%)" if cover and ours320 else (
        "up to 20%" if cover else "15%")
    rows = [f"| lightningv08's [0.704 GLM Fable Routing]({FABLE_URL}) | 0.704 |",
            f"| ours, [0.706]({OURS706}): the 0.704 + a 256-token head | 0.706 |",
            "| ours: the 0.704 + a 320-token head (old prefix), ~6x blend, 15% cover | 0.710 |",
            "| ours: the same at cover up to the budget (~17%) | 0.705 |",
            f"| estopadilla's [0.716]({P716_URL}): the 0.701 stack + the user-turn prefix and its 160-token member, "
            "cover up to 30% | 0.716, 0.715 |"]
    for k, v in sorted((lb or {}).items()):
        name = next((n for n, i in NUM.items() if i == k), None)
        if name and name != variant:
            rows.append(f"| ours: {WHAT[name]} | {v} |")
    rows.append(f"| **this notebook**: {WHAT[variant]} | **{score}** |")
    table = "\n".join(rows)
    fable_section = f"""
## Keeping GLM → Fable moves (areebbb's rule)

The 0.704's last step (lumibee's sibling residual and typography rules) runs on the ensemble's logits from before the
GLM stage, so the stage's answer survives only where it says GLM. claude-fable-5 is the model the ensemble most often
confuses with the GLM pair, and the stage's likelihoods do move some of those passages to Fable. areebbb's
[notebook]({AREEB}) keeps such a move when the passage started as GLM, the stage raised the Fable-minus-best-GLM margin
by at least 0.30 and the margin ends at 0.25 or more. Out of fold the rule adds +0.0015 to +0.0025 at every cut,
cover and strength we tried.
""" if fr else ""
    refit_section = f"""
## Our 320-token refit

The 0.716's member reads the first 160 tokens of each passage. On our earlier stage (the old prefix), reading 320
tokens was worth +0.003 to +0.004 on the board over 160 (our 0.706 and 0.710). So we recomputed the train features
under the prefix: estopadilla's `run_pipeline.py` and `ntl-segrun` build, with his prefix and user turn, over all 2,699
train passages under GLM-5.3-Flash and GLM-5.3, cut at 512 tokens. At 160 tokens our refit agrees with his published
member on 78% of argmaxes (in-sample 0.258 vs his 0.262), and the head alone scores, out of fold:

| head | 160 tokens | 256 | 320 |
|---|---:|---:|---:|
| old prefix (`Reasoning Effort: Max`, empty user turn) | 0.190 | | 0.222 |
| user-turn prefix | 0.208 | 0.231 | **0.239** |

The recipe is the 0.716's: the stage's 24 features per model plus six Flash − GLM-5.3 differences, StandardScaler and
multinomial logistic regression, C = 0.05.
""" if ours320 else ""
    head = f"""# {title}

**Public LB {score}** · lightningv08's [0.704 GLM Fable Routing]({FABLE_URL}) with estopadilla's user-turn GLM prefix
from his [0.716]({P716_URL}), {head_what} · T4 ×2 · internet off · every input is public

**In short.** estopadilla's 0.716 showed that GLM-5.3 tells its own passages apart much better when it reads each one
as the answer to a request like the one that produced it (prvsiyan's idea). Before each passage the models see

```
{P716['prefix'].replace('{user}', P716['user_template'])}
```

where `{{n_words}}` is the passage's word count. His notebook runs on the 0.701 stack. This one moves the prefix stage
onto lightningv08's 0.704, the base of our 0.710, with {head_what}, blended at {strength}, on {share} of the test
passages{", and areebbb's rule that keeps the stage's GLM → Fable moves" if fr else ""}. The code cells below are byte
for byte the version that scored {score}.

## What changed

* **The head** (the cell that writes `ll_model.json`): {head_what}; {cut} tokens, W = {W:g} with `entropy_ref` 0.569.
  The head carries the prefix, the user turn and the prefix's 30 rows, so the stage cannot read the test differently
  from the train features.
* **`v1_stage.py`**: it passes the head's prefix and user turn to the GLM runner, counts the prefix rows in the work
  estimate, allows 130,000 scored token positions (was 90,000){f", and raises the cover cap to {cover:.0%} (was 15%)" if cover else ""}.
* **`run_pipeline.py`**: the 0.716's (per-passage user turn), with one change: the GGUF segments are a pinned list.
* **`ntl-segrun`**: the 0.716's build ([`{P716_KERNEL}`]({PREFIX_AB})), the one his prefix train features came from,
  checked by sha256 before any GPU work.
{"* **`apex_postprocess.py`**: areebbb's Fable return (below)." if fr else ""}

## The evidence before submitting

Out of fold (5 folds grouped by prompt, on a stand-in ensemble), against our 0.710's stage (old prefix, 320 tokens, 15%
cover, ~6x): **{OOF[variant]}** balanced accuracy, paired bootstrap by prompt. A stronger blend than the 0.716's 1.5x
is flat at 160 tokens (1.5x to 9.6x) and peaks near 3x at 320. A cover above 15% pays under the user-turn prefix
(+0.004 to +0.006 from 15% to 20% at 160 tokens), where on the old prefix it was worth ~+0.003 out of fold and nothing
on the board.
{refit_section}{fable_section}
## Leaderboard A/B

| Notebook | Public LB |
|---|---:|
{table}

Each row is one submission. Identical code with a GLM stage has scored up to ±0.006 apart here, so a single 0.005 step
is not proof.

## How it works

1. **The stack** (lightningv08's pipeline): multi-depth LoRA read-outs of Qwen3-14B, Qwen3-8B, Llama-3.1-8B and
   Qwen2.5-14B, the Qwen3-14B adapters of nuridudak and Nishant Dahal, CHEN Han's five-fold Qwen3-Embedding-8B expert,
   lightningv08's Qwen3.8-27B classifier, a DeBERTa reader, soft Sinkhorn balancing.
2. **The GLM stage** (estopadilla's, with the 0.704's Fable routing): the most GLM-like passages, ranked by the
   ensemble's GLM mass plus 0.35 × its Fable mass, are scored under the real GLM-5.3-Flash and GLM-5.3 (jamesliebel's
   IQ3_XXS GGUF segments, estopadilla's `ntl-segrun`) after the user-turn prefix; the head turns the two models'
   likelihood statistics of the first {cut} tokens into class log-probabilities, added to the ensemble's as
   `argmax(z + (W / T') · log p_head)`, where T' brings the ensemble to the entropy the weight was chosen at.
3. **Apex post-processing** (lumibee's sibling residual and typography rules, lightningv08's version with post-stage
   probabilities){", with areebbb's Fable return" if fr else ""}.

## Credits

* **José Padilla (estopadilla)**: the [0.716]({P716_URL}): the user-turn prefix measured and its member, the robust
  stage, the GLM likelihood stage itself, `ntl-segrun`, its features and the [head recipe]({ESTO_TRAIN}).
* **prvsiyan**: the idea of reading each passage after a prompt-shaped user turn.
* **lightningv08 (Vladislav Lavrentev)**: the [0.704]({FABLE_URL}) this notebook runs, with its Fable routing, and the
  pipeline behind it.
* **Areeb Ali (areebbb)**: the [Fable return rule]({AREEB}){"" if fr else " (not used in this version)"}.
* **sanpier**: the [0.709]({SANPIER}), the first sign that a much stronger blend pays.
* **jamesliebel**: the public GLM-5.3 / GLM-5.3-Flash GGUF segment mirrors.
* Everyone credited in lightningv08's credits section below; each input keeps its own licence. **Built with Llama.**
  Llama 3.1 is licensed under the [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/)
  (Copyright © Meta Platforms, Inc.) and its [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).

## Running it

Attach the inputs below, choose **GPU T4 ×2** and Internet **off**, then *Save Version → Save & Run All* and submit
that version. The three visible test rows only run a fast format preview and the input checks; Kaggle's rerun on the
hidden rows runs everything (about 8.8 hours).
"""
    stage_md = f"""## The GLM likelihood stage, user-turn prefix, {cut} tokens

The next cells are the base's GLM stage with the changes listed at the top: the 0.716's `run_pipeline.py` and
`ntl-segrun` build, the head ({head_what}, W {W:g}), and in `v1_stage.py` the prefix, the 130,000-position budget
{f"and the {cover:.0%} cover cap" if cover else "(cover still 15%)"}.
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
