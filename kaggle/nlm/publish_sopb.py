"""Publication page for ntl-sopb (build_sopb.py): ranjeet258's public 0.720 (Sibling Odds) with the GLM-stage head of
lumibee's public NTL Kiro v66 PB115 Hybrid Apex ported in. Our header, a note before each changed cell, the 0.720's own
cells byte for byte (its long documentation cells trimmed for Kaggle's 1 MB limit, as in the scored version).
Published only if the LB score beats the Code tab's top (user, 2026-11-19).

    python kaggle/nlm/publish_sopb.py <score> <scored.ipynb> [--title "..."] [--lb "ranjeet=0.720,v66=0.721"]

Writes kaggle/nlm/publish/ntl-sopb/ (notebook + kernel-metadata.json, public) for kaggle/tools/quick_save.py.
"""
import json
import sys
from pathlib import Path

from build_l681 import text
from build_sopb import PB115_SETUP, STAGE_CELL, TOKFEAT, URL, V66_URL

HERE = Path(__file__).resolve().parent
VARIANT = "ntl-sopb"
K = "https://www.kaggle.com"
DENNIS = f"{K}/code/dennis6886/glm-user-prefix-guarded-fable-return"
ESTO = f"{K}/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix"
GOODPJW = f"{K}/code/goodpjw2008/name-that-llm-user-prefix-calibrated-glm-clock"
PB115_DS = f"{K}/datasets/lumibee/ntl-prefixb-full-115"


def head_md(score, title, lb):
    return f"""# {title}

**Public LB {score}** · ranjeet258's [Name That LLM | Sibling Odds]({URL}) (0.720) with one change: the GLM-stage head
of lumibee's [NTL Kiro v66 PB115 Hybrid Apex]({V66_URL}) · T4 ×2 · internet off · every input is public

**In short.** The 0.720 reads the most GLM-like test passages under GLM-5.3-Flash and GLM-5.3 and turns 54 likelihood
statistics of their first 160 tokens into an 18-class member (one logistic regression), blended into the stack.
lumibee's v66 replaced that member by **PB-115**: the same 54 statistics plus 61 token-aligned ones (per model: means
over high- and low-entropy tokens, the first and last 32 tokens, z-score quantiles; and 35 paired statistics of the
per-token Flash − GLM-5.3 differences), fitted at run time on his public
[Prefix-B train features]({PB115_DS}) as 55% logistic regression + 45% LightGBM (3 seeds), with a second, direct
3-class head (other / GLM-5.3 / GLM-5.3-Flash) whose log-odds make up a quarter of the blend and leave the order of the
16 other classes untouched.

v66 changed several other things at the same time (the comp stack off, other V1 cost constants, a broader Fable return,
no sibling odds). **This notebook ports only the head**, verbatim, into the 0.720 and keeps everything else as the 0.720
has it. Our out-of-fold checks said the head is the part that should transfer:

| check (vs the 0.720's head, on a replay of the 0.720's whole stage and post-processing) | gain |
|---|---:|
| 4 fold splits, one GLM-5.3 run | +0.0007 / −0.0015 / +0.0011 / +0.0015 |
| test-like draws (1-3 passages per prompt) | +0.005 |
| **head fitted on one GLM-5.3 run, scored on another** (the hidden test is always a new run) | **+0.0020 / +0.0025** |
| fitted on lumibee's own train run, scored on ours (how this notebook uses it) | +0.0015 to +0.0041 |

The cross-run line matters most: GLM-5.3's batched decode leaves run-to-run noise in the likelihoods (about 1% of
passages are visibly corrupted), and a head is only useful if it survives a new run. The broader Fable return looked
even better on the same replay (+0.004), but the public board has disagreed with that replay on return rules before
([goodpjw2008]({GOODPJW}) used it on dennis6886's 0.719 line and that team's best is 0.718), so it is not in here.

## Leaderboard

| Notebook | Public LB |
|---|---:|
| estopadilla's [0.716]({ESTO}): robust GLM stage + user-turn prefix | 0.716 |
| dennis6886's [guarded Fable return]({DENNIS}) | 0.719 |
| ranjeet258's [Sibling Odds]({URL}) (this notebook's base; identical copies score 0.719-0.721) | {lb.get('ranjeet', '0.720')} |
| lumibee's [v66 PB115 Hybrid Apex]({V66_URL}) (team best) | {lb.get('v66', '0.721')} |
| **this notebook**: the 0.720 + v66's GLM head | **{score}** |

Identical code scores within about ±0.001 here from run to run, so read single steps with care.

## What changed, cell by cell

Four code cells differ from the 0.720, each preceded by a note: the two input checks list lumibee's dataset, the setup
cell finds it (`PB115_DIR`), the stage file `prefix_variant_stage.py` is v66's (PB-115 head, hybrid blend, the
post-stage log-probs written through `--post-logits` for the sibling-odds step as before), and the V1 cell writes v66's
token-feature module, passes the new options and runs v66's commit smoke test. Nothing else differs.

## Credits

* **RanJeet Gupta (ranjeet258)**: [Sibling Odds]({URL}), the notebook this one runs.
* **lumibee**: the PB-115 head and hybrid blend ([v66]({V66_URL}), [features]({PB115_DS})), and the sibling residual
  post-processing the whole line uses.
* **dennis6886**: the guarded Fable return. **José Padilla (estopadilla)**: the robust likelihood stage, the
  user-turn prefix, `ntl-segrun` and its features. **prvsiyan**: reading each passage after a prompt-shaped user turn.
* **alexchilton, feiyu26, lightningv08, lbjyang, ozertuu, CHEN Han, nuridudak, Nishant Dahal, dhruvtibarewal,
  Lucas Boesen** and everyone credited in the cells below, for the stack the stage runs on.
* **jamesliebel**: the GLM-5.3 / GLM-5.3-Flash GGUF segment mirrors; **Z.ai** for the open GLM-5.3 weights; llama.cpp /
  ggml (MIT).
* Each input keeps its own licence. **Built with Llama.** Llama 3.1 is licensed under the
  [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/) (Copyright © Meta Platforms, Inc.) and its
  [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).

## Running it

Attach the inputs below, choose **GPU T4 ×2** and Internet **off**, then *Save Version → Save & Run All* and submit
that version. The three visible test rows only run a fast format preview and the input checks (including v66's PB-115
smoke test); Kaggle's rerun on the hidden rows runs everything (about 8.8 hours).

**From the next cell on, the text is ranjeet258's and the earlier authors' (some long documentation cells are shortened
to fit Kaggle's 1 MB limit; see the linked originals); "we" and "our" there mean those authors.**
"""


NOTES = [
    (lambda s: PB115_SETUP in s, "**Changed (from v66):** the last three lines find lumibee's PB-115 train features."),
    (lambda s: s.startswith(STAGE_CELL), "**Changed (from v66):** the V1 stage file is lumibee's v66 version: the PB-115 "
     "head fitted at run time, the hybrid blend (0.75 × 18-class + 0.25 × GLM-pair log-odds), and the post-stage "
     "log-probs written through `--post-logits`."),
    (lambda s: TOKFEAT in s, "**Changed (from v66):** one added line writes v66's token-feature module next to the stage."),
    (lambda s: "'--pb115-dir', PB115_DIR" in s, "**Changed (from v66):** the stage's command line passes the PB-115 "
     "options (`--post-logits`, `--pb115-dir`, `--train-csv`, `--hybrid-alpha 0.25`), and the commit-only block before "
     "the preview is v66's end-to-end smoke test of the new head."),
]


def build(score, scored, title=None, lb=None):
    nb = json.loads(Path(scored).read_text(encoding="utf-8"))
    built = json.loads((HERE / VARIANT / f"{VARIANT}.ipynb").read_text(encoding="utf-8"))
    codes = [text(c) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes == [text(c) for c in built["cells"] if c["cell_type"] == "code"], "scored code differs from the build"
    title = title or f"{score} | Sibling Odds + PB-115 Hybrid GLM Head"
    assert 5 <= len(title) <= 50, (title, len(title))
    cells = list(built["cells"])
    assert text(cells[0]).startswith(f"# {VARIANT}")
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    out, used = [md(head_md(score, title, lb or {}))], set()
    for c in cells[1:]:
        if c["cell_type"] == "code":
            for j, (hit, note) in enumerate(NOTES):
                if hit(text(c)):
                    out.append(md(note))
                    used.add(j)
        out.append(c)
    assert used == set(range(len(NOTES))), used
    nb_out = dict(nb, cells=out)
    assert [text(c) for c in nb_out["cells"] if c["cell_type"] == "code"] == codes
    size = len(json.dumps(nb_out, ensure_ascii=False).encode())
    assert size < 1_000_000, size
    meta = json.loads((HERE / VARIANT / "kernel-metadata.json").read_text(encoding="utf-8"))
    slug = title.lower()
    slug = "".join(ch if ch.isalnum() else "-" for ch in slug)
    slug = "-".join(p for p in slug.split("-") if p)[:50].rstrip("-")
    meta.update(id=f"omerfarukmerey/{slug}", title=title, is_private=False)
    dest = HERE / "publish" / VARIANT
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{VARIANT}.ipynb").write_text(json.dumps(nb_out, indent=1, ensure_ascii=False), encoding="utf-8")
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"publish/{VARIANT}: {meta['id']}, title {title!r}, {len(out)} cells, {size} bytes, "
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
    build(args[0], args[1], opts.get("--title"), lb)
