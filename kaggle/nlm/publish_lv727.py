"""Publication page for a scored build_lv727.py fork of lightningv08's 0.727 (ntl-lv727cs, ntl-lv727cs-c50): GLM-5.3's
slot-corrupted likelihoods kept out of the PB-115 fit and out of the test-time update (and, for -c50, the stage's cover
cap at 50%). Our header, a note before each changed cell, the 0.727's own cells (its text and credits included) and the
scored code cells byte for byte. Published only if the fork's LB score beats the Code tab's top (user, 2026-11-19).

    python kaggle/nlm/publish_lv727.py <variant> <score> <scored.ipynb> [--title "..."] [--lb "top=0.728,lv727=0.727"]

Writes kaggle/nlm/publish/<variant>/ (notebook + kernel-metadata.json: same kernel, public, new title) for
kaggle/tools/quick_save.py; the scored version keeps its score.
"""
import json
import sys
from pathlib import Path

from build_l681 import text
from build_lv724 import CLEAN, FIT, SKIP
from build_lv727 import COVER, STAGE_CELL, URL

HERE = Path(__file__).resolve().parent
K = "https://www.kaggle.com"
MATH_V12 = f"{K}/code/mathleteutd/name-that-llm-pb115-coverage-sibling-odds?scriptVersionId=373953199"
V66 = f"{K}/code/lumibee/ntl-kiro-v66-pb115-hybrid-apex?scriptVersionId=373265187"
PB115_DS = f"{K}/datasets/lumibee/ntl-prefixb-full-115"
SIB = f"{K}/code/ranjeet258/name-that-llm-sibling-odds?scriptVersionId=372780350"
ESTO = f"{K}/code/estopadilla/0-716-robust-glm-5-3-likelihood-user-prefix"
DENNIS = f"{K}/code/dennis6886/glm-user-prefix-guarded-fable-return"
AREEB = f"{K}/code/areebbb/0-728-the-model-lineup"
OURS_706 = f"{K}/code/omerfarukmerey/0-706-glm-fable-routing-256-token-likelihood"


def snippet():
    fit = "".join(l[4:] + "\n" for l in (FIT[1] + CLEAN).splitlines())
    skip = "".join(l[4:] + "\n" for l in SKIP[1].splitlines())
    return fit, skip


def head_md(variant, score, title, lb):
    c50 = variant.endswith("-c50")
    fit, skip = snippet()
    what = ("two changes: our fix for GLM-5.3's corrupted likelihoods, and the GLM stage's cover cap at 50% (was 40%)"
            if c50 else "one change: our fix for GLM-5.3's corrupted likelihoods")
    cover_md = """
## Change 2: the cover cap at 50%

The stage scores the test passages with the most GLM-5.3 / GLM-5.3-Flash mass under the stack, up to a cap. The cap went from 30%
to 40% in mathleteutd's V12, and that step helped on the board. With sibling odds, the stage's log-probs also decide close calls
*inside* the Claude, GPT and Gemini families, so every extra covered passage is a chance to fix a sibling mix-up, not only a GLM
call. On the same replay, with the fix in:

| cover cap | as deployed | old-prefix runs |
|---|---:|---:|
| 30% | −0.0006 | −0.0005 |
| 40% (the 0.727) | reference | reference |
| **50% (this notebook)** | **+0.0008** (4 of 4 splits > 0) | **+0.0002** (3 of 4) |
| 60% | +0.0010 | +0.0002 |

The cap is only an upper bound: the stage's planner still scores no more passages than fit before its 8.8-hour deadline, so a
higher cap can't overrun the time limit. It just lets the stage use idle time if there is some.
""" if c50 else ""
    rows = [f"| mathleteutd's [V12]({MATH_V12}): PB-115 hybrid at 40% cover + sibling odds | 0.725 |",
            f"| lightningv08's [0.727]({URL}) (this notebook's base: V12 + GSQ 3.5% + hybrid 0.40) | {lb.get('lv727', '0.727')} |",
            f"| areebbb's [0.728 · The Model Lineup]({AREEB}) (lightningv08's V52 code with notes and checks) | {lb.get('top', '0.728')} |"]
    if c50:
        rows.append(f"| our 0.727 + corruption fix (cover 40%) | {lb.get('cs', 'pending')} |")
    rows.append(f"| **this notebook** | **{score}** |")
    table = "\n".join(rows)
    return f"""# {title}

**Public LB {score}** · lightningv08's [0.727 | Qwen3.8-27B + PB115 Hybrid + Sibling Odds]({URL}) with {what} ·
T4 ×2 · internet off · every input is public

## In short

The GLM likelihood stage reads the most GLM-like test passages under GLM-5.3-Flash and GLM-5.3 and turns their token
log-probs into features for lumibee's PB-115 head. **About 1% of GLM-5.3's passages come back corrupted, in every run:** their mean log p
is −5 to −8.5 per token where Flash reads −1.5 to −3, so they look nothing like GLM-5.3 text. It is not the text: it is the decode
batch. Of the 27 worst passages in one of our runs, 20 sat in the first slot of an 8-passage batch, 4 in the second and 3 in the
third, and none in slots 3–7. Two runs in the same order flag the same passages (23 of 26); Flash never shows it. We found it
in every GLM-5.3 run we have, including the public train features this notebook fits on.

So the PB-115 head learns from some garbage rows, and the hidden run garbles its own ~1% of test passages. This notebook keeps
both out:

1. **Clean fit.** PB-115 is fitted at run time on lumibee's [Prefix-B train features]({PB115_DS}). Rows whose
   `d:lp_mean` (Flash minus GLM-5.3 mean log p) is above median + 4 robust sd (MAD × 1.4826) are left out: 42 of 2,699.
2. **Skip at test time.** A selected test passage above median + 6 robust sd (the same train constants, 1.204 here) keeps
   the stack's log-probs, so neither the stage nor sibling odds acts on its corrupted scores.

Nothing else in the pipeline changes. The stage file gets these lines, and the rest of it is the 0.727's (the full cell is below):

```python
# in fit_and_predict_pb115, after the train design matrix is built
{fit}
# in main, after the hybrid delta is computed
{skip}```

## Why we trust it

* **It has moved the board before.** On estopadilla's 0.716 line, the same rule (clean fit + skip) took our build from 0.716 to
  0.718, the same code apart from it.
* **It survives a new GLM run.** The hidden test is always a fresh GLM-5.3 run, so we replay the 0.727's whole stage and
  post-processing out of fold (prompt-grouped folds, our own stack predictions): heads fitted on lumibee's train run and scored
  on our own independent run of the same prefix, exactly as the notebook uses them. Against the 0.727 as published:

| check (vs the 0.727's head, as deployed) | gain |
|---|---:|
| 4 fold splits | **+0.0010** (mean) |
| clean fit without the skip | +0.0003 |
| test-like draws (1–3 passages per prompt; two draw schemes) | +0.0001 / +0.0006 |
| the skip, given the clean fit (draws) | +0.0003 to +0.0007; the fit without the skip came out ahead in only 0–9% of draws |

A second check, which fits and scores on two of our older-prefix runs (13 corrupted rows instead of 42), is slightly negative
(−0.0002 to −0.0005). That fits the size of the problem: the more corrupted the training run, the more the clean fit helps, and
lumibee's public run is the most corrupted we have measured. Even there, the skip helps.
{cover_md}
## Leaderboard

{table}

Identical code moves about ±0.001–0.002 here from run to run, because each GLM-5.3 run is noisy. Read single steps with care.

## Credits

* **lightningv08 (Vladislav Lavrentev)**: the [0.727]({URL}) this notebook runs, the Qwen3.8-27B GSQ3 reader and the pipeline
  behind it.
* **mathleteutd**: [V12]({MATH_V12}), the 40% cover with sibling odds. **goodpjw** measured the GLM timings it uses.
* **lumibee**: the PB-115 features, head and hybrid ([v66]({V66}), [features]({PB115_DS})), and the sibling residual.
* **RanJeet Gupta (ranjeet258)**: [Sibling Odds]({SIB}). **dennis6886**: the [guarded Fable return]({DENNIS}).
  **Areeb Ali (areebbb)**: the guarded-Fable implementation and the 0.696 / 0.728 reproductions.
* **José Padilla (estopadilla)**: the [GLM likelihood stage]({ESTO}), `ntl-segrun`, the user-turn prefix and the likelihood
  head training. **prvsiyan**: the prompt-shaped user turn. **jamesliebel**: the GLM-5.3 / GLM-5.3-Flash GGUF segment mirrors.
  **Z.ai** for the open GLM-5.3 weights; llama.cpp / ggml (MIT).
* Everyone credited in lightningv08's credits section at the end. Each input keeps its own licence. **Built with Llama.**
  Llama 3.1 is licensed under the [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/)
  (Copyright © Meta Platforms, Inc.) and its [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).
* Ours: the corruption finding and rule, the replay checks, this fork (we published the [0.706]({OURS_706}) earlier on this line).

## Running it

Attach the inputs below, choose **GPU T4 ×2** and Internet **off**, then *Save Version → Save & Run All* and submit that
version. The three visible test rows only write a format preview; Kaggle's rerun on the hidden rows runs everything (about
8.8 hours). The stage writes `skipped_corrupt` and the train-run constants (`corrupt`) into `/kaggle/working/v1/report.json`.

**From the next cell on, the text is lightningv08's and the earlier authors'; "I", "we" and "our" there mean them.**
"""


def notes(variant):
    out = [(lambda s: s.startswith(STAGE_CELL), "**Changed (ours):** this stage file is the 0.727's with three additions, "
            "each marked `# ours`: the corruption constants (`CORRUPT`, `SKIP_CORRUPT`), the clean PB-115 fit (train rows "
            "above median + 4 robust sd of `d:lp_mean` left out) and the test-time skip (selected passages above median + 6 "
            "robust sd keep the stack's log-probs).")]
    if variant.endswith("-c50"):
        out.append((lambda s: "'--max-cover', '0.50'" in s, "**Changed (ours):** `--max-cover 0.50` (was 0.40). The planner "
                    "still caps the cover at what fits before the deadline."))
    return out


def build(variant, score, scored, title=None, lb=None):
    nb = json.loads(Path(scored).read_text(encoding="utf-8"))
    built = json.loads((HERE / variant / f"{variant}.ipynb").read_text(encoding="utf-8"))
    codes = [text(c) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes == [text(c) for c in built["cells"] if c["cell_type"] == "code"], "scored code differs from the build"
    assert (COVER in "".join(codes)) != variant.endswith("-c50")
    c50 = variant.endswith("-c50")
    title = title or (f"{score} | GLM-5.3 Corruption Fix + 50% Cover" if c50 else f"{score} | 0.727 + GLM-5.3 Corruption Fix")
    assert 5 <= len(title) <= 50, (title, len(title))
    cells = list(built["cells"])
    assert text(cells[0]).startswith(f"# {variant}")
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    out, used, ns = [md(head_md(variant, score, title, lb or {}))], set(), notes(variant)
    for c in cells[1:]:
        if c["cell_type"] == "code":
            for j, (hit, note) in enumerate(ns):
                if hit(text(c)):
                    out.append(md(note))
                    used.add(j)
        out.append(c)
    assert used == set(range(len(ns))), used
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
