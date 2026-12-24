"""Publication page for a scored build_bicl757.py fork: the public 0.758 line with Bi-Cluster readers in its base blend.

Our header (the idea, how the readers' inference was rebuilt, the fresh-row evidence, the leaderboard A/B), short notes
before the new cells, the upstream's own section texts and credits, and the scored code cells byte for byte. Published
only if the fork's public LB score is above the Code tab's top at that time (user, 2026-12-21).

    PYTHONPATH=src:kaggle/nlm python kaggle/bicluster/publish_bicl.py <variant> <score> <scored.ipynb> '<json>'

<json>: {"title": "...", "share": 0.5, "lean": true, "top": "0.758", "lb": [["what", "score"], ...]}
Writes kaggle/bicluster/publish/<variant>/ (notebook + kernel-metadata.json, public) for kaggle/tools/quick_save.py.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
U = dict(
    fg="https://www.kaggle.com/code/maratsaratov/0-756-line-qwen3-8-27b-flash-morphology-gate",
    lv="https://www.kaggle.com/code/lightningv08/0-756-qwen3-8-27b-kimi-cross-family-atlas",
    gate="https://www.kaggle.com/code/evereschen/ntl-flash-morphology-gate",
    kozy="https://www.kaggle.com/code/kozykappa/lb-0-757-ntl-probe-calibration-family-atlas",
    banany="https://www.kaggle.com/code/banany338/name-that-llm-0-754-explained-readers-glm-kimi",
    wellkilo="https://www.kaggle.com/code/wellkilo/lb-0-757-name-that-llm-kimi-0-08-atlas",
    csv="https://www.kaggle.com/code/csvyyds/ntl-757-fg-probe008-cross032",
    v24="https://www.kaggle.com/datasets/stupidxie/ntl-v24-assets",
    audit="https://www.kaggle.com/datasets/stupidxie/ntl-e11b-audit-oofs",
    kirderf="https://www.kaggle.com/datasets/kirderf/ntl-proxy-gens",
    colton="https://www.kaggle.com/datasets/coltondowning/ntl-passages-non-claude-classes",
    phi4="https://www.kaggle.com/models/jagatkiran/microsoft-phi-4",
    q14="https://www.kaggle.com/models/qwen-lm/qwen-3",
    mistral="https://www.kaggle.com/models/mistral-ai/mistral-small-24b",
    p764="https://www.kaggle.com/code/omerfarukmerey/0-764-bi-cluster-readers-from-public-weights",
    nf4="https://www.kaggle.com/code/omerfarukmerey/ntl-mistral-nf4",
    p769="https://www.kaggle.com/code/omerfarukmerey/0-769-three-bi-cluster-readers-mistral-nf4",
    gemma="https://www.kaggle.com/models/google/gemma-4",
    dennis="https://www.kaggle.com/code/dennis6886/name-that-llm-glm-review-and-sibling-odds",
    artkoo="https://www.kaggle.com/code/artkoo/0-770-bi-cluster-readers-improved-groups-of-6",
    nf4m="https://www.kaggle.com/datasets/chesteryuan/mistral-small-24b-base-2501-nf4",
    nf4g="https://www.kaggle.com/models/naotaka1128/ntl-gemma4-31b-text-nf4",
)
text = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def header(title, score, share, lean, top, lb):
    kept = ("the Qwen3.8-27B reader, DeBERTa and the n-gram core" if lean else
            "everything except two small members (the Llama-3.1-8B and Qwen2.5-14B read-outs)")
    rows = "\n".join(f"| {a} | {b} |" for a, b in lb)
    time_note = ("The five multi-depth LoRA read-outs of the public base (about 2.7 of its 4.5 hours) are removed and the two "
                 "readers add about half an hour: the scored run took 6 h 37 min, against 7.5-8.8 hours for the public line "
                 "(whose slowest run here ended 11 minutes inside the limit)."
                 if lean else
                 "The two removed members and their 16 GB model copy cost about as much time as the two readers add, so the "
                 "run is as long as the public line's (7.5-8.8 hours).")
    return f"""# {title}

**Public LB {score}** (public notebooks topped out at {top} when this scored) · T4 ×2 · internet off · every input is public

**In short.** A team at 0.771 on the leaderboard (stupidxie's, "Yang Kuang Ou") published the *weights* of the readers
in their pipeline and a full description of it, but no inference code, and no public notebook used them. This notebook
rebuilds the inference for two of those readers from their `meta.json` files, checks it, and mixes them into the base
blend of the public 0.758 line. On passages that neither side was trained on, **each of these readers alone is more
accurate than the whole public base ensemble**, and the mix is 3.5 to 5 points better. Everything after the base blend
(the GLM and Kimi likelihood stages, the class-tag reader, ATLAS, the reviews, the Flash gate) is the public line,
unchanged.

## 1. The readers

* **Where they come from.** [stupidxie/ntl-v24-assets]({U['v24']}) (CC0) holds five "Bi-Cluster" reader checkpoints;
  [stupidxie/ntl-e11b-audit-oofs]({U['audit']}) holds the team's pipeline spec with every weight and temperature. This
  notebook uses the two smallest readers: [Phi-4]({U['phi4']}) and [Qwen3-14B-Base]({U['q14']}), each with a LoRA
  (rank 32 on every linear layer) and two linear heads.
* **What a reader does.** It reads all answers to one prompt *together*. The pipeline already groups the test passages
  by prompt; each group (up to four passages) becomes one sequence

  `Instruction: Compare the responses to the same prompt and identify the language model that generated each response.`
  `[Response 1] passage 1 [/Response]<eos> [Response 2] passage 2 [/Response]<eos> ...`

  and the model reads it **without the causal mask**, so every token sees every passage of its prompt. For each
  passage, the state at its `<eos>` and the mean state over its own tokens are taken at eight depths, each through its
  own LayerNorm, concatenated and scaled by 0.25. A `plain` head classifies that vector; a `centered` head classifies
  the vector minus the mean of its cluster (what this answer does differently from the other answers to the same
  prompt).
* **How the inference was rebuilt.** The token ids of the header and the response markers, the depths, the pooling and
  the scale are in `meta.json`; the rest follows the public multi-depth LoRA readers of this competition, which these
  readers extend. The open choices were settled by measuring the published heads on training passages the checkpoints
  had seen (the right forward must classify them well):

  | Forward (Phi-4 reader, 305 train passages in clusters of 2-4) | Accuracy |
  |---|---:|
  | **no causal mask, whole cluster visible, positions running through the cluster** | **0.833** |
  | no causal mask, but passages do not see each other | 0.761 |
  | one passage per sequence | 0.780 |
  | causal mask | 0.656 |
  | positions restarting at every passage | 0.151 |

  Block order `[eos blocks, mean blocks]` 0.83 against 0.77 interleaved; last depth taken after the model's final norm;
  centring with the factor sqrt(k / (k - 1)) for a cluster of k (centred-head loss 0.55 against 0.67 without it).
* **A real hold-out.** [kirderf/ntl-proxy-gens]({U['kirderf']}) has exact generations of 12 of the 18 classes made on
  12-12..21 December, after these checkpoints and every member of the public pipeline were trained: 623 prompts nobody
  has seen. On 1,460 of those passages, 1-4 answers per prompt as in the hidden test, grouped by the pipeline itself
  (balanced accuracy over the 12 classes, decision over all 18):

  | Read alone | Balanced accuracy |
  |---|---:|
  | Qwen3.8-27B e162 reader (the strongest public member) | 0.716 |
  | multi-depth LoRA read-outs: Qwen3-14B ×6 / Qwen3-8B ×6 / Llama-3.1-8B ×6 / Qwen3-14B ×2 / Qwen2.5-14B | 0.650 / 0.630 / 0.619 / 0.644 / 0.580 |
  | n-gram SVC / DeBERTa | 0.608 / 0.539 |
  | the public base ensemble, all of the above (after native q8 and Sinkhorn) | 0.728 |
  | **Bi-Cluster reader, Phi-4** (one forward pass) | **0.745** |
  | **Bi-Cluster reader, Qwen3-14B** (one forward pass) | **0.737** |
  | both readers | 0.758 |

## 2. How they enter the pipeline

The readers run after the base members, on the pipeline's own prompt groups. Their log-probabilities are averaged with
the team's published weights (0.118 / 0.154) and temperatures (0.948 / 1.012), the centred head at 0.15, and mixed into
the base blend in log space before the native-q8 step:

`log P' = (1 - s) · log P_blend + s · log P_readers`, with **s = {share}**.

Every later stage reads `P'`. The base blend keeps {kept}. {time_note}

| On the 1,460 fresh passages (final decision of the base stage) | Balanced accuracy |
|---|---:|
| public base | 0.728 |
| readers mixed in at s = 0.3 / 0.5 / 0.7 | 0.755 / 0.763 / 0.766 |
| the same without the Llama-3.1-8B and Qwen2.5-14B members | 0.757 / 0.766 / 0.767 |
| lean base (27B reader + DeBERTa + n-gram core) with the readers at 0.3 / 0.5 / 0.7 | 0.768 / 0.779 / 0.777 |

At s = 0.5 the gain over the public base is +0.035 (bootstrap over prompts: +0.021 to +0.049); 138 decisions change,
82 become right and 28 wrong. It holds at every group size, including passages that are alone in their prompt
(0.713 → 0.760). A second fresh set, [coltondowning's]({U['colton']}) 1,076 passages of the 12 non-Claude classes
(GLM, Kimi and Gemini 3.7 Flash included; a much harder set for every model), agrees: public base 0.459, readers mixed
in 0.494, lean base with the readers 0.515, no class worse, and every GLM passage still enters the GLM likelihood queue.
Two classes are in neither set (claude-fable-5, qwen3.8-max), and the later stages could not be run on them: the
leaderboard is the test for those.

## 3. Leaderboard

| Notebook | Public LB |
|---|---:|
{rows}

Each row is one submission; this line scores the same for the same code, so one step of 0.001 is about one public
passage.

## 4. Engineering notes

* **No causal mask without touching the model code**: while a reader runs, `torch.nn.functional.scaled_dot_product_attention`
  is wrapped so that the attention mask is the reader's own (one block per prompt cluster). A self-test confirms that
  a change in passage 2 moves passage 1's states only with the override on.
* **Packing**: several clusters go through the model in one forward, with a block-diagonal mask and positions
  restarting per cluster; it equals reading them one by one (to 2e-7 on a small model).
* **Two T4s, both busy**: a 14B model in fp16 needs both GPUs (half of the layers on each, the embedding table on the
  CPU). One forward at a time leaves each GPU idle half of the time, so two threads read packs at once and each GPU
  holds one pack at a time: 880-900 tokens per second instead of 425, about 16 minutes per reader for 4,000 passages.
* **One process per reader** (`bicl_worker.py`): with the reader loaded inside the pipeline's process, a block of
  13.5 GiB per GPU stayed reserved and the 27B stage could no longer start. A subprocess returns everything.
* **Fail-safe**: a reader that cannot load, runs out of memory or would start too late is skipped and logged; without
  readers the notebook is the public line. The commit run (three visible rows) loads both readers and checks them on
  training passages (0.849 and 0.887), so mounts, weights and the forward are tested on the scoring image.

## 5. What did not help

* The team's Mistral-Small-24B reader (4-bit, run-time LoRA) reads the fresh passages as well as the two used here
  (0.744), but adds nothing once they are in, and its base takes half an hour to load.
* The team's Gemini-Flash specialist changed one or two passages at any weight.
* On the public line itself: the Flash gate and a lower Kimi probe weight add once (0.757 → 0.758); probe weights 0.05,
  0.07 and 0.08, either cross-family review and the prompt-peer review all score 0.758.

## Credits

* **stupidxie and team "Yang Kuang Ou"** (stupidxie, yangkuangou, derrickkwan, isahht): the Bi-Cluster readers, their
  [weights]({U['v24']}) and the [pipeline spec]({U['audit']}) that made this possible. All the reader quality is theirs;
  this notebook only rebuilds the forward.
* **Vladislav Lavrentev (lightningv08)**: the [0.756 pipeline]({U['lv']}) that everything else here is.
  **Marat Saratov**: the [0.756 line + Flash Morphology Gate]({U['fg']}) notebook this one starts from.
  **evereschen**: the [Flash Morphology Gate]({U['gate']}). **Kydyrbek Kozykorpesh (kozykappa)**,
  **banany338** and **sssskilo (wellkilo)**: the [lower]({U['kozy']}) [Kimi probe]({U['banany']}) [weight]({U['wellkilo']}).
  **csvyyds**: the first public [0.758]({U['csv']}) with the same two levers.
* **kirderf** and **coltondowning**: the fresh generations ([1]({U['kirderf']}), [2]({U['colton']})) used as hold-outs.
* Everyone credited in lightningv08's credits section at the end of this notebook; each input keeps its own licence.
  **Built with Llama.** Llama 3.1 is licensed under the [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/)
  (Copyright © Meta Platforms, Inc.) and its [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).

## Running it

Attach the inputs below, choose **GPU T4 ×2** and Internet **off**, then *Save Version → Save & Run All* and submit that
version. The three visible test rows only run a format preview, the input checks and the readers' self-check; Kaggle's
rerun on the hidden rows runs everything.
"""


def header3(title, score, top, lb):
    """The three-reader notebook (the 0.764 + the Mistral-Small-24B reader from an NF4 copy)."""
    rows = "\n".join(f"| {a} | {b} |" for a, b in lb)
    return f"""# {title}

**Public LB {score}** (best public notebook when this scored: {top}) · T4 ×2 · internet off · every input is public

**In short.** This is our [0.764 notebook]({U['p764']}) with one more reader. A team at 0.771 (stupidxie's, "Yang Kuang
Ou") published the *weights* of the "Bi-Cluster" readers of their pipeline and a full description of it, but no
inference code. The 0.764 notebook rebuilt the inference for two of those readers (Phi-4 and Qwen3-14B) from their
`meta.json` files and mixed them into the base blend of the public 0.758 line. Here the team's **Mistral-Small-24B**
reader joins them. It is the reader their own pipeline weights highest, but its base took 34 minutes to load from the
Kaggle model (47 GB read and quantised to 4 bits on the fly). A 4-bit copy saved once
([this small notebook]({U['nf4']})) loads in one to seven minutes, which makes a third reader affordable inside the
9-hour limit: **0.764 → {score}**.

## 1. What changed from the 0.764 notebook

* **A third reader** in the cell that lists the readers: `cluster_mistral24b_soup_v20_v18r_final` from
  [stupidxie/ntl-v24-assets]({U['v24']}), with the weight and temperature of the team's
  [published spec]({U['audit']}). The three readers are averaged with weights 0.118 (Phi-4) / 0.154 (Qwen3-14B) /
  0.299 (Mistral-24B), so Mistral carries about half of the readers' vote.
* **4-bit loading with the LoRA applied at run time** (`bicl_reader.py`: `load_model_4bit`, `attach_lora`). The two
  14B readers run in fp16 with their LoRA merged into the weights. A 24B model does not fit two T4s in fp16, so it runs
  in NF4 (bitsandbytes, from the wheel shipped with the public 27B reader assets), and the LoRA is added by a hook on
  every adapted linear layer: `out + scale · B(A x)`. On a small model this equals the merged LoRA to 1e-6.
* **The NF4 copy** of [Mistral-Small-24B-Base-2501]({U['mistral']}) (Apache 2.0), attached as the output of
  [ntl-mistral-nf4]({U['nf4']}): the same weights the on-the-fly quantisation gives, saved once.

Every other code cell is the 0.764 notebook's: the lean base (Qwen3.8-27B reader, DeBERTa, n-gram core), the readers'
share of 0.7 in the base blend, native q8, and every later stage of the public line (GLM and Kimi likelihood stages,
class-tag reader, ATLAS, reviews, Flash gate). The code cells below are byte for byte the version that scored {score}.

## 2. The readers, briefly

A Bi-Cluster reader reads all answers to one prompt *together*. The pipeline already groups the test passages by
prompt; each group (up to four passages) becomes one sequence

`Instruction: Compare the responses to the same prompt and identify the language model that generated each response.`
`[Response 1] passage 1 [/Response]<eos> [Response 2] passage 2 [/Response]<eos> ...`

read **without the causal mask**, so every token sees every passage of its prompt. For each passage, the state at its
`<eos>` and the mean state over its own tokens are taken at eight depths, each through its own LayerNorm, concatenated
and scaled by 0.25. A `plain` head classifies that vector and a `centered` head classifies the vector minus the mean of
its cluster. None of this came with code: the layout is in each checkpoint's `meta.json`, and the open choices were
settled by measuring the published heads on training passages the checkpoints had seen (Phi-4 reader: 0.83 with the
whole cluster visible and no causal mask, 0.76 when passages do not see each other, 0.66 with the causal mask, 0.15
with positions restarting at every passage). The [0.764 notebook]({U['p764']}) has the full account.

The readers' log-probabilities are averaged with the published weights and temperatures and mixed into the base blend
in log space before the native-q8 step, `log P' = 0.3 · log P_blend + 0.7 · log P_readers`, so every later stage reads
the mixed blend.

## 3. What the readers are worth

[kirderf/ntl-proxy-gens]({U['kirderf']}) has exact generations of 12 of the 18 classes made after these checkpoints and
every member of the public pipeline were trained. On 1,460 of those passages, 1-4 answers per prompt as in the hidden
test and grouped by the pipeline itself (balanced accuracy over the 12 classes, decision over all 18):

| Read alone | Balanced accuracy |
|---|---:|
| Qwen3.8-27B e162 reader (the strongest member of the public base) | 0.716 |
| the public base ensemble, all members (after native q8 and Sinkhorn) | 0.728 |
| Bi-Cluster reader, Phi-4 (fp16) | 0.745 |
| Bi-Cluster reader, Qwen3-14B (fp16) | 0.737 |
| **Bi-Cluster reader, Mistral-Small-24B (NF4)** | **0.744** |
| the two 14B readers together | 0.758 |
| **all three readers together** | **0.766** |

A caution that cost us a day: mixed into the base blend, the third reader made *no visible difference* on these
passages (0.772 with it, 0.777 without; one point is about the noise of 1,460 passages), so we first set it aside. On
the leaderboard it is the largest single step since the readers themselves. A hold-out of this size can show that a
reader works; it cannot rank changes that are worth half a point.

## 4. Leaderboard

| Notebook | Public LB |
|---|---:|
{rows}

Each row is one submission. This line scores the same for the same code, so the steps are real, but one step of 0.001
is about one public passage.

## 5. Engineering notes

* **Run time.** The Mistral reader adds its load (51 s from a local disk, about 7 minutes from the notebook-output
  mount in the commit run) and about 20 minutes of reading for 4,000 passages. The two-reader notebook ran 6 h 37 min
  to 8 h 13 min depending on the session, so this one is closer to the limit on a slow session; on the base that keeps
  the five multi-depth LoRA read-outs, the readers do not fit (two of three such runs exceeded 9 hours).
* **No causal mask without touching the model code**: while a reader runs, `torch.nn.functional.scaled_dot_product_attention`
  is wrapped so that the attention mask is the reader's own (one block per prompt cluster); a self-test confirms it.
* **Packing and two threads**: several clusters share one forward (block-diagonal mask, positions restarting per
  cluster), and two threads keep both T4s busy (one pack per GPU at a time): about 880 tokens per second for the fp16
  readers and 500 for the NF4 one.
* **One process per reader** (`bicl_worker.py`), so each reader's GPU memory is fully returned before the next stage.
* **Fail-safe**: a reader that cannot load, runs out of memory or would start too late is skipped and logged. The
  commit run (three visible rows) loads all three readers and checks them on training passages (0.849 / 0.887 / 0.887).

## 6. What did not help

* **One author per prompt, exactly**: moving each prompt group to the exact marginals of "all authors distinct" scored
  **0.753** (-0.011), although both fresh sets liked it. Those sets have one answer per model per prompt; the hidden
  test evidently does not behave that way.
* **A lower weight for the GPT class-tag reader** (0.30 instead of 0.60): 0.762. On the fresh passages the tag reader
  looked harmful next to the readers; the board says keep it.
* **More or less of the readers**: share 0.5 → 0.762, 0.85 → 0.763; 0.7 is the peak for two readers.
* The team's Gemini-Flash and Claude specialists, and a second reading of every cluster in reverse order: no gain on
  the fresh passages, not submitted.

## Credits

* **stupidxie and team "Yang Kuang Ou"** (stupidxie, yangkuangou, derrickkwan, isahht): the Bi-Cluster readers, their
  [weights]({U['v24']}) and the [pipeline spec]({U['audit']}). All the reader quality is theirs; these notebooks only
  rebuild the forward. **Mistral AI**: [Mistral-Small-24B-Base-2501]({U['mistral']}), Apache 2.0.
* **Vladislav Lavrentev (lightningv08)**: the [0.756 pipeline]({U['lv']}) that everything after the base blend is.
  **Marat Saratov**: the [0.756 line + Flash Morphology Gate]({U['fg']}) notebook our fork starts from.
  **evereschen**: the [Flash Morphology Gate]({U['gate']}). **Kydyrbek Kozykorpesh (kozykappa)**, **banany338** and
  **sssskilo (wellkilo)**: the [lower]({U['kozy']}) [Kimi probe]({U['banany']}) [weight]({U['wellkilo']}).
* **kirderf** and **coltondowning**: the fresh generations ([1]({U['kirderf']}), [2]({U['colton']})) used as hold-outs.
* Since the 0.764 was published, several forks have moved the public line to 0.768 (areebbb, ozertuu, dennis6886,
  csvyyds, lightningv08). This notebook does not contain their changes: it is the 0.764 plus the third reader, so the
  two directions have not been combined here.
* Everyone credited in lightningv08's credits section at the end of this notebook; each input keeps its own licence.
  **Built with Llama.** Llama 3.1 is licensed under the [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/)
  (Copyright © Meta Platforms, Inc.) and its [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).

## Running it

Attach the inputs below (the output of [ntl-mistral-nf4]({U['nf4']}) among them), choose **GPU T4 ×2** and Internet
**off**, then *Save Version → Save & Run All* and submit that version. The three visible test rows only run a format
preview, the input checks and the readers' self-check; Kaggle's rerun on the hidden rows runs everything.
"""


def header4(title, score, top, lb):
    """The four-reader notebook (the 0.769 + the Gemma-4 31B reader, without the native-q8 step). Its two NF4 copies are
    outputs of private kernels (the user asked for this notebook only, 2026-12-24), so the page says how to make them."""
    rows = "\n".join(f"| {a} | {b} |" for a, b in lb)
    return f"""# {title}

**Public LB {score}** (best public notebook when this scored: {top}; [0.770]({U['artkoo']}) when it was published) · T4 ×2 ·
internet off · the scored run took under 5 h 15 min

**In short.** This is our [0.769 notebook]({U['p769']}) with a fourth and larger reader. stupidxie's team ("Yang Kuang
Ou") published the *weights* of five "Bi-Cluster" readers: language models that read all answers to one prompt together
and name the author of each. They came without inference code, which our [0.764 notebook]({U['p764']}) rebuilt. Here four
of the five read the test set: Phi-4, Qwen3-14B, Mistral-Small-24B and, new, **Gemma-4 31B**. The Gemma reader is worth
**+0.006** on the leaderboard (0.767 → {score}, the same notebook without and with it). The time for it comes from
dropping the native-q8 step, about an hour of work that no longer helped once the readers were in.

> **Two inputs are not public.** The 4-bit copies of the Mistral and Gemma bases are outputs of two private notebooks of
> ours, so a fork of this page does not run as it is. They contain nothing but public models in NF4. Section 7 links
> public copies made by others and says how to make your own.

## 1. What changed from the 0.769 notebook

| | 0.769 notebook | this notebook |
|---|---|---|
| Readers | Phi-4, Qwen3-14B, Mistral-24B | the same + **Gemma-4 31B** |
| Reader weights | 0.118 / 0.154 / 0.299 | 0.150 / 0.123 / 0.299 / 0.265 |
| Share of the readers' vote | 21 / 27 / 52 % | 18 / 15 / 36 / 32 % |
| Native-q8 step after the blend | share 0.40 | off (about 62 minutes less) |

* **The Gemma reader** is `cluster_gemma4_31b_soup3_v21r_final` from [stupidxie/ntl-v24-assets]({U['v24']}), with the
  weight and temperature of the team's [published spec]({U['audit']}).
* **Phi-4 against Qwen3-14B**: their two weights keep their sum and are split 55 / 45, which public forks of the 0.764
  notebook found first ([dennis6886]({U['dennis']})).
* **Everything else is the same**: the lean base (Qwen3.8-27B reader, DeBERTa, n-gram core), the readers' share of 0.7 in
  the base blend, and every later stage of the public line (GLM and Kimi likelihood stages, class-tag reader, ATLAS,
  reviews, Flash gate). The code cells below are byte for byte the version that scored {score}.

## 2. A 31B reader on two T4s

* **Only the text model.** Gemma-4 31B is a 58 GiB multimodal checkpoint. The reader's LoRA was trained on its language
  model, so the copy keeps that part alone: 18 GiB in NF4. The LoRA (410 pairs) is added at run time by a hook on every
  adapted linear layer, `out + scale · B(A x)`, as for the Mistral reader.
* **Uneven split.** GPU 0 also holds the 2.8 GiB embedding table, so it gets 26 of the 60 layers and GPU 1 gets 34. The
  peak in the commit run's check is 11.3 / 10.4 GiB.
* **Copy first, then load.** Notebook outputs are mounted over the network, and `from_pretrained` reads them slowly.
  Eight parallel readers bring the 18 GiB to local disk in about a minute and a half, and the model loads from there.
* **The sliding windows do not matter here.** 50 of Gemma-4's 60 layers attend within a 1,024-token window, and the
  checkpoint does not say whether its training kept that. On 143 training passages the loss is 0.5389 with the whole
  cluster visible, 0.5389 with the 1,024 window and 0.5404 with a 512 window, so the whole cluster stays visible.
* **A check that cannot fail silently.** The readers work without the causal mask, through a wrapper around
  `scaled_dot_product_attention`. A model that attends another way would be read causally and just score badly, so every
  forward now verifies that each layer's attention went through the wrapper.
* **Speed**: about 345 tokens per second (Mistral 500, the two fp16 14B readers 880), or 33 minutes for the hidden test.

## 3. The readers, briefly

A Bi-Cluster reader reads all answers to one prompt *together*. The pipeline already groups the test passages by
prompt; each group (up to four passages) becomes one sequence

`Instruction: Compare the responses to the same prompt and identify the language model that generated each response.`
`[Response 1] passage 1 [/Response]<eos> [Response 2] passage 2 [/Response]<eos> ...`

read **without the causal mask**, so every token sees every passage of its prompt. For each passage, the state at its
`<eos>` and the mean state over its own tokens are taken at eight depths, each through its own LayerNorm, concatenated
and scaled by 0.25. A `plain` head classifies that vector and a `centered` head classifies the vector minus the mean of
its cluster. The layout is in each checkpoint's `meta.json`; the open choices were settled by measuring the published
heads on training passages the checkpoints had seen, and the [0.764 notebook]({U['p764']}) has that account.

The readers' log-probabilities are averaged with the weights above and mixed into the base blend in log space,
`log P' = 0.3 · log P_blend + 0.7 · log P_readers`, and every later stage reads the mixed blend.

## 4. Leaderboard

| Notebook | Public LB |
|---|---:|
{rows}

Each row is one submission. The same code scores the same on this line, but 0.001 is only a couple of passages: the two
steps from the large readers (+0.005 and +0.006) are the ones to trust, and the 0.002 between 0.769 and 0.767 is not.

## 5. What a hold-out could and could not tell

On 1,460 [fresh passages]({U['kirderf']}) generated after these checkpoints were trained (12 of the 18 classes), the
Phi-4, Qwen3-14B and Mistral readers alone reach a balanced accuracy of 0.745, 0.737 and 0.744, against 0.728 for the
whole public base ensemble. So each reader clearly works. But mixed into the base blend, the Mistral reader showed *no*
gain on those passages, and on the leaderboard it was worth +0.005. A hold-out of this size can show that a reader works;
it cannot rank changes worth half a point. The Gemma reader was therefore only checked for a correct forward (0.839 on
143 training passages it had seen, against 0.85 to 0.89 for the other three on a smaller sample) and then given a slot.

The native-q8 step was the opposite case. After the readers it moved the same hold-out from 0.781 to 0.779, so its hour
was free to spend.

## 6. Also tried

* **A smaller native-q8 step instead of none** (share 0.20, three readers, 55 / 45): 0.763. With four readers it ran past
  the 9-hour limit.
* **One author per prompt, exactly**: moving each prompt group to the exact marginals of "all authors distinct" scored
  0.753 on the two-reader notebook, 0.011 lower, although the hold-outs liked it.
* **Run time is a lottery.** This run took under 5 h 15 min; a three-reader version that does less work exceeded 9 hours
  on the same day. If yours times out, submit it again before changing it.

## 7. Running it

1. **Get the two model copies.** Either attach public ones, [chesteryuan's Mistral]({U['nf4m']}) and
   [naotaka1128's Gemma-4 text model]({U['nf4g']}), and point the `_bases["mistral"]` and `_bases["gemma"]` lines at
   their folders. They use double quantisation, ours do not, and we have not scored with them. Or make your own (once,
   35 to 45 minutes each on T4 ×2): load [Mistral-Small-24B-Base-2501]({U['mistral']}) and [Gemma-4 31B]({U['gemma']}) with bitsandbytes in NF4 (fp16 compute,
   no double quantisation) and `save_pretrained` them to folders named `mistral-nf4` and `gemma-nf4`, with the tokenizer
   files next to the weights. For Gemma, save only the `language_model` part, with the quantisation settings kept in its
   `config.json`. Any notebook output or dataset will do: the cell after the input checks looks for
   `mistral-nf4/config.json` and `gemma-nf4/config.json` anywhere under `/kaggle/input`, and stops if one is missing.
2. **Attach them with the inputs below**, choose GPU T4 ×2 and Internet off, then *Save Version → Save & Run All* and
   submit that version. The three visible test rows only run a format preview, the input checks and a self-check of the
   two large readers on training passages (0.887 for Mistral, 0.868 for Gemma); Kaggle's rerun on the hidden rows runs
   everything. A reader that cannot load, runs out of memory or would start too late is skipped and logged.

## Credits

* **stupidxie and team "Yang Kuang Ou"** (stupidxie, yangkuangou, derrickkwan, isahht): the Bi-Cluster readers, their
  [weights]({U['v24']}) and the [pipeline spec]({U['audit']}). All the reader quality is theirs; these notebooks only
  rebuild the forward. **Google**: [Gemma-4 31B]({U['gemma']}), and **Mistral AI**:
  [Mistral-Small-24B-Base-2501]({U['mistral']}), both Apache 2.0.
* **Vladislav Lavrentev (lightningv08)**: the [0.756 pipeline]({U['lv']}) that everything after the base blend is.
  **Marat Saratov**: the [0.756 line + Flash Morphology Gate]({U['fg']}) notebook our fork starts from.
  **evereschen**: the [Flash Morphology Gate]({U['gate']}). **Kydyrbek Kozykorpesh (kozykappa)**, **banany338** and
  **sssskilo (wellkilo)**: the [lower]({U['kozy']}) [Kimi probe]({U['banany']}) [weight]({U['wellkilo']}).
  **dennis6886**: the [55 / 45 split]({U['dennis']}) of the two 14B readers.
* **kirderf** and **coltondowning**: the fresh generations ([1]({U['kirderf']}), [2]({U['colton']})) used as hold-outs.
* Everyone credited in lightningv08's credits section at the end of this notebook; each input keeps its own licence.
  **Built with Llama.** Llama 3.1 is licensed under the [Llama 3.1 Community License](https://www.llama.com/llama3_1/license/)
  (Copyright © Meta Platforms, Inc.) and its [Acceptable Use Policy](https://www.llama.com/llama3_1/use-policy/).
"""


READER_MD = """## The Bi-Cluster readers

`bicl_reader.py` is the reader (sequence layout, attention override, pooling, heads, packing, two-thread reading);
`bicl_worker.py` runs one reader in its own process. The checkpoints, weights and temperatures are set in the cell
after the input checks above.
"""
INFER_MD = """## The base ensemble, with the readers mixed in

`infer.py` is lightningv08's, with three additions: the `bicl` member type (starts `bicl_worker.py`, reads its result),
`bicl_mix` (the log-space mix into the base blend) and the arguments `--bicl_share` / `--bicl_twin`.
"""


def build(variant, score, scored, opts):
    nb = json.loads(Path(scored).read_text(encoding="utf-8"))
    cells = [dict(c, source=text(c)) for c in nb["cells"]]
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    codes = [c["source"] for c in cells if c["cell_type"] == "code"]
    assert cells[0]["cell_type"] == "markdown" and cells[0]["source"].startswith(f"# {variant}"), cells[0]["source"][:60]
    title = opts["title"]
    assert 5 <= len(title) <= 50, (title, len(title))
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    one = lambda start: next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and c["source"].startswith(start))
    r, inf = one("%%writefile bicl_reader.py"), one("%%writefile infer.py")
    assert r < inf
    by_readers = {3: header3, 4: header4}.get(opts.get("readers"))
    head = by_readers(title, score, opts["top"], opts["lb"]) if by_readers else \
        header(title, score, opts["share"], opts["lean"], opts["top"], opts["lb"])
    out = [md(head)] + cells[1:r] + [md(READER_MD)] \
        + cells[r:inf] + [md(INFER_MD)] + cells[inf:]
    assert [c["source"] for c in out if c["cell_type"] == "code"] == codes, "code cells must stay byte for byte"
    meta = json.loads((HERE / variant / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update(title=title, is_private=False)
    dest = HERE / "publish" / variant
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{variant}.ipynb").write_text(json.dumps(dict(nb, cells=out), indent=1, ensure_ascii=False), encoding="utf-8")
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"publish/{variant}: title {title!r} ({len(title)} chars), {len(out)} cells, header {len(out[0]['source'])} chars, "
          f"{len(meta['dataset_sources'])} datasets, {len(meta['model_sources'])} models")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4]))
