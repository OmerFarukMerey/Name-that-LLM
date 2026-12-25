# Experiments

One script per idea, named `expNNN_<slug>.py` and started from [`template.py`](template.py).
Every experiment uses the same 5-fold prompt-grouped split (`ntl.cv`, seed 42), so CV
numbers in this table are directly comparable. Outputs go to `outputs/expNNN_<slug>/`
(gitignored): `oof.parquet` holds out-of-fold probabilities for later ensembling.

| Exp | Idea | CV balanced acc. | Public LB | Notes |
|---|---|---:|---:|---|
| exp001 | char 1-5 + word 1-2 TF-IDF → logistic regression (train only) | 0.350 | (forum: 0.353) | worst: claude-fable-5 0.12, glm-5.3-flash 0.15 |
| exp002 | pseudo-label refit of the stack's SVC (simulation, 3 folds as test) | stack 0.646 → 0.638 | not submitted | refit SVC worse on non-pseudo rows (0.422 → 0.402); dropped |
| exp003 | stack's 4-view SVC with bigger public pools | pool_v4 0.468 · nuri122k 0.470 · nlm_v5 0.461 | not submitted | pool size is not a lever for the SVC |
| exp004 | stack's SVC: pool rows down-weighted (sample weight) / domain weighting / C | pool w 1.0: 0.468 · 0.5: 0.477 · **0.3: 0.483** · 0.2: 0.483 · domain-w 0.472 · C=1 0.462 · C=0.25 0.476 | v2: 0.621 (anchor only, see INDEX #1) | calibrated T* rises 3.23 → 4.66 at w 0.3, so blend weight scaled ×1.44 |
| exp005 | host C and pool C (= C × pool weight) moved separately; class balance on weighted counts | C .5/w .3: 0.483 [+.005, +.025] · C 1/w .15: 0.485 [+.006, +.027] · C 1/w .3: 0.476 · C .25/w .6: 0.478 · weighted balance: 0.482 | not submitted | [95% paired-prompt bootstrap of the gain over pool w 1]. A plateau at pool C ≈ 0.15, so v2 already sits on it |
| exp006 | pool_v4 rows that are also in fleongg's quality-selected pool at weight 0.3, the rest lower | quality pool alone w .3: 0.490 · drop the rest (w 0): 0.484 · **rest at 0.1: 0.496** [+.016, +.040] · rest .05: 0.496 · .15: 0.495 · quality .5/rest .1: 0.495 · plus the 5k quality rows pool_v4 lacks: 0.496 | v3: 0.622 (anchor only) · **v5 (full stack): 0.640** vs 0.639 unmodified (v4) | vs v2's SVC: [+.004, +.023]. T* 5.31, so blend weight ×1.64. Low-quality rows still help at a small weight |
| exp007 | exp006's weighting ported to lightningv08's pre-fitted SVC (`ntl627-svc-prefit`), refit offline ([`kaggle/lightning/svc_refit`](../kaggle/lightning/svc_refit/refit_svc.py)), shipped as the private dataset omerfarukmerey/ntl-svc627-quality-tiers | same SVC recipe as exp006 (refit with all weights 1 reproduces the published coef to 2e-7) | 6: **0.640** vs 0.641 (V25) · 7: **0.639** vs 0.642 (V28) | fork built by [`kaggle/lightning/build.py`](../kaggle/lightning/build.py); the commit-time self-test checks every change, because the 3-row commit run skips inference |
| exp008 | variants of lightningv08 V28 (0.642) chosen from a survey of every public notebook at 0.635+ ([docs/public_notebooks.md](../docs/public_notebooks.md)): Kirill helper 15% / 12.5%, Qwen3.8-27B 15%, Roman Tamrazov's dual-head 27B, Kirill's rare-class SVC + helper 15%, and an unmodified control | none (mixing shares and full-data heads; no OOF for this ensemble) | LB vs V28's 0.642: helper 15% **0.641**, rare-class SVC + helper 15% **0.639**, dual head **0.642** (2026-10-26); Qwen 15% **0.641**, Qwen 20% **0.640**, control v2 **0.642** (2026-10-27). With Areeb Ali's public Qwen 15% + helper 15% (0.643), only the Qwen share had moved V28 up, and here it does not | built by [`kaggle/lightning/build_variants.py`](../kaggle/lightning/build_variants.py) (+ `variants_dual.py`, `variants_rare.py`); every variant passed its Kaggle commit self-test. All are near-noise changes; read them against the control |
| exp009 | training track, phase 1: LoRA sequence classifier (r 16, 2 epochs, 4-bit, batch 8) on a backbone family the public 0.64x notebooks don't use, official rows only, on lightningv08's OOF-bank folds ([`kaggle/member`](../kaggle/member/build_member.py)), scored by [`ntl.oofbank`](../src/ntl/oofbank.py) ([`exp009_member_pilot.py`](exp009_member_pilot.py)) | Mistral-7B v0.1: **0.422** alone (folds .453/.424/.420/.417/.398) · bank + Mistral at ~25%: 0.475 → **0.503** [+.014, +.042] · greedy over 38 heads + Mistral: 0.496 → 0.503 [−.004, +.019] (3 / 6 replies per prompt: +.014 / +.011, intervals > 0) · Phi-4 14B: no result (out of GPU memory at prediction after training; fixed, not rerun) | none | gate (alone >= 0.45 and share gain > 0) **fails on the standalone score**; the member is very different from the bank (argmax agreement 0.41 vs 0.70 between two Qwen heads). Cost: Mistral 2.7 GPU h (~240 tok/s per T4), Phi-4 1.8 GPU h (~110 tok/s) |
| exp010 | training track, Option A (approved 2026-10-26): exp009's Mistral-7B recipe trained on all 2,699 rows, seeds 0 and 1 ([`ntl-member-mistral7b-full`](../kaggle/member/full_driver.py)), mixed into lightningv08 V28's prior before its Qwen blend at 5% / 10% ([`variants_mistral.py`](../kaggle/lightning/variants_mistral.py)); inference applies the LoRA weights by hand ([`mistral_infer.py`](../kaggle/member/mistral_infer.py)), so it needs no peft, and falls back to V28 if the member fails or cannot finish by 8.5 h | exp009 (OOF only) | 10%: **0.641**; the control v2 on the same inputs scores **0.642**, so the member is -0.001 | trained 2026-10-26 in 1.09 h on T4 x2 (676 steps per seed, final loss 1.08 / 0.98; in-sample accuracy on 256 fixed rows 0.73 / 0.82, so the member stays weak alone); the peft-free reload reproduces the training logits exactly (max abs diff 0.0, both seeds). ntl-v28-mistral-10 v1 and -5 v1 passed their commit self-tests (in V28's image the member reproduces the training probabilities on 24 rows, max diff 0.0018; the late and failing paths keep V28's prior); 10% submitted 08:30 (sub 57659947). Control on the same (updated) inputs: ntl-v28-ctrl v2, self-test passed 08:38 |
| exp011 | [nlm-v27](https://www.kaggle.com/code/dhruvtibarewal/nlm-v27) (Dhruv Tibarewal, public 0.651) without its Llama-3.1-8B member ll8v5 (weight 1.0 of 10.5), whose base model is gated for this account ([`kaggle/nlm/build_nlm.py`](../kaggle/nlm/build_nlm.py)) | none | **0.643** (nlm-v27 0.651) | runs on today's upstream inputs (lucasboesen's gen_passages.csv v8), not the ones 0.651 was scored with. Commit (3 public rows) ran end to end in 2.4 h with no errors; submitted 2026-10-26 09:37 (sub 57661800) |
| exp012 | more typography guards for nlm-v27 ([`exp012_typography_guards.py`](exp012_typography_guards.py)): every non-ASCII character and a few ASCII marks; allowed = models using the mark in train, kept only with zero violations on Dhruv's 120k pool; scored on lightningv08's OOF bank with the allowed sets re-mined without the held-out fold | bank 0.4752: v27's 5 guards as published +0.0033 (sets seen the fold), fold-safe +0.0004; new marks +0.0004 [0, +.001] | in ntl-nlm27-mb | only one new mark survives: any em dash rules out gemini-3.1-pro-preview / 3.6-flash / 3.8-flash (0 of 1,052 train and 42,968 pool passages). The published spaced-em-dash guard has 189 pool violations, the straight-quote guard 14. Guards are close to exhausted |
| exp013 | nlm-v27 + Llama-3.1-8B from avazaku's public cache (the user's choice, 2026-10-26; his 0.651 reproduction ran on the same updated inputs as exp011) + Dhruv's ModernBERT-large two-stage member (nlm-enc-v5, weight 1.5, from his newer notebook, +0.6 OOF there) + ATLAS kept on the rows scored before the time budget + exp012's em-dash guard + no fit for the zero-weight TF-IDF member ([`ntl-nlm27-mb`](../kaggle/nlm/build_nlm.py)) | n/a | **0.645** (sub 57681640; nlm-v27 0.651) | commit (3 public rows) ran end to end in 2.6 h: Llama from the cache (shard sizes asserted; the first load takes ~35 min, a cold read of the notebook output, as in avazaku's run), in-sample checks q14v5 .93 / q8v5 .88 / ll8v5 .85 / n14b .90 / q25_14 .88 / deb .78 / mb .93, TF-IDF skipped, ATLAS mixed on 3/3 rows, same 3 predictions as exp011 |
| exp014 | two-stage encoder members of our own, Dhruv's ModernBERT recipe: RoBERTa-large and DeBERTa-v3-large, 2 epochs on the 120k pool (class-weighted) then 3 on the official rows, per outer fold of lightningv08's OOF bank plus a full fit ([`enc_worker.py`](../kaggle/member/enc_worker.py), kernel ntl-member-enc-pool) | RoBERTa-large: **0.523** OOF (folds .538/.470/.519/.585/.502), the best single member we have scored offline (best bank head 0.462) · bank + RoBERTa: share 0.475 → 0.547 [+.053, +.090], greedy 0.496 → 0.549 [+.036, +.069] · DeBERTa-v3-large: no result (out of GPU memory at its first step, batch 8 x 384 on a T4) | | RoBERTa trained 2026-10-26 in 2.36 h on one T4 (stage 1 14,988 steps, 116 min, not cut short); in-sample check on 40 rows 0.825 (infer.py requires > 0.5). The bank gain mostly measures the 120k-pool stage 1, which the bank lacks and nlm-v27's members share, so exp015 decides |
| exp015 | out-of-fold replica of nlm-v27's core, to score additions offline ([`exp015_nlm_core_oof.py`](exp015_nlm_core_oof.py)): q14v5 / q8v5 / ll8v5 from their own fold adapters (kernel [`ntl-nlm-oof`](../kaggle/nlm/build_oof.py), fold split inferred from the adapters) + the 4-view SVC refitted per fold on train + the pool, blended as infer.py does | fold split inferred cleanly from the adapters (540/539/540/540/540; each fold adapter 0.88 on its training rows, 0.61 on its held-out prompts; not sklearn's GroupKFold) · alone: q14v5 **0.634**, q8v5 0.615, ll8v5 0.596, SVC 0.465 (folds .456/.485/.463/.465/.455) · core blend 0.642, with Sinkhorn at the hidden run's divisor (15 LP entries) **0.646** · + RoBERTa (exp014): w 0.5 +.003 [-.002, +.007], **w 1.0 +.004 [-.002, +.010]**, w 1.5 +.005 [-.002, +.012], w 2 +.006 [-.003, +.014], w 3 +.002 | ntl-nlm27-mb-enc (exp013 + RoBERTa at w 1.0): committed, **not submitted** (see the replicas) | the members without fold models (Nishant's LoRAs, DeBERTa, ModernBERT), the prompt-group heads, the stack, ATLAS and the guards are not in it, so a gain there is an upper bound for the full ensemble. ntl-nlm-oof pushed 2026-10-26 18:03 UTC. To test RoBERTa against encoders like nlm-v27's own, kernel ntl-member-enc-rep (pushed 18:10 UTC) trains replicas of its two encoders with exp014's recipe on the same folds: ModernBERT-large (Dhruv's mb, 2 pool epochs) and DeBERTa-v3-large (Nishant's deb; batch 4, 1 pool epoch). **Replicas (2026-10-26):** ModernBERT 0.579 alone (Dhruv's 0.588), DeBERTa 0.549 (Nishant's 0.546); core + deb + mb = **0.6561**, the base for candidates. mb adds +0.008 [+.000, +.016] on core + deb, matching Dhruv's +0.6 points, so the replica tracks the real ensemble. On that base RoBERTa is negative at every weight (w 1: -.004 [-.010, +.002]), so ntl-nlm27-mb-enc is dropped. Ablations of the base: q14v5 +.017, mb +.008, ll8v5 +.003, q8v5 +.002, svc4 +.002, deb -.002; decoder members agree on 0.70-0.72 of argmaxes whatever the family (Llama vs Qwen 0.70), encoders 0.59-0.65. Dhruv's newer Qwen2.5-14B member (nlm-q25-v5; depths not published, recovered from its full-data adapter as [3, 5, 8, 11, 16, 21, 27, 32], in-sample 0.91; kernel ntl-nlm-oof-q25) scores 0.609 alone but adds +.001 at w 0.5 and less above: redundant with the Qwen members. Weakest classes: glm-5.3 0.27, glm-5.3-flash 0.41, claude-fable-5 0.46, kimi-k3 0.49, gemini-3.7-flash 0.49; top confusions gemini-3.7/3.8-flash, glm-5.3/flash, fable/glm-5.3 |
| exp016 | phase 2 of the training track (GPU quota cleared by the user 2026-10-26): a two-stage LoRA24 member on a decoder family nlm-v27 lacks, Ministral-3-8B-Base-2512 (Mistral AI, Dec 2025, Apache 2.0; Mistral-7B-v0.1 as fallback if it fails an fp16 / memory check), with Lucas Boesen's public LoRA24 recipe (24 layers, LoRA r16 on every linear layer, 8 pooled depths, plain + prompt-centred heads on same-prompt triplets) and Dhruv's two stages: 2 epochs (time-boxed at 9 h, data-parallel on T4 x2) on his 120k pool with class weights, then 2 epochs on the official rows per inferred fold + a full fit ([`l24_worker.py`](../kaggle/member/l24_worker.py), kernels ntl-l24-mn8-s1 / -s2), saved in infer.py's adapter + heads.pt layout and scored by exp015 | exp015 (`--plain`, on top of ll8v5): +0.0004 (w 1), +0.0041 (w 2), +0.0059 (w 3) | **0.641** (w 2, #18), **0.635** (w 3, #19), **0.637** with ATLAS off (#22, vs 0.643): -0.006 to -0.016, more weight more loss, so the replica's gain had the wrong sign and the member is dropped | Stage 1 v1 (22:05 UTC): the Kaggle check passed for Ministral-3-8B (fp16: 0 of the 48 longest pool texts overflow; peak 13.1 GiB at 2 triplets x 384 tokens; 375 tokens/s per T4, so 6.7 h per pool epoch on T4 x2), but stage 1 ran out of GPU memory at its first step: from_pretrained returns eval mode, in which the decoder layers skip gradient checkpointing, and only the check called train(). Fixed (train() plus an assertion that the layers are checkpointed), budget raised to 10 h (about 1.5 epochs); v2 pushed 22:23 UTC. Local CPU smoke test on a tiny Mistral3: stage 0, 2-rank stage 1 (time box and checkpoints), stage 2, and infer.py's merge path reproduces the trainer's predictions (max abs diff 0.0014, argmax agreement 1.0). N3 = ntl-nlm27-mn8 (exp013 + this member) is built by build_nlm.py; its own l24_predict, run locally on the smoke adapters, matches the trainer too (max abs diff 0.0017, argmax agreement 1.0). Probe (ntl-l24-probe, 2026-10-27 00:03 UTC, 14 min) for the next members: GLM-4-9B-0414 (Lucas Boesen's 25-layer copy) 0/48 fp16 overflow, peak 12.6 GiB, 327 tokens/s per T4, 7.5 h per pool epoch on T4 x2, and 61 two-GPU stage-1 steps without overflow or skipped steps; Mistral-7B-v0.1 0/48, 12.4 GiB, 374 tokens/s, 7.4 h per epoch. Both can be trained after the weekly reset. **Stage 1 v2 done (2026-10-27 08:23 UTC):** 5,293 steps in 9.98 h = **0.99 pool epochs** (the time box; real speed ~10.1 h per epoch on T4 x2, not the probe's 6.7 h), 0 overflow micro-batches, 0 skipped steps, final loss 2.19 (cosine to zero over the boxed steps). Stage 2 pushed 08:39 UTC. A second pool epoch (Dhruv: +1.1 points on his 8B) needs a 10 h continuation run (ntl-l24-*-s1b) after the reset. **Stage 2 done (10:43 UTC, 2.03 h):** five fold adapters (held-out balanced accuracy 0.574 / 0.630 / 0.594 / 0.619 / 0.607) and a full fit (in-sample 0.95 on 40 rows; reload check max abs diff 0.022, argmax agreement 1.0), 0 overflow. **exp015 (`--plain`, the 0.651 recipe's 14 hidden LP entries):** mn8v1 alone **0.605** (ll8v5 0.596, q8v5 0.615, q14v5 0.634); it agrees least with the other decoders (argmax agreement 0.69-0.71, they agree 0.70-0.73 among themselves). In ll8v5's place it adds +0.0048 [-0.002, +0.011] where ll8v5 adds +0.0029 [-0.003, +0.009] (and ll8v5 gave +0.008 on the LB: 0.643 -> 0.651). On top of ll8v5: w 0.5 +0.0000, **w 1.0 +0.0004** [-0.006, +0.006], w 1.5 +0.0037, **w 2.0 +0.0041** [-0.004, +0.013], w 3.0 +0.0059; per class it helps claude-sonnet-5, gemini-3.8-flash, gpt-5.6-luna, kimi-k3 and hurts gemini-3.6/3.7-flash, gpt-5.6-terra. With Dhruv's q25_14v5 too: +0.0064 (both at w 1.0) to +0.0071 (q25 at 1.5). In the hidden run it costs ~45 min (6 adapters x ~4,000 rows). LB A/B (exp017's ATLAS-off control vs the same + mn8v1): ntl-nlm27-mn8-noatlas (w 1.0) and ntl-nlm27-mn8w2-noatlas (w 2.0), pushed 10:50 UTC; both commits passed (all six adapters averaged: in-sample 0.97 on 40 rows, 0 bf16 redo batches; Llama copied to local disk in 88-98 s). At scale an 8B member runs ~9-10 rows/s per adapter (q8v5 featurized the 2,699 train rows in ~300 s), so ~45-50 min on the hidden test. If ATLAS matters: ntl-nlm27-mn8-deadline / -mn8w2-deadline, where ATLAS scores rows (shortest first) until its budget runs out and keeps them, instead of upstream's all-or-nothing projection check (#13's partial ATLAS stopped at the first overrunning checkpoint, possibly after 104 rows); stub-tested locally (full, mid-way and zero rows; label remap). 13:20 UTC: weight 3.0 too (exp015 +0.0059; q14v5's weight, fold 2 carries most of it): ntl-nlm27-mn8w3-noatlas / -mn8w3-deadline, both commits passed (in-sample 0.97, 0 bf16 redo, Llama copy 107-145 s). ntl-nlm27-mn8q25-noatlas is dropped: Dhruv's "Name That LLM Fully Reproducible" (public 0.651, like nlm-v27) runs q25_14v5 with all six adapters at w 2.0 in place of Nishant's q25_14 and depths [3, 5, 8, 11, 16, 21, 27, 32] (we had recovered 29 for 27), and its LB did not move. [`publish_nlm.py`](../kaggle/nlm/publish_nlm.py) builds the documented public version of a variant that beats the top public score (code cells checked byte for byte against the pulled scored version) |
| exp017 | the 0.651 recipe with ATLAS off: ATLAS (a 10% mix of a source-conditioned likelihood on rows whose top-2 margin is below 0.3) must finish by a fixed 8.3 h mark or is dropped whole, and by our estimate (pre-ATLAS ~5.9 h on ~4,000 rows, ATLAS ~2-2.8 h) it sits at that edge on the hidden test; five runs with different load times all scored exactly 0.651, so its fate may never change, or it may add nothing. Off makes the run deterministic and frees ~2 h for new members ([`ntl-nlm27-noatlas`](../kaggle/nlm/build_nlm.py), fast commit) | n/a | **0.643** (sub 2026-10-27 08:10, scored by 15:17 UTC) | **ATLAS adds +0.008 on the LB** and completes in the 0.651 runs, so its time is protected. The run without it took at most 7.1 h including queueing. The mn8v1 deadline variants (2026-10-28) start ATLAS ~11 min later than avazaku's run (-31 min Llama copy, -6 min TF-IDF, +~48 min Ministral: load, 40-row check, 6 adapters x ~4,000 rows at ~9 rows/s). Upstream's projection passes only with ~10% of ATLAS's remaining time to spare, so at most the longest few % of ATLAS rows should miss the deadline (shortest rows are scored first) |
| exp018 | runtime for ATLAS and new members: infer.py's l24_predict loads every member with device_map='auto', which splits even a 24-layer 8B model (~11 GiB in fp16) across both T4s, so each forward pass runs on one GPU while the other waits, and it pools on the CPU (per batch eight ~100 MB hidden-state copies leave the GPU). The fork (L24_DP in [`build_nlm.py`](../kaggle/nlm/build_nlm.py)) pools on the GPU for every member and, for members marked "dp" (q8v5, ll8v5, mn8v1), loads a full copy on each GPU (Ministral 3's unused image encoder dropped) and runs upstream's batches, in upstream's order, alternately on the two copies in two threads; if the largest batch (16 x 384) would leave under 1 GiB free it keeps upstream's split copy, and a failed two-copy pass is redone on one copy | n/a | carried by #18-#21 (exact, so their LB changes are the levers'): 0.641 / 0.635 with Ministral, 0.650 / **0.652** with the ATLAS levers | Local CPU check on the tiny Mistral3 smoke base: single-copy, two-copy and failed-copy paths all bit-identical to upstream. [`ntl-l24-dp-check`](../kaggle/nlm/build_dp_check.py) v1 (T4 x2, upstream's image, CPU pooling): copy per GPU bit-identical for ll8v5 / q8v5 (plain, centred and Gaussian features: max diff 0.0), but only 1.14-1.17x on one adapter's merge + pass; mn8v1 (13.86 GiB peak with its image encoder) fell back to the split copy, correctly. [`ntl-l24-dp-diag`](../kaggle/nlm/build_dp_diag.py) (Llama-3.1-8B, 256 train rows, mean 149 tokens, batch 16): upstream 1.81 s per batch (forward 1.38 s + CPU pooling 0.42 s); GPU pooling 1.47 s; one full copy on one GPU 1.72 s; a copy per GPU 1.21 s with CPU pooling, **1.08 s with GPU pooling (1.68x)**; GPU pooling moves features by at most 3.8e-6, a copy per GPU by 0.0; no allocator retries. Estimated hidden-run saving ~75 min (8B members ~57 min, 14B members' pooling ~20 min). **ntl-l24-dp-check v2 (final code) PASS**: every log-probability within 7.6e-6 of upstream's and every argmax the same (mn8v1 / ll8v5 400 rows, q8v5 240, q14v5 160; Gaussian-head train features within 3.6e-7); no fallback (mn8v1 now fits without its image encoder: peak 13.42 / 13.09 GiB). One adapter's merge + pass: mn8v1 62.7 -> 22.8 s (2.75x), ll8v5 156.4 -> 37.0 s (4.23x; these rows include the 48 longest, where CPU pooling costs most), q8v5 154.2 -> 126.5 s (1.22x; both copies ran, no failure logged, cause not found), q14v5 (GPU pooling only) 218.6 -> 208.7 s (1.05x). Estimated hidden-run saving ~1 h, so ATLAS starts ~55 min earlier than in avazaku's 0.651 run. ntl-nlm27-mn8w2-dp / -mn8w3-dp pushed 17:19 UTC (their l24_predict is byte for byte the checked one); both commits passed (mn8v1 on a copy per GPU: in-sample 0.97 on 40 rows, as before; 0 bf16 redo; no fallback; ~19 s per adapter on the 40 rows vs ~26 s split). **2026-10-28 lineup changed (17:40 UTC)**: mn8w2-dp, mn8w3-dp, mn8w2-deadline, mn8w2-noatlas, mn8w3-noatlas (w1 and mn8w3-deadline dropped): the w2 deadline / dp pair shows whether ATLAS was cut short without the speed-up, the noatlas pair measures Ministral against #17's 0.643 |
| exp019 | ATLAS levers on the 0.651 recipe (ATLAS is +0.008 there, #17), each one change on the plain recipe with exp018's l24_predict (ntl-nlm27-dp): **a2** a second, independent ATLAS bundle, harshitakumari256's [ntl-atlas-bundle](https://www.kaggle.com/datasets/harshitakumari256/ntl-atlas-bundle) (Qwen3-4B-Base with a learned prefix and LoRA up-projection per source; readout softmax(tau x mean token log-likelihood); it ships out-of-fold scores on train), mixed at 10% after ATLAS-8B on the same low-margin rows, one worker process per GPU, shortest rows first, up to ATLAS's deadline (ATLAS2 in [`build_nlm.py`](../kaggle/nlm/build_nlm.py)); **a20** ATLAS-8B at 20% instead of its author's untuned 10% (no time cost) | exp015 replica (`--plain` terms, core + deb; no ATLAS-8B in it): the 4B alone 0.427; at 10% on rows with top-2 margin < 0.3 (55% of rows; 3.9% of argmaxes change) **+0.0074** [+0.0004, +0.0145], 20% +0.0078, 30% +0.0086, on all rows at 10% +0.0041; with mn8v1 in the blend +0.0051 (w 2) / +0.0074 (w 3) | a2 **0.650** (#20, -0.001 vs 0.651: the replica's +0.0074 did not transfer); a20 **0.652** (#21, +0.001) | [`ntl-atlas2-check`](../kaggle/nlm/build_atlas2_check.py) (T4 x2, upstream's image, the variants' worker cell and parent function on 400 train rows): load 132 s, then ~87 tokens/s per GPU (200 texts, 33k tokens per GPU in 373-397 s), so ~35 min for ~2,200 hidden low-margin rows. The bundle is 100% right on these train rows: its final weights saw all of train, and the OOF file (0.465 on them) comes from fold models whose split is not published. The check cell then failed on a bug of its own (a 352-row slice against 400 labels) before its deadline pass, so the control flow was tested locally with a stub atlas_core instead: full pass, a pass cut at the deadline (shortest rows first), the skip when under 5 min remain, workers killed while still loading; all pass. In the plain recipe with exp018's l24_predict, ATLAS-8B starts ~1.5 h earlier than in avazaku's run, so ATLAS2's ~35 min fit; short of time it keeps the rows it scored, or is skipped. Commits: FAST_COMMIT (placeholder; cell 0 resolves the bundle and Qwen3-4B-Base); ntl-nlm27-dp-a2 v1 and -dp-a20 v1 both COMPLETE at 20:27 UTC (Llama copy 150 s, every input found, atlas2_worker.py written). Built and not pushed: the same two changes on mn8w2-dp (ntl-nlm27-mn8w2-dp-a2 / -a20) and the plain control ntl-nlm27-dp |
| exp020 | the new top public notebook, Roman Tamrazov's [Name That LLM | Who am I?](https://www.kaggle.com/code/romantamrazov/name-that-llm-who-am-i) (public **0.654**, 2026-10-27), is nlm-v27 plus one step at the end of infer.py ("v38a"): a typography log-likelihood (34 binary markers such as spaced em dash, curly quotes, colon, bullet, "However,"; per-class Bernoulli rates (hits + 2) / (n + 4) from train, clipped to [0.015, 0.985], averaged, centred per row, doubled, clipped to +-0.35) added to the log-probabilities after Sinkhorn, gated by (0.8 - top-2 margin) / 0.8, whose argmax replaces upstream's post step (em-dash guards, then a Hungarian assignment inside estimated prompt clusters of 12-18 passages). His other two changes (no zero-weight TF-IDF fit, ATLAS keeping the rows it scored) we already make. Replica: [`exp020_typobayes_oof.py`](exp020_typobayes_oof.py) (rates fitted on the other folds; upstream's clustering run on train's texts) | exp015 replica (`--plain`, core + deb): the clustering finds 375 clusters on train (ARI 0.867; 74% of rows in 12-18 clusters, since train is 150 prompts x 18), so there the post step's Hungarian is worth +0.11 and v38a, which drops it, loses 0.107. The hidden test has only a few answers per prompt (docs/competition.md), so the fair base is no post step: v38a **+0.0030** (0.6472 -> 0.6502); on top of the 4B ATLAS (exp019) **-0.0011** (0.6546 -> 0.6535), so the two may overlap (both act on low-margin rows) | n/a | Built (V38A in [`build_nlm.py`](../kaggle/nlm/build_nlm.py); his block verbatim in [`who_am_i_v38a.txt`](../kaggle/nlm/who_am_i_v38a.txt), sha256-pinned): ntl-v38-dp, -dp-a2, -dp-a20, -dp-a2-a20, -mn8w2-dp, -mn8w2-dp-a2 = the 0.654 recipe + exp018/019 levers. The fast commit does not run infer.py, so the patched tail was run locally on 300 train texts with stub ensemble outputs: the written submission equals argmax(log-probabilities + gate x evidence) from an independent implementation and the reference file equals upstream's post step (PASS on three builds). The block runs after upstream's own submission.parquet is written and `!python infer.py` ignores the exit code, so a failure there would leave the 0.651-style file. Not committed yet: 2026-10-28's scores pick which levers go on this base on 2026-10-29 |
| exp021 | tuning Roman's typography step (exp020) out of fold: scale x clip x gate on a 120-point grid, also tuned on the other folds and applied to the held-out fold (cross-fitted); class rates helped by fleongg's public quality pool (40,129 rows, all 18 classes: pool rates alone, or as the prior mean with k = 20 / 100 pseudo-rows); 37 extra markers chosen before any result (straight apostrophe, `...`, double space, `--`, headings, `!`, `?`, contractions, discourse openers). Script: [`exp021_typobayes_tuning.py`](exp021_typobayes_tuning.py) | exp020's no-post replica, vs v38a 0.6502: the gate threshold does nothing (0.5-1.5 give identical predictions, since the clipped evidence only flips rows whose top-2 log-probabilities are within 0.7, all low-margin anyway); scale 3 0.6517 in sample, cross-fitted tuning **+0.0011** [-0.0011, +0.0033]; pool rates alone **-0.0030** [-0.0056, -0.0004], pool prior k = 20 +0.0007 [+0.0000, +0.0019], k = 100 -0.0007; extra markers **-0.0015** [-0.0037, +0.0007] (the marker evidence alone rises 0.170 -> 0.179, but it adds less to the ensemble). With the 4B ATLAS in the base every change is inside +-0.003 with intervals across 0 | n/a | Roman's knobs sit on a plateau and nothing here beats them reliably, so no tuned variant gets an LB slot |
| exp022 | more weak style evidence of the kind of Roman's step, added the same way (gated, clipped, scale tuned on the other folds): a diagonal Gaussian likelihood of 16 length / layout / rate features (log words, paragraphs, sentence length, commas per sentence, ...), and a logistic regression on his 34 markers + those 16 features; each alone in place of his markers and on top of them. Script: [`exp022_style_evidence.py`](exp022_style_evidence.py) | exp020's no-post replica, vs v38a 0.6502: shape features **-0.0056** [-0.0104, -0.0007] alone, **-0.0060** on top; the logistic regression (0.257 alone, the strongest of the three) -0.0041 in place, -0.0037 on top; with the 4B ATLAS in the base all negative too. The members already see length and layout, so this evidence is counted twice; his markers work because they are narrow characters the members miss | n/a | negative; also the 4B ATLAS replica's weight curve (scratchpad sweep): flat 0.1-0.3, -0.005 at 0.4, -0.018 at 0.5 with v38a |
| exp023 | Roman's step widened from 34 hand-picked markers to every punctuation / layout pattern: passages reduced to their shape (letters -> a / A, digits -> 0, the rest kept), binary shape n-grams with a non-alphanumeric character (26 single characters; 304 1-4-grams with >= 20 passages), same Bernoulli likelihood and gate, in place of his markers or next to them. Script: [`exp023_shape_ngrams.py`](exp023_shape_ngrams.py) | no-post replica, vs v38a 0.6502 (cross-fitted scale): single characters in place +0.0007 [-0.0015, +0.0030], shape n-grams in place **-0.0037** [-0.0074, -0.0000], either next to his markers -0.0008 / -0.0015; with the 4B ATLAS in the base -0.0022 to +0.0004 | n/a | negative: his 34 markers are as good as this kind of evidence gets here, so the typography direction is closed |
| exp024 | stacking the three one-change LB gains on the 0.651 recipe at their three stages: PeterDreamHan's public [Soft Sinkhorn 0.5](https://www.kaggle.com/code/peterdreamhan/name-that-llm-soft-sinkhorn-0-5-t4) (avazaku's reproduction with `--sinkhorn 1.0` -> `0.5`, i.e. the final log-probabilities (1 - a) log P + a log Q move half way to the balanced ones = half of Sinkhorn's per-model log-offset; public **0.653**, +0.002, read off the Code tab 2026-10-28 10:20 UTC), Roman's typography step after balancing (0.654, +0.003) and ATLAS-8B at 20% before it (#21, +0.001). Variants on the 0.654 recipe with exp018's l24_predict: `-sk50`, `-sk50-a20`, `-sk50-a30`, `-sk25-a20`, `-sk25` (SOFT_SK in [`build_nlm.py`](../kaggle/nlm/build_nlm.py); publisher support in [`publish_nlm.py`](../kaggle/nlm/publish_nlm.py)). Script: [`exp024_soft_sinkhorn_oof.py`](exp024_soft_sinkhorn_oof.py) | out-of-fold rows carry no train-test shift, so they cannot show the balancing gain itself. exp020's no-post replica (core + deb), balanced accuracy without / with Roman's step: on all rows (even mix) a = 1 0.6472 / 0.6502, 0.5 0.6468 / 0.6487, 0.25 0.6480 / 0.6491, 0 0.6454 / 0.6457, so the step adds +0.0030 / +0.0019 / +0.0011 / +0.0004: **the two levers partly overlap**. On 2,000-row pools with a Dirichlet model mix (40 draws, Sinkhorn on each pool), with the step: concentration 100 a = 1 0.6477, 0.5 0.6487, 0.25 0.6485; concentration 20: 0.6438 / 0.6478 / 0.6490; 5: 0.6295 / 0.6416 / 0.6442; 1: 0.5980 / 0.6356 / 0.6452. The replica's a = 0.5 vs 1 gain on nearly even pools (+0.0016 without the step) is the size of the LB's +0.002, which fits a mildly uneven public mix; there 0.25 is as good as 0.5 and the safer hedge for the private mix. Roman's scale x clip re-tuned at each a (scratchpad step_scale_by_alpha.py): cross-fitted vs his defaults +0.0011 (a = 1), +0.0008 (0.5), -0.0003 (0.25), all CIs across 0, so his defaults stay | pending (2026-10-29) | each new notebook differs from its parent (ntl-v38-dp / -dp-a20 / -dp-a30) only in the `--sinkhorn` value and the intro; the old builds rebuild byte-identical; the extended publisher gives byte-identical documents for 10 existing variants |
| exp025 | mercurydust's public [Name That LLM-Submission](https://www.kaggle.com/code/mercurydust/name-that-llm-submission) (**0.660**, read off the Code tab 2026-10-28 15:20 UTC) is Roman's 0.654 notebook with "V31" changes: matched-clean external rows de-duplicated against train and used, source-weighted with the pool, by the SVC, plus TF-IDF (0.25) and text-distortion (0.10) members; the comp stack's fitted family gates applied within each family; Sinkhorn 0.45 towards 0.65 x the predicted + 0.35 x the train class marginals (Roman: 1.0 towards even ones); a reworked typography step (37 markers, rates shrunk to the global rate, marker weights, gate = margin x length x marker count); no post step; the Qwen3.5 token-attention flag is on, but no Qwen3.5 checkpoint is among the inputs, so that head is skipped. Its version 2 (scored code) is a second verified base in [`build_nlm.py`](../kaggle/nlm/build_nlm.py) (`upstream_mercury_v31.ipynb`, its docker image pinned). Variants: `ntl-v31-dp` (our speed-up: copy-per-GPU l24_predict, Llama on local disk, ATLAS to its deadline without the projected-overrun stop), `-a20`, `-a30`, `-mg` (typography margin gate only), `-a20-mg`. Script: [`exp025_v31_typography_oof.py`](exp025_v31_typography_oof.py) | exp020's no-post replica (core + deb). On V31's balancing: no step 0.6472, Roman's step 0.6476, V31's step 0.6480, V31's evidence with its margin gate alone **0.6498** (+0.0019 [-0.0004, +0.0044] vs V31's step; ahead or level on every Dirichlet pool: 100 0.6492 vs 0.6482, 20 0.6498 vs 0.6493, 5 0.6456 vs 0.6447, 1 0.6467 vs 0.6467). On Roman's full balancing the steps add more (none 0.6472, Roman's 0.6502, V31's 0.6517), but full balancing costs 0.05 on the most uneven pools (0.5978 vs 0.6467), and OOF cannot show its LB gain. V31's 3 extra markers +0.0004, marker weights +0.0000 | -dp 0.660 (= mercurydust), -a20 **0.663**, -a30 **0.663**, -mg 0.660, -a20-mg 0.661 (2026-10-29) | each variant differs from mercurydust's version 2 only by the listed patches (diff reviewed); l24_predict is byte-identical to the one in our scored -dp builds |
| exp026 | Roman Tamrazov's [Who am I?](https://www.kaggle.com/code/romantamrazov/name-that-llm-who-am-i) v33 ("V40A", pushed 2026-10-28 15:57 UTC, not yet scored at 22:30 UTC) is mercurydust's 0.660 plus a family-only stylometry residual: per family (claude, gemini, gpt, glm) a balanced logistic regression on handcrafted style features, its reliability from a 5-fold GroupKFold, mixed into the family's renormalised probabilities at 0.08 x reliability x (0.65 - within-family margin) / 0.65, family mass kept, after the typography step. Script: [`exp026_v40a_sibling_style_oof.py`](exp026_v40a_sibling_style_oof.py) (Roman's code verbatim, nested in the outer folds) | exp025's replica, V31's step 0.6480: + V40A 0.08 **0.6479** (+0.0000 [-0.0026, +0.0026], changes 0.7% of rows), 0.2 0.6465, 0.5 0.6431; on the margin-gate-only step (0.6498) + V40A 0.08 0.6491. Style model's within-family OOF balanced accuracy: claude ~0.41 (chance 0.20), gemini ~0.44 (0.25), gpt ~0.38 (0.17), glm ~0.53 (0.50) | not submitted | no OOF gain at Roman's strength and a loss above it, so it does not replace any of the 2026-10-29 lineup |
| exp027 | lightningv08's public [0.661 \| Qwen3.8-27B LoRA + Spectral Ensemble](https://www.kaggle.com/code/lightningv08/0-661-qwen3-8-27b-lora-spectral-ensemble) (pulled 2026-10-29 12:20 UTC, kept as `kaggle/nlm/upstream_lightningv08_0661.ipynb`) is mercurydust's 0.660 recipe rebuilt from prefit caches plus his own Qwen3.8-27B GSQ3 LoRA readout ("GSQ": 3-bit packed base, LoRA on decoder layers 56-63, plain linear head on mean-pooled states at 8 depths, full text, batch size 1, one worker per T4) mixed at 10% after ATLAS (10% there) and before the balancing: +0.001 over 0.660. Variants `ntl-v31ac-*` ([`build_nlm.py`](../kaggle/nlm/build_nlm.py)): our scored a20 code with Llama from alexchilton's public `llama-3-1-8b-base` model (avazaku's cache is gone; [`build_llama_mirror_check.py`](../kaggle/nlm/build_llama_mirror_check.py): sha256 of all four shards and the config/tokenizer/index blob ids match), plus his five gsq/ files verbatim, run after the comp stack in their own processes with his wheels (time charged to ATLAS's budget; 90 min timeout; any failure leaves the run as without GSQ), his asset collection hidden from the pipeline's glob searches (it holds a bitsandbytes 0.50.2 wheel, Llama/Qwen bases in other layouts and a Qwen3.5 config that would enable the Q35 token-attention head). `-a20-gsq10`, `-a30-gsq10`, `-a20-gsq20`; without GSQ `-a40`, `-a30-m45` (30% on rows with top-2 margin < 0.45). Check kernel: [`build_gsq_check.py`](../kaggle/nlm/build_gsq_check.py) | ntl-gsq-check v2 (240 random train rows, T4 x2, V31's image): stage 401 s = 185 s local copy of the 11.85 GB base + 216 s for the two workers (25 s load each), i.e. ~1.45 s per row per GPU, so ~50-55 min for the ~4,000 hidden rows; in-sample accuracy of the plain head 0.746 (his final weights saw train for two epochs, so this only shows rows and labels line up). v1 of the check found that the ids array was saved as an object array, which `np.load(allow_pickle=False)` refuses (the mix would have been skipped); fixed before any variant was committed | a20-gsq10 **0.661**, a30-gsq10 **0.659**, a20-gsq20 **0.655**, a40 **0.661**, a30-m45 **0.662** (2026-10-30, all on the 10-29 inputs, where #24's a20 code scores 0.662): GSQ -0.001 to -0.007 on top of our ATLAS weight, dropped | the non-GSQ `-ac` builds differ from the scored #24 only in the Llama lines and the ATLAS flags; the mix was replayed locally on shuffled rows and labels (exact) |
| exp028 | The recipe's untouched test-time knobs, bracketed on the pinned a20 code (our scored 0.663 code with Llama from alexchilton's copy and the extra passages pinned to their 10-28 batches; [`build_nlm.py`](../kaggle/nlm/build_nlm.py) `KNOBS_V31`), one change each: the complementary stack's share of the first mixture (`--comp_w` 0.15 -> 0.10 / 0.22), the balancing strength (`--sinkhorn` 0.45 -> 0.30 / 0.60; PeterDreamHan's softer Sinkhorn was +0.002 on nlm-v27) and ATLAS-8B at 25% (the middle of the 20-30% plateau). The pin was re-checked on 2026-10-30 against the newest inputs (abdullah1afify/ntl-generations v6 adds batch d1030 and a new `ntl_claude_plain.csv` that no loader pattern matches): the built loader still returns exactly the 10,325 rows of 10-28 | n/a (test-time knobs; OOF has no class shift) | sk30 **0.664**, a25 0.663, comp10 0.661, sk60 0.658, comp22 0.655 (pinned a20: 0.663) | each build differs from the pinned a20 in one line (checked). Softer balancing is the one step up (sk 0.60 / 0.45 / 0.30: 0.658 / 0.663 / 0.664); the stack share stays at 0.15; ATLAS 20-30% is flat. Single public scores of identical code have moved by up to ~0.009 (alexchilton), so 0.001 steps are weak evidence |
| exp029 | ATLAS-8B is the one member whose LB weight moved the score (+0.003 at 20% on V31), but its adapters saw only the 150 official passages per label. Retrain it with Joseph Adamski's code and training_config (his training loop is not published, so [`atlas_train.py`](../kaggle/atlas/atlas_train.py) follows the config: AdamW 1e-4, 128-row steps, 5% warmup then cosine, clip 1.0, fp16 base with loss scaling) on the official rows plus 500 real-model passages per label from crtproduction/name-that-llm-open-pool (public, CC BY / BY-SA / CC0, already filtered against the train prompts; gemini-3.7 rows flagged for API routing dropped). Out of fold first: ntl-atlas-cv-off and -ext hold out prompt fold 0 (ntl.cv) and score it ([`build_atlas_cv.py`](../kaggle/atlas/build_atlas_cv.py)); [`exp029_atlas_ext.py`](exp029_atlas_ext.py) compares them alone and mixed into the exp015 replica the way infer.py does | fold 0 (540 rows, 30 prompts): alone off 0.341, ext 0.406 (+0.065 [+0.037, +0.093]). Mixed linearly at 10-30% on the top-2 margin < 0.3 rows, both give the same picks (replica 0.6593 -> 0.6630): ATLAS's prod readout is nearly flat (top 0.067 of 18, top-2 margin 0.002), so the linear mix only shrinks those rows towards uniform. Power mix (rows x ATLAS^k after the 20% linear mix): ext k 3-6 0.678-0.680, +0.015 to +0.017 on the linear mix (k 4: 57 picks changed, 23 fixed, 15 broken); cross-fitted k +0.009 [-0.013, +0.032]; off k 2-10 -0.004 to -0.024. Fold 1 (ntl-atlas-cv-ext-f1, 539 rows): ext alone 0.416; power mix k 4 0.629 vs its linear mix 0.610, +0.019 [+0.002, +0.035], k 2-8 all +0.009 to +0.021. Both folds pooled (`pool`, 1,079 rows, one Sinkhorn over all): k 4 0.650 vs 0.633, +0.018 [+0.003, +0.032], k 2-8 positive on each fold | 2026-11-01 | CPU smoke test on a tiny random Qwen3: loss falls, the saved bundle reloads through the bundle's own load_trainable with scores equal to 8e-6. ntl-atlas-full-ext (all 2,699 official rows + 9,000 open-pool passages) pushed 2026-10-31 07:23 UTC; LB variants ntl-v31ac-a20-atlasx-p2/p4/p6 (pinned a20 + that bundle + `--atlas_pow` 2/4/6) built, and ntl-atlasx-check runs the variants' atlas_scores on the new bundle first: PASS 2026-10-31 17:40 UTC (72 train rows: all scored, valid probabilities, in-sample accuracy 1.0 for ours and Joseph's, mean top 0.083 / 0.082, ~2.7 s per row after a ~190 s load). The 2026-11-01 ax4 variants sit on the sk30 code instead (build_nlm.py) |
| exp030 | zbigniewkirchner's public 0.664 trains the 4-view SVC on crtproduction's open pool (198k public real-model passages, CC BY-SA 4.0, minus regenerated train prompts) instead of nlm_pool_v5 (120k) and raises `--svc_w` from 1.5 to 12 (his LB ladder: 1.5 0.664, 6 0.659, 12 0.664, 20 0.664). [`exp030_open_pool_svc.py`](exp030_open_pool_svc.py) fits infer.py's SVC recipe out of fold (exp015's folds, source weights official 1.0 / pool 0.35, exact-text de-duplication) on each pool and scores it alone and in exp015's --plain replica at svc weights 1.5-20, Sinkhorn 0.45 and 0.30 | SVC alone: open pool 0.508 (folds 0.50-0.52) vs the v5 pool with the same recipe 0.482 (exp015's unweighted v5 SVC 0.465). The v5 SVC with the same recipe: 1.5 -0.001, 12 +0.001, 20 -0.001. In the replica (Sinkhorn 0.45; 0.30 alike), against the v5 SVC at 1.5: open pool at 1.5 +0.000, 6 +0.004, 12 +0.002, 20 +0.008 [-0.005, +0.020]; the v5 SVC upweighted loses (12: -0.004, 20: -0.005) | 2026-11-01 (sk30-osvc12 / -osvc20 and combinations) | the open pool has no exact duplicate of an official passage (198,507 rows kept) |
| exp031 | The two test-time knobs the public 0.664s moved, out of fold: V31's Sinkhorn strength (exp028 on the LB: 0.60 0.658, 0.45 0.663, 0.30 0.664; judith007 runs 0.60) and the scale of V31's typography evidence (1.5; judith007 uses 1.2). [`exp031_sk_typo_grid.py`](exp031_sk_typo_grid.py): alpha 0.20/0.30/0.45/0.60 x scale 1.0/1.2/1.5 on exp025's replica, on all out-of-fold rows and on Dirichlet(20/5/1)-drawn uneven pools of 2,000 rows (40 draws each) | even rows 0.6461-0.6487, Dirichlet(20) 0.6479-0.6493, (5) 0.6439-0.6450, (1) 0.6457-0.6479: every cell within 0.002 of the others in its pool, so neither knob is visible offline (no train-test shift to balance) | 2026-11-01 (typo12 on sk30) | the LB decides; spare ntl-v31ac-a20-sk30-typo12 committed |
| exp032 | ATLAS's argmax-prod readout averages per-token soft wins, which leaves its 18 scores nearly flat; read the adapters' evidence directly instead. Kernels ntl-atlas-rescore-f0/-f1 ([`build_atlas_rescore.py`](../kaggle/atlas/build_atlas_rescore.py), [`atlas_rescore.py`](../kaggle/atlas/atlas_rescore.py)) reload exp029's 500-per-label hold-out bundles the way infer.py does and keep every token's log-probability under each adapter (argmax-prod reproduced exactly); [`exp032_atlas_readout.py`](exp032_atlas_readout.py) scores softmax((S - n mu) / (tau n^gamma)) of the passage log-likelihoods S (mu: a label-free adapter offset) and token wins, alone and in the 0.664 code's mix, tau cross-fitted between the folds | 1,079 rows (folds 0 + 1): alone argmax-prod 0.411, summed log-likelihood 0.430, minus the offset 0.360, token wins 0.224. Mixed on the margin < 0.3 rows (the 20% linear mix: 0.633): argmax-prod^k best k 5 0.652, cross-fitted +0.014; mean log-likelihood (gamma 1, tau 0.316 picked on both folds) 0.652-0.653, cross-fitted +0.020 [+0.005, +0.036]; the sum (gamma 0) +0.005; every row instead of margin < 0.3 no better. The readout is not the bottleneck: the power mix already takes what the likelihoods hold | not submitted | 2 x ~28 min on T4 x2; a mean-likelihood readout is a refinement for later only if the ax4 runs score |
| exp033 | judith007's public 0.664 (Sinkhorn 0.60 + typography x1.2) against our pinned Sinkhorn 0.60 (0.658), now that x1.2 is flat on our code (#43, #45, #47): the only other difference is the extra passages (not pinned). [`exp033_extra_rows.py`](exp033_extra_rows.py) emulates V31's loader on each date's batches. Split on the LB (2026-11-03): 10-30 rows at Sinkhorn 0.60 (H1, data) vs x1.2 at 0.60 on the 10-28 rows (H2), plus 10-30 rows at 0.30 / 0.45 and x1.2 at 0.45 | loader rows: 10-28 10,325 (= our logs), 10-29 10,599 (+274, the two 0.662 reruns), 10-30 and later 10,743 (+418; d1031, d1101 and v2b21 add none, prompts with < 12 labels; ntl_claude_plain.csv and ntl_fal_paid.csv match no loader pattern) | 2026-11-03 | build_nlm.py's P30 whitelist (-p30 kernels) |
| exp034 | areebbb's public 0.666 (version K of a ladder on alexchilton's all-public fork of our 0.663) draws the external rows of infer.py's TF-IDF, distort and SVC members (`--extra`, weight 0.5; upstream nlm_matched_clean, 24,443 rows) from crtproduction's open pool (release v11 = Kaggle version 13, 190,588 rows) by its typography `match_weight`, 2x nlm_matched_clean's count per label (48,886 rows), with the open-pool SVC at 12 and Sinkhorn 0.30. [`exp034_matched_extra.py`](exp034_matched_extra.py) refits the TF-IDF and distort members out of fold on exp015's folds (infer.py's code; the draw as pandas 2.2 does it, written out in numpy: identical to K's file, 48,886 rows in the same order) and scores them alone and in exp015's --plain replica (core + deb, exp030's open-pool SVC at 12, soft Sinkhorn 0.30) | alone, TF-IDF / distort: nlm_matched_clean 0.418 / 0.323, 2x **0.464** / 0.337, 4x (94,688 rows) 0.471 / 0.346 (areebbb's own TF-IDF test: 0.413, 1x 0.429, 2x 0.447). Replica: nlm_matched_clean 0.6483, K (2x, TF-IDF 0.25) 0.6498 (+0.0015; LB +0.002); 4x at 0.25 0.6498 (= K). TF-IDF weight on top of K: 2x 0.5 +0.0022, **0.75 +0.0040** [-0.0007, +0.0085], 1.0 +0.0033, 1.5 +0.0051; 4x 0.75 +0.0040; most of it from one fold (fold 1 +0.015). Checks against the LB: nlm_matched_clean at 0.5 -0.0008 (areebbb's I: -0.002), SVC at 1.5 instead of 12 -0.0022 (their C: +0.001) | 2026-11-03 | build_nlm.py's osvc_xm(k), TFIDF_W; the first run (12 workers) pushed the Mac into swap and was stopped |
| exp035 | exp034's idea for the complementary stack: its stylegram SVC (four TF-IDF views, LinearSVC), that SVC's centred twin and the GPT / Gemini / GLM family gates learn from public extra passages, one per (prompt, model) from prompts answered by >= 12 models (P30: 10,743 rows, 738 prompts). The open pool records each passage's prompt (`prompt_group`); 2,560 of its prompts have >= 12 models' answers. build_nlm.py's CX adds them as one more loader source (prompt ids `op_...`, the loader's own filters): 43,071 rows, 2,956 prompts (every label 1,738-2,941 except gemini-3.7-flash, still 253: the pool moved its unverified gemini-3.7 rows out; glm-5.3 / glm-5.3-flash / kimi-k3 / qwen3.8-max 253 -> ~2,100). [`exp035_comp_extra.py`](exp035_comp_extra.py) runs each build's load_extra_passages verbatim on local copies and fits the plain stylegram SVC out of fold on exp015's folds with the stack's weighting (a class's extra rows share half its weight) | stylegram SVC alone: P30 0.4227, + open pool **0.4352** (+0.0124 [+0.0004, +0.0244]). The family gates (`exp035_comp_extra.py gates`: comp_stack.py's family_gate per fold, scored within the family on the held-out official rows): GPT 0.507 -> **0.549**, GLM 0.490 -> **0.553** (glm extra rows 506 -> 4,321), Gemini 0.575 -> 0.560 (gemini-3.7 gets no new rows). The centred twin is not refitted offline | 2026-11-03 (#52 cx: **0.666** = K; with TF-IDF 0.5, #49: 0.662) | neutral on the LB; kept as an equal-score alternative to K |
| exp036 | exp034 refitted the TF-IDF and distort members on K's matched rows but kept exp030's SVC, which learnt from no external rows. infer.py's 4-view SVC fits the official rows (1.0), the `--extra` rows (0.5) and the open pool (0.35), each exactly de-duplicated against the rows before it, so K moves its 49k drawn passages from 0.35 to 0.5. [`exp036_svc_matched.py`](exp036_svc_matched.py) fits that SVC out of fold on exp015's folds for nlm_matched_clean, 2x (K) and 4x (~193-200k fit rows, ~7 min a fold on one worker) and scores the replica with all three n-gram members from the same rows | SVC alone: nlm_matched_clean 0.5130, 2x 0.5105, 4x 0.5086 (exp030, no external rows: 0.5082). Replica (core + deb, SVC 12, Sinkhorn 0.30), all three members refitted: nlm_matched_clean 0.6472; 2x at TF-IDF 0.25 (= K) **0.6498** (+0.0026; LB +0.002), 0.5 **0.6542** (+0.0071 [+0.0004, +0.0138]; 4 of 5 folds up on K), 0.75 0.6528, 1.0 0.6539, 1.5 0.6509; 4x 0.6476-0.6491 at every weight. The rows at `--extra_w` 1.0 instead of 0.5 (m2w1, kernel -xm2-ew10; TF-IDF / distort / SVC alone 0.466 / 0.335 / 0.511): 0.6516 at TF-IDF 0.25 (+0.0018 on K), 0.6531 at 0.5 and 0.75, 0.6524 at 1.0: the same lever as the TF-IDF weight and no better than 0.5 at 0.5. Mixing rows (TF-IDF and distort on 2x, the SVC on nlm_matched_clean, its best alone): 0.6509 / 0.6516 / 0.6505 at TF-IDF 0.25 / 0.5 / 0.75, below all three on 2x; 4x n-gram members lose with either SVC. A TF-IDF x distort x SVC-weight grid on 2x tops out at +0.0052 over K (TF-IDF 1.0, distort 0.3, SVC 8): flat, so only the one-knob TF-IDF 0.5 goes to the LB | 2026-11-03 (#48 TF-IDF 0.5: 0.663, #51 0.75: 0.663, vs K's 0.666) | 4x drops out of the lineup; the TF-IDF weight stays 0.25 |
| exp037 | The other public 0.666 is synthreaper's Sovereign Gold Apex (alexchilton's verbatim run; 0.665 on synthreaper's page): One Swap + Sinkhorn 0.30, typography x1.35, atlas_margin 0.32, and after the typography step Roman Tamrazov's sibling-style residual (V40A: per family a stylometric LR mixed into the sibling probabilities of low-margin rows, family mass kept, max_alpha 0.10) and mercurydust's V34.1 pairwise verifier (a same-model pair classifier on the official rows with the ChatGPT A/B annotations, revision 03; fused at 0.10 on rows with top-2 margin < 0.35). K has neither. [`exp037_sovereign_posthoc.py`](exp037_sovereign_posthoc.py) runs both verbatim from the pinned notebook out of fold (V40A cross-fitted; V34.1 per fold with only the training rows' annotations, as in the real run) on exp036's K replica | V34.1 alone: **0.044** (chance 0.056; true class's mean rank 9.85 of 18, random 9.5; probabilities nearly flat, 0.04-0.07): no signal on unseen prompts. On K: + V40A +0.0008, + V34.1 -0.0004, both (Sovereign) -0.0007. On K + TF-IDF 0.5 (**0.6542**, +0.0045 [+0.0015, +0.0078] vs K): + V40A -0.0026, + V34.1 -0.0033, both -0.0044. So Sovereign's 0.665/0.666 is One Swap + Sinkhorn 0.30 (C, 0.664) within noise | not submitted | build_nlm.py's sov knob (verbatim cells + block) and -xm2-sov / -xm2-tf50-sov fast commits kept for later |
| exp038 | K's rows make infer.py's TF-IDF member much stronger alone and weighing it 0.5 is the steadiest gain on K (exp036), so is the member itself too small for ~51k fit rows (char_wb 2-5 at 60k features + word 1-2 at 30k, C 20)? [`exp038_tfidf_capacity.py`](exp038_tfidf_capacity.py) refits it out of fold with K's rows at char_wb 2-5 200k + word 1-2 100k (big) and char_wb 1-6 300k + word 1-3 150k (big3) and scores it in exp036's K replica | alone: infer.py's 0.4638, big 0.4638, big3 0.4657. Replica at TF-IDF 0.25 / 0.5 / 0.75 / 1.0: infer.py's 0.6498 / **0.6542** / 0.6528 / 0.6539, big 0.6498 / 0.6516 / 0.6516 / 0.6531, big3 0.6498 / 0.6535 / 0.6516 / 0.6535: no gain, the member's weight is the lever, not its size | not submitted | 2 workers; its first run was stopped while exp036 ran (swap), the saved folds resumed |
| exp039 | Public data the open pool lacks (the rules allow external data that is freely and publicly available). The open pool already merges 55 public Kaggle sources; a Kaggle search (2026-11-02) found two new ones with real API text, kilupy's [18-model prompt-paired corpus](https://www.kaggle.com/datasets/kilupy/ntl-18-model-corpus) (CC BY 4.0: 16,603 Claude passages from the Anthropic API, 3,338 prompts x 5 Claude models, + 300 per other model via OpenRouter; no overlap with the pool or train) and enaimaan's 9,719 GPT-5.6 / GPT-6 passages (mixed licence); a search off Kaggle (HF, GitHub, Zenodo) found lechmazur's debate transcripts (GitHub, 683 shared motions, 14 of the 18 models, no licence file; 57,269 ~120-word passages after removing claim tags), lechmazur's stories, woog's arena-prose (100 prompts x 12 models) and single-model sets (glm-5.3-flash, kimi-k3, qwen3.8-max-preview, mostly off-genre). [`exp039_external_corpora.py`](exp039_external_corpora.py) fits infer.py's TF-IDF LR on external rows only (K's 2x draw, then + each source) and scores it on the official rows; exp034 / exp036's m2k refits the members with K's rows + kilupy | within Claude: K's draw 0.642, + kilupy 0.662; within GPT: 0.513, + enaimaan 0.517. 18-class: K's draw 0.4586, + debate (1.5k / label) **0.4449**, + kilupy 0.4583, + both 0.4483: off-genre debate text hurts, as the open pool's author found. Members with K's rows + kilupy (69,389 rows): TF-IDF alone 0.4605, distort 0.3327, SVC **0.5160** (K's: 0.4638, 0.3368, 0.5105). Replica with all three refitted, TF-IDF 0.25 / 0.5 / 0.75 / 1.0 / 1.5 / 2.0 / 3.0: 0.6487 / 0.6502 / 0.6535 / 0.6554 / **0.6568** / 0.6587 / 0.6539, against K + TF-IDF 0.5's 0.6542 (1.5: +0.0026 [-0.0044, +0.0100]; mostly fold 4; the same at Sinkhorn 0.20 / 0.45); K's rows alone at 1.5: 0.6509. Prior correction of the TF-IDF / distort members (minus their fit rows' log class share, which the external rows skew 1.3k-3.9k per label (kilupy: 7.2k for Claude)): within +/-0.001 at every weight, the Sinkhorn step already absorbs it. Zek-Takai's glm53-flash-harvest prose register (Hugging Face, MIT; 149,146 single-paragraph passages of GLM-5.3-Flash fiction from the open FP8 weights, temperatures 0.6-1.05), within GLM: K's draw 0.597, + 1.5k **0.543**, + 4k 0.523: off-genre again, dropped | 2026-11-03 (#50: **0.655**, -0.011 vs K) | build_nlm.py's kx knob and tf150; dropped after the LB (log: kilupy rows appended 20,503, external rows 69,389) and in the 2026-11-03 lineup instead of -xm2-tf75-cx; combo_check now reverts knobs last-first (builds unchanged) |
| exp040 | The open pool flags 69,745 of its 190,588 passages `flag_kb_proxy` (thousands for every label but gemini-3.7-flash and qwen3.8-max; about half of each GPT label). If the competition's passages came through the same proxy, those rows would match the hidden test best. [`exp040_pool_origin.py`](exp040_pool_origin.py) fits infer.py's TF-IDF member on pool rows only, 1,500 per label from each arm, and scores it on every official row (the pool holds no train-prompt rows, so this is out of sample) | proxy rows 0.3912, non-proxy rows 0.3978 (on the 16 labels with both arms 0.3746 vs 0.3884), the match_weight draw (35% proxy) **0.4230**: typography matching is what transfers, not the proxy route. Per label the proxy rows are much worse for kimi-k3 (recall 0.09 vs 0.31), glm-5.3-flash (0.15 vs 0.23) and claude-fable-5 (0.13 vs 0.19) and better for gpt-5.5 (0.41 vs 0.28) | not submitted | no lever; a per-label origin choice is left (n-gram members move the LB little) |
| exp041 | Why did TF-IDF 0.5 lose on the LB (#48, #51: 0.663 vs K's 0.666) after the replica's +0.0045? The replica has no complementary stack, which infer.py mixes in at 15% and whose largest term is an n-gram model (the stylegram SVC, weight 1.516 of ~3). [`exp041_replica_stack.py`](exp041_replica_stack.py) adds that SVC's out-of-fold scores (exp035, P30 or cx extra passages) as a stand-in stack at 15% (softmax of 1.516 or 3 x its log-softmax) and scans the TF-IDF weight | without the stack TF-IDF 0 / 0.1 / 0.25 / 0.5 / 0.75 / 1.0: 0.6502 / 0.6509 / 0.6498 / **0.6542** / 0.6528 / 0.6539; with the P30 stylegram at x3: 0.6490 / 0.6513 / 0.6509 / **0.6498** / 0.6528 / 0.6539 (cx at x3: 0.5 -0.0011 vs 0.25). With a stack as sharp as the real one the gain of 0.5 is gone, as on the LB, so the replica overrated the n-gram weight because the stack already carries n-gram evidence. Weights 0-0.25 change almost no pick | 2026-11-03 | the TF-IDF weight stays 0.25; replica verdicts on n-gram members need the stack |
| exp042 | The replica's largest confusion is gemini-3.7-flash -> 3.8-flash; the pool's author found AI Studio's "3.7" rows indistinguishable from 3.8 (AUC 0.498) and kept only Vertex AI ones from v11 (3,278 rows vs 21,550 for 3.8). [`exp042_gemini_pair.py`](exp042_gemini_pair.py): out of fold on K's replica, the Gemini confusion, each member's 3.7-vs-3.8 offset on true 3.7 / 3.8 rows, and a shift on the 3.7 logit chosen on the other folds | true 3.7: 48 right, 73 called 3.8; predicted 3.7 81 times, 3.8 199 (150 each). The LLM members are unbiased (q14v5 mean 3.7-minus-3.8 log-prob +0.37 on 3.7 rows, -0.35 on 3.8 rows; AUC 0.65-0.68); the n-gram members lean to 3.8 on both (SVC -0.43 / -0.64, TF-IDF -0.46 / -1.27, distort -0.55 / -1.22), and the SVC weighs 12. The blend separates the pair at AUC 0.69, so a shift only trades recall: +0.2 -> 3.7 0.44 / 3.8 0.65, +0.5 -> 0.65 / 0.50; cross-fitted (+0.45 on 4 folds) **+0.0015** [-0.0037, +0.0067] | not submitted | small; balancing the n-gram members' pool per label is the cleaner fix to try with the next member refit |
| exp043 | Where else does the blend lose? [`exp043_member_counts.py`](exp043_member_counts.py): per member, out of fold on K's rows, the predicted count per class (150 true each) and recall; [`exp043_class_bias.py`](exp043_class_bias.py): a per-class bias on the final log-scores learnt on four folds and applied to the fifth | The three LoRA members are balanced (127-165 predictions per class) and carry the best recalls (3.7-flash 0.47-0.49, kimi-k3 0.49-0.51). The n-gram members are skewed by their data: the SVM (weight 12) predicts 3.8-flash 283 times and 3.7-flash 39 (recall 0.12), sonnet-5 234, qwen 207, kimi-k3 98, glm-5.3 100; TF-IDF / distort / stylegram likewise. The blend keeps part of it (3.7 81, 3.8 199, kimi 108) and trades 3.7 for 3.8 recall (0.32 + 0.72 vs a LoRA member's 0.47 + 0.57: the same sum). A learnt 18-way bias does not help: coordinate ascent +0.0002 [-0.0103, +0.0104] (with the stack stand-in -0.0080), even counts -0.0043 (-0.0058): the leftover count skew is confusion, not removable bias, and the soft balancing at 0.30 is about right | not submitted | the post-processing is at its optimum; gains must come from the members, above all the three LoRA members |
| exp044 | Test-time self-training: nothing public uses the hidden test's own passages beyond clustering, balancing and the twin/Gaussian heads. [`exp044_selftrain.py`](exp044_selftrain.py): the replica's final predictions (K + stylegram stand-in x3 at 15%, Sinkhorn 0.30; 0.6520) label all 2,699 out-of-fold rows as one test set; infer.py's TF-IDF views (vocabulary from the test) feed an LR fitted on those pseudo-labels only, cross-fitted by true prompt (oracle) or by infer.py's own test clusters (capped_agglo 0.15: 375 clusters, ARI 0.867), all rows or the top 60% per class, C 3-30, mixed at 0.1-1.0 after or before the balancing | The pseudo-label LR is weak alone (0.29-0.34). With oracle prompt groups it is noise (+0.0026 [-0.0026, +0.0078] at best, w 0.1); with the clusters the hidden run could use, every setting loses (-0.0026 to -0.055): passages of the same prompt split across clusters carry their topic into the neighbour's label | not submitted | dropped (a forum user reports the same for pseudo-labelling the n-gram SVM) |
| exp045 | A new member trained by us on Kaggle's free TPU v5e-8 (forum: ~14x T4x2 for a Qwen3-8B LoRA): [`kaggle/member/tpu_member.py`](../kaggle/member/tpu_member.py) ports l24_worker's LoRA24 recipe to torch_xla SPMD (bf16, fixed bucket shapes, XLA checkpointing); stage 1 on crtproduction's open pool v13 (190,588 passages, 2 epochs), stage 2 on the official rows per exp015 fold and on all; kernel ntl-tpu-op8. [`exp045_tpu_member.py`](exp045_tpu_member.py) rates its out-of-fold log-probs in K's replica (stylegram stand-in) at weights 0.5-4 | op8 version 1 (2026-11-04, ~34 h queued, 2.6 TPU h): stage 1 stopped by its time budget at 1.71 of 2 epochs (4,274 steps in 2.05 h, loss 2.66 -> 1.51); pool-only stage 1 scores 0.6020 on the official rows, out of fold **0.6305** alone (q8v5 0.6146, q14v5 0.6339, ll8v5 0.5964; argmax agreement with q8v5 0.74). In the replica (0.6520) a sixth member is noise at every weight (w1 -0.0022, w4 +0.0012); in q8v5's place at its weight 2.0 **+0.0041** [-0.0044, +0.0126], 3/5 folds up (w2.5 +0.0049; q8v5 1.0 + op8 1.5 +0.0045) -> -xm1-sov-cx-op8r (op8 in q8v5's line). CPU smoke test and the reload check through infer.py's own merge path pass (max diff 1e-6). 2026-11-03 afternoon, for the next kernel (ntl-tpu-ll8q14: Llama-3.1-8B, then Qwen3-14B split 4 ways): the model now goes onto the chips one parameter at a time with its tensor-parallel split (a replicated 14B, 19 GB in bf16, does not fit a 16 GB chip), catch-all prompt_groups of more than 24 rows go solo (33k rows), and --pool-weight p weights stage 1's rows by match_weight^p (exp046); exp045 takes several `dir:tag` members | build_nlm.py -xm1-op8w*, -xm1-sov-op8w* | |
| exp046 | Should a pool-trained member weight the open pool's rows by their typography `match_weight`? The J / K draws (rows drawn in proportion to it) moved the LB and the pool's own study (dataq4_paired.csv: typography-matched sampling +0.026 on 45k passages) agrees, but our TPU members' stage 1 reads the pool uniformly. [`exp046_pool_weighting.py`](exp046_pool_weighting.py) fits infer.py's TF-IDF member on one fixed pool sample (pool release "v12" = Kaggle version of 2026-11-03, 4,000 rows per label at most: 71,541) with per-row loss weights match_weight^p (mean 1 within each label, clipped to [1/c, c]) and scores every official row (out of sample: the pool holds no train-prompt rows) | uniform 0.4290; p 0.5 0.4393 (+0.0103 [+0.0022, +0.0189]); **p 1, clip 4: 0.4460** (+0.0169 [+0.0078, +0.0267], effective sample 0.61); p 2 0.4453 (+0.0162); p 1, clip 10 0.4438 (+0.0147). Every family gains (GPT +0.028, GLM +0.017, Claude +0.015, Gemini +0.010) | not submitted | stage 1 of ntl-tpu-ll8q14's two members uses `--pool-weight 1.0` (clip 4); exp047 tries the same weights on infer.py's SVC pool |
| exp047 | exp046's weights in the submission pipeline: infer.py's 4-view SVC (weight 12) reads the open pool's rows at a flat source weight 0.35; would 0.35 x match_weight (per label mean 1, clip 4) help? [`exp047_svc_pool_weight.py`](exp047_svc_pool_weight.py) refits that SVC out of fold with K's external rows. On the whole pool one fold peaks above ~10 GB (two in parallel starved the Mac and every background job was killed, the midnight job included), so it ran on a fixed 80,000-row pool sample, both arms (`EXP047_POOL_N`) | SVC alone: flat 0.5075, weighted 0.5082 (3.7 recall 0.22 -> 0.26); K's replica with the stylegram stand-in: flat 0.6524, weighted at SVC 12 0.6513 (-0.0011 [-0.0059, +0.0037]), at 6 0.6476, at 20 0.6553 (+0.0029 [-0.0048, +0.0104]); the same without the stand-in | not submitted (-xm1-sov-pw / -xm1-sov-g37-pw built, uncommitted) | no lever for the SVC: the official rows (1.0) and J's rows (drawn by match_weight) already set its typography; the weighting stays for the TPU members' pool-only stage 1 (exp046) |
| exp048 | Does V34.1's test-loop index fix (sambitpadhan's public 0.667; build_nlm.py `vfix`) change the pairwise verifier? Its test loop reads `Cte[q-start]`, `Wte[q-start]`, `test_texts[z-start]` where q already indexes the test rows, so after the first 128 test rows 4 of its 10 pair features come from the wrong passage. [`exp048_v34_fix_oof.py`](exp048_v34_fix_oof.py) builds kernel ntl-v34-fix-oof (CPU; the verifier is public code, so it runs on Kaggle, not here): the scored 0.668's v34_pairwise.py on each exp015 fold as the test set, published and fixed (simulation edits: the A/B canonical train file and the A evidence spans cut to the training folds); `score` rates both outputs alone and as V34.1's fusion on K's replica | Kernel ran 2026-11-05 00:13-00:22 UTC (44 s per run; fold 0: 2,159 training rows, 540 held out, 17,218 evidence spans, 18,000 positive / 51,977 negative pairs, as designed). On unseen prompts the verifier is **uninformative**: standalone balanced accuracy 0.0456 as published, 0.0400 fixed (chance 0.0556); the true class ranks 8.84 / 9.30 of 0-17 on average (random 8.5), its probabilities are nearly flat (mean max 0.074) and lean to the Gemini labels. Fused as infer.py does (margin < 0.35, weight 0.10, before the balancing) on K's replica (0.6520): published **-0.0018** [-0.0048, +0.0011], fixed -0.0004 [-0.0037, +0.0030]; at 0.2 / 0.4 both lose more. The fix halves a small loss; it does not make V34.1 useful, so the verifier is not what lifted J + Sovereign (0.666 -> 0.667), which agrees with V35's settings scoring the same on the board (#53) | build_nlm.py -xm1-sov-cx-vfix-pp13-p30 and -xm1-sov-cx-pv0-pp13-p30 (Sovereign's steps with the verifier fused at 0; both one line from the scored 0.668; built, not pushed) | |
| exp049 | ozertuu's later public notebooks (0-672-dual-svc-residual-refinement-apex, 0-669-dirichlet-stylometric-blend, 0-668-sinkhorn-optimal-transport-blend; 2026-11-05 18:14-18:22 UTC) describe the private SVM behind the 0.672 in a code comment: "Super-SVC V5 (trained on 39.8k clean balanced pool + Claude extra, CV 0.3630)", read at 6.0 beside the open-pool SVC at 4.0; the public fallback (Nuri Dudak's v4n at 1.2 beside 10.0) is labelled a "decoy", "safely capped at 0.665-0.666". [`exp049_balanced_pool_svc.py`](exp049_balanced_pool_svc.py) fits v4n's recipe (four TF-IDF views, LinearSVC C 0.5, balanced class weights) on pool v14 rows only (out of sample on every official row: the pool holds no train-prompt rows), 2,211 per label (= 39.8k / 18): at random (r2211), by match_weight (m2211, J's draw), the top match_weights (t2211), 3,541 by match_weight (m3541), m2211 with the Claude labels 2x (m2211c), and a 39,798-row draw in the pool's own label mix (p39798); ~75-115 s a fit on one worker. Scored alone and in K's replica (exp047's, the stylegram stand-in at 15%, Sinkhorn 0.30) in the pre-fit SVC's slot against version 4's SVMs (in-notebook 10 + v4n 1.2, v4n's out-of-fold stand-in = the in-notebook SVM) | alone: r2211 0.4175, **m2211 0.4656**, t2211 0.4353, m3541 0.4634, **m2211c 0.4697**, p39798 0.4182 (in-notebook SVM 0.5105). Balanced pools remove the SVM's count skew (gemini-3.7 / 3.8-flash predicted 166 / 185 times for m2211, 14 / 349 for p39798, 39 / 283 for the in-notebook SVM). Replica (version 4's SVMs 0.6502; our 0.668's in-notebook 12: +0.0019 [-0.0000, +0.0041]; target mix 0.5 / 0.75: +0.0004 / +0.0007): version 1's 4 + 6 -0.0033 (m2211) to +0.0004 (m3541), m2211c -0.0011; beside the in-notebook SVM at 10, at 6: m2211c **+0.0042** [-0.0026, +0.0107], t2211 +0.0033, m3541 +0.0019; at 7 + 3: m3541 +0.0030, m2211 / m2211c +0.0022. Every interval spans 0; none of ours reaches his CV 0.3630, so his V5 is not one of these | 2026-11-06 | build_nlm.py `bs` (m2211c fitted in the setup cell, saved in v4n's format, reload-checked, read through --ours_svc) with `w46` (4 + 6) or `w106` (10 + 6), each with and without tm50 |

## Next

- exp008 is scored: none of helper 15%, rare-class SVC or dual head beats V28 (0.642). The Qwen share is the one lever
  with LB support (5 -> 10% gave +0.001 twice for lightningv08; 15% + helper 15% gave 0.643 for Areeb Ali, while
  helper 15% alone gave 0.641 here). The public top is 0.651 (dhruvtibarewal/nlm-v27, a separate pipeline whose
  Llama-3.1 input is gated for this account).
- 2026-10-26 ("do it all"): today's 2 slots go to exp011 (nlm-v27 without Llama) and exp010 at 10%; 2026-10-27's go to
  exp010 at 5%, Qwen 15% (V28's inputs), Qwen 20% and the re-committed control (both on upstream's updated inputs:
  lightning assets v15, lucasboesen's gen_passages.csv v8, because Kaggle ignores version pins).
- The SVC pool-weighting lever (exp004-exp007) is done: +0.001 / -0.001 / -0.003 on three bases.
- 2026-10-26 (user: build on the public 0.651): exp013 (nlm-v27 + Llama via avazaku's cache + ModernBERT + small fixes)
  goes in at 00:00 UTC 2026-10-27 with the three remaining V28 variants (exp010 at 5% dropped). One slot is kept for
  exp013 + RoBERTa (exp014), if exp015 shows it adds out of fold. Publish only above 0.651 and only after checking that
  Dhruv's own ModernBERT notebook has not already scored the same thing.
- 2026-10-26 22:30 (user: "Use the gpu quota as much as you want", the free 45 h/week; pay-to-scale is still money): the
  replicas show RoBERTa does not add once nlm-v27's own encoder types are in, so the reserved slot does not go to
  ntl-nlm27-mb-enc. Another pool-trained Qwen member (Dhruv's q25_14v5) does not add either. The bet is a new decoder
  family (exp016, Ministral-3-8B); next candidates, after the weekly reset (2026-10-31): GLM-4-9B-0414 (MIT, Lucas
  Boesen's 25-layer copy is already an nlm-v27 input; GLM-5.3 / -flash are the weakest classes) and, only with the user's
  say-so on its licence, a Gemma base for the Gemini confusions.
- 2026-10-27 00:30 UTC: #13-#16 submitted at 00:00 (one slot left today, kept for N3). The probe passed GLM-4-9B and
  Mistral-7B. Kernels for a GLM-4-9B member are built and wait for the weekly reset (2026-10-31 00:00 UTC), since this
  week's quota (25.2 of 45 h used at 23:53 UTC, ~14 h committed to Ministral stage 1, stage 2 and N3) cannot fit its
  ~18 h: ntl-l24-glm9-s1 (10 h, ~1.3 pool epochs), ntl-l24-glm9-s1b (continues it to 2 epochs: l24_worker's stage 1
  now takes --init, loading the adapter before the process group because peft's loader takes a tensor-parallel path once
  one exists; smoke-tested on two CPU ranks, the first run's loss bit-identical to before), ntl-l24-glm9-s2. Whether
  GLM runs depends on what Ministral adds in exp015. N3's hidden run gains ~1 h of Ministral inference (6 adapters on
  ~4,000 rows), which comes out of ATLAS's time budget; #13's scoring time shows how much slack there is.
- 2026-10-27 08:00 UTC: #13 (exp013) scored **0.645**, 0.006 below the 0.651 it builds on; the V28 variants scored 0.640-0.642
  (control 0.642). The public forks of the same pipeline locate the loss: jnliang's C9 notebook records Dhruv's
  ModernBERT (nlm-enc-v5) at weight 1.5 on its own 0.651 reproduction as **0.632** (and a READER-adapted ModernBERT as
  0.647); maverickss26's v3 skips the zero-weight TF-IDF fit, as exp013 does, and keeps 0.651; avazaku's Q35 restoration
  scores 0.649; kozykappa's SVC topic correction (its only version, alpha 0.62) stays at 0.651 (mohammedafreedpasha's
  0.651 is its V24, a plain reproduction; the re-weighted V25 is unscored). So ModernBERT, though
  +0.008 in the exp015 replica, loses on the hidden test, like every other OOF-only gain so far (exp007, exp010, exp014).
  Next candidate: the exact 0.651 recipe (avazaku's cells) + our Ministral member only, no ModernBERT, guard or partial
  ATLAS. Its ~45 min of inference must not starve ATLAS, whose budget ends at a fixed 8.3 h: loading Llama from avazaku's
  notebook-output mount took ~2,140 s in our commit run (~7.6 MB/s), so a CPU probe (ntl-llama-copy-probe, no GPU quota)
  times one sequential copy to local disk instead.
- 2026-10-27 13:40 UTC (user: submit the top public notebook with our experiments; experiment until the slots reopen;
  share it if it becomes the top public score): the top public Code score is still 0.651, now held by seven notebooks
  (nlm-v27, avazaku's reproduction, maverickss26 v3, kozykappa, mohammedafreedpasha V24, Dhruv's Fully Reproducible,
  a plain copy). Today's five slots are used, so 2026-10-28 00:00 UTC gets five of the six committed Ministral variants
  (w 1 / 2 / 3, ATLAS off or kept to its deadline), chosen by #17. GPU quota: 37.5 of 45 h used (settings page). The
  remaining ~7 h are held for the follow-up the LB picks: a second pool epoch for Ministral (ntl-l24-*-s1b) if it
  helps, a GLM-4-9B member if not. A short GLM run tonight would see only ~0.3 pool epochs (Ministral's real speed was
  1.5x below its probe), too little to be a fair test of the family.
- 2026-10-27 17:40 UTC: #17 (ATLAS off) scored 0.643, so ATLAS is worth +0.008 and its time is protected. exp018 made
  the l24 members ~1 h faster on the hidden run (GPU pooling; a copy per GPU for the 8B members; exact to 7.6e-6),
  so 2026-10-28 00:00 UTC submits mn8w2-dp, mn8w3-dp, mn8w2-deadline, mn8w2-noatlas, mn8w3-noatlas. Reading the scores
  (~08:00 UTC): dp vs deadline at w2 = was ATLAS cut short; noatlas w2 / w3 vs 0.643 = Ministral's own effect; any of
  them above the top public score -> recheck the Code tab and publish (publish_nlm.py knows the -dp variants). GPU
  quota left 5.6 h (the checks and commits used 1.75 h); the TPU probe (separate 20 h) has been queued since 13:53.
- 2026-10-27 20:30 UTC: exp019 (ATLAS levers). 2026-10-28 00:00 UTC now submits mn8w2-dp, mn8w3-dp, mn8w2-noatlas,
  dp-a2 and dp-a20 (mn8w2-deadline and mn8w3-noatlas dropped: dp2 against n2 still shows what ATLAS adds in the faster
  run, dp3 against dp2 the weight). The two ATLAS changes run on the plain recipe, whose score (0.651) is known, so each
  reads directly against it and either can win without Ministral; the winners combine on 2026-10-29.
- 2026-10-28 00:50 UTC: the five submissions went in at 00:00 (INDEX #18-#22, scores ~08:00). The top public Code score is now **0.654** (Roman Tamrazov's "Who am I?" = nlm-v27 + a gated typography likelihood in place of the post step, exp020), so a variant must beat 0.654 to be published. 2026-10-29's slots go to that recipe plus whichever of a2 / a20 / Ministral wins today (ntl-v38-* built, committed after the scores; ~10 GPU min per fast commit, 5.2 h of quota left).
- 2026-10-28 07:00 UTC: all five scored by 06:37 (INDEX #18-#22). Ministral loses 0.006-0.016 (dropped), the second ATLAS -0.001, ATLAS-8B at 20% +0.001 (0.652). None beats the top public 0.654. exp021/022: Roman's step sits on a plateau and no other style evidence adds. 2026-10-29 00:00 UTC maps ATLAS-8B's weight on the 0.654 recipe: ntl-v38-dp (control), -dp-a20, -dp-a30, -dp-a40, -dp-a30-m45 (30% on rows with top-2 margin < 0.45). All five fast commits COMPLETE by 07:11 (v1 each: FAST_COMMIT placeholder, Llama copied, inputs found; 4.77 GPU h left until 2026-10-31) and scheduled for 00:00:05 UTC.
- 2026-10-28 08:00 UTC: forum (read-only): HALX2158 reports hidden-test deltas are not rerun noise (the same predictions rescore identically), zero-weight ablations where a weak but differently trained member is worth -0.014 and two centred twins -0.017, and a Mistral-7B v5-pool member at w 1.0 +0.002 on nlm-v27 without Llama; Harshita Kumari's v5-pool retrain of q25_14 (OOF 0.569 -> 0.605) lost 0.004; s0chn1y / GoPain: full Sinkhorn is a bet on an even test mix (the private LB's mix differs), and fold CV over-picks test-time centring. Since the hidden rerun costs no GPU quota (only the ~10 min fast commit does), the next LB probes, after the ATLAS weight, are the recipe's test-time knobs on the 0.654 base: twin weight (`--adapt_w` 1.0), cluster cut (`--adapt_thr` 0.15), complementary stack share (`--comp_w` 0.15); a partial Sinkhorn is a hedge for the final selection.
- 2026-10-28 10:20 UTC (goal: 0.655+ by the 00:00 reset, submit, publish if it scores): the Code tab now has PeterDreamHan's Soft Sinkhorn 0.5 at **0.653** (one change on the 0.651 reproduction). With Roman's +0.003 and our ATLAS 20% +0.001 at other stages, the best bets stack them (exp024). The control slot (ntl-v38-dp, ~0.654 by construction) and the a30 / a40 / a30-m45 slots are replaced: 2026-10-29 00:00 UTC submits ntl-v38-dp-sk50, -dp-sk50-a20, -dp-sk25-a20, -dp-sk50-a30 and -dp-sk25: a 2 x 2 of Sinkhorn 0.5 / 0.25 x ATLAS 10% / 20% plus 0.5 with 30%. -dp-a20 (Sinkhorn 1.0) was in the plan as a hedge against overlap until exp024's replica put a = 1 last on every uneven mix, with or without the step. All five fast commits COMPLETE by 10:42 UTC (v1 each: FAST_COMMIT placeholder, Llama copied in 91-128 s, inputs found, no errors); the scheduler (midnight_submit8.sh) submits them at 00:00:05 UTC, and the Code tab's top three are polled every 30 min until 23:40. 13:13 UTC: the poll flagged alexchilton's [0.654: Full Ensemble + What Failed](https://www.kaggle.com/code/alexchilton/name-that-llm-0-654-full-ensemble-what-failed) at the top of the score sort. Its version 5 is a quick save that only rewrites the intro: the code is Roman's 0.654 notebook unchanged, which scored 0.654 on their account (version 4). No new lever, the top public score stays 0.654, the lineup stands; the poll now compares the top three as a set with each one's latest version time, so ties swapping places do not trigger it.
- 2026-10-28 15:20 UTC: mercurydust's [Name That LLM-Submission](https://www.kaggle.com/code/mercurydust/name-that-llm-submission) took the Code tab's top score, **0.660** (exp025), so the Roman-based Sinkhorn lineup (best guess ~0.655-0.657) can no longer be shared. 2026-10-29 00:00 UTC submits five forks of its scored version 2 instead: `ntl-v31-dp`, `-dp-a20`, `-dp-a30`, `-dp-mg`, `-dp-a20-mg`, a 2 x 2 of ATLAS 10% / 20% x V31's typography gate / margin gate only, plus ATLAS 30%. Publish only a variant that beats 0.660 (rechecked on the Code tab first). The five Roman-based -sk commits stay ready for a later day. All five V31 fast commits COMPLETE by 15:42 UTC (v1 each, on V31's docker image: FAST_COMMIT placeholder, Llama copied in 103-122 s, every input found, no errors); midnight_submit9.sh submits them at 00:00:05 UTC, and the Code tab's top three are polled every 30 min until 23:40.
- 2026-10-28 22:30 UTC: the Code tab's top three are unchanged (mercurydust 0.660 first; a new otmaneelmahdaouy "NTL v33 Championship Veritable", Roman's 0.654 with his older blend code, sits fourth). Roman pushed v32-v33 (V40A, exp026: no OOF gain), so the midnight lineup stays as planned.
- 2026-10-29 06:37 UTC: the V31 lineup scored (INDEX #23-#27): ATLAS-8B at 20% or 30% **0.663** (+0.003 over the control's 0.660), the margin gate 0.000 alone and -0.002 on top of ATLAS 20%. The Code tab's top was 0.660 (Roman's v33 "V40A" and mercurydust), so `ntl-v31-dp-a20` was published at 06:41 UTC as [0.663 | 0.660 V31 + ATLAS 20%](https://www.kaggle.com/code/omerfarukmerey/0-663-0-660-v31-atlas-20) (publish_nlm.py with kaggle/nlm/publish/ntl-v31-dp-a20/results.json; code = the scored v1; the save renamed the slug, so later doc versions must be saved with id omerfarukmerey/0-663-0-660-v31-atlas-20, as its kernel-metadata.json now has). avazaku's Llama asset cache is gone since the night of 2026-10-28/29 (403; shows as `deleted/140855160` in our inputs), so new commits of any nlm-v27 / 0.654 / 0.660 fork can no longer load Llama-3.1-8B from it: the alternative is Meta's `metaresearch/llama-3.1` model, whose licence only the account owner can accept (without Llama the 0.651 recipe lost 0.008, #12).
- 2026-10-29 13:20 UTC (goal: beat 0.663): alexchilton's public `llama-3-1-8b-base` model is byte-identical to the Llama copy in avazaku's deleted cache (ntl-llama-mirror-check), so commits work again (`ntl-v31ac-*`, Llama copied in 203-274 s); the published notebook's rerun note now points to it (version 4, docs only). lightningv08's new public 0.661 = mercurydust's 0.660 + his Qwen3.8-27B GSQ3 readout at 10% (exp027), a second lever measured on the same base as our ATLAS 20% (+0.003). 2026-10-30 00:00:05 UTC submits (midnight_submit10.sh) `ntl-v31ac-a20-gsq10`, `-a30-gsq10`, `-a20-gsq20` (GSQ ran on the 3 public rows in each fast commit: 220-289 s, no skip), and without GSQ `-a40`, `-a30-m45`, all v1. A score above 0.663 gets published after a Code-tab recheck; the tab's top three are polled every 30 min until 23:40 (watch_top.sh).
- 2026-10-29 14:40 UTC: alexchilton re-ran our published 0.663 code (Llama line pointed at his own upload of the same weights) and scored **0.662** ([0.662: All Public + What Failed](https://www.kaggle.com/code/alexchilton/name-that-llm-0-662-all-public-what-failed)); his table of identical-code reruns: nlm-v27 0.651 / 0.651 / 0.643 / 0.651, Roman's 0.645 / 0.654, V31 0.660 / 0.660. The 0.643 / 0.645 runs match ATLAS being dropped (our ATLAS-off control scored 0.643), which our forks avoid; a +-0.001 spread remains (GPU nondeterminism or input drift). Inputs updated after our 0.663 commits (2026-10-28 15:30): abdullah1afify/ntl-generations (10-29 03:02), lucasboesen/ntl-free-proxy-generations (10-29 01:27), prvsiyan/prvsiyans-extended-name-that-llm-dataset (10-28 19:20), all extra-passage sources of the comp stack; every push attaches the latest versions, so the 2026-10-30 variants (#28-#32) run on them (V31 still scored 0.660 for alexchilton after those updates). He also lists turning the Qwen3.5-9B token-attention member back on at -0.011 (0.651 -> 0.640), so hiding lightningv08's Qwen3.5 config from the comp stack (exp027) matters.
- 2026-10-29 18:30 UTC: the Code tab's score sort now puts leoprovorov's "He-Who-Must-Not-Be-Named" first with a displayed score of 1645.5 (not a balanced accuracy; its own text says public 0.552), so our 0.663 is still the top real score. roserrll's public copy of our a20 code (Llama lines pointed at alexchilton's model, nothing else changed, same Docker image) scored **0.662**, like alexchilton's rerun: both ran on the 10-29 inputs. The three updated sources only appended tagged batches: abdullah1afify/ntl-generations v3 -> v4 (+770 rows, batch d1029), lucasboesen/ntl-free-proxy-generations v10 -> v11 (+480, batches v2b19-v2b20), prvsiyan's extended dataset v6 -> v7 (`passages_clean.csv` +144, split new2 = dataset version 5). Replaying comp_stack's `load_extra_passages` locally: 10,325 rows / 708 prompts on the 10-28 files (our 0.663 run) vs 10,599 / 726 on the 10-29 files (+274 rows in 18 prompts, which feed the stylegram SVC, its centred twin and the GPT / Gemini / GLM gates), and nothing else among the inputs changed after 10-28 15:30 except lightningv08's GSQ assets (hidden from the comp stack). build_nlm.py's `PIN_10_28` keeps only the batches each file had on 10-28 (a whitelist, so later uploads are dropped too); the built notebook's own loader gives exactly the 10-28 rows (order and every column) on both the 10-28 and the 10-29 files. Pushing the pinned variants failed: the weekly GPU quota is used up (`get_accelerator_quota_statistics`: 84,757 s used of a 75,600 s allowance; refresh 2026-10-31 00:00 UTC; the account reports pay-to-scale enabled). So 2026-10-30 submits the unpinned v1 commits as scheduled (#28-#32, run on the 10-29 inputs), and pinned versions can be committed from 2026-10-31 00:00 UTC.
- 2026-10-30 08:31 UTC: the five exp027 variants scored (INDEX #28-#32), all on the 10-29 extra passages, where #24's a20 code scored 0.662 in two outside reruns: GSQ at 10% after ATLAS 20% **0.661** (-0.001), after ATLAS 30% **0.659**, at 20% **0.655**, so lightningv08's +0.001 on the plain 0.660 does not stack with our ATLAS weight and GSQ is dropped; ATLAS 40% **0.661** and 30% on margin < 0.45 **0.662** (0.000). Nothing beats 0.663, so nothing is published. The pinned (PIN_10_28) builds can be committed after the 2026-10-31 00:00 UTC quota refresh.
- 2026-10-30 09:30 UTC: the Code tab's top real score is still our 0.663; lightningv08's new [0.662 | Qwen3.8-27B + ATLAS](https://www.kaggle.com/code/lightningv08/0-662-qwen3-8-27b-atlas) is his GSQ at 7.5% after our ATLAS 20% (frozen prefit caches), in line with exp027's GSQ result. Staff confirmed in the rules thread that public community datasets (proxy-generated ones included) and public weights are fine to train on. exp028 (five one-knob probes on the pinned a20 code) is built; `kaggle/tools/midnight_push_submit.sh` commits them after the 2026-10-31 00:00 UTC quota refresh and submits each completed commit.
- 2026-10-31 03:48 UTC: the 00:00 job never ran: the Mac slept on battery with the lid closed, and a single long `sleep` only counts awake time (the scheduler now waits on the wall clock). With the quota back (GPU 2.1 of 45 h), the five exp028 commits were pushed from 03:49 (a25 and sk30 COMPLETE by 03:55, logs clean: FAST_COMMIT placeholder, Llama copied in 199 s, every input found); each is submitted when the batch completes. exp029's two fold-0 ATLAS kernels follow in the freed GPU sessions.
- 2026-10-31 07:25 UTC: exp029's fold-0 kernels finished (cv-off 85 steps, cv-ext 155 steps; scoring 26-29 min for 540 rows). The retrained ATLAS-8B with open-pool passages is clearly better alone but invisible through the linear mix (flat scores); a power mix uses it in the replica (+0.015 on the linear mix, about +0.01 cross-fitted, CI includes 0), while the official-only retrain power-mixed loses. Next: the full-data retrain, the check kernel, and the p2/p4/p6 LB probes on 2026-11-01.
- 2026-10-31 16:55 UTC: exp028 scored: Sinkhorn 0.30 gives **0.664** (new best). The Code tab's top is now 0.664 twice, both forks of our 0.663: judith007 (Sinkhorn 0.60 + V31 typography evidence x1.2 instead of x1.5, extra passages unpinned) and zbigniewkirchner (SVC pool = crtproduction's 198k open pool, --svc_w 12; his ladder: svc_w 1.5 0.664, 6 0.659, 12 0.664, 20 0.664). A tie, so nothing is shared. exp029's 1,000-per-label fold-0 run matches the 500 run alone (0.404 vs 0.406) but its power mix gains nothing (k 4: 0.661 vs the linear mix's 0.663), so the 500 run's +0.015 is partly the luck of which low-margin rows it fixes; the power mix stays an LB probe. The full-data bundle trained 180/180 steps (finished ~10:55 UTC; the local waiters had died on a DNS outage, so the check kernel went out at 16:53). exp030 (open-pool SVC out of fold) started.
- 2026-10-31 22:05 UTC: exp029's fold-1 run (ntl-atlas-cv-ext-f1, 500 open-pool passages per label, 155 steps) corroborates the power mix: k 4 +0.019 [+0.002, +0.035] on fold 1, +0.018 [+0.003, +0.032] on both folds pooled, k 2-8 positive on each fold. The 1,000-per-label fold-0 null stays the counterexample, and all of it is the replica, not the full V31 pipeline, so the 2026-11-01 ax4 submissions (full-ext bundle, 500 per label) remain the test.
- 2026-10-31 22:45 UTC: exp032: the token log-probabilities of both hold-out bundles give no better ATLAS readout than the power mix (mean log-likelihood 0.652-0.653 vs argmax-prod^5 0.652 in the replica), so nothing new is built for it; exp031 recorded (Sinkhorn and typography knobs flat out of fold).
- 2026-10-31 22:45 UTC: exp029, two retrains together: on fold 0 the mean of the 500- and 1,000-per-label bundles' scores is 0.452 alone (0.406 and 0.404 each; they agree on 49% of argmaxes), but power-mixed it gains less than the 500 run alone (k 6 +0.007 vs +0.017; 540 rows, CIs about +-0.02). ntl-atlas-cv-ext-f1-s18 (fold 1, seed 18, so another open-pool sample) tests a two-bundle ATLAS on a second fold; ntl-atlas-full-ext-s18 is the matching second bundle for the LB (both pushed 22:43 UTC).
- 2026-11-01 00:35 UTC: #38-#42 submitted 00:00:38-00:01:05 UTC. `exp029_atlas_ext.py pair` now runs the two-retrain test (rows both bundles scored, bundle a alone vs the mean and the geometric mean of a and b, one Sinkhorn over every fold); on fold 0 it reproduces the scratch numbers above. 2026-11-02 candidates: judith007's 0.664 is Sinkhorn 0.60 + typography x1.2, while our Sinkhorn 0.60 alone scored 0.658 (#36), so x1.2 looks worth about +0.006 there, which no OOF can see (exp031: <= 0.0008 between x1.0, x1.2 and x1.5). Built and queued for fast commits after the s18 kernels: ntl-v31ac-a20-sk30-typo10 (sk30 + x1.0) and ntl-v31ac-a20-sk20-typo12 (Sinkhorn 0.20 + x1.2), each one line from a committed variant; spares sk30-typo12, sk20, sk30-osvc15 are already committed.
- 2026-11-01 02:40 UTC: exp029, two retrains on fold 1 as well: ntl-atlas-cv-ext-f1-s18 (seed 18, so another 500-per-label open-pool sample; 155/155 steps) scores 0.436 alone (seed 17: 0.415) and power-mixes as well as seed 17 on fold 1 (k 4 +0.015 each, k 6 +0.028 vs +0.019). Pooled over folds 0+1 (1,079 rows, `exp029_atlas_ext.py pair`), the mean of two bundles' scores is better alone (0.446 vs 0.410 and 0.420) but power-mixed it loses to bundle a alone at k 2-6 (k 4 -0.010 [-0.021, +0.001]) and only ties at k 8 (+0.001), so no two-bundle variant is built and ntl-atlas-full-ext-s18 (180/180 steps) stays unused. Over the four retrains, the power mix at k 4 gains +0.004 to +0.020 per fold on the 20% linear mix; only the 1,000-per-label fold-0 run is flat. Fast commits ntl-v31ac-a20-sk30-typo10 v1 (pushed 02:06 UTC, COMPLETE) and ntl-v31ac-a20-sk20-typo12 v1 (pushed 02:17 UTC) are ready for 2026-11-02.
- 2026-11-01 07:18 UTC: #38-#42 scored (INDEX): open-pool SVC at 12 **0.664** and at 20 **0.664** (= #34, neutral on the sk30 code); x ATLAS^4 with our retrained bundle **0.654** (-0.010), with the open-pool SVC 0.657, plus typography x1.2 0.656. So exp029's power mix, +0.018 [+0.003, +0.032] out of fold on two folds and positive for three of four retrains, lost on the LB like the replica's earlier positives (ModernBERT, Ministral, the margin gate); it is dropped and the two-bundle idea with it. Nothing beats 0.664 and nothing is shared. The margin-gate scan (scratch, both bundle sets) had shown the power mix flat from gate 0.2 to all rows, so coverage was not the issue. 2026-11-02 lineup, all one or two lines from the 0.664 code: Sinkhorn 0.20 (sk20 v1), Sinkhorn 0.10 (ntl-v31ac-a20-sk10, built and committed today: lightningv08's new public 0.662 runs with no balancing at all, and every softer step has paid on ours: 0.60 0.658, 0.45 0.663, 0.30 0.664), typography x1.2 (sk30-typo12 v1) and x1.0 (sk30-typo10 v1), and Sinkhorn 0.20 + x1.2 (sk20-typo12 v1). sk30-osvc15 is dropped (svc_w 12 and 20 already tie).
- 2026-11-02 01:55 UTC: #43-#47 submitted 00:00:41-00:01:10 UTC (sk30-typo12, sk20, sk20-typo12, sk10, sk30-typo10, subs 57887256-57887347), scores expected ~07:00-08:00 UTC. The user restated the sharing rule for them (20:57 UTC 11-01): one that passes 0.664 is published (the best one, after the Code-tab recheck); publish_nlm.py dry runs exist for all five.
- 2026-11-02 07:50 UTC: #43-#47 scored at 07:38 (INDEX): Sinkhorn peaks at 0.30 (0.10 0.658, 0.20 0.662, 0.30 0.664, 0.45 0.663, 0.60 0.658); the typography scale is flat (x1.0 / x1.2 / x1.5 all 0.664 at 0.30, x1.2 = x1.5 = 0.662 at 0.20). Nothing beats 0.664, nothing is shared. So judith007's +0.006 at 0.60 is not x1.2 alone on our evidence; exp033: her run read 418 more extra-passage rows (10-30 batches). 2026-11-03 lineup (fast commits pushed from 07:47 UTC): ntl-v31ac-a20-sk60-p30 (H1) and -sk60-typo12 (H2), the two halves of her change, plus -sk30-p30, -p30 (Sinkhorn 0.45) and -typo12 (0.45).
- 2026-11-02 12:40 UTC: the Code tab's top moved to **0.666** (areebbb, "NTL | WE BACK? | 0.666") and four 0.665s. 0.666 = version K of areebbb's controlled ladder on alexchilton's all-public fork of our 0.663: the open-pool SVC at weight 12 with Sinkhorn 0.30 (their C, 0.664), the open pool at release v11 (Kaggle version 13, 190,588 rows, `match_weight` typography weights), and the external rows of the TF-IDF, distort and SVC members (`--extra`, nlm_matched_clean's 24k) replaced by 2x nlm_matched_clean's count per label drawn from the pool by `match_weight` (48,886 rows; their TF-IDF-member CV 0.413 / 0.429 at 1x / 0.447 at 2x); unpinned extra passages (= P30's 10,743 rows). The 0.665s: qasminumber v5 (One Swap + Sinkhorn 0.60 + typography x1.2), chyibo (the same + the V40A sibling residual), synthreaper (One Swap + sibling 0.10 + typography 1.35 + a pairwise verifier + Sinkhorn 0.30) and ayodejiibrahimlateef (our sk30 unpinned, blended 0.9 / 0.1 with a Sinkhorn 0.45 / typography 0.25 endpoint). The user stopped the 2026-11-03 p30 / typo lineup (midnight job killed) for K-based variants: build_nlm.py's osvc_xm(k) (the draw written out in numpy, since pandas 3 refuses it) gives ntl-v31ac-a20-sk30-osvc12-xm{2,3,4}-p30 (xm2 = K on our code), -xm2-ew10 / -xm2-tf50 / -xm4-tf50 and -sk60-osvc12-xm2-typo12-p30; exp034 (TF-IDF and distort members out of fold at 1x-4x) and exp035 (the stack's stylegram SVC with the open pool's 2,560 multi-model prompts) pick the lineup. xm2 and xm4 fast commits pushed 12:41 UTC.
- 2026-11-02 13:40 UTC: exp034 / exp035 done (table). All K-family fast commits COMPLETE with the expected row counts on Kaggle (external rows 48,886 / 73,226 / 94,688; svc pool 190,588); our numpy draw is identical to K's file (downloaded from the 0.666 notebook's output). Our xm2 build differs from areebbb's K only in the fast-commit flag, the Llama path line, the P30 pin (same 10,743 rows) and passing svc_w / sinkhorn on the command line, so their 0.666 is the K anchor and all five 2026-11-03 slots go to candidates on top of it: -xm2-tf75-cx (both levers), -xm2-tf75 (TF-IDF 0.75: replica +0.0040 vs K), -xm2-cx (the stack's extra passages + the open pool's 12-model prompts: stylegram +0.012), -xm4-tf75-cx and -xm4-tf75 (4x rows: = K in the replica, members +0.007 / +0.009 alone). Midnight job armed (00:00:30 UTC, caffeinate).
- 2026-11-02 15:40 UTC: exp036 done (table): with the SVC refitted too, 4x trails 2x at every TF-IDF weight and TF-IDF 0.5 is the steadiest step on K (+0.0044, 4 of 5 folds up). The 2026-11-03 lineup drops both 4x slots: -xm2-tf50-cx (new, fast commit 15:30 UTC), -xm2-tf50, -xm2-tf75, -xm2-cx, -xm2-tf75-cx, i.e. TF-IDF 0.5 / 0.75 each with and without the stack's open-pool prompts, plus those prompts alone on K.
- 2026-11-02 15:50 UTC: the Code tab gained alexchilton's "Name That LLM 0.666: All Public + What Failed" = synthreaper's Sovereign Gold Apex run verbatim (0.666 on their account, 0.665 on synthreaper's), with a table of identical-code reruns differing by up to 0.009 on their account. exp037 (table): its two post-hoc steps add nothing on K out of fold, so the 2026-11-03 lineup stays -xm2-tf50-cx, -xm2-tf50, -xm2-tf75, -xm2-cx, -xm2-tf75-cx (midnight job restarted 15:37 UTC with it). mercurydust's own notebook is now V36.1 (One Swap + GSQ27 + V34.1 + a content-masked style expert, no score).
- 2026-11-02 19:15 UTC: the user pointed out that public data is allowed, from any platform. exp039 (table): of the datasets the open pool does not already merge, off-genre text (debates) hurts, and kilupy's new Anthropic-API Claude corpus helps within Claude (0.642 -> 0.662) and, with all three members refitted, lifts the best TF-IDF weight: 0.6568 at 1.5 vs K + TF-IDF 0.5's 0.6542, mostly one fold. -xm2-tf150-kx replaces -xm2-tf75-cx in the 2026-11-03 lineup (midnight job restarted 19:20 UTC): -xm2-tf50, -xm2-tf50-cx, -xm2-tf150-kx, -xm2-tf75, -xm2-cx.
- 2026-11-03 06:40 UTC: #48-#52 scored at 06:38 (INDEX), all on K (areebbb's 0.666): the stack's open-pool prompts (-xm2-cx) **0.666** (= K, ties the Code tab's top, so nothing is shared), TF-IDF 0.5 0.663 and 0.75 0.663 (-0.003), TF-IDF 0.5 + the stack's prompts 0.662, kilupy + TF-IDF 1.5 **0.655** (-0.011). So the replica's steadiest step (TF-IDF 0.5, +0.0044 [+0.0015, +0.0078], 4 of 5 folds) and exp039's kilupy lift both reversed on the LB: with external rows in the n-gram members, out-of-fold gains are no guide to the LB (as for the new members before), and K's TF-IDF 0.25 stays.
- 2026-11-03 07:00 UTC: the Code tab's top is still 0.666 (seven notebooks: alexchilton, lightningv08's new "Qwen3.8-27B LoRA + Weighted Ensemble" = J + his GSQ27 head at 7% + V40A at 0.08 with ATLAS at 10%, areebbb, mohanrajvelu, Sovereign v3, ayodeji's "Areeb J control", rahulkrttty's "v14 apex"); kirilltym's new version (One Swap + GSQ27 7% + V34.1 + V40A 0.10) has no score yet. The LB's top is 0.747 (50th: 0.674); we are 246th of 4,393 at 0.666. areebbb's own version history: the scored 0.666 is version 14 = **J** (1x nlm_matched_clean's count per label), K (version 15, 2x) came after it, so build_nlm.py's xm1 is the scored configuration (xm2 + cx scored 0.666 too, #52). exp040: the pool's proxy-routed rows transfer no better than the others. exp041: the replica overrates n-gram weight because it lacks the stack. GPU quota 36.2 / 45 h until 2026-11-07, so no new LLM member this week. 2026-11-04 lineup (fast commits pushed from 06:58 UTC): -xm1-cx (J + the stack's open-pool prompts), -xm1-cx-sib08 and -xm2-cx-sib08 (+ Sovereign's sibling-style residual alone at the conservative max_alpha 0.08 of Kirill's and lightningv08's forks), -xm1-sov (J + Sovereign's steps: the two public 0.666 lines together; on One Swap they were +0.001-0.002) and the committed -xm2-sov. Later the same morning exp042 added -xm1-cx-g37 (J + cx + gemini-3.7-flash +0.3 after the balancing), which takes -xm2-cx-sib08's slot (kept as a spare).
- 2026-11-03 09:10 UTC (user: give everything to pass 0.667): forum (one page and three threads, read-only): GoPain measured Kaggle's free TPU v5e-8 training a Qwen3-8B LoRA24 classifier ~14x faster than T4x2 (bf16, SPMD; queue waits up to ~23 h); Joseph Adamski replaced ATLAS's predictions with a uniform guess at the same 20% on our scored V31 a20 notebook and scored 0.662 vs 0.663 (ATLAS acts mostly as smoothing); crtproduction's single Qwen adapter on his pool scores 0.637 alone. exp044 (self-training, table) is negative. So the next lever is a new member: exp045's kernel ntl-tpu-op8 (TpuV5E8, 0 of 20 TPU h used) was pushed at 09:05 UTC and is queued; tonight's five (J lineup) stay.
- 2026-11-03 09:30 UTC: the Code tab's top is now **0.667**: zbigniewkirchner's [Pairwise Verifier + Matched External Rows](https://www.kaggle.com/code/zbigniewkirchner/0-667-pairwise-verifier-matched-external-rows) = synthreaper's Sovereign Gold Apex + areebbb's J rows. Its code cells (infer.py, the run cell, gauss / sibling_style / v34_pairwise, the stack runner) are byte-identical to our -xm1-sov; the only difference is our 10-30 pin of the stack's extra passages (theirs reads every batch; the later batches added no rows after the loader's filters as of 11-02). So -xm1-sov should reproduce ~0.667, and a share now needs >= 0.668. The 11-04 lineup moves onto that configuration: -xm1-sov, -xm1-sov-cx, -xm1-sov-g37, -xm1-sov-cx-g37 (fast commits 09:15-09:25 UTC) and -xm2-sov; -xm1-cx, -xm1-cx-sib08 and -xm1-cx-g37 (built on the 0.666) are kept as spares. Publication drafts (scratchpad pub1104) credit the 0.667 with a link.
- 2026-11-03 13:30 UTC: the Code tab's top is still 0.667 (zbigniewkirchner). mohammedafreedpasha's new "Name That LLM Solution" is that notebook with one cell reformatted (sibling_style.py's marker list reordered, which a refitted model does not see) and scores **0.666**: it ran at 11:08 UTC, after crtproduction/name-that-llm-open-pool moved to a new Kaggle version at 10:49 (pool release "v12": 211,369 rows, gemini-3.7-flash 3,541 Vertex-AI rows, the 10,838 unverified 3.7 routes moved to a side file, still no train-prompt regenerations or near-train-prompt rows) and abdullah1afify/ntl-generations added a batch at 04:58. The same code on the new inputs is no better. All five 11-04 commits read the old pool (log: "svc pool = open pool 190588", J rows 24,443 / K 48,886), as the 0.667 run did, and P30 drops abdullah1afify's new batch. hardikgautam25's new "Two-Stage LoRA Pool Champion" (0.664) uses the same public members, no new one. exp042 rerun: the 3.7 shift's out-of-fold curve is flat from +0.2 to +0.5 (0.6509-0.6513 vs 0.6498 at 0), so +0.3 stays and the -xm1-sov anchor keeps its slot. TPU: our v3-8 probe queued 17 h on 10-27/28 (pushed 13:45, ran 06:49), GoPain's v5e-8 run ~23 h, so ntl-tpu-op8 (queued since 09:03) should start ~02:00-08:00 UTC 2026-11-04 and its variants go into the 11-05 lineup; ntl-tpu-ll8q14 (built for the new pool, same columns) is pushed when op8 ends (one TPU session per account, queued ones included).
- 2026-11-03 21:40 UTC: pre-midnight Code tab check: the top is still **0.667**, now three notebooks: zbigniewkirchner's, matterhorn3838's "Name THAT LLM V1!" (the same code cells with the markdown removed, run before the pool update) and mohammedafreedpasha's new version of "Name That LLM Solution" = the 0.667 code + "V35" of mercurydust's pairwise verifier (8 reference passages per class instead of 6, support thresholds 8/6/8 -> 6/5/6, '-' among the punctuation counts, the top-4 mean instead of the top 3, weight 0.12 instead of 0.10 on disputed rows), run on pool v14. alexchilton's "0.667: All Public + What Failed" (the 0.667 code + an input-assert cell, run after the update) shows 0.666. So on v14 the unchanged code scored 0.666 twice and V35 0.667; on v13 the unchanged code scored 0.667 three times. New **-xm1-sov-v35-pp13** = our -xm1-sov (byte-identical cells to zbigniewkirchner's) + V35, reading v13 from omerfarukmerey/ntl-open-pool-v13-pin (private, unmodified copy of Kaggle version 13, sha256 38e48b40...; a push attaches every dataset's current version, and the pool is the only input that changed since our 11-03 commits); pushed 21:40 UTC. It takes the plain -xm1-sov control's slot tonight (that code already has three public 0.667s on v13). lightningv08's 0.666 (new version: + the pairwise verifier, ATLAS 20%) reads kirilltym's paired-4404 dataset, so it is not a base for us.
- 2026-11-04 06:18 UTC: the 11-04 five scored: **-xm1-sov-cx 0.668** (#54), -xm1-sov-v35-pp13 0.667, -xm1-sov-cx-g37 0.667, -xm1-sov-g37 0.666, -xm2-sov 0.665. Against the 0.667 code (J + Sovereign, 0.667 three times publicly on pool v13): the stack's open-pool prompts (exp035) +0.001 (on K they were neutral, #52), V35's verifier settings 0.000 on v13, the gemini-3.7-flash +0.3 shift (exp042) -0.001 with or without the prompts, K's 2x rows -0.002 under Sovereign's steps. +0.001 is one or two of the ~1,600 public passages, so -xm1-sov-cx is the new anchor but not a proven gain. The Code tab's top at 06:22 UTC was still 0.667 (matterhorn3838's copy and zbigniewkirchner), so -xm1-sov-cx was published at 06:23 UTC as [omerfarukmerey/0-668-verifier-matched-rows-pool-prompts](https://www.kaggle.com/code/omerfarukmerey/0-668-verifier-matched-rows-pool-prompts) ("0.668 | Verifier + Matched Rows + Pool Prompts", version 2 = QUICK_SAVE of the scored code with publish_nlm.py's documentation; its open-pool section says the scored run read pool version 13 and how to pick it). publish_nlm.py now also names the stack loader's p30 / cx changes in the stack cell's heading. An offline V35 check (exp037's fold protocol) was not run: it would execute the downloaded verifier locally.
- 2026-11-04 06:55 UTC: 11-05 candidates on the 0.668 (-xm1-sov-cx), each a fast commit; all but -v14 read pool v13 from the pinned copy (a push attaches every dataset's newest version): **-cx-v35-pp13** (V35's verifier settings; neutral on the 0.667 code), **-cx-kx-pp13** (kilupy's 18-model corpus appended to J's rows, 44,946 external rows, TF-IDF kept at 0.25: its only LB test, #50, came with TF-IDF 1.5), **-cx-mw-pp13** (exp046 in the stack: its op_ rows weighted by match_weight, per label mean 1, clipped [0.25, 4], in the stylegram SVC, its centred twin and the GPT / Gemini / GLM gates, class shares kept; the stack does not run in the fast commit, so the lines were checked by compiling the patched comp_stack.py and by a local harness on the v13 rows: 36,618 op_ rows weighted 0.25-4.00, class totals unchanged, a try/except falls back to equal weights), **-cx-kc-pp13** (exp039 in the stack's Claude gate: kilupy's 16,603 Anthropic-API Claude rows join seyitkaangunes's API rows at weight 1) and **-cx-v14** (the 0.668 code on pool v14, what a new copy of the published notebook reads). Lower thresholds for the stack's prompts are out: gemini-3.7-flash has no open-pool rows on prompts with >= 10 models (143 at >= 8) while the other Gemini labels gain 200-3,300, and the Gemini gate already lost with cx (0.575 -> 0.560). The stack's share stays 0.15 (#35: 0.22 scored 0.655). Up to three slots go to the TPU member if op8 finishes in time. publish_nlm.py knows mw / kc / v14 and kx on J's rows (dry runs pass; the published 0.668 page regenerates byte-identical).
- 2026-11-04 19:30 UTC: evening Code tab check: the top is **0.668**, ours (86 votes, silver) and ezberch's new `nlm-v72` (run 07:23 UTC), which is our published code with one line changed: the open pool is read from an attached copy of version 13 (a path containing `v13` or `190588`), so the 0.668 reproduced on pool v13 by someone else; no new lever, the 11-05 lineup stays. Below: lomnafsk's "NTL triple margin0.7" 0.667, "NTL Four Top2 Gate" 0.667. ntl-tpu-op8 left the TPU queue at 19:10 UTC (pushed 2026-11-03 ~09:00 UTC, so ~34 h queued); -xm1-sov-cx-op8w{5,10,15,20}-p30 are built (one member line on top of -cx-v14, pool v14) for when exp045 has rated it.
- 2026-11-04 21:50 UTC: ntl-tpu-op8 finished at 21:46 UTC (exp045, table): op8 alone 0.6305 out of fold beats q8v5 (0.6146) on the same base, but as a sixth member it is noise in the replica; in q8v5's place +0.0041 (3/5 folds up, interval spans 0). build_nlm.py's new knob `op8r` swaps q8v5's line for op8's (same base, weight 2.0, twin 0.35, gaussian head 0.44, data parallel; only the adapters differ), so the runtime does not grow; -xm1-sov-cx-op8r-p30 differs from -cx-v14 by that line and the attached ntl-tpu-op8 output (pool v14 in both: -cx-v14 is its control). Pushed with ntl-tpu-op8-check (T4 reload of op8v1 / op8v1_f0 through the merge path on 40 rows), since the fast commit never loads the adapters. ntl-tpu-ll8q14 (Llama-3.1-8B, then Qwen3-14B-Base split 4 ways, stage 1 rows weighted by match_weight) is queued for the TPU (rebuilt identical to the committed kernel). Per class, out of fold, op8 vs q8v5: glm-5.3 +0.087, gpt-5.5 +0.080, claude-sonnet-5 +0.073, claude-opus-4-8 +0.067, gemini-3.6-flash +0.047; qwen3.8-max, glm-5.3-flash and gemini-3.8-flash -0.033 to -0.027; they disagree on 25.5% of rows (op8 right on 37.6% of those, q8v5 on 31.3%); NLL 1.064 vs 1.103. The pool-only stage 1 is the best of the three on gpt-5.6-terra (0.673 vs 0.587) and gemini-3.8-flash (0.653 vs 0.533). ntl-tpu-op8-check passed (T4, 40 rows: argmax agreement with the TPU's predictions 1.000 for op8v1 and op8v1_f0, in-sample 0.875 on both, max log-prob difference 0.24-0.31 from bf16 vs fp16; it finds the adapters with the notebook's own `glob('/kaggle/input/**/<tag>/heads.pt')`). Both op8r commits completed (fast commit; v14 run read 211,369 pool rows, pp13 190,588). The 11-05 lineup was re-armed at 22:00 UTC: **-cx-op8r-pp13** (the scored 0.668 with only q8v5's adapters swapped: a clean A/B), -cx-mw-pp13, -cx-kx-pp13, -cx-kc-pp13 and **-cx-op8r** (pool v14; against -cx-op8r-pp13 it measures the pool version). Dropped: -cx-v35-pp13 (V35 was neutral on the 0.667 code) and the -cx-v14 control (the op8r pair measures the pool too).
- 2026-11-05 00:10 UTC: the five went in at 00:00:38-00:01:06 UTC (#58-#62). Pre-midnight Code tab (23:15 UTC): top still 0.668 (ours, 94 votes; nlm-v72). Read statically (kernels pull, never run) the two public 0.667s not yet read: **sambitpadhan/ntl-four-top2-gate** = the 0.667 code (J + Sovereign) with (1) a correction of V34.1's test loop, (2) a "Top2 gate" (the verifier only acts where its pick is among the blend's two best), (3) open-pool rows flagged `flag_gemini37_routing_risk` dropped from the SVC pool, (4) unpinned extra passages; it scored 0.667 like the code without them, so the parts are not separable on the board. (1) is a real bug in the public V34.1 that every Sovereign-line notebook (ours included) runs: `Cte = C[n:]` / `Wte` hold the test rows only and `q = repeat(arange(start, stop), R)` already indexes them, so `Cte[q-start]`, `Wte[q-start]` and `test_texts[z-start]` re-read the first 128 test passages in every batch: 4 of the verifier's 10 features (char / word similarity, length ratio, punctuation) come from the wrong passage on ~97% of the test while the training pairs use the right rows (a_prof / b_test are indexed correctly). **lomnafsk/ntl-triple-margin0-7** = alexchilton's rerun of our published 0.663 (0.662) + typography x1.2 + `--atlas_w 0.30 --atlas_margin 0.7 --svc_w 3.0` (no open pool, no matched rows, no Sovereign): 0.667 on its own route; its siblings with ATLAS 40%, Sinkhorn 0.6, SVC 5 are below 0.665, so the 0.7 margin looks like the lever (our a30-m45, margin 0.45, was 0.000 vs a20, #32). ATLAS scores shortest-first and stops at its budget, so a wider gate cannot overrun the session. build_nlm.py knobs `vfix` (the three index expressions, cells only), `top2` (two lines in Sovereign's fusion block) and `am70` (ATLAS 30% below margin 0.7, after Sovereign's 0.32); -xm1-sov-cx-{vfix,top2,am70}-pp13-p30 are built (each differs from the scored 0.668 by exactly those lines; 50-character names), not pushed: the 11-06 lineup waits for tonight's scores.
- 2026-11-05 02:50 UTC (waiting for #58-#62): the Code tab's top (API listing, 02:45 UTC) is unchanged: ours (0.668, 104 votes), ezberch's nlm-v72, then the 0.667s. exp045's replica, op8's pool-only stage-1 model (`op8v1_s1`) on top of the op8r swap (+0.0041): added as a seventh member at 1.0 +0.0026 [-0.0018, +0.0067] (3/5 folds), 0.5 +0.0015, 1.5-3.0 -0.0007 to 0.0000; in ll8v5's place -0.0001 to -0.0012 (the Llama base's diversity counts); q8v5 kept at 0.5 / 1.0 beside op8 -0.0007 / -0.0011. So the swap alone stays. Built -xm1-sov-cx-op8r-{vfix,top2,am70,pv0}-p30 (pool v14, the 50-character names; each is its knob's lines on -cx-op8r, metadata otherwise identical), not pushed. publish_nlm.py now knows vfix / top2 / am70 / pv0 (a section each with exp048's numbers, sambitpadhan and lomnafsk credited); the eight existing Sovereign-line pages regenerate byte-identical and the eight new variants pass dry runs. GoPain's TPU post is discussion 754657 (gp_url in the op8r drafts). ntl-tpu-ll8q14 still queued (5 h). Quota: GPU 15.1 / 21 h (5.9 h left until 2026-11-07), TPU 2.6 / 20 h. Combinations pass Kaggle's 50 characters, so build_nlm.py names them with `s668` for the scored 0.668's a20-sk30-osvc12-xm1-sov-cx (publish_nlm.py expands it): -s668-am70-pv0-pp13-p30 and -s668-op8r-am70-pv0-p30, each the pv0 line on its am70 build. Fast commits of the ten 11-06 candidates (-cx-{am70,pv0,vfix,top2}-pp13, -s668-am70-pv0-pp13 and the five op8r ones on pool v14) pushed 02:54-03:25 UTC, all COMPLETE by 03:34; their logs read `svc pool = open pool 190588` (pp13) and 211369 (op8r, v14), no errors.
- 2026-11-05 07:10 UTC: the 11-05 five scored at 06:43 UTC: **-cx-op8r-pp13 0.660** (#58, -0.008 vs the scored 0.668, identical apart from q8v5's adapters), -cx-mw-pp13 0.666, -cx-kx-pp13 0.662, -cx-kc-pp13 0.668 (tie), -cx-op8r 0.662 (pool v14). So exp045's out-of-fold +0.0041 for op8 is the largest miss yet (members rated on the 150 training prompts keep failing on the hidden test); op8r is dropped, and ntl-tpu-ll8q14 (same two-stage recipe; still queued since 2026-11-04 21:51 UTC) is deprioritised. kilupy's corpus loses again on J's rows (-0.006), match_weight in the stack -0.002, kilupy's Claude rows in the Claude gate 0.000. On the op8r line pool v14 scored +0.002 over v13, while the 0.667 code scored -0.001 on v14: the pool version is open. First comment on the published 0.668 (BokingChen, 05:17 UTC): a copy scored 0.661. A copy of the published version (QUICK_SAVE on 11-04 06:23 UTC, so pool v14 attached) reads v14 or newer; #62 makes v14 alone an unlikely cause of -0.007, so the reply (the user posts it) should ask for the log's `svc pool = open pool` line and the accelerator rather than blame the pool. Inputs of the 0.668 since its commit: crtproduction's pool gained Kaggle version 15 at 05:46 UTC today (release v13: +1,254 gap-filling passages), abdullah1afify/ntl-generations version 11 (2026-11-04 00:46; P30 drops its new batches), the rest unchanged; ezberch's nlm-v72 (the 0.668 reproduced on v13) is no longer public. Code tab top unchanged (ours, 109 votes). The 11-06 lineup is a 2 x 2 on the 0.668, {pool v13, newer} x {ATLAS 30% below 0.7 + verifier at weight 0, neither}, plus the two single knobs: **-cx-v14** (the 0.668 code on v14, committed 11-04), **-cx-am70-pp13**, **-cx-pv0-pp13**, **-s668-am70-pv0-pp13** and new **-s668-am70-pv0-v15** (the pair on pool v15: code cells identical to its pp13 twin, two lines from the 0.668 code; fast commit pushed 06:48 UTC, COMPLETE, log `svc pool = open pool 212623`, publish_nlm.py knows v15 and the eight existing pages still regenerate byte-identical). Armed for 2026-11-06 00:00:30 UTC; spares -cx-vfix-pp13, -cx-top2-pp13. New read-only kaggle/tools/kernel_comments.py prints the comment threads on our public notebooks (the kernel listing reports private kernels as public; it checks each with get_kernel). Quota: GPU 16.1 / 21 h until 2026-11-07, TPU 2.6 / 20 h.
- 2026-11-05 08:45 UTC: Code tab (browser, sorted by score): the top is still **0.668**, now two notebooks: ours (112 votes) and pablodiegoo's new "Name That LLM Starter Notebook" (run 00:59 UTC, 8 votes), which is our published 0.668 rewritten for readability (an EDA cell, a 1-fold TF-IDF ablation that only the commit run executes): gauss.py, infer.py, sibling_style.py and v34_pairwise.py byte-identical, the same infer.py command line, and the open pool (SVC pool, J rows, the stack's prompts) read from melvindenishl/ntl-open-pool-v13-snapshot (a path with `v13` / `190588` or a 96,388,050-byte file). That is the third 0.668 of this code on pool v13 (ours, ezberch's nlm-v72, pablodiegoo's), against BokingChen's 0.661 copy on a newer version; no new lever, so the 11-06 lineup stays. New below the 0.667s: mercurydust's "Name That LLM-Submission" new version 0.666. A background watch (watch_top.sh, every 30 min until 23:30 UTC) reports any change in the top three before midnight.
- 2026-11-05 09:45 UTC: the watch fired at 09:26: ozertuu's new [0.672 | Dual-SVC Calibrated Blend + Proven 3-LoRA](https://www.kaggle.com/code/ozertuu/0-672-dual-svc-calibrated-blend-proven-3-lora) (run 09:03 UTC) tops the Code tab at **0.672** (browser), so a share now needs > 0.672. Read statically (kernels pull, never run): our published 0.668 with every code cell byte-identical except (1) the n14b member averaged over three adapters, Nishant's lora_qwen3_14b plus Nuri Dudak's public nuridudak/ntl-q14-lora and ntl-q14-lora-v4 (the same keep 27, layers [2, 4, 6, 9, 13, 17, 22, 27] and end token 151643; their meta.json: two-stage, out-of-fold plain balanced accuracy 0.6265 / 0.6361), weight 2.8 instead of 2.5 (infer.py averages adapters equally; the spec's `adapter_weights` key is never read); (2) nuridudak/ntl-svc-prefit-pool-v4n, a pre-fit 4-view LinearSVC (char 3-5, word 1-3, shape 2-6, function-word 1-3; C 0.5; 244,374 rows = his 241,675-row pool v4n + train; sklearn 1.8.0) read from its vocabularies, idf vectors and readout.npz, as one more member at 0.85 (log-softmax of the raw decision values); (3) a "top34" LightGBM at 0.15 that cannot run: the code loads `top34.lgb`, which the dataset lacks (it holds 25 `top34_f*_s*.txt` models for 34 features; the code builds 16), inside the try that only logs a warning, after the SVC member is already in the blend. Its commit log reads `svc pool = open pool 212623` (pool v15) and it ran in Kaggle image de153e6d (ours: 2757e0c7; both Python 3.13). So against our 0.668 it differs in code, pool (v15 vs v13) and image. Its markdown is our 0.668's documentation plus one table row, still saying the code cells are the 0.668's byte for byte; our notebook is not linked. All inputs public (nuridudak's two LoRA datasets: licence "other" with no terms in their description; the SVC dataset CC BY-SA 4.0). New build_nlm.py knob `z672`: its four changes taken verbatim from the vendored upstream_ozertuu_0672.ipynb (sha256 fdf5335d...), its three datasets and its image; ntl-v31ac-s668-z672-p30 reproduces the 0.672's nine code cells byte for byte with the same input sets and image (built, not pushed); every earlier build regenerates byte-identical. ATLAS stops at one deadline counted from infer.py's start, so the two extra 14B adapter passes leave it less time, and am70's wider gate spreads that time over more (shorter-first) rows. The 11-06 lineup moves onto the 0.672 (midnight job stopped, script edited, re-armed 09:40 UTC for 00:00:30): **-s668-z672-am70**, **-s668-z672-pv0**, **-s668-z672-am70-pv0** (pool v15, a 2 x 2 with the 0.672 itself), **-s668-z672-pp13** (the 0.672 on pool v13) and **-cx-v14** (the exact 0.668 on pool v14, kept for the BokingChen follow-up); the 0.668-line candidates (-cx-am70-pp13, -cx-pv0-pp13, -s668-am70-pv0-pp13, -s668-am70-pv0-v15) are dropped. Fast commits of the four pushed from 09:37 UTC (two GPU sessions at a time). GPU quota 16.2 / 21 h before them.
- 2026-11-05 10:05 UTC: publish_nlm.py knows `z672` (lineage line and header naming ozertuu's 0.672 and our 0.668, a section on the three additions incl. the LightGBM that does not run, the members line, credits for ozertuu and Nuri Dudak with the datasets' licences, cell headings; unpinned z672 builds count as pool v15). The eight existing Sovereign-line pages regenerate byte-identical (16 / 16 files vs base_after4) and the four z672 candidates pass dry runs (scratchpad pub1104/dryrun_z672.json, 19 cells each). A pp13 winner still needs our v13 pin made public (the user's call). The Code tab watch is re-armed until 23:30 UTC.
- 2026-11-05 09:53 UTC: the four z672 fast commits are COMPLETE (version 1 each, pushed 09:37-09:45 UTC). Logs: `svc pool = open pool 212623` for -z672-am70 / -pv0 / -am70-pv0 and 190588 for -z672-pp13, 24,443 matched rows, Nuri Dudak's two adapters and pre-fit SVM found (`Super-SVC V5 fallback to OSVC4N`, as in the 0.672's log), V34.1 ran, no errors. One session mounted the inputs at `/kaggle/input/<slug>` instead of `/kaggle/input/datasets/<owner>/<slug>`; every input lookup is a recursive glob, so either layout resolves. The midnight job (re-armed 09:40 UTC) submits them with -cx-v14 at 00:00:30.
- 2026-11-05 12:40 UTC: **the 0.672 is version 1 of ozertuu's notebook, not the version our z672 builds copy.** The watch fired at 12:15 (ozertuu re-ran it at 11:58 as version 4, renamed [0.672 | Dual-SVC Blend + Residual Refinement](https://www.kaggle.com/code/ozertuu/0-672-dual-svc-blend-residual-refinement)). Its page says "Best Score 0.672 V1"; the API serves only the latest version (`kernels pull .../N` is 403, `kernels output .../N` returns the latest), so version 1 was read in the browser's version viewer. Version 1 (2026-11-04 23:03 UTC, submitted 23:17, our 0.668's markdown unchanged) has the same members, the same infer.py block 2b and the same setup cell, but (1) its run cell weighs the two SVCs **open-pool SVC 4.0 and pre-fit SVC 6.0** (versions 2-3: 12 and 0.85; version 4: 10 and 1.2, ATLAS 22% below 0.36, top34 0.20) and (2) its log reads `Super-SVC V5 LOADED: /kaggle/input/datasets/ozertuu/ntl-svc-prefit-v5`: ozertuu's own pre-fit SVC ("trained on 39.8k clean balanced pool + Claude extra, CV 0.3630" in the code), a **private** dataset (API 403, not in his public list). Versions 2-4 attach no V5, so their code falls back to Nuri Dudak's public v4n (their logs: `Super-SVC V5 fallback to OSVC4N`). Nobody can rerun the 0.672 from the public notebook, and our four z672 commits are version 3: never scored as far as the page shows (his leaderboard entry's last submission is 2026-11-04 23:17). build_nlm.py gains `w46` (version 1's two weights with the public v4n; the z672-w46 run cell equals version 1's apart from the SVC it loads; pool v15 where version 1 read v14: its log prints `svc pool = open pool 211369`, so it did not inherit our 0.668's v13) and `w4` (version 4's two run-cell lines, vendored as upstream_ozertuu_0672_v4.ipynb, sha256-pinned; the z672-w4 build equals version 4 byte for byte, inputs identical). All 153 builds regenerate unchanged apart from the 22 K-line builds (xm2-4), whose only change is one code comment edited on 11-03 (checked against the Kaggle copy of -xm2). The 11-06 lineup moves (midnight job stopped, script edited, re-armed 12:37 UTC for 00:00:30): **-z672-w46**, **-z672-w46-pv0**, **-z672-w46-am70-pv0**, the committed **-z672-am70-pv0** (version 3's weights, same two knobs: the weights' effect) and **-cx-v14** (BokingChen follow-up); -z672-am70, -z672-pv0, -z672-pp13 dropped. The four w4 variants are committed as spares (if version 4 shows a score above 0.672).
- 2026-11-05 13:05 UTC: publish_nlm.py knows `w46` and `w4`: the 0.672 section now says that version 1 scored (with ozertuu's private Super-SVC V5 at 6.0 and the open-pool SVM at 4.0), that the public versions fall back to Nuri Dudak's v4n with other weights, which weights this version takes, that version 1 read pool v14 (`211369`) while ours read v15, and that whether version 1's private dataset held `top34.lgb` cannot be seen; the 0.672's URL is its new slug (renamed at version 4); the open-pool SVM's weight, the members line, the run text and the credits follow the variant (zbigniewkirchner keeps the SVM, ozertuu the weights). The eight Sovereign-line pages regenerate byte-identical (16 / 16 files vs base_after5); dry runs pass for -z672-am70-pv0, the three -z672-w46 and three -z672-w4 pages. The four w4 fast commits are COMPLETE (logs: pool 212623, 190588 for -w4-pp13; `Super-SVC V5 fallback to OSVC4N`; placeholders written). The three w46 fast commits (tonight's -z672-w46, -w46-pv0, -w46-am70-pv0) are COMPLETE at 12:52 UTC with the same log lines (pool 212623).
- 2026-11-05 13:55 UTC: the watch fired at 13:51: ozertuu saved version 5 at 13:39, renamed "0.672+ | Dual-SVC Blend + Residual Refinement V5" (slug -v5). Code cells, written files, inputs and image are identical to version 4 (nbcompare; input sets equal); the markdown gains a "Version 5 changelog" (the 0.36 ATLAS margin described as calibrated thresholding; no score). Super-SVC V5 is still not attached, so the public code still falls back to Nuri Dudak's v4n. The -z672-w4 spares match it; no change to the 11-06 lineup. Watch re-armed; a 21:30 UTC check of the notebook's Best Score decides whether the w4 spares replace anything before midnight.
- 2026-11-05 14:25 UTC: the watch fired again at 14:22 on ozertuu's version 6 (saved 13:56): code, inputs and image identical to version 4 once more. watch_top.sh gains a `refs` mode (fires only when the top 3 notebooks themselves change, not on re-saves); re-armed in that mode until 23:30 UTC. The 21:30 UTC Best Score check still covers a new score on the 0.672 notebook.
- 2026-11-05 14:55 UTC: version 7 of ozertuu's notebook (14:46, renamed "0.672+ | ... V7", slug -v7): code, inputs and image identical to version 4 again; its "Version 7 changelog" lists adaptive temperature scaling and multi-scale stylometric fusion, which no code cell contains, and its header now reads "Gold Medal Notebook (55+ Upvotes)". The renames moved the slug, so watch_top.sh gains an `owners` mode (the top 3's authors); re-armed in it until 23:30 UTC.
- 2026-11-05 17:05 UTC: the watch fired at 16:54: ozertuu's 0.672 notebook left the Code tab. A pull of ozertuu/0-672-dual-svc-blend-residual-refinement-v7 now returns 403 and his public list has a "[Private Notebook]" row instead, so it was made private; the API's score-sorted top is now a run of 0.668 ties (pablodiegoo's starter, ours, gloriachen0816's fork of pablodiegoo's). In that run sits tamerlanomralinov/ntl-lb-dual-svc-reproduction (run 10:32 UTC; the score-sorted Code tab read at 17:15 UTC shows it at **0.668**, with pablodiegoo, ours, gloriachen0816 and tamerlanomralinov's starter; no 0.672 listed): its code is ozertuu's version 4 (open-pool SVC 10.0, Nuri Dudak's v4n at 1.2, ATLAS-8B 22% below margin 0.36) plus a fast-commit skip of the model copies; same inputs as the 0.672 minus the private Super-SVC V5, same image. So the public recipe does not beat 0.668, and the reason is visible in the code: v4n's metadata (4 views char 3-5 / word 1-3 / shape 2-6 / small 1-3, C 0.5, balanced, fit_rows 244,374 = its 241,675-row pool + the 2,699 official rows) is the in-notebook svc4's design on another pool version, so in versions 2-4 it nearly duplicates a member we already have. Version 1's gain must come from the private V5 (39.8k balanced rows + private Claude passages), which nobody else can run; our w46 trio keeps version 1's weights with v4n in its place. Lineup change: slot 4 (-z672-am70-pv0, version 3's weights 12 / 0.85, close to the reproduction's) is replaced by -s668-am70-pv0-v15 (our 0.668 + ATLAS-8B 30% below margin 0.7 + the pairwise verifier at weight 0, pool v15; fast commit COMPLETE, code cells identical to the local build, pool 212623 in its log). The five now separate the changes: pv0 (w46-pv0 vs w46), am70 (w46-am70-pv0 vs w46-pv0), the 0.672's members and version-1 SVM weights (w46-am70-pv0 vs s668-am70-pv0-v15), am70 + pv0 on our own line (s668-am70-pv0-v15 vs -cx-v14, with the pool version as a confound). Midnight job re-armed at 17:01 (b4afrxqcs); the 21:30 Best Score check is moot (the notebook is private) and was stopped; watch_top.sh gains a `first` mode (the first entry's author: the rest are 0.668 ties) and watches until 23:30. With the 0.672 private, a 0.669 would top the public Code tab again; recheck the tab before any publication.
- 2026-11-05 20:38 UTC: the watch fired at 20:32 on aboodps's two public notebooks, both version 1, both **0.669** on the score-sorted Code tab (read at 20:40 UTC; the 0.668s follow): "NTL 672 Sinkhorn 050" = ozertuu's version 4 with `--sinkhorn_target_mix 0.50` instead of 0.35 (all inputs public); "NTL 672 Q14top 025" = version 4 + a Qwen3-14B member `q14top` at weight 0.25 whose adapter sits in a dataset the API shows only as an empty ref (private to us), so it cannot be rerun. Version 4 itself is 0.668 (tamerlanomralinov), so moving the balancing's target class shares from 35% to 50% of the way toward the official rows' (uniform) shares is +0.001 on the public LB: the first public lever since the 0.668. build_nlm.py gains `tm50` / `tm75` (the run cell's target mix 0.50 / 0.75) and five variants; all 326 earlier build files rebuild byte-identical, each new build differs from its 0.35 twin by that one line (inputs equal), and -z672-w4-tm50's code cells equal aboodps's 0.669 byte for byte. Tonight's lineup moves onto that measured 0.669: -z672-w4-pv0-tm50, -z672-w4-am70-pv0-tm50, -z672-w4-tm75 (one step further on the same code), -s668-am70-pv0-tm50-v15 (our own line), and -cx-v14 (BokingChen's question). The w46 trio and -s668-am70-pv0-v15 drop out (unmeasured bases). Fast commits pushed from 20:36 UTC (push_when_free.sh, two at a time); the 17:01 midnight job stays armed as the fallback until they are COMPLETE. The bar for a share is now > 0.669.
- 2026-11-05 20:39 UTC: publish_nlm.py knows `tm50` / `tm75`: it asserts the run cell's target mix (0.35 when absent), adds a "what changed" bullet, the balancing line's target shares and an aboodps credit linking NTL 672 Sinkhorn 050. The eight Sovereign-line pages regenerate byte-identical (16 / 16 files vs base_after7, pub1104/base_after8); dry runs pass for -z672-w4-pv0-tm50, -z672-w4-am70-pv0-tm50, -z672-w4-tm75 and -s668-am70-pv0-tm50-v15. A z672 page still links ozertuu's 0.672, which is private since 16:54: write that into its notes at publication.
- 2026-11-05 20:54 UTC: the four fast commits are COMPLETE (pushed 20:36-20:44, two at a time): logs show `FAST_COMMIT True`, `svc pool = open pool 212623` and, on the three z672 ones, `Super-SVC V5 fallback to OSVC4N` (as in aboodps's 0.669); each pulled version 1 has the local build's code cells and inputs, and each wrote the 3-row placeholder submission.parquet. The 17:01 job was stopped, the four messages added to midnight_submit_versions.sh (172-300 chars; syntax checked) and the 11-06 lineup armed at 20:53 (bnv69p554, 00:00:30 UTC): -z672-w4-pv0-tm50, -z672-w4-am70-pv0-tm50, -z672-w4-tm75, -s668-am70-pv0-tm50-v15, -cx-v14. Watch re-armed in `first` mode (baseline aboodps) until 23:30.
- 2026-11-05 21:35 UTC: the watch fired at 21:23 on ozertuu/0-670-residual-sibling-gating-m4-apex ("0.670+ | Residual Sibling Gating (M4 Apex)"), sorted above aboodps's 0.669s. Its page reads "Best Score 0.670 V 1"; version 2 (Save & Run All, 21:12 UTC, diff +25 -30) has no score yet. The API serves version 2: version 4's code with the SVM weights back at 12 / 0.85, top34 0.15, ATLAS-8B 22% below margin 0.36, Sinkhorn strength 0.42 (target mix 0.35), a dead `hf_cls` member (`DEB_M4_DIR` is never set) and three extra-passage datasets detached (abdullah1afify's ntl_generations.csv, dophuchung's ntl_proxy_generations.csv, lucasboesen's gen_passages.csv), so the complementary stack keeps only seyitkaangunes's Claude passages, prvsiyan's and the open pool's prompts. Version 1, read in the browser viewer (version history, scroller `.jnEqXn`): the first cell keeps the Super-SVC V5 glob and adds "Setup our M4 fine-tuned DeBERTa-v3 from ozertuu/ntl-deberta-m4-finetuned" (DEB_M4_DIR), and its output prints `Super-SVC V5 LOADED: /kaggle/input/datasets/ozertuu/ntl-svc-prefit-v5` and `OUR M4 DEBERTA-V3 FOUND: /kaggle/input/datasets/ozertuu/ntl-deberta-m4-finetuned` (pool 212623). So the 0.670 rests on two private datasets again (the 0.672's SVC + a private DeBERTa member at 2.2); version 2 is its public remainder, unscored. No lineup change. The bar for a share is now > 0.670 (a public notebook shows 0.670); watch re-armed in `first` mode until 23:30.
- 2026-11-06 00:22 UTC: the five 11-06 submissions went in at 00:01:02-00:01:34 UTC (subs 58038377-58038486, INDEX #63-#67, pending). ozertuu's three newer public notebooks (18:14-18:22 UTC 11-05: "0.672+ | Dual-SVC Residual Refinement Apex", "0.669+ | Dirichlet Stylometric Blend", "0.668+ | Sinkhorn Optimal Transport Blend") are the 0.670's code with a hidden private input (an empty dataset slug in their metadata) and Super-SVC V5 weights 6/4, 4/6 and 3/7 (pre-fit / open-pool), with the comment above and the fallback marked a decoy. exp049 builds a balanced pool-only SVM from public data instead; out of fold it is within noise at every weight (best +0.0042 at 10 + 6). build_nlm.py `bs` fits it in the setup cell (local run of the extracted block on pool v14: 50,853 rows, 91 s, reload check 0.0, log-probabilities equal to exp049's m2211c within 2.4e-7), `w106` = open-pool SVC 10 + it at 6. Built ntl-v31ac-s668-z672-w46-bs-p30, -w106-bs-p30, -w46-bs-tm50-p30, -w106-bs-tm50-p30 (all 162 builds; the 336 earlier files byte-identical); fast commits pushed from 00:22 UTC, two at a time (GPU 17.9 / 21 h before them, refresh 11-07 00:00 UTC).
- 2026-11-06 00:49 UTC: the four bs fast commits are COMPLETE (version 1 each, pushed 00:22-00:36 UTC, two at a time): logs show `FAST_COMMIT True`, `svc pool = open pool 212623` (pool v15), the v4n fallback line and then `balanced SVM: 50853 open-pool rows, 2211 - 4422 per label, fitted in 268-329 s; reload check 0.0 -> /kaggle/working/bsvc`, no errors. The hidden rerun repeats the fit (~5 min on Kaggle's CPU) before infer.py reads it through --ours_svc.
- 2026-11-06 08:40 UTC: the 11-06 five scored (by 08:19 UTC): -z672-w4-pv0-tm50 **0.669** (ties aboodps's public 0.669; below ozertuu's 0.670, which scored on private inputs, so nothing shared), -w4-am70-pv0-tm50 0.668, -w4-tm75 0.665, -s668-am70-pv0-tm50-v15 0.664, -cx-v14 **0.661** (#54's code, scored 0.668, re-pushed 11-04 on pool v14 = BokingChen's copy score). Cause check: commit logs show two input-mount layouts (`/kaggle/input/<slug>` for -cx-v14 and -s668-...-v15, `/kaggle/input/datasets/<owner>/<slug>` for the rest); a CPU kernel (ntl-input-tree-check, every input of the z672-bs line attached) listed the tree: each order-sensitive lookup in the notebook (sorted config.json scans by model_type and hidden size, the encoder directories, the LoRA markers, the A/B manifest, the pool, the extra-passage files) has exactly one match, and the only two qwen3/4096 configs (Qwen3-8B-Base, Qwen3-8B) sort the same in both layouts, so the layout changes nothing (old-layout commits also scored 0.666 and 0.667, #52 #56). Side findings: `**/lora24/final/COMPLETE.json` matches nothing (the stack's lora24_public member is skipped in all our runs) and no Qwen3.5 backbone is attached (tokattn_q35 skipped). That leaves the pool version: on the 0.668 code v13 scored 0.668 twice (#54, #61), v14 0.661, v15 (+am70/pv0/tm50) 0.664; on the op8r line v14 beat v13 by 0.002, so it is not settled. mercurydust's A/B dataset got version 2 at 06:36 UTC (licence files added, the same files one folder deeper): the verifier's recursive glob still finds its revision-03 manifest. 11-07 lineup (armed, bs2r6j07j, 00:00:30 UTC): -z672-w4-pv0-tm50-pp13 (the 0.669 on pool v13), -w106-bs-tm50-pp13, -w106-bs-tm50, -w46-bs-tm50-pp13, -w46-bs-tm50 (pp13 ones pushed 08:29-08:38 UTC; GPU 18.7 / 21 h before them). publish_nlm.py: `bs` / `w106` tokens, BS_SECTION (the in-notebook balanced SVM, ozertuu's description credited, replica numbers per weight pair) and the 0.672's private status in the intro (`oz_state`); the 12 earlier pages regenerate byte-identical, the z672 dry runs change only in that phrase.
- 2026-11-06 08:55 UTC: the three pp13 fast commits are COMPLETE (version 1 each, pushed 08:29-08:38 UTC): logs show `svc pool = open pool 190588` (pool v13), the v4n fallback line, for the two bs builds `balanced SVM: 50853 open-pool rows, 2211 - 4422 per label, fitted in 278-283 s; reload check 0.0`, no errors. melvindenishl/ntl-open-pool-v13-snapshot (public, 2026-11-04) holds the byte-identical `ntl_open_pool.parquet` (sha256 38e48b40e1db0ab1..., checked by download), so a pp13 winner can be published on it (publish_nlm.py `pool13`); our published 0.668 (version 2, saved 11-04 through the API) attaches pool v14, which is why copies of it score 0.661.
- 2026-11-06 17:05 UTC: the Code tab (read 16:58 UTC) has ozertuu's two **0.672**s on top, both "Best Score 0.672 V1": 0-672-dual-svc-better is the original 0.672 (kernel id 142779456) public again under a new name, its latest version 9 is version 4 with SVMs 12 / 0.85 and Sinkhorn 0.42; 0-672-dual-svc-residual-refinement-apex version 2 strips the private SVM (its comment: the public settings are a decoy that caps forks near 0.664-0.666). 0.669s: alexchilton's all-public notebook (latest version: ozertuu's 12 / 0.85 / Sinkhorn 0.42 settings, three extra-passage datasets dropped), aboodps x2, andrewoscar (version 4 + target mix 0.50), and whitegg's ntl fuse33: our 0.668 + the open pool cut to its v13 ids for the SVM and matched rows + olegzholobov's response corpus (public since 2026-10-15, licence "Other": 40-250-word view, 24,015 responses) appended to the external rows at the matched per-label counts (<= 24,443). build_nlm.py `rc` adds whitegg's block verbatim (+ the dataset); built -z672-w4-pv0-tm50-pp13-rc and -w106-bs-tm50-pp13-rc (the 165 other builds byte-identical), pushed 17:02 UTC. 11-07 lineup re-armed (b3loe0y0h): -w4-pv0-tm50-pp13, -w4-pv0-tm50-pp13-rc, -w106-bs-tm50-pp13, -w106-bs-tm50-pp13-rc, -w106-bs-tm50 (pool v15, the hedge); the two w46 builds dropped. publish_nlm.py: `rc` token and section (whitegg and olegzholobov credited), the 0.672's new slug; earlier pages unchanged.
- 2026-11-06 17:15 UTC: both rc fast commits are COMPLETE (version 1, pushed 17:02 UTC): `svc pool = open pool 190588`, `fuse33 response corpus: rows 13642 -> labelled cells kept 24015 -> injected 16638 ; extra_matched rows 41081 (base 24443)` (the per-label caps bind below 24,443), the bs one `balanced SVM ... fitted in 285 s; reload check 0.0`, no errors. All five 11-07 kernels are committed; GPU 19.4 / 21 h used (refresh 11-07 00:00 UTC).
- 2026-11-06 22:52 UTC: Code tab re-read at 22:45 UTC: top unchanged (ozertuu's two 0.672s); new 0.669s, all version 4 plus small changes: andrewoscar's group sinkhorn (target mix 0.50 + a within-prompt-group assignment step after clustering; the same 0.669 as without it), adobi1231 (pool cut to v13 ids + open-pool SVM 12: **0.669**, so pool v13 is worth ~+0.001 on this line, not the +0.004 we hoped), lijprac (SVM 12 + Sinkhorn 0.45), omkarpattanaik123 (alexchilton's), prvsiyan (ozertuu's 12 / 0.85 / Sinkhorn 0.42 + target mix 0.50, top34 0) and evgendvorkin: scored version 17 = version 4 + target mix 0.50 + EDA cells; his version 18 (unscored) adds nuridudak's public ntl-two-stage-encoders DeBERTa-v3 classifier (desklib folder, the 18 labels) as an hf_cls member at 2.2 with version 1's 4 / 6 weights. build_nlm.py `dc` takes his member code (guarded: a failure skips the member) on -w4-pv0-tm50-pp13; it compiles (infer.py, run and setup cells), fast commit pushed 22:51 UTC (it cannot exercise infer.py). 11-07 lineup re-armed (broa9smlc): -w4-pv0-tm50-pp13, -pp13-rc, -w106-bs-tm50-pp13, -w106-bs-tm50-pp13-rc, -w4-pv0-tm50-pp13-dc (the pool-v15 hedge dropped). publish_nlm.py: `dc` token and section; earlier pages unchanged.
- 2026-11-06 22:59 UTC: the dc fast commit is COMPLETE (version 1): `svc pool = open pool 190588`, `DeBERTa-v3 classifier: /kaggle/input/datasets/nuridudak/ntl-two-stage-encoders/desklib`, no errors (the member itself first runs in the hidden rerun). All five 11-07 kernels committed; GPU 20.3 / 21 h used before the 00:00 UTC refresh.
- 2026-11-07 05:08 UTC: the top-3 watch fired at 05:06 UTC; Code tab: ozertuu's two 0.672s, then three **0.670**s (the page prints them as 0.67): evgendvorkin's notebook ("Best Score 0.670 V18": version 4 with version 1's weights, open-pool SVM 4 + Nuri Dudak's public SVM 6, ATLAS 20% below 0.32, + nuridudak's DeBERTa-v3 classifier at 2.2; his version 17 = version 4 + target mix 0.50 scored 0.669), areebbb's 0-670-this-actually-works (version 1 = the same recipe, image de153e6d) and ozertuu's starter-notebook-670 (version 1: 5 / 5 weights when his private SVM is attached, otherwise a fallback his comment calls a decoy). So the classifier recipe reproduces 0.670 twice on public inputs; our #72 puts the same member on version 4's weights + target mix 0.50 + pool v13. Bar for a share still > 0.672.
- 2026-11-07 05:09 UTC: pre-built 11-08 candidates on the public 0.670 recipe (no GPU yet): -z672-w46-dc (the recipe on our code: equal to areebbb's scored version 1 apart from comments, one blank line and our guard around the classifier; same 22 datasets, same image), -w46-dc-tm50-pp13, -w46-bs-dc-tm50-pp13 (our balanced SVM in the 6.0 slot), -w106-bs-dc-tm50-pp13, -w46-dc-tm50-pp13-rc; the 168 other builds byte-identical. The choice waits for #68-#72.
- 2026-11-07 08:36 UTC: the 11-07 five scored (by 08:29 UTC): -w4-pv0-tm50-pp13 0.668, -pp13-rc **0.671**, -w106-bs-tm50-pp13 0.668, -w106-bs-tm50-pp13-rc **0.671**, -w4-pv0-tm50-pp13-dc 0.668. The response-corpus rows are the lever: +0.003 on both bases; pool v13 -0.001 against #63 on v15; the balanced SVM and the DeBERTa classifier 0.000 on version 4's weights. Code tab at 08:31 UTC: new top **0.673** = areebbb/0-673-i-m-better: their 0.670 recipe + their own ModernBERT-large classifier at 1.4 (a private notebook output: an empty kernel slug in its metadata) with the DeBERTa at 0.8; then ozertuu's 0.672s (private SVM), the three 0.670s. Our 0.671 is the best all-public score but below the top, so not shared (the user chose to wait for 0.674+). nuridudak's ntl-two-stage-encoders also holds a public ModernBERT-large classifier (modernbert/: 28 layers, the 18 labels). build_nlm.py `mb`: that model at 1.4 + the DeBERTa at 0.8 (areebbb's split, `kw` attn sdpa passed to from_pretrained). Built and pushed (fast commits from 08:35 UTC, two at a time) the 11-08 five on pool v15: -w46-dc-rc (the public 0.670 + corpus rows), -w46-dc-mb, -w46-dc-mb-rc, -w46-dc-mb-tm50-rc, -w46-dc-tm50-rc; the 173 other builds byte-identical. publish_nlm.py: `mb` token, note and credits; earlier pages unchanged.
- 2026-11-07 09:09 UTC: the five 11-08 fast commits are COMPLETE (version 1, pushed 08:35-08:51 UTC): `svc pool = open pool 212623` (v15), the rc ones `injected 16638 ; extra_matched rows 41081`, `DeBERTa-v3 classifier: .../ntl-two-stage-encoders/desklib` and for mb `ModernBERT classifier: .../modernbert` (both mount layouts seen), no errors. GPU 0.6 / 21 h used this week (refresh 2026-11-14). Midnight job armed for 2026-11-08 00:00:30 UTC (b4x5c8zam).
- 2026-11-07 11:03 UTC: at the user's request, #69 (0.671) published as [0-671-all-public-response-corpus-pinned-pool](https://www.kaggle.com/code/omerfarukmerey/0-671-all-public-response-corpus-pinned-pool): publish_nlm.py on the scored version 1 (code byte-identical, sha256 57d476b8d5024059) with `pool13` (melvindenishl's public v13 snapshot replaces our pin in the metadata), a TL;DR, the 0.672's current title; QUICK_SAVE version 2, public; visibility_of.py: the kernel and all its inputs public; the page shows "Best Score 0.671 V1". Code tab at 09:47 UTC: 0.673 x2 (ozertuu/0-673-starter-notebook-name-that-llm: version 1 looks for his private SVM, later versions are his decoy settings; areebbb's private ModernBERT), 0.672 x2, then 0.670s (alexchilton now 0.670 all public). The page makes no claim about the notebooks above it.
- 2026-11-09 19:25 UTC: the 11-08 five scored (by 07:43 UTC 11-08): -w46-dc-rc 0.670, -w46-dc-tm50-rc **0.671**, -w46-dc-mb 0.668, -w46-dc-mb-rc 0.669, -w46-dc-mb-tm50-rc 0.664. On the public 0.670 recipe the corpus rows add nothing (0.670) and target mix 0.50 adds 0.001; Nuri Dudak's public ModernBERT in areebbb's slot costs 0.001-0.007, so his model is no stand-in for areebbb's private one. Best still 0.671 (#69, #71, #77). No submissions were armed for 11-09. The top-3 watch fired at 15:37 UTC 11-07: a new first entry, concyclics/0-679 ("0.679", last run 2026-11-04 14:29 UTC, 1 vote), not yet read.
- 2026-11-09 19:38 UTC: the Code tab's top is **0.681** x2: lightningv08/0-681-qwen3-embedding-lora-qwen3-8-27b ("Best Score 0.681 V15" of 16) and heliosli/name-that-llm-lv681-a15 (V2). Version 15 is lightningv08's own weighted stack (GSQ runtime: LoRA members, V5 / two-stage readouts, Open Pool text heads pre-fitted on pool v13, complementary stack, ATLAS 10%) plus CHEN Han's (concyclics, the obfuscated 0.679) five prompt-fold Qwen3-Embedding-8B LoRA classifiers, recovered into his asset dataset (v22), mixed geometrically at a **40%** share before the per-fold balancing and typography, then the five folds averaged; the Qwen3.8-27B GSQ3 classifier at 6% inside the parent. Grid on the board: native 0.4 / GSQ 0.03 0.680, 0.4 / 0.06 0.681 (twice, with ATLAS 10% and 15%), 0.5 / 0.03 0.679 (twice: feiyu26, dfenglei, mislabelled as reproductions). Version 15 binds fixed input paths for one mount layout (hence the path-fix forks); heliosli's mount shim maps them. kirilltym's 4404 dataset is attached but never read. The asset dataset also holds CHEN Han's WeMM4 five-fold weights, full-document ModernBERT / DeBERTa / SVC states and an `ntl673-response-core`, none used by version 15. kaggle/nlm/build_l681.py forks version 15 (upstream copy sha256 334ca315...) with heliosli's shim, without Kirill's dataset, and the knobs tm50 (core_math.balance_logits target_mix .35 -> .50), g09 / g12 (GSQ share and its assert in ensemble.py), n35 (native share). Built and pushed -tm50, -g09, -g09-tm50, -g12-tm50, -n35-g09-tm50 for today's slots.
- 2026-11-09 19:46 UTC: the five 0.681 forks are COMPLETE and submitted at 19:42-19:43 UTC (subs 58173837-58173849, INDEX #78-#82); commit logs: `mount_shim` audit 30 sources, 7 or 22 moved (both layouts seen), 132 input paths, `missing: []`, only kirilltym's dataset absent (by design). Further reading of the 0.681: its parent members are q14v5 (3.0), q8v5 (2.0), ll8v5 = Llama-3.1-8B first 24 layers from the asset dataset (1.0), n14b (2.5), q25_14 (1.0), DeBERTa (1.0), so a publication needs the Llama notice; `sequence_classifiers` / `additional_sparse` / `primary_svc_weight` are set in the last cell but no code reads them. CHEN Han's WeMM4 expert (asset ntl-native-wemm4-fivefold-0679, share 0.2 in his 0.679) runs on a Qwen3.5-architecture backbone (qwen3_5: gated linear attention, full attention every 4th of 32 layers, hidden 2560) with Tencent's own modelling code: not wired into the 0.681 and not a small change. kaggle/nlm/publish_l681.py writes a publication page for any scored fork (our header, lightningv08's section texts with the changed numbers, the scored code byte for byte); dry runs pass for all five.
- 2026-11-10 05:44 UTC: the five 0.681 forks scored (read 05:34 UTC 11-10): -tm50 0.680, -g09 0.680, -g09-tm50 0.680, **-g12-tm50 0.682**, -n35-g09-tm50 0.676. Target mix 0.50 or GSQ 9% alone cost 0.001 against version 15's 0.681; GSQ 12% with target mix 0.50 is +0.001; the native share is the sensitive knob (40% -> 35% at GSQ 9% + tm50: 0.680 -> 0.676; 50% at GSQ 3% was 0.679). One submission each, so single 0.001 steps sit near the public split's noise. Code tab at 05:40 UTC: top 0.681 x3 (a new "Deep Forensic EDA with Analogie" 0.681, lightningv08 V15, heliosli lv681 a15), then 0.680s. -g12-tm50 published 05:44 UTC as [0-682-0-681-qwen3-8-27b-gsq-12-mix-0-50](https://www.kaggle.com/code/omerfarukmerey/0-682-0-681-qwen3-8-27b-gsq-12-mix-0-50) ("0.682 | 0.681 + Qwen3.8-27B GSQ 12% + Mix 0.50"): publish_l681.py on the scored version 1 (code cells byte-identical), header with the A/B grid incl. all five forks, credits (lightningv08, CHEN Han, heliosli, aboodps, upstream authors), "Built with Llama" + Llama 3.1 Community License; visibility_of.py: kernel and all inputs public; QUICK_SAVE version 2, page shows "Best Score 0.682 V1". Next share needs > 0.682.
- 2026-11-10 21:52 UTC: Code tab at 21:45 UTC 11-10: new top **0.683** = omkarpattanaik123/name-that-llm-v28-sovereign-titan-apex ("Best Score 0.683 V1", version 1 of 1), then 0.682 x6: ours (74 votes), heliosli lv681 a15 (latest version 7 = a copy of ours, experiment 'omer682-copy'), muazibnkamal/ntl-base682 and kirderf/name-that-llm-v11a (both ours, 2 lines apart), kirilltym/lora-trained27-evidence-for-close-calls (ours + an adaptive GSQ / ATLAS weight) and evgendvorkin's forensic EDA (its latest version 27 runs the 0.683's inference cells byte for byte, plus EDA cells). A fork of ours titled "0.683 | 0.682 + Qwen3.8-27B GSQ 15% + Mix 0.52" scored **0.679**. The 0.683 = lightningv08's version 15 + heliosli's shim + ATLAS 15% + CHEN Han's WeMM-Embedding-4B five-fold expert at 7% (log-linear after the Qwen3-Embedding 40%; the worker and wemm_fusion come from lightningv08's 0-680-five-fold-embeddings notebook, whose version 28 is at GSQ 0.12) + its own sibling_style re-ranking (within-family logistic on stylometric counts, OOF-rated, max 10% on close calls, family mass kept) + typographic negative evidence (-15 logits per rule: spaced em dash outside claude-opus-4-6/opus-5/glm-5.3/-flash; curly apostrophe or curly opening quote for claude*/glm*); GSQ 0.06, target mix 0.35. kirilltym's 4404 dataset is only named in the shim's table. Built kaggle/nlm/build_e683.py (upstream copy sha256 1702ea2b9c6101c7): -g12-tm50, -tm50, -g12, -g12-tm50-w10, -g12-tm50-w04; pushed 21:49 UTC onward (2 GPU sessions at a time); publish page: publish_e683.py. visibility_of.py: all inputs public (incl. dangkhoa2016/tencent-wemm-embedding-4b). Share needs > 0.683.
- 2026-11-11 10:24 UTC: the five forks of the 0.683 scored (by 06:44 UTC 11-11): -g12-tm50 0.681, -tm50 0.679, -g12 0.679, -g12-tm50-w10 0.674, -g12-tm50-w04 0.681. On this stack each of our two settings alone costs 0.004 and both together 0.002; WeMM 4% = 7% at GSQ 12% + tm50, 10% costs 0.007 (the WeMM log-probabilities are peaked). Offline checks on the OOF bank (data/external/oofbank, nested_calibrated, balanced accuracy 0.5501; scratchpad typo_rules.py / sibling_sweep.py, our own re-implementations, prompt-grouped 5-fold): the 0.683's spaced-em-dash rule +0.0019 (0 held-out violations in 86 rows), curly apostrophe +0.0004, a stricter curly-quote rule (8 users) +0.0004 with 1 violation, en dash 0 with 1 violation in 11; the sibling-style re-ranking -0.0007 at caps 0.05 and 0.10, -0.0019 at 0.15, -0.0045 at 0.20, -0.0089 at 0.50. External pools break the em-dash rule often (nuri130k 215/2593, curated 2987/7374) but they come from other generation set-ups. Test ~4,000 rows, so one flipped public row is ~0.0005-0.001. build_e683.py gains sib / atlas knobs; 11-11 five: -nosib, -nosib-w05, -nosib-a10, -w05, -sib05 (GSQ 0.06, tm .35 kept).
- 2026-11-11 10:58 UTC: Code tab at 10:50 UTC 11-11: top **0.684** x3, lbjyang/ntl-684-ozertuu-mirror, krshs90/qwen-embedding-clean-lora-ensemble-v14 and wadigongren/name-that-llm-0684-clean-baseline, each "Best Score 0.684 V1" (version 1 of 1) and byte-identical code (image de153e6d, 17 datasets incl. crtproduction's Open Pool v16 and dhruvtibarewal/nlm-matched-clean v3, 8 models). It is ozertuu/ntl-atlas-v9-qwen-embed version 2 ("Best Score 0.679 V2", a compact re-implementation: LoRA24 members q14v5 3 / q8v5 2 / ll8v5 1 / n14b 2.5 / q25_14 1 / DeBERTa 1, prefit core heads at 0, adapt 1.0 / 0.15, Qwen3-Embedding native 0.40, semantic prompt groups 0.70, GSQ 0.03, comp 0.15, Sinkhorn 0.30 / 0.35) with two changes: infer.py applies `adapter_weights`, and n14b reads nuridudak/ntl-q14-lora-v4 0.72 + nishantdahal two-stage lora_qwen3_14b 0.28 (was those + q14 LoRA v1, equal): **+0.005**. v4's meta.json (fetched, 1 KB): same recipe as the two-stage LoRA (Qwen3-14B-Base, keep 27, layers 2-27, max_len 447, eos 151643), OOF plain BA 0.6361. 0.683s: evgendvorkin V27 now 0.683, ozertuu/llm-dual-embedding V10 (= the 0.683's code byte for byte) 0.683, prvsiyan/the-prompt-is-not-the-author V26 (a variable rename) 0.683: that code reproduces. The 0.683's n14b reads the two-stage LoRA alone (v4 attached, unused). Built kaggle/nlm/build_z684.py (upstream lbjyang V1 sha 340d29bb90e4dc60): -oq85, -oq100, -oq60, -n14w35, -g06; build_e683.py -oq72 / -oq100 port the change (n14b adapters + v4's inventory record + adapter_weights in core_readout.member_scores; CONFIG parsed: only n14b and its inventory differ). Armed for 00:00:30 UTC 11-12: e683-oq72, e683-oq100, z684-oq85, z684-oq100, z684-g06. Share needs > 0.684.
- 2026-11-12 08:32 UTC: the 11-11 five scored: -nosib 0.678, -nosib-w05 0.678, -nosib-a10 0.681, -w05 0.677, -sib05 0.677. The sibling-style re-ranking is worth ~+0.005 on the board (the OOF-bank check on a 0.55 model pointed the other way: an offline proxy that does not transfer); WeMM 5% and a 5% cap both lose ~0.006; every knob moved off the 0.683 loses. The Mac slept on battery overnight: the 00:00:30 job submitted e683-oq72 at 03:14 UTC during a dark wake, then hung on the client call (and the round-2 poller on its own call for 9.5 h); both stopped at 08:26, the other four submitted 08:27-08:28. Code tab 08:28 UTC: top 0.684 x10, nearly all the 0.684 notebook itself (areebbb V11, prvsiyan V31, whitegg V9 byte-identical; alexchilton V25 + plots / input checks; kirilltym V17 path refactor; evgendvorkin V28 + EDA; pablodiegoo V13 different); nobody has ported the v4 adapter into the 0.683 stack. Share needs > 0.684.
- 2026-11-12 12:13 UTC: #93 e683-oq72 scored **0.683** (= the 0.683): the q14 LoRA v4 adds nothing to that stack, so the 0.684's +0.005 more likely came from dropping q14 LoRA v1 from Atlas V9's equal three-adapter average. The 0.684's infer.py has no typography step (final = per-fold soft Sinkhorn, fold mean). build_z684.py gains `neg` (the 0.683's -15 typographic rules) and `sib` (the 0.683's sibling_style.py unchanged, cap 0.10, train prompt groups) applied to the final fold-averaged scores via post_rules(); -neg, -sib, -neg-sib built (other builds byte-identical). The commit's FAST_COMMIT path never runs infer.py, and a failure there would fall back silently to the pre-native blend, so a private CPU kernel (omerfarukmerey/ntl-post-check, the 0.684's image) ran post_rules + the module on the 2,699 train rows with random probabilities: rules hit 86 / 567 / 93 rows (14 / 7 / 7 classes), re-ranking 7 s, both off = no decision changed, POST CHECK OK.
- 2026-11-12 17:37 UTC: the 11-12 five scored: e683-oq72 0.683, e683-oq100 0.683, z684-oq85 0.680, z684-oq100 0.677, z684-g06 0.682. Both public tops sit on peaks: every knob moved off them loses 0.002-0.009 (selection on the public split). Leaderboard (kaggle API, 12:30 UTC): top 0.769 (NguyenThanhNhan), 0.765, 0.756, ten teams >= 0.747; 5,575 teams; top 1% (rank 55) 0.705 per discussion 758301; a 0.684 copy is ~rank 308. Forum: discussion 754860, the 3rd team's best single model ~0.65 (so the top teams' gain is ensembling / test-side, not one stronger model); discussion 757199 (solo 0.68): OOF accuracy glm-5.3 0.32, glm-5.3-flash 0.44, claude-fable-5 0.48 (the GLM / Claude corner), GLM-4-9B + Qwen3-8B likelihood features -0.002, extra public rows lower OOF, test pseudo-labels negative in simulation; public GGUF of the real GLM-5.3-Flash (rahim3/glm53-flash-iq3xxs-1/-2, 49 + 71 GB, UD-IQ3_XXS) suggests source-model likelihood as the missing signal (layer streaming over the whole set; days of work, parked). Literature: Sun et al., Idiosyncrasies in LLMs (arXiv 2502.12150; fine-tuned embedding classifiers, word-level signal). Next: post-processing A/B on the unchanged 0.684 (it has no typography step): build_z684.py `typo` ports the 0.683's per-fold typography (typography_evidence copied unchanged + gates + -15 rules); 11-13 five: z684-typo, -typo-sib, -neg-sib, -sib, -neg (neg/sib/neg-sib re-pushed as v2).
- 2026-11-12 17:59 UTC: build_z684.py `wemm` (CHEN Han's WeMM-Embedding-4B via the 0.683's wemm_embedding_worker.py and wemm_fusion.py unchanged; one worker per T4, folds 0-2 / 3-4; monotonic deadline = native deadline + 20 min; any failure logs WEMM SKIPPED and keeps the 0.684 path; earlier builds byte-identical). GPU check omerfarukmerey/ntl-wemm-check (the 0.684's image, the generated glue on 48 train rows): v1 failed only on the harness (no __file__ in a notebook cell; the guard caught it), v2 OK: workers exit [0, 0], folds 0-4, shapes right, WeMM mean accuracy 0.896 on those (mostly in-fold) rows; load 57 s / 17 s, 14-21 s per fold per 48 rows = ~0.35-0.43 s per row per fold, so ~75-85 min on ~4,000 rows (3 folds on GPU 0). 11-13 slots (armed 00:00:30 UTC): z684-typo-sib, -typo, -neg-sib, -sib, -neg; wemm07 next.
- 2026-11-12 18:04 UTC: ntl-z684-wemm07 committed (v1; its setup cell resolved the WeMM model and assets). 11-13 slate re-armed for 00:00:30 UTC: z684-typo-sib v1, z684-wemm07 v1, z684-typo v1, z684-neg-sib v2, z684-sib v2 (z684-neg dropped: sib vs neg-sib isolates the rules).
- 2026-11-13 06:04 UTC: the 11-13 five scored (06:03 UTC): z684-sib 0.683, -neg-sib 0.683, -typo 0.681, -typo-sib 0.681, -wemm07 0.678. Every port of the 0.683's parts onto the 0.684 loses (re-ranker -0.001, typography step -0.003, WeMM 7% -0.006), as every knob moved on either public top did: 25 submissions on the 0.683 / 0.684 lines, best 0.683, none above 0.684. Both tops behave like selected peaks of the public split; cheap edits sample below them. What remains is new signal: source-model likelihood (GLM-5.3-Flash UD-IQ3_XXS GGUF, 120 GB, layer streaming), new members (TPU v5e-8 20 h / week unused), or more lottery draws.
- 2026-11-13 06:49 UTC: new-member track (user's choice 11-13: train a new member). (1) kaggle/member/tpu_member.py: place() now replaces each parameter by a device copy (ntl-tpu-ll8q14 v1 died at `p.data = p.data.to(xla)`: incompatible tensor type), --eos-id (truncate to max_len - 1, then the end token) and --shapes q14 (448 bucket, 2 data shards x 4-way tensor parallel); CPU smoke test on a tiny random Qwen3 + word-level tokenizer passed (448 bucket, eos in meta, stage 1 + jobs 0 / full). ntl-tpu-q14v16 pushed (Qwen3-14B-Base, the n14b recipe: keep 27, depths 2-27, max_len 447, eos 151643; Open Pool v16 224k rows, match-weighted; 8.6 h session; TPU 0 / 20 h used) - queued. (2) ntl-tpu-ll8q14 v1's first member ll8op1 (Llama-3.1-8B, pool v12 211k rows 1.48 epochs + official; OOF 0.6146; s1 alone 0.595) survived: full-data adapter uploaded as private dataset omerfarukmerey/ntl-ll8op1-full (Kaggle unzipped it to the root, so the forks find it by the dataset name); ntl-ll8op1-check on a T4 through the merge path: 168 LoRA pairs, argmax agreement 1.000, in-sample 0.950, CHECK PASS. build_z684.py: ll25 / ll40 (ll8op1 inside the ll8v5 member at 25 / 40%), op25 / op40 (op8v1, OOF 0.6305, first in the q8v5 member so the Gaussian head keeps q8v5's full adapter), ll25-op25.
- 2026-11-13 20:09 UTC: Code tab 19:55 UTC 11-13: new top **0.692** = mathleteutd/name-that-llm-glm-5-3-likelihood-gsq-3 (latest version 3; = estopadilla's 0.689 + mount shim + GSQ 0.12 -> 0.03), 0.689 = estopadilla/0-689-real-glm-5-3-likelihood-on-2xt4 (alexchilton's all-public stack = our 0.682 recipe, V15 + target mix 0.50 + GSQ 0.12, plus his 'V1' stage), 0.687 pengyipeng1/0-687-it-actually-works. The V1 stage (payload decoded statically: v1_stage.py, run_pipeline.py, segio.py, features.py, ll_model.json): after the stack writes final-logits.npz (~6.7 h on 4,000 texts) it ranks the test by P(glm-5.3) + P(glm-5.3-flash), scores the top prefix that fits the time left (<= 30%) under the real GLM-5.3-Flash and GLM-5.3 (jamesliebel's IQ3_XXS GGUF segment mirrors, run by estopadilla's compiled ntl-segrun with prefetch), turns the likelihoods into 18-class log-probs with a logistic head (estopadilla/ntl-glm-likelihood-train) and blends them into the stack's logits (entropy-matched temperature) on the scored texts; falls back to the stack when time runs out; OOF: 15% coverage +0.030, 20% +0.0315, 30% +0.032. Built kaggle/nlm/build_g692.py (upstream sha 517c5733bb81854e): -negsib, -sib, -neg (the 0.683's -15 rules in core_math.finalize and its sibling-style block right before final-logits.npz, CPU only); commits OK (inputs: 33 roots + 101 paths, missing []; V1 checks OK: binary sha256 + CUDA libs, 6 + 19 segments, tokenizer); publish_g692.py ready. 11-14 slate re-armed: g692-negsib, g692-sib, g692-neg, z684-ll25-op25, z684-ll25. ntl-tpu-q14v16 still QUEUED (~10 h). Share needs > 0.692.
- 2026-11-13 23:00 UTC: Code tab via API at 22:50 UTC 11-13 (browser extension not connected, so the scores come from the titles): two new **0.693**s, sanpier/0-693-real-glm-5-3-glm-5-3-flash-likelihood (version 4) and ozertuu/0-693-sota-real-glm-5-3-likelihood-on-2xt4 ("0.693+", version 94 of a renamed notebook); dhananjayk2609/name-that-llm-style-fingerprints-llm-ensemble and evgendvorkin's EDA rank between them by score. Static diffs (scratchpad celldiff.py / tokdiff.py): sanpier's and ozertuu's code cells equal estopadilla's version 6, which equals his scored version 4 (the 0.689); only mount paths differ (no shim; ozertuu: his own resolve_p), GSQ stays 0.12. dhananjayk = mathleteutd's 0.692 (GSQ 0.03, shim) + EDA cells that skip on the rerun; evgendvorkin = EDA + estopadilla's pipeline. **So one pipeline scored 0.689, 0.692 and 0.693 (x2) in different runs:** the spread is run noise, and GSQ 3% vs 12% is not a lever. The GLM stage (v1_stage.py) scores the top texts by P(glm-5.3) + P(glm-5.3-flash) that fit before 8.7 h (cost model 1350 s + 0.0113 s/row Flash, 1820 s + 0.0199 s/row GLM-5.3, rows = min(chars x 0.235 x 1.05, 160) + 13 per text, at most 30%); estopadilla's page puts the stack at ~6.0 h with the parallel 8B lanes, i.e. ~25% coverage, where his OOF curve is flat (10% +0.020, 15% +0.030, 20% +0.032, 30% +0.032). estopadilla/ntl-glm-likelihood-train only outputs the compiled ntl-segrun and libraries (no train features), so the head cannot be retuned offline. User asked 22:55 UTC to cancel tonight's slate (bl0160goq stopped before it submitted anything) and to build on the new tops instead: the z684 member forks (no GLM stage, ceiling ~0.684) are dropped; build_g692.py gains a GSQ knob (0.03 default, existing builds unchanged): ntl-g693-sib (GSQ 0.12 + re-ranker, ac386aba), -negsib (0e3187d4), -g0-sib (GSQ off: the 27B two-T4 pass is skipped by ensemble.py's `if gsq_share > 0`, its time goes to the GLM stage; 99cd8ad7), -g0 (fd47e1f8). Slate for 00:00:30 UTC 11-14: g693-sib, g693-negsib, g693-g0-sib, g693-g0, g692-sib. Bar to publish: > 0.693.

### 2026-11-14 00:43 UTC: exp050, refitting the GLM likelihood head (started)

- New public top **0.694** (lightningv08, V42; the bar for sharing is now > 0.694). Diffed against estopadilla's 0.689 V4,
  it is the same pipeline with: the V1 stage inlined and given a fixed allocation (top texts by P(glm-5.3) +
  P(glm-5.3-flash) up to 130k token rows, at most 20%, no deadline), GSQ 0.06 and Sinkhorn target mix 0.35. V39 to V42 step
  GSQ 0.02, 0.12, 0.06 and then target mix 0.35, so these are knob sweeps by submission. Which version scored 0.694 is
  unknown (the browser extension is not connected). The **likelihood head (ll_model.json) is byte-for-byte estopadilla's**
  in every 0.689 to 0.694 notebook: the stage is shared, and nobody has refit it.
- exp050: kernels ntl-glmll-flash / ntl-glmll-glm53 (kaggle/glmll/build_glmll.py) run estopadilla's own run_pipeline.py
  (the 0.689's V1 payload, unchanged, in kaggle/glmll/v1src) on all 2,699 train texts, cut at 512 tokens (430,704 rows,
  longest 394 tokens, so this is the full text). Free GPU quota, about 1.7 h and 2.9 h. experiments/exp050_glm_ll_head.py:
  1. rebuild his 160-token features and check that his recipe reproduces his scaler and coefficients;
  2. out of fold (prompt folds), blend into a stand-in stack the way v1_stage.py does (exp015 core + Sinkhorn, tempered to
     his entropy_ref), sweeping C, W, cover and cut (160/256/320/512).
- kaggle/nlm/build_lv694.py: forks of the 0.694 V42 with a refit head (outputs/exp050_glm_ll_head/heads/<name>.json)
  and the sib/neg knobs, for the 11-15 slate.

### 2026-11-14 03:56 UTC: exp050 results (head refit, stage error analysis)

- Both GLM kernels finished (flash 5,749 s, glm53 11,121 s). Our 160-token features reproduce his train features: the
  24 flash columns match his stored scaler within 0.0002 sd, the refit with his recipe gives coefficient correlation
  0.994. exp050 now uses our own transcription of features.py (kaggle/glmll/extra_features.py; the downloaded file is
  never run locally).
- Out of fold on the stand-in stack (0.6465): **his recipe +0.027** (cover 0.20). Refits vs his recipe (paired prompt
  bootstrap, cover 0.15/0.20/0.25): every C at W 1 is within +-0.001; **W 1.25 at C 0.05 +0.0018/+0.0025/+0.0033**
  (lower bound ~0 at 0.20); higher W helps at every C (W 0.75 always loses); focus weighting, cut 512 and lp bins add
  nothing; per-token flash - glm53 contrasts (pd_std, quantiles, rank wins; needs a stage change) at W 1.5
  +0.0021/+0.0043/+0.0043 (intervals cross 0).
- The stage is saturated in cover: 88% of the GLM rows lie in the top 20% by GLM mass, cover 0.30 adds +0.001. It fixes
  GLM recall (glm-5.3 0.29 -> 0.55, flash 0.40 -> 0.58); the GLM-5.3 / Flash swap is small afterwards (6-7 rows each
  way). **The remaining errors are GLM <-> Claude** (~50 of 300 GLM rows go to claude-fable-5 / opus-5 / sonnet-5, ~30
  false GLM calls are Claude or kimi-k3): Claude text is likely under GLM too.
- So the next signal is a neutral reference likelihood (Binoculars-style ratio): kernel ntl-refll
  (kaggle/glmll/build_refll.py) scores train under Qwen3-4B-Base and Qwen3-8B-Base (attached to the 0.694 offline);
  exp050 `ref` mode tests them next to his 54 columns. build_lv694.py heads may now declare extra evidence (pair
  contrasts, a reference model); the stage computes it with extra_features.py and falls back to his head on any
  failure; a local simulation of that path rebuilds the offline columns exactly (max gap 7e-15). The commit never runs
  the stage, so kaggle/glmll/build_stagecheck.py runs a variant's stage end to end on 120 train rows on Kaggle.

### 2026-11-14 04:06 UTC: exp050, reference model and boosted trees

- ntl-refll: Qwen3-4B-Base on all train texts (221 s, no non-finite values); the 8B pass ran out of GPU memory after
  the 4B (not rerun). exp050 `ref`: the 4B's 24 features next to his 54 raise the head alone from 0.19 to 0.24, but
  in the blend they add no more than the other refits (best +0.0036, intervals cross 0): the stand-in stack already
  holds what a Qwen likelihood adds. Dropped.
- exp050 `gbm` (outputs/exp050_glm_ll_head/gbm.log): boosted trees (HistGradientBoosting, depth 2, lr 0.1, 150 rounds,
  L2 1) on his 54 columns + the 12 per-token pair contrasts, probability-averaged 50/50 with his recipe: **vs his recipe
  +0.0037 / +0.0063 [+0.0019, +0.0108] / +0.0062 [+0.0015, +0.0111]** at cover 0.15 / 0.20 / 0.25 (W 1); trees on his
  54 alone +0.0019 / +0.0040 / +0.0032; with the 4B too +0.0026 / +0.0047 / +0.0040. Robust across depth 2-4 and
  learning rates (+0.003 to +0.007, scratchpad sweep); the best of ~80 configurations tried, so expect less.
- Head gbmpair (0.68 MB JSON, trees exported by extra_features.gbm_export, evaluated by gbm_logp: equal to sklearn
  within 5e-7) -> **ntl-lv694-gbm** (member_logp patched to average in the trees; falls back to his head on any
  failure). Local simulation: identical arithmetic; 2 of 2,699 train rows flip only because the features CSV
  round-trip moves values by 7e-15 at train split points (none off them). Stage checks on Kaggle (120 train rows, end
  to end): ntl-stagecheck (pair head), ntl-stagecheck-gbm.

### 2026-11-14 04:39 UTC: stage check (ntl-stagecheck, pair head) and test-time feature noise

- ntl-stagecheck ran ntl-lv694-pair's stage end to end on 120 train rows (flash 767 s, glm53 1,285 s): extra_done
  with the pair block, then his sanity guard stopped it (38.3% changed > 25%), as it must here: the check scores only
  the 120 most GLM-like rows (the real guard counts all test rows; every head changes 6-9% of all rows on the stand-in
  at cover 0.20-0.30). From the run's own features CSVs and npz, our code reproduces the report exactly (changed
  0.3833, member agreement 0.4167, T' 4.8116), so the patched stage computes what exp050 computes.
- But the test-style GLM scores differ from our train run's on the same texts: per-token |log p| gap median 0.013
  (flash) / 0.096 (glm53), up to 5.6 / 20.8 nats; glm53 z_mean up to 13 sd on a row (both runs f32 state; GLM-5.3 and
  Flash are mixture-of-experts, so batch-dependent numerics can flip expert routing). 110 of 120 blend predictions
  match the train-run expectation. The same noise sits between estopadilla's train run and every test run.
- Robustness on those 120 hard rows (stack alone 59 right), out-of-fold heads fed train-run vs test-run features:
  his recipe 87 / 87, w125 91 / 88, pair150 91 / 92, gbm 90 / 88. The noise hits every head alike; no refit is fragile.
- 2026-11-14 04:42 UTC: ntl-stagecheck-gbm (gbm head, stage end to end): the same pass, then the guard (32.5% of 120 = the 39
  changes built offline). From its features, our code reproduces the report exactly (changed 0.325, member agreement,
  T') with the tree mix; 114 of 120 rows match the train-run expectation. The two Kaggle runs of the same 120 texts are
  bit-for-bit identical, so the GLM noise is deterministic per batch composition, not random.
- ntl-lv694-w125 v1 failed cell 8's input check: V42 names ten datasets by the flat path /kaggle/input/<slug>, and an
  API-pushed kernel mounts every input at /kaggle/input/datasets/<owner>/<slug>. build_lv694.py now maps those literals
  (cells 8 and 18 only; the stage cells have none, so both stage checks still apply). Pushed: ntl-lv694-w125 v2,
  ntl-lv694-gbm v1.
- 2026-11-14 04:57 UTC: commits COMPLETE (missing [], 25 segments verified, patched stage imported): ntl-lv694-w125 v2,
  -gbm v1, -pair v1, -gbm-sib v1, -gbm-neg v1 (-gbm-negsib built, not committed). 11-15 slate armed for 00:00:30 UTC
  (kaggle/tools/midnight_submit_lv694.sh, a copy of midnight_submit_versions.sh with their messages; the original is
  still polling 11-14's scores): gbm, gbm-sib, pair, w125, gbm-neg. Re-armed if 11-14's sib / neg results say otherwise.

### 2026-11-14 08:23 UTC: LB of the 0.692 forks (11-14) and the new public copies of the 0.694

- 11-14 public LB (build_g692.py, mathleteutd's 0.692 base, time-boxed GLM stage): g693-sib (GSQ 0.12 + sibling
  re-rank) 0.691, g693-negsib 0.685, **g693-g0-sib (GSQ off + re-rank) 0.693**, g693-g0 (GSQ off) 0.685, g692-sib
  (GSQ 0.03 + re-rank) 0.690. Nothing above the 0.694. The 0.683's typographic rules cost 0.006 (negsib vs sib), so
  ntl-lv694-gbm-neg leaves the 11-15 slate. The re-rank is +0.008 at GSQ off but -0.002 at 0.03 / 0.12 against the public
  unre-ranked runs. On this line identical code scores 0.689 / 0.693 / 0.694, because the stage covers what fits
  before 8.7 h, so single differences under ~0.005 are noise.
- New public notebooks between the 0.694 and the 0.693 (score-sorted Code tab, API order; scores hidden). None adds a
  method; they only change the GSQ share:
  - heliosli/name-that-llm-lv683-a15 v22: lightningv08's V40 (0.694) with GSQ 0.12 -> 0.03.
  - dhananjayk2609/...-style-fingerprints-llm-ensemble v10: estopadilla's 0.689 with GSQ off, so its GLM stage gets
    more of the 8.7 h budget. It cites Areeb Ali's tests on the 0.684 code: GSQ 3% / 6% / 12% scored 0.684 / 0.682 / 0.681.
  - lightningv08 V47: GSQ 0.12 and Sinkhorn target mix 0.50 (V42: 0.06 / 0.35).
  V42's stage covers a fixed set (130k token rows, at most 20%) with no deadline, so on our forks GSQ changes only the
  stack blend.
- build_lv694.py gains a GSQ knob (assert in ensemble.py + the last config cell; 0 takes the pipeline's own
  gsq_share == 0 branch). New variants: ntl-lv694-gbm-g3 (GSQ 0.03), -gbm-g0, -gbm-g0sib (GSQ off + re-rank), all
  with the gbm head. The six earlier variants rebuild byte for byte.

### 2026-11-14 08:29 UTC: 11-15 slate re-armed; exp051 (head trained at the stage's 160-token cut)

- ntl-lv694-gbm-g3 v1 and -gbm-g0sib v1 committed (missing [], same outputs as the checked -gbm-sib commit). The 11-15
  slate is re-armed (kaggle/tools/midnight_submit_lv694.sh, 00:00:30 UTC): gbm, gbm-g0sib, gbm-g3, gbm-sib, pair. w125
  and gbm-neg are dropped (the typographic rules lost 0.006 on 11-14).
- Train/test mismatch in every public GLM head: the train runs (estopadilla's and our ntl-glmll-*) score whole texts
  (cut 512, so decodes of 8 texts are up to 8 x 400 rows). The stage cuts at 160 (decodes mostly 8 x 173 rows). On the
  120 stage-check texts, GLM-5.3's stage scores differ from our train run by a median 0.096 nats per token, with only 1%
  of tokens identical; feature |gap|/sd has a median of 0.08 and a max of 13. Flash differs by 0.013. If the gap comes
  from decode shape, a train run cut at 160 matches the test. ntl-glmll160-{flash,glm53} (build_glmll.py 160) are
  running. experiments/exp051_glm_cut160.py:
  - drift: stage run vs the 512- and 160-cut train runs on the 120 texts;
  - oof: heads trained on 512 / 160 / both cuts, each scored on 160-cut features against the public setting (trained
    at 512, tested at 160);
  - export: heads for build_lv694.py.

### 2026-11-14 21:46 UTC: exp051 results (GLM-5.3 test noise = decode neighbours), feiyu26's graft forked

- exp051 (ntl-glmll160-{flash,glm53} done): the 160-cut train run equals the 512-cut one on most rows (feature
  |gap|/sd median 0.0000, p99 0.58). Against the stage run on the 120 check texts, Flash moves from 0.013 to 0.005 nats
  per token (median), but GLM-5.3 stays at 0.096. Heads trained on 160-cut features do not beat the 512-cut ones when
  scored on 160-cut features (cover 0.20, vs the public setting): lr 160 +0.0014 [-0.0019,+0.0045]; gbm 512 +0.0063
  [+0.0022,+0.0108], gbm 160 +0.0040, gbm both +0.0062. Hypothesis rejected.
- What moves GLM-5.3's scores is which 7 texts share a text's decode: run_pipeline decodes rows in input order (no
  --pack), and the stage decodes the selected test rows in test order. ntl-glmll160s1-glm53 (build_glmll.py 160 1,
  train rows shuffled with seed 1) differs from the unshuffled 160-cut run by a median 0.104 nats per token (2% of
  tokens identical), the same size as the stage gap. Flash barely moves.
- Robustness to that noise (scratchpad crossview.py, OOF, cover 0.20, scored on the shuffled view): gbm trained at 512
  gives +0.0315 vs the stack, the same as on the unshuffled view, and +0.0060 [+0.0019,+0.0104] over the public head.
  Training on all three views (512 + 160 + shuffled) gives only +0.0040, and lr on all three +0.0011. On the 120 real
  stage-check texts the noise flips ~9% of blend decisions with no change in accuracy (his 0.783 / 0.783, gbm 0.767 /
  0.767, train vs stage features). Conclusion: the gbmpair head in the slate is robust to the test noise and stays.
- Stage selection rules at the same budget (OOF): ranking by the stack's GLM mass is already best. Adding Claude mass
  costs -0.02; uncertainty-weighted rules are within +-0.0015. Cover 0.25 adds nothing for the gbm head (+0.0315 at both
  0.20 and 0.25), so the fixed 130k-row budget stays and the 9 h limit is not risked.
- New top of the score-sorted Code tab (14:00 UTC; scores hidden, listed above lightningv08's 0.694):
  feiyu26/ntl-0684-v1-graft = the public 0.684 stack (Atlas V9 + Qwen3-Embedding multidepth, GSQ 3%, native 0.40,
  comp_w 0.15) followed by estopadilla's time-boxed V1 stage (8.8 h deadline, at most 30%) as a base64 tar.gz payload
  byte-identical to his 0.689 files (kaggle/glmll/v1src). Second: lbjyang/ntl-693-sanpier-glm-likelihood, a rerun of
  sanpier's copy of the 0.689.
- kaggle/nlm/build_graft.py: forks of the graft. It rewrites the payload (his ll_model.json -> our head, build_lv694.py's
  v1_stage.py patches whose four anchors occur once in his file, + extra_features.py), re-embeds it and updates its
  sha256 assert. Only the setup cell changes; the patched stage differs from ntl-lv694-gbm's only in his time-boxed
  selection. ntl-graft-gbm v1 committed 21:52 UTC (FAST_COMMIT preview; V1 checks OK: payload sha, binary, 25 segments, GPU smoke test). The 11-15 slate is re-armed: graft-gbm, gbm, gbm-g0sib, gbm-g3,
  gbm-sib (pair dropped).

### 2026-11-14 23:25 UTC: goal "experiments for passing 0.7" (18 h before any submission), first checks

- User's goal (23:00 UTC): stop everything, experiment at least 18 h, then submit one notebook at a time and only
  when confident, no sharing. The 11-15 midnight slate (b3fkt8y78) was stopped at 23:02 UTC before it submitted
  anything. Earliest submission: 2026-11-15 17:01 UTC.
- The bar: the public leaderboard CSV (23:13 UTC) gives feiyu26's team (gugugaga) 0.696 at 05:05 UTC 11-14, i.e. the
  graft's run, and lbjyang 0.696 (prvsiyan's page: his rerun of sanpier's 0.693 code). Identical V1-stage code has
  now scored 0.689 / 0.693 / 0.694 / 0.696: about +-0.003 of run-to-run noise (cover and decode neighbours).
  The top of the board is 0.771; jamesliebel (the GLM-5.3 segment mirrors) is 2nd at 0.765, and ggayoayogg's team
  (who uploaded Kimi-K3 UD-Q2_K_XL, 19 x ~49 GB = 840 GB, 2.78T MoE) is 26th at 0.736.
- Kimi-K3 likelihood: out of reach this week (840 GB of weights read per pass, a new KDA + MLA architecture with no
  public segment runner, ~5 h of GPU for train features, 7.8 h of GPU quota left until 11-21).
- Out of fold on exp050's stand-in after the GLM stage (gbm head, cover 0.20; scratchpad p70/):
  - Peng Yipeng's within-family style residual (his 0.687, our transcription, strength 0.10, width 0.65): -0.0004
    on the stack, -0.0015 after the stage; stronger mixes lose up to -0.011. His own header says the check failed;
    his +0.003 on the board is noise. Dropped.
  - Qwen3-4B-Base reference likelihood (ntl-refll) outside the GLM rows, alone or with the GLM columns, LR or trees,
    by qwen / GPT+Kimi+Qwen / uncertainty mass at covers 0.2-1.0: every result within -0.004..+0.005, all intervals
    across 0. A neutral likelihood adds nothing anywhere.
  - Entropy-banded sampling-signature features (lp + H, rank-1 rate per entropy band, cross-model gaps at GLM-5.3's
    high-entropy positions) in the trees: -0.0044 [-0.0081, -0.0011] clean view, -0.0034 shuffled view. Dropped.
  - Errors left after the stage: gemini-3.7 <-> 3.8-flash (46 rows each way), GPT-5.6 variants, kimi-k3 (recall
    0.47; every member 0.30-0.51, true class outside the top 2 on ~40% of kimi rows), GLM <-> Claude.
- Running: ntl-q38ll (kaggle/glmll/build_q38ll.py: every train passage under the open Qwen3.8-27B chat model, NF4 from
  lightningv08's assets, no-think assistant turn; a sibling likelihood for qwen3.8-max, evaluated by
  experiments/exp052_qwen_sibling_ll.py) and ntl-stagecheck-graft (kaggle/glmll/build_stagecheck_graft.py: ntl-graft-gbm's
  own V1 cells end to end on the 120 most GLM-like train rows; build_stagecheck.py now shares offline_expected(),
  ntl-stagecheck-gbm rebuilds byte-identical).
- 2026-11-15 00:00 UTC: ntl-stagecheck-graft COMPLETE: ntl-graft-gbm's own V1 cells (payload sha, binary, 25 segments,
  GPU smoke test) and its patched v1_stage.py on the 120 rows: status applied, blocks flash + glm53 + pair, changed
  0.325, **0.950 agreement with exp050's offline predictions** (114 / 120; the rest is decode-neighbour noise). The
  graft's own commit log (feiyu26, 11-14 04:57) resolves every model / adapter path as ours and reads the same open
  pool (v17, 226,191 rows), so ntl-graft-gbm differs from the 0.696 run only in the head. Stage timings: Flash 519 s
  (est. 524), GLM-5.3 1,123 s (est. 933) for 18,794 rows; with the 160-cut train runs (362,706 rows) that gives
  Flash ~260 s + 0.0136 s / row and GLM-5.3 ~690 s + 0.022 s / row (estopadilla's own constants: 870 + 0.0141,
  1,140 + 0.0231). The graft's 100 + 0.0225 / 100 + 0.0442 overestimate by ~40% at test scale (130k rows): it covers
  ~19% where ~30% would fit, and never overruns. Kept as is (the scored setting).
- Out of fold, more stage rows chosen by kimi / Claude / uncertainty mass beyond the GLM 20%: all within +0.002
  (intervals across 0); tree class-weighting and depth / rate variants: +-0.001. Blend W / cover for gbmpair: W 1 at
  cover 0.20-0.30 is the optimum on both views; cover 0.15 costs -0.003.
- 2026-11-15 00:20 UTC: exp052 (ntl-q38ll COMPLETE: 2,699 texts, 327,567 tokens, 3,015 s on two T4s, no non-finite
  rows; outputs/exp052_qwen_sibling_ll). The open Qwen3.8-27B is no sibling of qwen3.8-max in likelihood: qwen3.8-max
  passages are less likely under it than Claude passages (mean lp -2.59 vs -2.12..-2.51; AUC qwen vs rest from lp_mean
  0.469, from lp_mean - Qwen3-4B 0.634, - Flash 0.600). Heads on its features alone: qwen recall 0.09-0.29. In the blend
  after the GLM stage (qwen or GPT+Kimi+Qwen mass, covers 0.1-0.4, W 0.5-1.5, 144 settings) the best is +0.0037
  [+0.0004, +0.0070] with qwen recall 0.767 -> 0.773: selection noise. Dropped (it would cost ~25 min of the 9 h).
- 2026-11-15 02:10 UTC: exp053 (experiments/exp053_glm_head_pool.py; ntl-glmllpool-flash / -glm53 COMPLETE: 2,000 open-pool
  v17 rows, 250 for each of the 8 stage labels, one per prompt, no proxy route after the pool's ruling, drawn by
  match_weight; outputs/exp053_glm_head_pool). Out of fold on the official rows with the pool rows in every training
  fold (label totals kept equal), cover 0.20, vs gbmpair: trees only alpha 0.5 / 1: -0.0037 / -0.0030 (clean view),
  -0.0027 / -0.0033 (shuffled); trees + LR: -0.0023 / -0.0026 and -0.0015 / -0.0008. Without kimi rows -0.0027;
  GLM rows only +0.0010 [-0.0022, +0.0044] at alpha 0.5; in-fold adversarial importance weights -0.0012 / -0.0016.
  Pool passages are told from official ones at AUC 0.64 on these features: the GLM labels match (glm-5.3 lp_mean
  -2.31 vs -2.33) but the Flash - GLM-5.3 contrast moves for Claude (opus-5 d:lp_mean 0.05 vs 0.16) and pool kimi-k3
  is far off (lp_mean -2.67 vs -3.02; the pool's own fidelity ratio for kimi is 0.46). The official-row learning curve
  does not extend to pool rows. Dropped; gbmpair stays the head.
- 2026-11-15 02:25 UTC: build_graft.py `cost` knob: ntl-graft-gbm-cost = ntl-graft-gbm with V1_COST = Flash 400 s +
  0.0165 s / row, GLM-5.3 900 s + 0.0265 s / row (~20% above the fit to three measured runs; ntl-graft-gbm rebuilds
  byte-identical). Simulated on 4,000 train-like texts (v1_stage's own row estimate and margins, Flash and GLM-5.3
  times from the fit, machines 1.0 / 1.11 / 1.3x slower): stage windows of 7,560 / 9,360 / 10,800 s give the graft's
  constants 17.8% / 22.2% / 25.8% cover, the refit 22.9% / 29.9% / 30.0% (the cap); no overrun in any case (tightest:
  1.3x machine, 9,360 s, 5,602 s needed of 5,956). By the gbmpair cover curve (shuffled view) that is worth ~+0.001
  on a slow-stack run and ~0 otherwise: a robustness change, kept for a second submission. v1 pushed for its commit.
- 2026-11-15 02:45 UTC: bagged trees in gbmpair (logit-averaged, prompt bootstrap K 5 / 10, or 80% of prompts K 5),
  vs the single tree model, cover 0.20: clean view +0.0007 / +0.0018 / +0.0019 (intervals across 0), shuffled
  (test-like) view +0.0003 / +0.0003 / -0.0001. No gain under test noise; gbmpair unchanged.
- 2026-11-15 02:47 UTC: submission #1 armed (kaggle/tools/midnight_submit_lv694.sh "2026-11-15 17:01:30"
  ntl-graft-gbm:1, the end of the 18 h experiment window): ntl-graft-gbm v1 = the 0.696 graft with only the GLM head
  replaced by gbmpair (OOF +0.0060 [+0.0019, +0.0104] over the public head on the test-like view; stage verified end
  to end on Kaggle; same inputs as the 0.696 run).
- 2026-11-15 02:52 UTC: ntl-graft-gbm-cost v1 committed (FAST_COMMIT preview: svc pool rows 226,191, V1 checks OK:
  payload sha, binary, 25 segments, GPU smoke test). Candidate for the second submission, to go in while #1 scores.
- 2026-11-15 03:00 UTC: leaderboard CSV (02:05 UTC): areebbb's team 0.696 (their path-fixed copy of the graft, 15:39
  UTC 11-14; now first in the score-sorted Code tab as areebbb/0-696-this-actually-works), feiyu26 0.696, lbjyang
  0.696, lightningv08 0.694, ours 0.693. The graft's code has scored 0.696 twice: the bar is 0.696.

### 2026-11-15 04:07 UTC: Code-tab change (ozertuu/0-689-dual-svc-residual-refinement-apex)

- A new entry heads the score-sorted Code tab.
  - Its 21 code cells are byte-identical to feiyu26/ntl-0684-v1-graft; only the markdown differs.
  - ozertuu's team best on the leaderboard CSV (04:06 UTC) is 0.696, so the bar stays at 0.696.
- Nothing to learn from it. Submission #1 (ntl-graft-gbm v1, 17:01:30 UTC) and #2 (ntl-graft-gbm-cost v1) are unchanged.

### 2026-11-15 08:31 UTC: what is left after the GLM stage (GLM-5.3 writes like claude-fable-5)

- The Mac hibernated at 1% battery from 07:11 to 08:21 UTC and resumed on AC. The armed job checks the wall clock
  every 30 s, so submission #1 is still due at 17:01:30 UTC.
- Errors after the stage, out of fold (exp050 stand-in, gbmpair head, cover 0.20; scratchpad p71/):
  - 865 errors: 524 within a provider family, 341 across families.
  - Gains if every cross-family error of a family were fixed: GLM +0.042, kimi +0.030, Claude +0.023, GPT +0.018,
    qwen +0.013.
  - The GLM errors are mostly claude-fable-5: 44 of the 89 wrong GLM rows inside the cover go to fable, and 27 of the
    64 false GLM calls are fable passages. 35 wrong GLM rows lie outside the cover.
  - On covered rows, the head alone and the stack tell GLM from the rest equally well (AUC 0.739 / 0.741).
- Head opinion among the 16 non-GLM classes flattened (total mass kept, spread evenly or by family): -0.005 at W 1;
  higher W only gets back to about 0. The head's non-GLM ranking carries information. Dropped.
- GLM-family vs claude-fable-5 text specialist (char 2-5 + word 1-2 TF-IDF, logistic):
  - Training sets: 12,000 open-pool v17 rows, official rows of the other folds, or both.
  - **AUC 0.55-0.57 on official rows**: by n-grams GLM-5.3 / Flash text is nearly indistinguishable from claude-fable-5.
  - Re-ranking GLM-vs-fable top-two rows with it, on the stand-in and on a pool-aware stand-in (core + exp030's
    open-pool SVC at weight 12, stack 0.6505, stage 0.6839): best +0.001, larger weights -0.005 to -0.010.
  - The stage's own margin separates the same rows at AUC 0.82: only the likelihood signal works there. Dropped.
- Stage rows ranked by GLM mass + beta x fable mass: no gain beyond cover. GLM mass alone at cover 0.25 / 0.30 gives
  +0.0004 / +0.0011 (stand-in A) and +0.0015 / +0.0007 (pool-aware B), intervals across 0, the same small edge #2
  (ntl-graft-gbm-cost) is meant to take.
- The stage already scores in GLM's assistant turn (`[gMASK]<sop><|user|><|assistant|><think></think>`).
- A Kimi likelihood (kimi recall 0.47, all errors cross-family) needs a new segment runner (ntl-segrun is GLM-specific)
  and the 840 GB weights: a multi-day project for the next GPU quota (11-21), not this window.

### 2026-11-15 08:36 UTC: ntl-graft-gbm-cost dropped (stage fallback risk); lbjyang's "700" notebook

- GLM-5.3 pass times of our eight runs fit 690 s + 0.0228 s/row within 3-15%:
  - 160-cut train run: 8,978 s for 362,706 rows; the same rows shuffled: 9,259 s.
  - Pool rows: 6,879 s for 271,872 rows.
  - 512-cut train run: 11,121 s for 430,704 rows.
  - 120-text stage checks: 1,123 / 1,285 s.
- The graft's config cell records feiyu26's own scale run: Flash 979 s, GLM-5.3 1,926 s for 47,098 rows. That is 1.09x
  our model, and an over-optimistic estimate there "lost the whole run to its budget".
- scratchpad p71/stagesim.py simulates v1_stage.py on 4,000 train-like texts: selection, Flash budget, post-Flash GLM-5.3
  re-check, and exit-3 fallback to the stack. Stage windows 6,000-10,800 s, machines 1.0-1.6x our speed:
  - **graft constants**: never fall back; cover 12.9 / 16.5 / 20.7 / 24.0%.
  - **committed cost (GLM 900 + 0.0265)**: 15.7-30.0%, but at 1.45x (1.33x feiyu26's machine) 18-20 of 20 runs
    fall back to the stack (about 0.684).
  - GLM 0.031 / 0.034 s/row: safe to 1.45x / 1.6x, cover +1.3 / +0.4 points at the short window, +4 points at the long
    ones, where cover past 20% is worth about 0 out of fold.
  - So the knob is worth about 0 in expectation, and the committed version risks the whole stage. **#2 =
    ntl-graft-gbm-cost is dropped** (never submitted). The earlier "no overrun up to 1.3x" was right but left too little margin.
- lbjyang/ntl-700-v3-share40-cover20-instrumented (08:22 UTC): lightningv08's V42 line with GSQ 0.12 / native 36% /
  cover 20%. lbjyang's best on the leaderboard CSV (08:32 UTC) is still 0.696, so "700" is a target. The public bar
  stays at 0.696 (feiyu26, areebbb, ozertuu, lbjyang).
- Public Kimi-K3 groundwork: ggayoayogg/kimik3-ud-q2kxl-1..6 (~840 GB, public) and tamerlanomralinov/ntl-kimi-toy-gguf
  (2-layer synthetic Kimi-K3 GGUFs, 11-14), i.e. someone is building a segment runner for it.
- Plan: #1 (ntl-graft-gbm v1) goes in at 17:01:30 UTC as armed. No second notebook goes in until an experiment earns
  confidence.

### 2026-11-15 10:13 UTC: Code-tab change (ozertuu/residual-sibling-gating-apex-better)

- It is areebbb's path-fixed copy of the graft. The only changes:
  - RUN_LIMIT_S drops from 7.5 h to 7.0 h, so the stage gets about 1.8 h.
  - V1_COST uses estopadilla's constants (Flash 1,350 + 0.0113 s/row, GLM-5.3 1,820 + 0.0199 s/row).
- By p71/stagesim.py's time model, those constants leave the GLM-5.3 pass 18-29% headroom: the same fallback risk
  that dropped our cost variant.
- Leaderboard CSV (10:12 UTC): ozertuu 0.696 (submitted 02:47), heliosli 0.696, feiyu26 / areebbb / lbjyang 0.696,
  lightningv08 0.694, ours 0.693. Nobody in this lineage is above 0.696, so the bar is unchanged.

### 2026-11-15 11:03 UTC: self-training the GLM head on the stage's own test rows (scratchpad p71/selftrain*.py)

- Idea: the stage scores ~800-1,200 test rows (a third of train's size) with test-like decode noise. Refit the head with
  the confident blended predictions as extra labels, then re-predict.
- OOF simulation:
  - gbmpair fitted on a train part (clean 512-cut features); the test part uses the shuffled 160-cut GLM-5.3 view.
  - The stage covers the top 20% of the test by stand-in GLM mass, then blends.
  - S2 (train 2 prompt folds, test 3) puts pseudo rows at ~7% of train, as on the real test; S3 is train 3 / test 2.
- First 5 splits (S2): +0.002 to +0.003. Repeated over 25 splits (5 random prompt-fold seeds):
  - **S2: best +0.0015 +- 0.0004** (trees + LR, tau 0.5, 18/25 splits positive); trees only +0.0004..+0.0011.
  - **S3: +0.0003..+0.0012.**
  - Controls: true labels on the same rows give only **+0.0018** (the ceiling); random labels -0.0037.
  - Blended predictions with confidence above 0.5 are 80% right, but only ~23% of covered rows reach it.
- Expected about +0.001 for a stage patch that refits sklearn models at test time: not worth the risk. Dropped.

### 2026-11-15 11:05 UTC: Kimi-K3 likelihood stage, feasibility (no GPU used)

- Sizes:
  - GLM-5.3 IQ3_XXS: 19 segments x ~14.6 GB, about 275 GB (pass about 690 s + 0.0228 s/row).
  - Flash: 6 x ~22 GB, about 125 GB.
  - Kimi-K3 UD-Q2_K_XL (ggayoayogg, public): 19 files x ~49 GB, about 840 GB, split by size, not by layer.
- At about 3x GLM-5.3, a Kimi pass over the top 10% of test rows by kimi mass is about 1.6 h; train features about
  7.5 h of GPU. The graft's 9 h is already full.
- ntl-segrun = llama.cpp b12247 + estopadilla's patch (source embedded in estopadilla/ntl-glm-likelihood-train; built
  in-kernel with internet in ~25 min). It is validated only for the glm5-next / glm-dsa archs. A Kimi stage needs:
  - Kimi-K3 arch support in llama.cpp;
  - the segment patch ported to KDA + MLA;
  - layer segments of 840 GB (or a runner that slices layers from the original files: tamerlanomralinov's toy
    slice0 / slice1 / whole GGUFs look like exactly that, in progress).
- **Single-model likelihood is weak (scratchpad p71/single_model.py, OOF, cover 0.20)**:
  - GLM-5.3 columns alone +0.0078 over the stack, Flash alone +0.0089 (head-alone GLM recall 0.25 / 0.28).
  - All 66 columns with the Flash-vs-GLM-5.3 contrasts: +0.0337 (recall 0.59).
  - The stage's gain comes from the sibling contrast. Kimi-K3 has no open sibling, so a Kimi stage would likely add
    about +0.003 to +0.008.
  - Not worth days of C++ and ~1.6 h of the budget unless a public runner appears (watch tamerlanomralinov).

### 2026-11-15 12:23 UTC: #1 submitted early; publish page ready (conditional share)

- At the user's request #1 (ntl-graft-gbm v1) was submitted at 12:16 UTC instead of 17:01 (sub 58383840, INDEX #108).
- The user allowed a share **only if it beats the highest public Code score** (0.696 now: the graft and its copies).
- kaggle/nlm/publish_graft.py builds the page from the scored notebook (pulled v1; its code cells match the build byte
  for byte): our header (what changed, why, OOF evidence, LB A/B, credits, Llama notice), a markdown cell before the
  V1 stage cells, the 0.684's header dropped. kirilltym's paired-4404 dataset is attached to the graft but never read
  (no cell names its files; no glob matches them), so the page leaves it out. Title: "<score> | GLM-5.3 Likelihood +
  Boosted-Tree Head". Every other input is public (visibility_of.py). quick_save.py --dry-run passes.
- 13:13 UTC Code-tab change: ozertuu/0-689-dual-svc-residual-refinement-apex left the top 5, and
  ozertuu/residual-sibling-gating-apex-better has a new version (12:57). The new version differs from the 11-15
  morning copy only by a markdown changelog. It mentions a "margin gating refinement", but no code cell changed; the
  model list is only reordered. LB CSV 13:13: every top Code-tab author is still at 0.696, so the share bar is 0.696.
- 14:25 UTC: the watcher's "change" was a false alarm. top_kernels.py printed a token-refresh notice, and the
  watcher now reads only kernel lines. ozertuu's notebook has another version (13:51, "v10"): again only a changelog
  line, no code change. The bar is still 0.696.

### 2026-11-15 15:32 UTC: new public top 0.701 (lumibee/ntl-kiro-v44-apex-grandmaster); OOF check; fork with our head

- Code tab 15:26 UTC: lumibee (team UJS, LB CSV 0.701, last submission 08:00, kernel run 07:53) is above the 0.696s.
  **The share bar is now 0.701.**
- Static diff against feiyu26's graft:
  - path sorting for both mount layouts plus an input-check cell (asserts that all 35 inputs are mounted, kirilltym's
    unread dataset included);
  - RUN_LIMIT 7.5 -> 7.0 h and estopadilla's V1_COST (= areebbb's / ozertuu's 0.696 copies);
  - a new post-stage cell (estopadilla's head unchanged, same payload sha b0bb99...):
    1. a per-family style logistic regression (pngy_residual.py: punctuation / function-word / shape counts, C 0.03,
       balanced) refines the **stack's** final-logits.npz within the claude / gpt / gemini / glm families (gate
       (0.65 - top-1/top-2 margin) / 0.65 x 0.10);
    2. every row whose stage prediction is not glm-5.3 / glm-5.3-flash is replaced by argmax(refined stack). This
       undoes the stage's moves out of GLM and keeps its moves into GLM;
    3. typographic invariants re-picked from softmax(refined): spaced em dash only for opus-4-6 / opus-5 / glm*; no
       curly apostrophe for claude* / glm*; no em dash for gemini*.
- OOF (scratchpad p72/lumipost.py, our transcription, stand-in stack + stage, 5 prompt folds; paired bootstrap vs
  the stage with his head):

  | | shuffled view, cover 0.20 | clean view, cover 0.30 |
  |---|---|---|
  | his stage | 0.6720 | 0.6743 |
  | his + lumibee post | -0.0041 [-0.0093, +0.0004] | -0.0067 [-0.0122, -0.0015] |
  | gbm stage (#1) | +0.0060 [+0.0019, +0.0104] | +0.0062 [+0.0018, +0.0111] |
  | gbm + lumibee post | -0.0012 [-0.0078, +0.0056] | -0.0027 [-0.0096, +0.0044] |
  | gbm+post vs his+post | +0.0030 [-0.0007, +0.0067] | +0.0040 [+0.0004, +0.0082] |

  - Step 2 ("undo") is the cost: his stage moves ~40 rows out of GLM, 63% of them correctly.
  - The sibling refine alone: stack 0.6465 -> 0.6461. The typography rules: -0.0004.
  - So OOF says the post-processing hurts, yet it scored +0.005 on the public board (0.696 -> 0.701). The OOF
    proxies for post-processing have misled before (11-11 sibling re-rank OOF -0.0007, LB +0.005).
  - Our head still adds +0.003 to +0.004 under the post-processing.
- Built **ntl-kiro-gbm** (build_graft.py, new upstream "kiro44", sha 652ed3ef): lumibee's notebook with the gbmpair
  payload. The only code change is the payload and its sha assert; the payload is byte-identical to ntl-graft-gbm's
  (stage-checked on Kaggle). Pushed 15:30 UTC for its commit run (GPU quota 63.7k / 75.6k s before the push). The
  TPU job ntl-tpu-q14v16 (queued since 11-13) started on its own at 12:04 UTC on the free TPU quota.
- 16:01 UTC Code tab: evgendvorkin's "Deep Forensic EDA" (run 08:00, LB CSV team best 0.696) is now second. It is
  lumibee's base without the post-stage cell (same path sorting, RUN_LIMIT 7.0 h, estopadilla's V1_COST, plus EDA
  cells). So the same base scores 0.696 without the post-processing and 0.701 with it: a clean public-LB A/B
  (+0.005), against the OOF's -0.004.

### 2026-11-15 16:36 UTC: dhrubangtalukdar's group cap (public 0.698 without a GLM stage); OOF; ntl-kiro-gbm-gcap

- 16:32 UTC Code tab: dhrubangtalukdar/transformer-ensemble-gda-score-0-680 (run 08:20, LB CSV 0.698; the title's 0.680
  is stale) is second. Static diff against the graft:
  - the 0.684 stack with **no GLM stage** (V1 cells removed), comp_stack.py importing gauss.py (same code), and a
    provenance guard;
  - **group_cap_probs** in infer.py's decide_scores, before the Sinkhorn step: within each test prompt group of 2..18
    rows (Gte: Qwen-embedding clusters, cap 18, sim 0.70), a class whose summed probability exceeds 1 is shrunk and
    the rows are renormalised (25 iterations), mixed geometrically at strength 0.5.
  - 0.684 -> 0.698 on the public board from this alone.
- OOF (p72/gcap_oof.py, stand-in stack, shuffled view, cover 0.20). Every train prompt has all 18 models (149 x 18
  + 1 x 17), so true groups are an upper bound:

  | groups | stack | his stage | gbm stage | gbm stage + lumibee post |
  |---|---|---|---|---|
  | none | 0.6465 | 0.6720 | 0.6780 | 0.6709 |
  | true prompts | 0.7284 | 0.7536 | 0.7561 | 0.7517 |
  | 30% of rows ungrouped | 0.6694 | 0.6954 | 0.6995 | 0.6950 |

  The GLM stage's gain (+0.025) is unchanged on top of the cap, and gbm still beats his head (+0.004): the two add up.
  lumibee's post-processing stays at about -0.004 OOF.
- Built (build_graft.py extra "gcap", dhrubangtalukdar's infer.py byte for byte + `--group_cap 0.5` in the command):
  - **ntl-kiro-gbm-gcap** = lumibee's 0.701 + gbmpair + group cap; pushed 16:34 UTC.
  - ntl-graft-gbm-gcap = the graft + gbmpair + group cap (no post-stage cell); built, not pushed.
  - Expectation if the public steps add up: 0.684 + 0.014 (cap) + 0.012 (stage) + 0.005 (post) + ~0.002 (head) ≈ 0.71.
- 17:40 UTC: neither GPU commit has started: ntl-kiro-gbm is QUEUED since 15:30, -gcap since 16:34.
  - The session status API gives no reason. GPU quota: 63.7k / 75.6k s used, none reserved. Earlier commits ran with
    1.7-5.6 h left, so the quota is probably not the cause.
  - The only change since our last GPU runs: the TPU job ntl-tpu-q14v16 has been RUNNING since 12:04 (32,400 s
    reserved: 9 h).
  - The API exposes no session id to cancel it with, and the deadline is 2027-01-13, so there is no end-of-competition
    rush. Asked the user whether to stop the TPU job (it is pre-goal work from the deprioritised TPU-member track).
- 18:14 UTC: ntl-kiro-gbm's commit ran 18:04-18:13 (queued 2.5 h for a GPU while the TPU job kept running, so the TPU
  was not the cause): 35 inputs, missing []; V1 checks OK (binary sha256, 6 + 19 segments, GPU smoke test). Submitted
  as #109 (sub 58396254). ntl-kiro-gbm-gcap is still queued.
- 18:53 UTC: ntl-kiro-gbm-gcap's commit COMPLETE (35 inputs, V1 checks OK; the fast commit never runs infer.py, whose
  group cap is byte-identical to dhrubangtalukdar's scored infer.py). Submitted as #110 (sub 58397486).
- 19:05 UTC Code tab: sanpier/0-693-real-glm-5-3-glm-5-3-flash-likelihood (new version, run 13:52; LB CSV 0.697 from
  an 11:25 submission) is third. It is the estopadilla-0.689 line (5 code cells, the original V1 payload sha
  b0bb99...); no group cap and no post-stage cell. Bar unchanged at 0.701.
- 19:53 UTC: **#1 ntl-graft-gbm scored 0.697**, +0.001 over the graft's 0.696 and our best so far (was 0.693). The head's
  +0.006 OOF became ~+0.001 on the public board (we expected ~+0.002). The public top is 0.701 (lumibee), so the
  user's share condition is not met: not shared. #109 / #110 are still pending.
- 22:36 UTC: Code-tab watcher fired on a rank-5 reorder only (ozertuu's 0-689-dual-svc vs residual-sibling-gating). LB
  CSV: no Code-tab author moved (lumibee 0.701, dhrubangtalukdar 0.698, sanpier 0.697, rest 0.696); we are 0.697. Bar
  unchanged at 0.701; #109 / #110 still pending.

### 2026-11-16 01:26 UTC: #109 ntl-kiro-gbm = 0.701; group-cap strength sweep; ntl-kiro-gbm-gcap75

- **#109 ntl-kiro-gbm scored 0.701**, the same as lumibee's 0.701 (identical code apart from the V1 head). So the gbm
  head is worth +0.000 on this base (+0.001 on the graft, #108). The LB CSV now shows ~17 teams at exactly 0.701, all
  copies of lumibee's notebook: it is deterministic at 0.701. No Code-tab author moved; bar unchanged at 0.701.
- The group cap keeps its effect in the stack's saved logits: infer.py calls `save_final_logits(decide_scores(P))`,
  and decide_scores applies the cap first. So the GLM stage and lumibee's step 2 (argmax of the refined stack) both
  see the capped logits.
- OOF sweep of the cap strength under imperfect groups (scratchpad p72/gcap_sweep.py, stand-in stack, then the gbm
  stage at cover 0.20; stack / stage balanced accuracy; no cap: 0.6465 / 0.6780):

  | groups | s=0.25 | s=0.5 | s=0.75 | s=1.0 |
  |---|---|---|---|---|
  | true prompts | 0.6909 / 0.7187 | 0.7284 / 0.7561 | 0.7621 / 0.7902 | 0.7806 / 0.8069 |
  | 30% of rows ungrouped | 0.6587 / 0.6898 | 0.6694 / 0.6995 | 0.6809 / 0.7113 | 0.6928 / 0.7217 |
  | 60% of rows ungrouped | 0.6520 / 0.6828 | 0.6565 / 0.6872 | 0.6591 / 0.6902 | 0.6609 / 0.6924 |
  | prompts split into chunks of 3..6 | 0.6502 / 0.6809 | 0.6546 / 0.6858 | 0.6572 / 0.6883 | 0.6583 / 0.6898 |
  | 30% of members wrong (sizes kept) | 0.6635 / 0.6928 | 0.6735 / 0.6995 | 0.6724 / 0.6987 | 0.6513 / 0.6743 |

  - Missing or split groups: stronger is better all the way to 1.0.
  - Impure groups: the best strength is about 0.5–0.75, and 1.0 loses 0.025.
  - dhrubangtalukdar's +0.014 on the public board (0.684 -> 0.698) matches the 30–60%-ungrouped or chunked rows, where
    0.75 adds +0.003 to +0.012 over 0.5. With 30% wrong members, 0.75 costs only 0.001.
- Built **ntl-kiro-gbm-gcap75** (build_graft.py extra "gcap75"; the same as #110 apart from `--group_cap 0.75`; the
  other builds are byte-identical after the change). Pushed 01:30 UTC for its commit run (GPU quota 64.7k / 75.6k s
  before the push; the TPU job has ended, 0 s reserved). It will be submitted only if #110 shows the cap working on top
  of the 0.701.
- 01:40 UTC: ntl-kiro-gbm-gcap75's commit COMPLETE (started at once, no queue; ran 10 min): 35 inputs, missing [];
  V1 checks OK; infer.py identical to #110's (the strength is a command argument). Held until #110 scores.
- 01:45 UTC: **#110 ntl-kiro-gbm-gcap scored 0.698**, -0.003 vs #109 (identical apart from the cap). So on the GLM
  stage + lumibee's post-processing the cap does not add; OOF had it adding +0.02 to +0.08.
  - Correction to the 16:36 note: the LB CSV gives each team's *best* score with its *last* submission date. So
    dhrubangtalukdar's 0.698 is not necessarily his cap notebook's score. The Code tab ranks his notebook second (above
    sanpier's and evgendvorkin's, whose team bests are 0.697 and 0.696), so it probably scored 0.696-0.701, i.e. the cap
    alone is likely worth +0.012 or more on the 0.684 stack.
  - Likely reading: the cap and the GLM stage fix the same errors (e.g. two rows of a prompt both claiming glm-5.3
    versus glm-5.3-flash), and lumibee's post re-picks from the capped logits, so their gains overlap.
  - Not submitting ntl-kiro-gbm-gcap75: 0.5 already loses 0.003 here, and a stronger cap is more of the same.
  - For the final two selections: the public score covers only part of the ~4,000 test rows (split size not in our
    notes), so a 0.003 gap is within noise; #110 may be worth a look as a private-LB hedge.
- 02:06 UTC Code tab: sosyuki/ntl-v44-apex-fork (run 18:24) is second. Its code cells and inputs are identical to
  lumibee's v44 (static diff: 0 lines); LB CSV team best 0.701. Bar unchanged at 0.701.
- 05:07 UTC Code tab: evgendvorkin's notebook (version run 21:06) moved to first, above lumibee's (fewer votes, later
  date, so probably a slightly higher unrounded score). LB CSV: his team best 0.696 -> 0.701 from that run. Static
  match: all 24 of lumibee's v44 code cells verbatim, plus 6 train-only EDA cells in front. So nothing new: any
  difference from lumibee's run is run-to-run (the time-boxed GLM stage's coverage depends on the run's timing).
- 05:38 UTC Code tab (static matches against lumibee's v44, scratchpad p72/cellmatch.py):
  - ozertuu/residual-sibling-gating-apex-better (04:52 version) is now second: all 24 v44 cells verbatim; team 0.701.
  - boandme/ntl-v48b (21:20, team 0.701, fifth): v44 + "native2", their own Qwen3-4B-base native expert bagged at
    0.3 into the native folds (`native4b/manifest.json`). Its asset source is listed as an empty kernel slug (not
    public), so it can't be reproduced. It ranks below lumibee's, so probably <= 0.701.
  - kirderf/name-that-llm-v16a (20:22, team best 0.697, eighth, below sanpier's 0.697) is "v45". It patches
    v1_stage.py to save the V1-blended logits, refines those, and *protects* every row V1 changed (no undo of V1's
    moves out of GLM). If that run is the team's 0.697 (likely from the Code-tab order), keeping V1's moves out of GLM
    costs ~0.004 against v44. That suggests v44's +0.005 comes mostly from step 2 (undoing V1's moves out of GLM),
    although OOF says those moves are 63% right. That fits test GLM likelihoods being shifted (exp051: decode
    neighbours).
- 08:48 UTC Code tab (static matches against v44):
  - lumibee/ntl-kiro-v45-adaptive-family-apex (23:43; team still 0.701, last submission 01:21; ranked sixth, below the
    v44 copies, so probably <= 0.701). The only change is pngy_residual.py: per-family strengths (claude 0.18, gpt 0.16,
    gemini 0.14, glm 0.05, was 0.10 for all), 9 more markers, 28 more function words, LR C 0.03 -> 0.05.
  - areebbb/0-701-read-the-fingerprints (07:33; team 0.701): all 24 v44 cells plus 6 train-only chart cells and a
    final format-check cell.
  - ozertuu's 08:11 version: v44 verbatim again.
  - Bar still 0.701, held by the v44 copies (ours #109 included).

### 2026-11-16 09:03 UTC: research sweep (user request: web search + deep dive into the public high scorers)

- Three read-only research agents started: (1) static diffs of the 0.701-lineage variants (lumibee v46/v47/v48,
  lbjyang "700" series, feiyu26 w15 variants, kirderf v16b-d, mohitnehete2005, satyabm24), scratchpad p73; (2) write-ups and
  other approaches (alexchilton "0.701: All Public + What Failed", prvsiyan "The Prompt Is Not the Author",
  dhananjayk2609, flexonafft, mercurydust, marceloasl99, sanpier), scratchpad p74; (3) web search (forum, blogs, open
  weights per class, attribution literature).
- Where the errors are (stand-in stack OOF 0.6465, per-class recall; scratchpad p72/base.npz):
  - glm-5.3 0.287 and glm-5.3-flash 0.400 (each other, then claude-fable-5 / claude-opus-5); this is what the GLM
    stage targets.
  - kimi-k3 0.447 (gpt-5.5, glm-5.3-flash, claude-fable-5); gemini-3.7-flash 0.460 vs gemini-3.8-flash 0.573 (46 each
    way); claude-fable-5 0.490 (glm-5.3 / glm-5.3-flash / claude-opus-5); gpt-5.6-sol 0.507 (luna / terra).
  - Best: gemini-3.1-pro-preview 0.907, gpt-6-astra and claude-opus-5 0.880, claude-opus-4-6 0.847.
  - 589 errors within a family, 365 across. The biggest non-GLM blocks are gemini 3.7 / 3.8 flash, the gpt-5.6
    trio, and kimi-k3 vs gpt-5.5.
- Agent 1 (0.701-lineage variants, scratchpad p73): nothing beats v44.
  - LB-ranked losses: lumibee v46 (char TF-IDF residual, ~0.697-0.698), v47/v48 (higher twin/gauss weights,
    ~0.694-0.696), cover 0.20 / 0.45 (kirderf v16b/d), W 1.5 without a GLM clamp (feiyu26 w15), ATLAS gemini_lite
    (satyabm24), comp_stack repair (mohitnehete2005 v27).
  - V1 member weight x0.6 ranked above 1.0 and 1.5 on lightningv08's 0.694 base (lbjyang mw06 #26, mw15 #60); untested
    on v44.
  - comp_stack (`--comp_w 0.15`) is probably dead in v44 and our forks: the checkpoint resolver returns a weightless
    config directory for q3_8b, and the loading loop has no try/except (static reading plus v27's commit log). Repairing it
    did not help.
- Agent 2 (write-ups, scratchpad p74):
  - alexchilton: identical-code reruns of estopadilla's 0.689 scored 0.682-0.694. The v44 copies all sit at exactly
    0.701, so v44 looks stable (its V1 probably always reaches the 30% cap).
  - GoPain's forum trick: out-of-fold scored on **2 answers per prompt** tracked the LB at correlation 0.91 over 15
    submissions, against 0.13 with all 18. This fits our misses on group-based methods (cap +0.02 to +0.08 OOF, -0.003 LB)
    and suggests the test has only a few answers per prompt.
  - sanpier's A/B/C are v44 plus a pair-mass-preserving V1 update (V1 only changes glm-5.3 vs flash odds, so no moves
    into GLM); team best 0.699 < 0.701. So v44's moves into GLM are probably worth keeping.
  - areebbb: post-processing on this stack is close to saturated; the next gain has to come from new signal in the
    readers.
- Agent 3 (web): the public LB is ~40% of the test, and per-model test counts are unequal and differ between public and
  private (search snippets of the overview). Test prompts have 1-3 passages each (dev.to write-up; another repo: test
  clusters 1-8, Hungarian assignment loses at base BA >= 0.66). gemini-3.7 vs 3.8-flash is near chance for everyone.
  Nothing public on the methods of the 0.72-0.77 teams.
  - Open weights by class: GLM pair (in use). **kimi-k3: open K3 is 2.8T (infeasible), but K3's text_config is
    `model_type: kimi_linear` with vocab 163,840 and bos/eos 163584/163586, identical to Kimi-Linear-48B-A3B-Base
    (both config.json files re-checked by hand).** Kimi-Linear is MIT and not gated, 49B total / 3B active MoE, 27 layers.
    llama.cpp supports kimi_linear since b7957 (PR #18755); Instruct GGUFs exist (DhruvalLabs, Myric); none found for
    Base. qwen3.8-max: only a 2.4T open model (the 27B failed as a sibling, exp052). Gemini: Gemma 4 (same
    tokenizer). GPT: gpt-oss-20b/120b. Claude: none.
- Plan: exp054, a Kimi-Linear-48B-A3B likelihood as a sibling for kimi-k3 (recall 0.447; mostly called gpt-5.5).
  Score the 2,699 train passages on a Kaggle CPU session with internet (llama.cpp >= b7957 built there, a 4-bit
  Instruct GGUF; no GPU quota), with exp052's per-token features, then the exp052 protocol.
  - Keep only if kimi recall rises clearly out of fold after the GLM stage (target 0.45 -> 0.6+).
  - Plus 2-per-prompt OOF scoring for group-dependent decisions.
- 09:29 UTC: pushed **ntl-kimill** (kaggle/glmll/build_kimill.py; private CPU session, internet on, no GPU quota).
  - Build: the newest llama.cpp release tag (>= b7957 asserted), plus a small C-API scorer (ntl-kll: per-token log p,
    entropy, E[log p^2], rank; the same columns as ntl-segrun / ntl-q38ll).
  - Model: bartowski's Kimi-Linear-48B-A3B-Instruct Q3_K_M GGUF (22.7 GB, sha256 d63efc0d... checked after download).
  - Scores the 2,699 train passages in an empty-user Kimi assistant turn (first 160 tokens), in a fixed shuffled order
    under a 10.5 h cap, and logs a first per-class lp_mean / kimi-vs-rest AUC readout.
  - Evaluation: experiments/exp054_kimi_sibling_ll.py (the exp052 protocol, with contrasts against Qwen3-4B-Base,
    GLM-5.3-Flash and Qwen3.8-27B; partial runs are evaluated on the texts scored).
- 10:21 UTC Code tab:
  - alexchilton's "0.701: All Public + What Failed" is now second (v44 verbatim; team 0.701).
  - mercurydust/name-that-llm-submission is eighth: v44 with only the post-stage cell changed (soft, bounded typography
    evidence instead of the three hard rules); team 0.699 (last submission 01:59). So soft typography is probably
    ~-0.002 against the hard rules.
  - ozertuu's 10:02 version: v44 verbatim. Bar still 0.701.
- 12:21 UTC: pushed **ntl-gossll** (kaggle/glmll/build_gossll.py; private CPU session, internet on, no GPU quota).
  - Same kernel as ntl-kimill: build_kimill.py now takes a model spec; the ntl-kimill notebook rebuilds byte-identical.
  - Model: ggml-org's gpt-oss-20b MXFP4 GGUF (12.1 GB, Apache 2.0, not gated, sha256 27cd6c43... checked after
    download), scored in a harmony final-channel turn after the default system message and an empty user turn.
  - Why: an OpenAI-family reference for kimi-k3's main confusion (gpt-5.5) and the GPT classes. Untried before.
  - Evaluation: experiments/exp055_goss_ll.py (exp054's protocol, now generic, plus a "gpt mass" rule; it adds the Kimi
    scores as one more feature set when both are in).
  - 12:22 UTC: ntl-kimill still running (since 09:29); no Code-tab change since 10:21.
- 15:25 UTC Code tab (watcher):
  - dhananjayk2609's "Style Fingerprints + LLM Ensemble" entered the top 5; it is v44 with every cell SAME (team 0.701).
    ozertuu's 15:24 version is v44 verbatim.
  - areebbb's "0.701 | Read the Fingerprints" (team 0.701, last submission 11-15 22:20) is v44 plus a config cell for
    section 19 and a mined habit-veto cell. It is a submitted ladder of single changes, with scores still pending:
    - 38a: vetoes;
    - 38b: style + TF-IDF residual;
    - 38c: style + TF-IDF residual at strength 0.15;
    - 38d: style + TF-IDF residual with vetoes.
  - areebbb's notes:
    - The GLM stage gets ~2.1 h after the stack. Fixed costs are 1,350 + 1,820 s for the two models plus ~0.031 s per
      token, so it fits ~22% of the test, not the 30% cap.
    - Its train OOF peaks at 20% cover.
    - Mined vetoes add ~+0.001 TF-IDF OOF.
    - 0.701 code scored 0.701 in 3 notebooks and the 0.696 code scored 0.696/0.695/0.696, so a +0.002 change is
      visible on the LB.
  - Consequence for a Kimi stage in v44: it would take GPU time from the GLM stage. That stage's OOF is flat from 15% to
    20% cover (+0.030 vs +0.0315), so losing a few points of GLM cover costs little.
- 18:26 UTC Code tab (watcher): flexonafft's "Kiro v44 Reproduction + Residual after GLM" is now second.
  - It is v44 with only the post-stage cell changed. The cell rebuilds the GLM stage's blend (z + w * ll, from the
    stage's saved features) and starts the sibling residual from it, so the stage's moves out of GLM are kept instead of
    undone.
  - Team score 0.701 (last submission 10:47 UTC), so this version scored <= 0.701.
  - kirderf's v45, which protected the V1 rows, had ~0.697. Keeping the stage's moves out of GLM is not a lever.
  - No team between 0.702 and 0.72 has public code.
- 20:03 UTC: **exp054 result: Kimi-Linear is not a kimi-k3 sibling. Dropped.**
  - Run: ntl-kimill finished at 20:02. It scored 2,562 / 2,699 train texts in 10.4 h on 4 CPUs (~8 tokens/s), with no
    non-finite rows. Files: outputs/exp054_kimi_sibling_ll/ (scores, log, oof.log).
  - Raw likelihood: kimi-k3 passages are among the LEAST likely under Kimi-Linear (lp_mean -3.10, 17th of 18). The AUC
    of kimi vs rest is 0.354, and of kimi vs gpt-5.5 is 0.453. This is the same failure as the Qwen3.8-27B sibling in
    exp052.
  - Contrasts: "lp - q4b" reaches AUC 0.722 for kimi vs rest. The Qwen3.8-27B scores, run through the same code as a
    stand-in, give 0.743, so this is a generic big-chat-model vs base-model effect, not a sibling signal.
  - Out of fold (stand-in stack 0.6486, + GLM stage 0.6822 on these rows): kimi recall after the stage is 0.466. The best
    of 270 blend configs reaches +0.0050 [+0.0012, +0.0089] with kimi recall 0.47-0.51, against a 0.6+ target.
  - The q38 stand-in's best was +0.0032 through the same code, so the gain is within max-of-many noise.
  - Not worth a 22 GB model and GPU time taken from the GLM stage.
- 21:27 UTC Code tab (watcher): prvsiyan's "The Prompt Is Not the Author" is third. It is a copy of v44 with an added
  input-preflight cell, and it says it has not been scored yet. The bar is still 0.701.
- 22:02 UTC Code tab (watcher): lightningv08's "0.701 | Apex Style + GLM-5.3 + Qwen3.8-27B LoRA" is second (17:48
  version).
  - It ports alexchilton's scored v44 copy with these changes:
    - the GLM stage is fixed at the top 15% of texts and 90k token positions (no time-boxing);
    - the comp_stack worker is switched off, since it is dead in the reference, matching our note;
    - Qwen3.8-27B reads full passages;
    - the assets are pinned.
  - Team best 0.701 (last submission 15:48), so this version is <= 0.701. Deterministic cover is not a lever above
    0.701 either.
- 22:55 UTC: **exp055 result: gpt-oss-20b carries no OpenAI signal. Dropped.**
  - Run: ntl-gossll finished at 22:54. It scored only 1,676 / 2,699 texts in 10.4 h (MXFP4 on 4 CPUs, ~5.4 tokens/s),
    with no non-finite rows. Files: outputs/exp055_goss_ll/.
  - Raw likelihood:
    - OpenAI vs rest: AUC 0.485 (chance).
    - gpt-5.5 vs kimi-k3: 0.558.
    - The most likely class under gpt-oss is claude-opus-4-6, then glm-5.3-flash and gpt-5.6-luna.
  - Contrasts: "lp - q4b" reaches 0.59 for OpenAI vs rest, below the Kimi contrast.
  - Out of fold on the 1,676 texts (stack 0.6424, + GLM stage 0.6749; kimi recall 0.446):
    - The best of 297 configs is "goss+q4b+glm lr, kimi mass, cover 0.20, W 1.5" at +0.0085 [+0.0009, +0.0166], with
      kimi recall 0.47.
    - Its gain comes from the q4b + GLM columns that every "+q4b+glm" set carries; the same set with q38 or kimi scores
      is also in the top.
    - Adding the Kimi scores (goss+d(q4b)+kimi) does not help.
  - Conclusion: neither open same-family chat model (Kimi-Linear, gpt-oss) nor Qwen3.8-27B (exp052) gives sibling
    evidence. Only the GLM pair works, because those open weights are the generators.
- 11-17 00:33 UTC: the public top is now **0.702**: lightningv08's "0.702 | Soft Typography + GLM + Qwen3.8-27B LoRA"
  (team 0.702, last submission 11-16 17:53; same code as the 22:02 pull).
  - It is alexchilton's v44 port with:
    - the GLM stage fixed at the top 15% of texts and 90k token positions;
    - the comp_stack worker off;
    - Qwen3.8-27B on full passages;
    - pinned assets;
    - apex_postprocess at strength 0.10 with soft typography (forbidden classes' probabilities x 0.05, not 0).
  - It uses the same inputs as our ntl-kiro-gbm.
- 00:35 UTC: **the account's weekly GPU quota is used up**: 76,401 s of 75,600 s (64,654 s at 11-16 01:30). The extra
  ~3.3 h came from the casmi26-om-* kernels of another project (11-16 12:38-19:57), not this one. Pay-to-scale is on,
  so any GPU push from here would be paid.
  - No GPU commits for this competition until the 11-21 00:00 UTC refresh.
  - Already-committed versions can still be submitted: the hidden-test rerun does not use the quota.
- 07:36 UTC Code tab (watcher): areebbb's "0.701 | Read the Fingerprints" (01:46 version) is second; areebbb's team is
  now 0.702 (last submission 01:16).
  - This version is NTL-40: the 0.702's code cells unchanged plus Open Pool sibling specialists. Inside Google, OpenAI
    and Anthropic, a char_wb(1-5) + word(1-2) TF-IDF SGD model trained on open pool v17 only (<= 12k per model)
    re-splits the lab's mass with weight 0.20, rescaled by the stack's within-lab spread. It runs on CPU beside the GLM
    stage, before apex_postprocess.
  - They claim OOF 0.550 -> 0.593 on lightningv08's reader OOF. Its LB score is not stated; the 0.702 is their
    resubmission of lightningv08's code (NTL-39).
  - ozertuu's "Residual Sibling Gating Apex Better!" is v44 byte for byte; mercurydust changes one cell of v44.
  - exp056 replicates the specialists on our stand-in (below).
- 08:20 UTC: **exp056 (Open Pool sibling specialists, NTL-40) out of fold.**
  - Code: experiments/exp056_pool_sibling_spec.py, our transcription of spec_worker.py / spec_apply. It goes through the
    0.702's tail: GLM stage at cover 0.15, then apex_postprocess (residual 0.10, GLM rows kept, soft typography 0.05)
    reading the specialised logits. Logs: outputs/exp056_pool_sibling_spec/.
  - The replica is exact: within-lab accuracy of the specialists alone is 0.622 / 0.555 / 0.658
    (Google / OpenAI / Anthropic), the same as NTL-40's 0.62 / 0.55 / 0.66.
  - Two bases, gain over the 0.702 tail (his head; the gbm head is the same within 0.001):

    | base | stack | within-lab stack acc. | w 0.10 | w 0.20 | w 0.30 |
    |---|---|---|---|---|---|
    | stand-in (exp015 core, has pool SVC) | 0.6465 | 0.69 / 0.71 / 0.79 | +0.0035 [-0.004,+0.010] | +0.0038 [-0.004,+0.012] | +0.0015 |
    | oofbank nested_calibrated s3 | 0.5438 | weak, like NTL-40's base | +0.024 [+0.017,+0.031] | +0.037 [+0.027,+0.046] | +0.047 |

    The gain shrinks as the base gets stronger inside the lab. The real stack is likely between the two, so the LB
    gain is likely between +0.000 and +0.02. NTL-40's own LB score is the deciding number.
  - NTL-40's rescale (w x the stack's within-lab spread / its OOF base's) gives w 0.27-0.34 on the stand-in, which is
    worse there than w 0.10-0.20 unscaled.
  - Variants: no 12k cap, proxy routes dropped, match_weight sample weights, alpha 1e-5 / 5e-7. All are within
    +-0.004 of NTL-40's settings on both bases; none is better on both.
  - In-fold train rows (weight 5) in the specialists: +0.0038 / +0.0023 on the stand-in, +0.037 on the bank at
    w 0.10 / 0.20. Same as without them.
- 14:00 UTC: areebbb renamed NTL-40 to "0.702 | Read the Fingerprints" with its code unchanged. Their team best is
  still 0.702 (last submission 02:03), so NTL-40 most likely scored 0.702.
  - That means the specialists add about +0.000 on the board, matching the stand-in, which is close to the real stack.
  - The 0.702 line has now scored 0.702 four times (lightningv08, alexchilton, NTL-39, NTL-40).
- 14:10 UTC: the user asked to submit the most promising candidate.
  - Choice: NTL-40's code unchanged (kaggle/nlm/build_ntl40.py -> ntl-702-spec, private). Its public 0.702 equals the
    plain 0.702, and the specialists are OOF-positive on both bases, which may help on the private board.
  - The GPU quota is used up (76,401 / 75,600 s, pay-to-scale on), so there is no commit run. Plan:
    - a CPU kernel (ntl-702-spec-paths) checks every pinned path and checkpoint under our mount layout and runs the
      specialist worker;
    - then a QUICK_SAVE version (no run, no GPU quota) is submitted.
  - If Kaggle refuses a never-run version, the submission waits for the 11-21 quota refresh.
  - All 26 datasets and 9 kernel inputs are unchanged since NTL-40 scored (latest update 11-13).
- 14:10 UTC: **a never-run version cannot be submitted.**
  - ntl-702-spec v1 was QUICK_SAVEd. Kaggle then ran an 8 s HTML render only, and the GPU meter stayed at 76,401 s.
  - CreateCodeSubmission answered 400 FAILED_PRECONDITION "Submission not allowed: Did not find provided Notebook
    Output File". Nothing was submitted.
  - The CPU check ntl-702-spec-paths v1 passed: 47 pinned paths and 51 checkpoints resolve under our mount layout
    (datasets/, models/, notebooks/), and spec_worker.py ran on the commit test (37,980 / 59,737 / 56,765 pool rows,
    550 s on 4 CPUs).
  - Armed kaggle/tools/refresh_push_submit.sh for 2026-11-21 00:05 UTC. It pushes ntl-702-spec only with more than
    2 h of free GPU quota left, then submits the committed version and waits for the score.
- 14:18 UTC Code tab (watcher): no new technique.
  - evgendvorkin's "Deep Forensic EDA with Analogie" (0.702 code + 6 new EDA cells) and heliosli's "lv683 a15" (the
    0.702 byte for byte) now sort above areebbb's 0.702. Several plain "ntl-702" copies follow.
  - All of these teams are at 0.702 on the LB CSV. 151 teams are at 0.702 and 335 at 0.701. The public line is still
    0.702.
- 16:19 UTC Code tab (watcher): no new technique.
  - alexchilton's "Name That LLM 0.702: All Public + What Failed" (08:47 version) is the 0.702 plus a chart cell and
    a mount check.
  - areebbb's 15:36 version of NTL-40 has the same code. Its notes still say the score is not known.
- 17:00 UTC: **exp057: an LLM trained on the open pool only works as a sibling specialist.**
  - Our TPU kernel ntl-tpu-op8 (11-04) trained a Qwen3-8B-Base LoRA24 classifier on open pool v13 (stage 1, 190,588
    rows). Its log-probs on every train row (s1_on_train.npy, 0.602 alone) never saw an official row.
  - Leakage check: v13 already had flag_near_train_prompt all False, and its max_sim_train_prompt has the same
    distribution as v17 (max 0.40). The only v13 rows missing from v17 are 284 mislabelled ones, so s1 is out of fold.
  - Within-lab accuracy alone (Google / OpenAI / Anthropic):

    | model | Google | OpenAI | Anthropic |
    |---|---|---|---|
    | op8 s1 | 0.642 | 0.683 | 0.782 |
    | TF-IDF specialists | 0.622 | 0.555 | 0.658 |
    | stand-in stack | 0.693 | 0.712 | 0.788 |

  - On top of NTL-40 as published, after the 0.702 tail (outputs/exp057_pool_llm_spec/combo.log):

    | w | stand-in gain [95% CI] | per fold | bank |
    |---|---|---|---|
    | 0.30 | +0.0081 [+0.0011, +0.0159] | +.006 +.017 +.006 +.000 +.013 | +0.034 |
    | 0.40 | +0.0121 [+0.0041, +0.0204] | +.011 +.019 +.013 +.002 +.017 | +0.032 |
    | 0.50 | +0.0114 [+0.0026, +0.0197] | +.015 +.017 +.006 +.000 +.020 | +0.032 |

    As an 18-class member it does less (+0.006 at a 0.10).
  - The stand-in holds OOF versions of the same q14v5 / q8v5 / ll8v5 readers the 0.702 runs, so op8's pool-only model
    adds information they lack.
  - Caution: op8's stage-2 adapters, swapped into q8v5's slot, scored -0.008 on the LB (11-05). This use is different:
    the stage-1 model as an added specialist with lab mass kept.
  - Built ntl-702-spec-op8 (kaggle/nlm/build_ntl40.py): NTL-40 + section 19b.
    - After the GLM stage, if at least 40 min of the 9 h remain, op8s1_worker.py runs infer.py's own l24_predict
      (extracted from infer.py's source) with op8v1_s1 on the test.
    - It adds the centred within-lab log-probs at w 0.40, rescaled by the stack's within-lab spread against the
      stand-in's (1.708 / 1.993 / 2.345). Any failure leaves NTL-40's scores.
    - The commit run smoke-tests the worker on the T4s.
  - CPU check ntl-702-spec-op8-paths pushed: pinned paths incl. op8v1_s1, and the worker on CPU on 3 train rows
    against the TPU's own predictions.
  - A second pool-only LLM is available: ntl-tpu-ll8q14's Llama-3.1-8B member ll8op1 finished both stages before its
    Qwen-14B member failed (tensor-type error). Its pool v14 has no rows near train prompts either.
    - ll8op1_s1 alone 0.595.
    - On top of NTL-40 (stand-in): ll8 w 0.20 +0.004, w 0.40 -0.001. mean(op8, ll8) at w 0.30-0.70 gives
      +0.004..+0.006, and op8 w 0.40 + ll8 w 0.10-0.30 gives +0.008, both below op8 alone (+0.012).
    - The bank likes all of them (+0.030..+0.035). Kept op8 alone: it is better and needs one 8B pass at test time.
- 16:51 UTC Code tab (watcher): flexonafft's "NTL | Kiro v44 Reproduction + Residual after GLM" (14:08 version) is the
  0.702 plus a mount-form rewrite cell. Its one change: the GLM stage selects rows by glm-5.3 + glm-5.3-flash +
  claude-fable-5 mass (--select-classes). Their team is 0.702, the same as the plain code (fable-mass selection lost
  OOF on 11-15). areebbb submitted again at 09:58; still 0.702.
  - CPU check ntl-702-spec-op8-paths:
    - v1 caught a real bug: the extracted l24_predict lacked its @torch.no_grad() decorator, so the LoRA merge
      failed. Fixed by extracting the function node with its decorators (ast).
    - v2 passes: 49 paths resolve. On CPU fp16 the worker matches the TPU's s1_on_train predictions on 3 train rows
      (argmax 16 / 11 / 0 both, max |log-prob diff| 0.098), 192 s.
  - Armed the second refresh_push_submit.sh job: ntl-702-spec-op8 at 2026-11-21 00:10 UTC, five minutes after
    ntl-702-spec. The commit smoke-tests the worker on the T4s; a failed commit submits nothing.

2026-11-17 18:06 UTC: areebbb re-submitted at 11:36 UTC (team best still 0.702). Their public notebook
0-702-read-the-fingerprints is byte-identical to the 16:19 pull (sha256 46f442c8cbd09657), so nothing new to fork.
- 18:08 UTC: **exp057 q14: a second, larger pool-only LLM confirms op8's gain** (outputs/exp057_pool_llm_spec/q14.log).
  - ntl-tpu-q14v16 (TPU, 11-15) had finished unexamined: Qwen3-14B-Base LoRA (keep 27, the n14b recipe), stage 1 on
    open pool v16 (223,840 rows, match-weighted, 1.46 of 2 epochs in 5.7 h), then official-row stage 2 (OOF 0.6417).
    Pool v16/v17 have no rows near train prompts (flag_near_train_prompt all False, max_sim_train_prompt <= 0.40),
    so its stage-1 scores on train (q14op16_s1_on_train.npy) are out of fold like op8's.
  - s1 alone 0.6146 (op8 0.6020), argmax agreement with op8 0.683. Within lab: Google 0.660, OpenAI 0.688,
    Anthropic 0.792 (op8 0.642 / 0.683 / 0.782).
  - On top of NTL-40 (stand-in | bank):

    | specialist | stand-in [95% CI] | bank |
    |---|---|---|
    | op8 w 0.40 | +0.0121 [+0.0041, +0.0204] | +0.032 |
    | q14 w 0.40 | +0.0115 [+0.0019, +0.0219] | +0.039 |
    | mean(op8, q14) w 0.50 | +0.0118 [+0.0026, +0.0211] | +0.039 |
    | op8 w 0.40 + q14 w 0.20 | +0.0129 [+0.0034, +0.0226] | +0.040 |

  - Two independently trained pool-only models give the same gain, so op8's +0.012 is not a fluke of one model.
    Both together add only +0.001 on the stand-in for a second (14B) pass at test time: ntl-702-spec-op8 stays as
    armed.
- 18:10 UTC: exp057 perlab / labmass (outputs/exp057_pool_llm_spec/perlab.log, labmass.log), all against NTL-40 + op8
  w 0.40 (stand-in 0.6828):
  - Per-lab weights (one lab at 0.20 or 0.60, the others at 0.40): -0.004..+0.001 on the stand-in; the uniform
    0.40 is at the optimum. The GLM pair as a fourth lab (op8 alone 0.587 inside the pair): +0.000..-0.002.
  - Moving the lab masses with the pool-only model's lab log-probs (stage recomputed, since its row selection
    follows the lab masses): op8 a 0.05-0.30 -0.003..+0.001; q14 a 0.05 +0.0034 [+0.0007, +0.0063] (4/5 folds),
    a 0.10 +0.003; mean a 0.10 +0.003. The bank gains +0.02..+0.04 (its lab accuracy is far lower: 0.82 vs 0.87).
    Small, needs the 14B pass at test time: not added.
- 18:12 UTC: exp057 stage2 (outputs/exp057_pool_llm_spec/stage2.log): the same TPU models after their official-row
  stage 2 (fold models, out of fold) as the specialist. Alone 0.6305 / 0.6417, within lab a little sharper (op8
  Google 0.672, q14 OpenAI 0.708). On top of NTL-40 (stand-in): op8 stage 2 w 0.60 +0.0111, q14 stage 2 w 0.60
  +0.0134 [+0.0023, +0.0244], against stage 1's +0.0121 / +0.0115 at w 0.40. Four separately trained LLMs all give
  +0.008..+0.013, so the effect is robust; none beats op8 stage 1 by more than noise, and stage-2 adapters have
  failed on the LB before (op8r 11-05). The armed ntl-702-spec-op8 is unchanged.
- 18:57 UTC: at the user's call ("push op8 now", any pay-to-scale charge accepted, control skipped), stopped both
  11-21 refresh_push_submit.sh jobs and pushed ntl-702-spec-op8 v1 (code sha 6e89b844a5479699) for its GPU commit.
  The API showed 76,401 / 75,600 s GPU used before the push. The submission follows if the commit completes.
- 19:13 UTC: ntl-702-spec-op8 v1 commit COMPLETE (18:57-19:12): 25 GLM segments + CUDA runtime + tokenizers
  verified, TF-IDF specialist smoke ok, op8 worker on the T4s (adapter op8v1_s1, bf16 redo 0) 37 s for the 3 rows,
  op8 apply smoke ok (spreads 1.708 / 1.992 / 2.345 on the smoke logits). The commit's submission.parquet is the
  upstream placeholder (all gpt-5.5; the rerun sets KAGGLE_IS_COMPETITION_RERUN and takes the full path).
  Submitted as #111 (sub 58479754).
- 19:20 UTC: **next notebook while #111 scores: ntl-702-spec-op8-q14lab** (exp057 both / labgate).
  - On top of NTL-40 + op8 w 0.40, q14 s1 moving the lab masses (a 0.05) adds +0.0034 [+0.0007, +0.0063] when it
    runs before the GLM stage (outputs/exp057_pool_llm_spec/both.log) and +0.0026 [+0.0004, +0.0052] (4/5 folds)
    after it (both_after_stage.log, the notebook's order); bank +0.015. q14 also inside the lab adds nothing more.
  - Only rows with a close lab decision can flip: scoring the quarter of rows with the smallest top-2 lab margin
    keeps the whole +0.0026 (labgate.log; stand-in lab margin quantiles 10/25/50/75/90% = 0.35 / 1.01 / 2.61 / 4.34 /
    5.31). So the 14B pass needs ~1,000 of the ~4,000 test rows.
  - build_ntl40.py: ntl-702-spec-op8-q14lab = ntl-702-spec-op8 + section 19c (q14s1_worker.py = op8's worker with
    q14op16_s1's recipe: keep 27, layers 2-27, max_len 447, eos 151643, default final norm as op8 since the same
    trainer). After op8, with >= 40 min of the 9 h left, it scores the lowest-margin quarter and moves each lab's mass
    by a 0.05 (rescaled by the median lab margin against the stand-in's 2.61), each row's normaliser kept. The commit
    run also checks the 14B path against q14op16_s1_on_train.npy on the 3 shortest train rows (argmax equal, max
    |diff| < 0.6) and fails otherwise. ntl-702-spec-op8 itself is unchanged (sha 6e89b844).
  - Local check (p74/q14_parity.py): the notebook's q14_rows / q14_apply on the stand-in's train scores select
    675 / 2,699 rows (the 25% quantile) and match exp057's lab_shift to 1.4e-6 with the worker's rows and labels
    shuffled; 30 top labels change.
  - CPU check ntl-702-spec-op8-q14lab-paths pushed 19:20 UTC (pins, and the 14B worker on CPU on 3 train rows).
- 19:30 UTC: CPU check ntl-702-spec-op8-q14lab-paths v1 PASS: 51 paths + 51 checkpoints resolve (q14op16_s1 and
  op8v1_s1 found under the namespaced kernel mount); q14s1_worker.py (infer.py's l24_predict, CPU fp16, 1 bf16
  redo batch) on the 3 shortest train rows: argmax [9, 11, 0] = the TPU's, max |log-prob diff| 0.086, 460 s.
  The 14B path reproduces the TPU model. Ready to push for its GPU commit once #111 has scored.
- 20:22 UTC Code tab (watcher): lightningv08's new "0.702 | Apex Style 15% + GLM + Qwen3.8-27B LoRA" (15:41 UTC,
  pulled to p74/dl_lightning_apex15) is their 0.702 (V59) with one change in v1_stage.py: the GLM stage covers up to
  22% of rows / 130,000 token positions (was 15% / 90,000). Their team is still 0.702 on the LB. Our OOF had cover
  15% +0.030, 20% +0.0315, 30% +0.032 (11-13), so at most ~+0.002, for more stage time before op8 / q14 run. Not
  ported into ntl-702-spec-op8-q14lab.

- 2026-11-17 22:07 UTC: LB change, ozertuu 0.701 -> 0.702 (team best; no new public notebook in the Code-tab watcher). Public top still 0.702.

- 2026-11-18 01:21 UTC: **#111 ntl-702-spec-op8 scored 0.684** (NTL-40 0.702, so -0.018). The op8 step ran (any failure
  falls back to NTL-40's scores). Post-mortem (01:21-01:30 UTC):
  - Inputs identical to areebbb's scored run: no dataset source updated after 11-13, no kernel source after 11-11
    (op8 11-04). Label orders identical (sorted 18 in infer.py, op8 summary.json, the notebook). infer.py's
    l24_predict writes each batch back to its original rows (`Z_[b] = r`), so length sorting and the two-GPU split
    cannot misalign rows; FINAL_LOGITS are log of averaged softmaxes (log-probs, like the stand-in).
  - exp057 `postmortem` (outputs/exp057_pool_llm_spec/postmortem.log, stand-in, NTL-40 tail 0.6705): op8 w 0.20 /
    0.40 / 1.00 = +0.004 / +0.012 / +0.009; op8 rows shuffled (no information) w 0.40 = -0.047..-0.055, shuffled
    within the true lab -0.080..-0.091. So on test op8 was far weaker than on train but not pure noise; the spread
    clip (w 0.20..1.00) cannot turn +0.012 into -0.018.
  - Prompt-overlap flattery not found (p75/proximity.py, outputs/exp057_pool_llm_spec/proximity.log): nearest pool v13
    passage per train row cosine 0.10-0.35 (pool capped at 0.30); op8's train accuracy by prompt-proximity quintile
    0.598 / 0.607 / 0.572 / 0.633 / 0.600, corr 0.10 (stand-in 0.06).
  - Noise: #111 changed ~8% of rows; -0.030 against the expected +0.012 is > 3 SD.
  - Cause unproven (rerun logs are not exposed). It is the second LB loss of an ntl-tpu-op8 model whose train OOF
    looked good (11-05 op8r member swap -0.008), and pool-only signals have all landed below the stand-in on the LB
    (NTL-40 TF-IDF specialists +0.004 OOF -> +0.000 LB). **Conclusion: train OOF does not validate pool-trained
    models; the pool-only LLM specialist track is closed.** ntl-702-spec-op8-q14lab (+0.0026 on the same evaluation,
    plus op8) will not be pushed.

- 2026-11-18 12:00-13:18 UTC: user: "continue your submissions to beat the highest public score", then "there is gpu
  quota please use that" (API: 77,132 / 75,600 s used, pay-to-scale on; told the user, proceeding at their call).
  - Code tab / LB: still no public notebook above 0.702. New today: ozertuu's "Residual Sibling Gating Apex Better!"
    = the 0.702's code with docstrings only; mathleteutd's wider-GLM notebooks (budget up to 120k rows / cover 0.20 by
    time left; team best 0.701); ddsleep v38 (hard 1e-5 vetoes + 2 extra rules, 25% / 180k; team best 0.701).
    lightningv08's apex-style-15 (cover 0.22, 130k) = 0.702, so a wider stage alone is +0.000 on the LB.
  - Candidate: **ntl-702-gbm** (build_ntl40.py) = NTL-40 with the GLM stage head = exp050 gbmpair. NTL-40's ll_model.json
    is byte for byte gbmpair's fallback (estopadilla's head), so only the tree half is new; LB record of that head:
    graft 0.696 -> 0.697 (#108), kiro 0.701 -> 0.701 (#109). Same v1_stage.py edits as #108/#109 (build_graft.
    patched_stage); a failure of the extra evidence falls back to his head = NTL-40. 3 code cells differ from NTL-40.
    Next: ntl-702-gbm-c22 (+ apex-style-15's 0.22 / 130k budget) while it scores.
  - Pushed ntl-702-gbm v1 13:18 UTC.
  - 13:33 commit COMPLETE (no errors; 25 GLM segments verified, specialist smokes ok, extra_features.py written).
    **Submitted 13:34 as #112 (sub 58511598).** Pushed ntl-702-gbm-c22 v1 13:34 (its commit only; submitted after #112
    scores, one at a time).
  - **#112 errored on the hidden rerun** ("unhandled error while rerunning your code", no log). wait_scores.sh had
    ended at 14:42 on an EMPTY API reply (bug, fixed: an empty reply no longer counts as scored), so the error time is
    only bounded to 13:34-15:45, i.e. inside the hours of main inference that precede our three changed cells; the
    patch cannot raise past his fallback, and the stage's 25% change guard cannot trip at 15% cover. The c22 commit was
    queued 13:34-14:15 behind the account's casmi26-om-tas / -nlt kernels (started 12:28), which explains the queue and
    most of the GPU-seconds jump (77,132 -> 80,741 s). Treated as transient: **retried the same version 15:47 as #113
    (sub 58516237).** If it errors again, the failure is ours or environmental and the c22 variant waits.
  - 15:48 ntl-702-gbm-c22 v1 commit COMPLETE (767 s in the notebook; no errors, 25 GLM segments verified, smokes ok,
    extra_features.py written). Held: submitted only after #113 scores (one at a time; a second error would hit it too).

- 2026-11-18 21:45 UTC: **#113 (ntl-702-gbm v1 retry) scored 0.690**, -0.012 against NTL-40's listed 0.702. The rerun
  completed, so the GLM stage ran (cell 59 runs v1_stage.py with check=True: a failed stage fails the notebook), and the
  gbm half needs only CPU pair features from the stage's own token scores (no extra model pass), so neither a skipped
  stage nor a time-out explains it. A head change can only move the two GLM classes on <= 15% of rows; the same head
  was +0.001 / +0.000 on the graft / kiro (#108 / #109). Our image, machine shape and every input match areebbb's
  commit (kernel-metadata diff empty; docker sha256 de153e6d...).
  - Common factor of our two NTL-40 forks (#111 op8 0.684, #113 gbm 0.690): NTL-40 itself. Its code = lightningv08's
    0.702 soft typography (all 29 code cells present unchanged) + charts + the Open Pool TF-IDF specialists (cells
    25/26/35) + a final gate. Its header says "Its score will be added here once it is known", still so in its latest
    version (ran 15:36 UTC 11-17, same code), and the Code tab shows a notebook's best score over its versions: the
    0.702 can be NTL-39 (the 0.702 code resubmitted). Hypothesis: NTL-40 itself scores ~0.690 (Open Pool specialists
    ~ -0.012 on the LB, like every other pool-trained signal), gbm is ~0 on top (as on #108 / #109) and op8 ~ -0.006.
    The API does not expose per-version scores and the browser extension is not connected, so it is tested on the LB:
  - **ntl-lv702-gbm** (build_ntl40.py) = #113's notebook minus the charts, the specialists and the final gate, i.e.
    lightningv08's public 0.702 (pulled 21:50, sha a30c6308) with the gbmpair head. ~0.702 confirms the hypothesis
    (and gives gbm on the 0.702); ~0.690 puts the loss on the head with this stage. Pushed v1 21:52 UTC (GPU
    81,509 / 75,600 s, pay-to-scale on, at the user's call). ntl-702-gbm-c22 (NTL-40 + gbm + 22% stage) is dropped:
    it carries the specialists.
  - Correction: lightningv08's apex-style-15 in its current version is the soft typography + a reciprocal prompt-pair
    adjustment (TF-IDF neighbours, strength 0.35) + typography penalty 0.15; its stage is the standard 0.15 / 90k.
  - 21:57 ntl-lv702-gbm v1 commit COMPLETE (no errors, 25 GLM segments verified, extra_features.py written).
    **Submitted 21:57 as #114 (sub 58526708)**; 2 submissions left on 11-18.
  - Next notebook built, not pushed: **ntl-lv702a-gbm** = lightningv08's apex-style-15 (pulled 21:50, sha f9948b63; =
    the soft typography + reciprocal prompt-pair adjustment + penalty 0.15, public 0.702) with the gbmpair head; 2 code
    cells differ from #114. Held until #114 scores: ~0.690 would rule the head out on this stage, and each GPU push is
    now over the free quota. Neither change has evidence above 0.702 (both public variants 0.702), so it is a
    tie-level candidate unless #114 shows the head adds on this line.

- 2026-11-19 12:01 UTC: **#114 (ntl-lv702-gbm) scored 0.702.** The hypothesis holds: NTL-40's Open Pool TF-IDF
  specialists cost ~0.012 on the LB (#113 = the same notebook with them, 0.690), so NTL-40 itself is ~0.690 and its
  Code-tab 0.702 is NTL-39. The gbm head is +0.000 on the 0.702 line (#108 +0.001, #109 +0.000): the head is neutral on
  the LB on all three bases. **Every pool-trained signal has now lost on the LB** (op8 member -0.008, op8 specialist
  ~-0.006 on top of NTL-40, NTL-40's TF-IDF specialists -0.012), although the TF-IDF specialists were +0.004 OOF on our
  stand-in and +0.037 on the reader OOF bank. #114 tied the public top at submission; by 12:06 UTC the Code tab has
  lightningv08's **0.704 "GLM Fable Routing + Qwen3.8-27B LoRA"** (ran 00:12 UTC 11-19): the bar is now > 0.704.
- 14:14 UTC: user: "submit the c22 one too, don't wait". **Submitted ntl-702-gbm-c22 v1 as #115 (sub 58563775)**
  (committed 11-18, no new GPU). It is #113 + the 22% / 130k stage, so against #113 (0.690) it measures the wider stage
  alone; expected ~0.690 since it carries the specialists (told the user).
- 14:16 UTC: **lightningv08's 0.704** (pulled 14:14, sha 75736a7a, same inputs / image as the 0.702) = the soft
  typography's code with three changes:
  - **Fable routing:** the GLM stage ranks rows by GLM mass + 0.35 * min(claude-fable-5 mass, GLM mass) (the stage's
    head is 18-class, so it can move Fable <-> GLM).
  - **Post-stage probabilities for the typography checks of GLM winners.**
  - **Typography penalty 0.15.**
  - The stage stays fixed at 15% / 90k, so routed Fable rows displace GLM rows from the budget.
  - Built **ntl-lv704-gbm** (+ the gbmpair head, +0.000 on the 0.702) and **ntl-lv704-gbm-c22** (+ the 22% / 130k stage,
    so routing adds rows instead of displacing GLM ones; an earlier apex-style-15 version ran that budget to 0.702, so
    it fits the time). Pushed both v1 at 14:16 UTC (GPU 81,798 / 75,600 s, pay-to-scale on, at the user's call).
    Expected: about 0.704 each; the wide one has the larger upside.
- 14:53 UTC: both commits COMPLETE (25 GLM segments verified, extra_features.py written, 3-row submissions ok).
  **Submitted ntl-lv704-gbm-c22 as #116 (sub 58565655) and ntl-lv704-gbm as #117 (sub 58565660)** at 14:54; with #115
  pending, 2 submissions are left on 11-19. #116 vs #117 measures the wider stage on the Fable-routed line; #115 vs #113
  measures it on NTL-40.
- 14:58 UTC Code tab (watcher): mzishran's "How the Ensemble Predicts" (ran 08:36, 1 vote) is second, below the 0.704.
  Same inputs; = the 0.704 with apex_postprocess changed: it keeps the GLM stage's moves from a GLM base winner to
  claude-fable-5 (stage Fable-vs-GLM logit gain >= 0.30 and >= 0.25 after) instead of resetting them to the residual's
  label, and drops the 0.704's post-stage probabilities for GLM winners' typography; plus a count chart. Score not
  exposed (<= 0.704 by the sort). Keeping the stage's moves out of GLM was not a lever on the kiro line (0.701 / ~0.697);
  not forked unless its score shows above 0.704.
- 18:20 UTC Code tab (watcher): bill123987's **ntl706w** (ran 11:50) and evgendvorkin's EDA notebook (ran 11:35) are
  listed with the 0.704. The LB CSV gives both teams 0.704 (mzishran 0.703), so the Code-tab bar is still > 0.704; ties
  are ordered by votes. ntl706w (sha 529d1d90, kept as kaggle/nlm/upstream_bill123987_ntl706w_1119.ipynb) = the 0.702
  soft typography with **one stage change: blend weight 1.25 W** (sanity guard 0.25 -> 0.32), and no Fable routing,
  post-stage probabilities or penalty 0.15. Plus two cells copied from our public 0.663 notebook (a chart and the
  mount check). So two different stage changes each took the soft typography from 0.702 to 0.704.
- **exp058** (experiments/exp058_stage_w_fable.py, outputs/exp058/run.log): exp050's W comparison rerun under both stage
  orders. Out of fold on the stand-in (0.6465); "vs his W 1" is his head at W 1 with the same order and cover:

  | order, cover | his W 1.25 | his W 1.5 | gbmpair W 1 | gbmpair W 1.25 |
  |---|---|---|---|---|
  | GLM mass, 0.15 | +0.0018 [-0.0004, +0.0041] | +0.0014 | +0.0037 | +0.0038 |
  | GLM mass, 0.22 | +0.0021 [-0.0004, +0.0048] | +0.0010 | +0.0063 | +0.0055 |
  | Fable routing, 0.15 | +0.0015 [-0.0000, +0.0033] | +0.0014 | +0.0033 | +0.0038 |
  | Fable routing, 0.22 | +0.0025 [-0.0000, +0.0055] | +0.0017 | +0.0055 | +0.0056 |

  - W 1.25 helps his head under both orders (its OOF size matches ntl706w's +0.002 on the LB). With gbmpair, W is flat.
    gbmpair's +0.003 to +0.006 OOF has been +0.000 on the LB three times.
  - The Fable routing alone is +0.0001 / +0.0007 OOF (cover 0.15 / 0.22). The OOF has no typography step, so the
    0.704's other two changes are not measured here.
- 18:24 UTC: built **ntl-lv704-w125** (kaggle/nlm/build_ntl40.py; code sha 46987849) = the public 0.704 with his head
  and only ntl706w's two stage lines (1.25 W, guard 0.32), so it merges the two public 0.704 recipes. The guard cannot
  trip at cover 0.15 anyway. Pushed v1 (GPU 82,301 / 75,600 s, pay-to-scale on). Expected: 0.704-0.706. Both changes
  are +0.002 on the LB from the same base, and they act on different steps (stage weight vs stage rows / typography).
- 18:30 UTC: ntl-lv704-w125 v1 commit COMPLETE at 18:29 (FAST_COMMIT, 25 GLM segments verified, 3-row submission ok;
  the pulled source has the 1.25 W, Fable routing and penalty 0.15 lines). **Submitted as #118 (sub 58574595)**; 1
  submission left on 11-19. Watcher p78/wait_fewer.sh 4 replaces wait_scores.sh 3, which would have tracked
  #116-#118 and missed #115.
- 19:17 UTC: user: "use kaggle gpu and continue you experiments on how we can beat the highest score of public
  notebooks. if you do so share it!" This is a standing go-ahead to publish any submission whose LB score beats the
  Code-tab top (0.704 now).
  - evgendvorkin's 0.704 = EDA cells + mzishran's fable_return in apex_postprocess (mzishran's own team: 0.703), so
    fable_return is about 0.703-0.704 and the same-code noise is about +-0.001.
  - Code-tab top 30 has nothing new above 0.704.
  - Built and pushed **ntl-lv704-w125-c22** (code sha d44a0b20; #118 + the 22% / 130k stage). It is committed only, for
    today's last slot, and is submitted only if #116 (c22) beats #117.
- **exp058 revert** (outputs/exp058/revert.log): the 0.704's apex_postprocess (corrected=False) sends every stage row
  whose result is not GLM back to its pre-stage label, so only moves into GLM count. Same table with that revert
  (pre-stage label = the stand-in's argmax):
  - his head W 1.25 vs W 1 under the routing: +0.0007 [-0.0007, +0.0022] at cover 0.15 and +0.0022 [+0.0000, +0.0048] at
    0.22;
  - gbmpair at W 1.5: +0.0029 / +0.0054;
  - the routing alone: +0.0004 / +0.0004.
  - The revert itself costs ~0.005 out of fold (0.6728 -> 0.6679). On the LB, though, keeping the stage's moves out of
    GLM lost on the kiro line (~0.697 vs 0.701), and fable_return is flat. So the OOF stage does not model the test's
    noisier GLM evidence on moves out of GLM; LB evidence ranks the stage changes, not this OOF.
- 19:23 UTC: ntl-lv704-w125-c22 v1 commit COMPLETE (FAST_COMMIT, 25 GLM segments verified, 3-row submission ok; the
  pulled source has cover 0.22 / 130k, 1.25 W, guard 0.32, Fable routing, penalty 0.15). Held for #116 vs #117.
- 19:56 UTC LB watcher: areebbb's team went 0.702 -> 0.703 (submission 13:42). Their notebook's latest version (ran 13:52,
  pulled to p78/dl_areebbb_1352) = the 0.704 with mzishran's fable_return in apex_postprocess, plus charts and a final
  file gate (neither changes predictions). fable_return now has three LB reads: mzishran 0.703, evgendvorkin 0.704,
  areebbb 0.703. That is flat to slightly below the 0.704, consistent with stage moves out of GLM not paying on the
  test. Not forked.
- 20:00 UTC: Claude Code stopped all three background watchers (Code tab, LB, scores) because the Mac was critically low
  on memory (vm_stat: ~11k free pages). Per the harness they are not restarted without the user. One-off check at 20:00:
  #115-#118 all still PENDING. ntl-lv704-w125-c22 (committed) waits for #116 vs #117.
- 20:02 UTC: kaggle/nlm/publish_lv704.py writes the public page for ntl-lv704-w125 / -w125-c22 if one beats the Code-tab
  top (variant, score, scored source, our other LB reads). Its parts:
  - our header (what changed, why, the OOF numbers, the LB A/B table, how it works, credits incl. bill123987 and
    estopadilla, Built with Llama);
  - a note before the GLM stage;
  - lightningv08's own intro and credits;
  - the scored code cells, asserted byte for byte.
  - It builds with placeholder scores; those test pages went to the Trash. Still PENDING at 20:02: #115-#118.
- 20:03 UTC, two Code-tab notebooks diffed against the soft 0.702 (team bests from the 18:20 LB CSV):
  - mathleteutd "GLM Scores Fable, Wider Budget" (11-18) = the soft + claude-fable-5 in the stage's selection classes
    (uncapped) + a time-adaptive budget (up to 120k token positions, cover 0.20, prefetch). Team best 0.702 over 110
    submissions. This is the second wider-budget read that did not beat its 0.702 base (lightningv08's c22
    apex-style-15 version was the first). So c22 has a weak prior; #116 vs #117 decides.
  - ozertuu "Residual Sibling Gating Apex Better!" (16:15) = the soft + a clean SVC4 staged next to the stock one,
    extra host-register passages, 4 more residual shape features, a 0.03 within-GLM residual gate. Team best 0.702.
    Not a lever.
- 20:08 UTC **exp059** (experiments/exp059_typography_rules.py, outputs/exp059/run.log): more typographic rules
  for apex_postprocess's last step.
  - Marker rates per label on Dhruv's 120k pool (nlm_pool_v5): straight '"' is used by GPT <= 0.1% and qwen 0.3% (Claude
    / GLM 14-21%); curly quotes never by Claude, GLM or gemini-3.1 / 3.6 / 3.7; the em dash by gemini-3.7-flash in 18%
    (other Gemini 0), so the public rule that penalises every Gemini label on '—' looked like it costs gemini-3.7.
  - Train disagrees on two of these: gemini-3.7's em dash rate is 0.01 in train (not 0.18), and the straight apostrophe
    is 5-11% in train's gpt-5.5 / terra / astra but ~1% in the pool. Pool typography is not the competition's.
  - Out of fold on the 0.704-style stage (his head, routing, cover 0.15, revert; W 1 and 1.25; penalty 0.15 / 0.05):
    the stand-in's predictions never break any rule. No rules = the public three = R3 without 3.7 = + curly-quote rule;
    the straight-quote rule changes 1-2 rows, both wrong (-0.0004 / -0.0007).
  - Dropped: the stack already respects typography; the public rules only matter where the real stack (pool-trained
    members) breaks them, which train cannot show.
- 20:09 UTC: #115-#118 still PENDING (one-off check; the watchers stay off, the Mac is at ~60 MB free).
  Decisions once they score:
  - **Tonight's last slot** (before 00:00 UTC): ntl-lv704-w125-c22 only if #116 (gbm + c22) > #117 (gbm). Otherwise
    hold the slot.
  - **Sharing:** publish (publish_lv704.py + quick_save.py, after re-reading the Code tab and checking every input is
    public) any of #116-#118 whose score is above the Code-tab top, 0.704 now.
  - **11-20 slate, by #118's result:**
    - \>= 0.705: W stacks on the routing. Try W 1.5 and w125-c22 if not used tonight.
    - 0.704: the two stage levers overlap (both add moves into GLM). Next try the 0.704's typography changes without the
      routing, plus W 1.25.
    - <= 0.703: W over-weights under the routing. Drop it on the 0.704 line.
- 20:10 UTC: free memory back to ~230 MB; restarted only the score watcher (p78/wait_fewer.sh 4, task buptzbo08:
  one API call every 5 min). The Code-tab and LB watchers stay off.
- 20:45 UTC: **#117 (ntl-lv704-gbm) scored 0.702** and **#115 (ntl-702-gbm-c22) 0.690**; #116 and #118 still PENDING.
  - #117: the gbmpair head on the Fable-routed 0.704 is -0.002. Its four LB reads are now +0.001 (graft), +0.000 (kiro),
    +0.000 (soft 0.702) and -0.002 (0.704). With the routing, the stage rows include Fable-heavy passages, where the
    trees' 18-class output may move rows into GLM that his head would not. Either way the head is retired on this
    line. Its +0.003-0.006 OOF never transferred.
  - #115 = #113 (0.690): the 22% / 130k stage is +0.000 on NTL-40.
  - Tonight's slot: w125-c22 still waits for #116 (gbm + c22) vs #117 (0.702). #116 > 0.702 means the wider stage helps
    on the routed line.
- 21:27 UTC user: "send submissions as much as you can that are promising that it will beat after your review and
  experiment". Plan: fill tonight's last slot and 11-20's five with a grid around #118 (the two public 0.704 recipes
  merged). build_ntl40.py's w_fork(w, wide, routing, penalty) replaces w125_fork; the w125 / w125-c22 builds are
  byte-identical (46987849 / d44a0b20). New builds, each differing from #118 in one place only (diffs checked):
  - **ntl-lv704-w15** (7793e91b): blend 1.5 W.
  - **ntl-lv704-w125-nof** (266fbaa5): no Fable routing (stage rows by GLM mass) = bill123987's ntl706w + the 0.704's
    typography changes. Out of fold the routing is only +0.0004, and with W 1.25 both levers add moves into GLM, so
    dropping it may not lose.
  - **ntl-lv704-w125-p05** (7ae33554): typography penalty 0.05 (the soft 0.702's and ntl706w's) instead of the 0.704's
    0.15.
  - Pushed -nof and -w15 at 21:29 (GPU 82,762 / 75,600 s, pay-to-scale on); -p05 follows (2 commits at a time).
  - Tonight's slot: w125-c22 if #116 >= 0.703, else w125-nof.
- 21:35 UTC: **#116 (ntl-lv704-gbm-c22) scored 0.702** = #117. The wider stage is +0.000 on the routed line, its 4th
  neutral LB read (apex-style-15's c22 version, mathleteutd, #115, #116).
  - p78/tonight_slot.sh then submitted **ntl-lv704-w125-nof as #119 (sub 58580358)**; 0 left on 11-19. -nof and -w15
    commits COMPLETE 21:34 (FAST_COMMIT, 25 GLM segments, 3 rows; pulled sources carry the intended lines). -p05 pushed
    21:34.
  - w125-c22 is dropped from the 11-20 slate: the wider stage reads neutral everywhere.
  - p78/midnight_1120.sh submits -w15 and -w125-p05 at 00:01 UTC 11-20 (each only if its commit is COMPLETE). The other
    3 slots wait for #118 (~02:30) and #119.
- 21:41 UTC: ntl-lv704-w125-p05 v1 commit COMPLETE (FAST_COMMIT, 25 GLM segments, 3 rows; source has the routing,
  1.25 W and penalty 0.05). Both midnight submissions (-w15, -w125-p05) are now ready.
- 00:01 UTC 11-20: p78/midnight_1120.sh submitted **ntl-lv704-w15 as #120 (sub 58584456)** and **ntl-lv704-w125-p05 as
  #121 (sub 58584482)**; 3 submissions left on 11-20, held for #118 (~02:30) and #119 (~05:30).
- 00:03 UTC 11-20: the score watcher now watches the latest 6 submissions (p78/wait_fewer.sh 6). With #120 / #121 in the
  list the old one (latest 4, started at 2 pending) would have waited for three of #118-#121. Pre-built the candidates
  for the 3 slots left on 11-20 (build_ntl40.py w_fork; earlier builds byte-identical):
  - **ntl-lv704-w135** (c26e4e62): #118 at 1.35 W (if W stacks on the routing);
  - **ntl-lv704-w11** (e0c11fc2): #118 at 1.1 W (if 1.25 W overshoots on the routed line);
  - **ntl-lv704-w125-nof-p05** (dcaacade): no routing, penalty 0.05 = ntl706w (0.704) + only the 0.704's post-stage
    probabilities for GLM winners.
  - GPU 3,285 / 75,600 s (the reading dropped from 82,762: a quota reset since 21:29 UTC 11-19; pay-to-scale on).
    w135 pushed 00:03; the other GPU batch slot is held by another session, so p78/push_queue.sh pushes -nof-p05 then -w11
    as slots free.
- 00:21 UTC: -w135, -w125-nof-p05 (pushed 00:10) and -w11 (00:16) v1 commits COMPLETE: FAST_COMMIT, 25 GLM segments
  verified, 3-row submission, no traceback; the pulled sources carry 1.35 W / routing / 0.15, 1.25 W / GLM-mass order /
  0.05 and 1.1 W / routing / 0.15. All three can be submitted once #118 picks the direction.
- 00:47 UTC 11-20: **#118 (ntl-lv704-w125) scored 0.704** = the 0.704 and ntl706w. The 1.25 W blend and the Fable
  routing are each +0.002 from the soft 0.702 but do not stack: both only add moves into GLM, after the revert. The
  W / routing / typography grid on this stage is flat at 0.704 (#119-#121 pending), so the rest of 11-20 goes to a
  lever that changes the stage's evidence itself: exp060 tests longer likelihood cuts.
- 00:47 UTC 11-20: **#118 (ntl-lv704-w125) scored 0.704** = the 0.704 and ntl706w. The 1.25 W blend and the Fable
  routing are each +0.002 from the soft 0.702 but do not stack: both only add moves into GLM, after the revert. The
  W / routing / typography grid on this stage is flat at 0.704 (#119-#121 pending), so the rest of 11-20 goes to a
  lever that changes the stage's evidence itself: exp060 tests longer likelihood cuts (the train scores cover full
  texts: median 130 tokens, 38% longer than the stage's 160-token cut, 11% longer than 256).
- 00:50 UTC **exp060** (experiments/exp060_glm_ll_cut.py, outputs/exp060/run.log): a longer likelihood cut for the
  0.704's GLM stage. estopadilla's head reads the first 160 tokens ("ll_trunc/L160"). Our train scores (ntl-glmll, the
  same segrun at 512) cover full texts, so his recipe (54 features, C 0.05) was refitted out of fold at each cut. Stage
  as exp058 revert: the stand-in, Fable routing, cover 0.15 (404 rows, 40% longer than 160 tokens), W 1 / 1.25.
  - The head alone (18-class accuracy) gains with the cut: L160 0.190, L192 0.200, L224 0.210, **L256 0.215**, L320
    0.222, L512 0.221. On texts longer than 160 tokens: 0.204 -> 0.241 (L256) -> 0.259 (L320).
  - After the stage (only moves into GLM count), vs L160 at the same W: W 1: L224 +0.0004, **L256 +0.0015 [-0.0004,
    +0.0033]**, L320 +0.0004; W 1.25: every cut +0.0000 to +0.0004. 12-19 rows differ. The stage barely uses the better
    evidence (it is saturated: exp051), so this is a weak lever OOF.
  - Still the only lever left that improves the stage's evidence rather than its weighting: the test-time GLM features
    are noisier than train's (decode neighbours, exp051), and more tokens average that noise down. LB read worth one
    slot.
- 00:52 UTC: built **ntl-lv704-l256** (build_ntl40.py cut_fork, code sha 1f33c46f) = the public 0.704 (W 1, routing,
  penalty 0.15) with only: the head = his recipe refitted on our train scores at L256 (exp060 export; our L160 refit
  matches his head at coef corr 0.994), and the stage's token budget 90k -> 130k so the 15% cover still binds (~100k
  token rows expected on ~4,000 passages; our c22 builds ran 130k through the hidden rerun; our ntl-glmll train runs
  used the same segrun at 512 tokens, seq-batch 8). The stage asserts the test cut = the head's max_text_tokens.
  Pushed v1 (GPU 6,920 / 75,600 s).
- 00:57 UTC: ntl-lv704-l256 v1 commit COMPLETE (FAST_COMMIT, 25 GLM segments, 3 rows; source as built). **Submitted as
  #122 (sub 58587458)**; 2 left on 11-20, held for #119-#121 (W 1.5, no routing, penalty 0.05 reads).
- 03:38 UTC: **#119 (ntl-lv704-w125-nof) scored 0.703**. Without the Fable routing, the 0.704's typography changes
  (post-stage probabilities for GLM winners, penalty 0.15) on ntl706w read -0.001. So the routing is the part of the
  0.704 that carries its gain, and w125-nof-p05 (ntl706w + post-stage probabilities) is dropped. The 2 slots left on
  11-20 wait for #120 (W 1.5) and #122 (L256).
- 03:45 UTC: pre-built **ntl-lv704-l320** (code sha 307b25a4; exp060 export 320; budget 130k) as #122's follow-up, to be
  committed only if #122 (L256) reads above 0.704. exp060: L320 has the best head alone (0.222) but only +0.0004 after the
  stage.
- 06:09 UTC: **#120 (ntl-lv704-w15) scored 0.704**. On the routed line W 1 / 1.25 / 1.5 all read 0.704: the blend
  weight is flat, so -w135 / -w11 (committed) are dropped. The routing carries the 0.704's gain (#119), so its
  coefficient is next (exp061).
- 06:10 UTC **exp061** (experiments/exp061_routing_coef.py, outputs/exp061/run.log): the routing coefficient out of
  fold (his head, cover 0.15, revert), vs the public 0.35 capped. W 1: coef 0 -0.0004, 0.2 +0.0003, **0.5 +0.0007
  [+0.0000, +0.0019]** (2 rows differ, 7 new stage rows), 0.75 / 1.0 +0.0000, uncapped 0.35 / 0.75 -0.0004; W 1.25 the
  same. At most 7 rows move: the OOF stage cannot see what the routing does on the LB (+0.002 there), as for W.
- 06:11 UTC: built and pushed **ntl-lv704-r05** (code sha 05affdab) = the public 0.704 with only the routing
  coefficient 0.35 -> 0.5 (W 1, guard 0.25, penalty 0.15 unchanged). A candidate for the 2 slots left on 11-20, with
  #122's follow-up (l320, built, not committed) if L256 beats 0.704. GPU 17,177 / 75,600 s.
- 06:16 UTC: ntl-lv704-r05 v1 commit COMPLETE (FAST_COMMIT, 25 GLM segments, 3 rows, no traceback; the pulled source has
  coefficient 0.5 and otherwise the 0.704's lines: guard 0.25, budget 90k, W 1, penalty 0.15). Ready to submit.
- 06:17 UTC: **submitted ntl-lv704-r05 as #123 (sub 58599266)**; 1 left on 11-20, for #122's follow-up or the next read.
- 06:27 UTC: **#121 (ntl-lv704-w125-p05) scored 0.704** = #118. On the routed 0.704 line the blend weight (1 / 1.25 / 1.5)
  and the typography penalty (0.15 / 0.05) are all flat at 0.704; only dropping the routing moved it (0.703). Pending:
  #122 (L256), #123 (routing 0.5).
- 06:30 UTC Code tab (top 25 by score; the API gives no scores) + public LB CSV (p78/lb/0620): the score-ordered top
  is evgendvorkin, lightningv08, areebbb, bill123987 (teams all 0.704; the order inside the tie is neither votes nor
  date, so likely the unrounded score), then asteriospanoras "0.704 | Which LLMs Look Alike?" (team best 0.703, so the
  notebook is <= 0.703), mzishran (0.703), wkdbskwsm (0.703). Nothing public above 0.704: the share bar stays > 0.704.
  mathleteutd's two new "Looser Fable Return" notebooks (05:29 / 05:34) rank below the 0.702s (team 0.702). Our team
  reads 0.704 (rank 209). Private teams moved overnight (eeshsaxena / aifycer 0.703 -> 0.707, QCJin1 0.702 -> 0.705);
  none of their notebooks is public.
- 07:03 UTC: **#122 (ntl-lv704-l256) scored 0.706**: +0.002 over the 0.704 and over every blend-weight / penalty read
  on it (#118, #120, #121 all 0.704). The longer likelihood cut is the first stage change on this line that moves the
  LB (exp060 OOF: +0.0015 at W 1; head alone 0.190 -> 0.215). Above the Code-tab top (0.704): published per the user's
  rule (below). Today's last slot: ntl-lv704-l320 (pushed 07:03) to read the cut's direction.
- 07:07 UTC: **published #122** as
  [0-706-glm-fable-routing-256-token-likelihood](https://www.kaggle.com/code/omerfarukmerey/0-706-glm-fable-routing-256-token-likelihood)
  ("0.706 | GLM Fable Routing + 256-Token Likelihood"), per the user's standing rule (share a submission that beats the
  Code-tab top). Checks first:
  - Code tab re-read at 07:07: top teams still 0.704.
  - visibility_of.py: all 44 inputs public (26 datasets, 9 kernels, 9 models; the 429 rate limit hid the last five
    models on the first try).
  - publish_cut.py: the scored v1 code cells byte for byte. Our header covers what changed (head refit at 256, budget
    130k), why (exp060 numbers, test-time GLM noise), the LB A/B table (0.702 / 0.704 / ntl706w / our five reads /
    0.706), how the head was fitted (snippet), how it works, credits (lightningv08, estopadilla, jamesliebel,
    bill123987, lightningv08's own list, Built with Llama). A stage note sits before the GLM cells.
  - quick_save.py: QUICK_SAVE v2, public, title changed; Kaggle re-slugged the kernel from the title (the old slug
    ntl-lv704-l256 now 404s, so kaggle/nlm/ntl-lv704-l256/kernel-metadata.json no longer points at it).
- 07:08 UTC: ntl-lv704-l320 v1 commit COMPLETE (FAST_COMMIT, 25 GLM segments, 3 rows; source as built). **Submitted as
  #124 (sub 58601185)**; 0 left on 11-20. Pending: #123 (routing 0.5), #124 (L320).
- 07:12 UTC: pre-built for 11-21 (not committed yet):
  - **ntl-lv704-l224** (code sha 4ac6190f; exp060 export 224): brackets the 0.706 from below;
  - **ntl-lv704-l256-r05** (13395faf): #122 + routing coefficient 0.5, to be used if #123 (r05) reads above 0.704.
  - #123 (~12:15) and #124 (L320, ~13:10) pick the 11-21 slate. Other candidates on the L256 line: W 1.25 (flat on the
    L160 line), a wider cover now that the evidence is better (needs a time check: 130k positions is the proven budget).
- 12:52 UTC: **#123 (ntl-lv704-r05) scored 0.699**, -0.005 vs the 0.704: raising the routing coefficient 0.35 -> 0.5
  (exp061: 7 more stage rows on train, +0.0007 OOF) costs far more than the same-code noise. The test's Fable passages
  routed into the stage are moved into GLM wrongly (the stage keeps only moves into GLM). The OOF stage misjudges the
  routing's sign at 0.5, as it misjudged W. Coefficient 0 (0.703 / 0.704 reads) and 0.35 (0.704) are the safe side; a
  smaller coefficient (0.2) on the L256 line is the only routing move left. ntl-lv704-l256-r05 dropped. Pending: #124 (L320).
- 13:00 UTC exp060 C sweep (experiments/exp060_c_sweep.py, outputs/exp060/c_sweep.log): his recipe at L256, C 0.01-0.5,
  head alone out of fold. C 0.05 (his) has the lowest log loss (2.419; L160 2.503) and the best stage read (+0.0015);
  GLM-vs-rest AUC is flat 0.848-0.852 for C >= 0.02 (L160 0.843). The refit keeps C 0.05: no C variant.
- 15:08 UTC: **#124 (ntl-lv704-l320) scored 0.706** = #122 (L256): only 1% of the stage's rows are longer than 320
  tokens (11% longer than 256), so 320 is in effect the full text and longer cuts cannot add more.
- 22:55 UTC Code tab + LB CSV (p78/lb/2255): the cut spread.
  - **sanpier "0.709 | 320-Token GLM Likelihood + Qwen Ensemble"** (16:56, team 0.709): the new public top.
  - lightningv08 "0.706 | 256-Token GLM + Fable" (14:22, team 0.706) and areebbb 0.706: our published cut, on their bases.
  - asteriospanoras's "0.709" title is not its team's score (0.706).
  - Share bar now **> 0.709**.
- sanpier's 0.709 (pulled to p78/dl_sanpier_709, static diff only) = the soft 0.702 + the 130k budget + **his own
  320-token refit** of estopadilla's recipe (coef corr 0.91 with ours: his own GLM train run), nothing else. No Fable
  routing, no post-stage probabilities, penalty 0.05, W 1. But his head ships **entropy_ref 2.368** (estopadilla's /
  ours: 0.569). v1_stage.py tempers the stack to entropy_ref (T') and blends zl + (W / T') ll. On the stand-in, T'
  is 0.429 vs 2.730, so his blend is **~6.4x stronger** (w 2.33 vs 0.37). Our W 1-1.5 reads only probed 1-1.5x.
- **exp062** (experiments/exp062_blend_strength.py, outputs/exp062/run.log): w swept 1-13x out of fold, L160 / L320,
  vs L160 at 1x (revert).
  - GLM-mass order: L320 2x +0.0029 [+0.0000, +0.0062], 3x +0.0022, 4.5-9x +0.0014, 13x +0.0002; L160 peaks at 4.5x
    (+0.0029).
  - Fable routing: L320 2x +0.0033, 3x +0.0029, 6.4x +0.0025, 9x +0.0028; L160 4.5x / 13x +0.0036.
  - A stronger blend helps up to ~2-4.5x and is flat beyond. sanpier's 6.4x sits on the plateau. ntl706w's 1.25 W
    (+0.002 on the soft) agrees in sign.
- 22:59 UTC: built for 11-21 (build_ntl40.py head_fork; mean_head folds each head's scaler into its coefficients,
  exact to 2e-15). All four: 130k budget, 320-token heads.
  - **ntl-s702-l320e** (88eecc18): the soft + the mean of our and sanpier's L320 heads (two independent GLM train runs:
    less train-run noise), sanpier's entropy_ref, W 1.
  - **ntl-s702-l320s** (14350937): the soft + our L320 head with sanpier's entropy_ref (= his 0.709 with our head).
  - **ntl-s702-l320e-w05** (612b412b): -l320e at W 0.5 (~3x, the OOF peak).
  - **ntl-lv704-l320e** (424c8c6f): the 0.704 (routing) + the mean head: routing under the strong blend.
  - Pushed through p78/push_queue.sh (GPU 17,671 / 75,600 s; the quota refreshes 00:00 UTC). Earlier builds
    byte-identical. A published winner must credit sanpier for the head and the entropy_ref finding.
- 23:10 UTC: all four v1 commits COMPLETE (FAST_COMMIT, 25 GLM segments, 3 rows, no traceback). Pulled sources are
  byte-identical to the builds. p78/midnight_1121.sh submits them at 00:01 UTC 11-21 (order -l320e, -l320s,
  -l320e-w05, lv704-l320e). The 5th slot is held for the first reads (blend strength).
- 00:02 UTC 11-21: p78/midnight_1121.sh submitted **#125 ntl-s702-l320e (58640560), #126 -l320s (58640589), #127
  -l320e-w05 (58640616), #128 ntl-lv704-l320e (58640646)**; 1 slot left on 11-21, held for these reads.
- 00:20 UTC: kaggle/nlm/publish_head.py writes the public page for #125-#128 if one beats the Code-tab top (> 0.709).
  - Its header covers: what changed, the blend strength (entropy_ref -> T' -> w, sanpier's finding, exp062), why two
    heads are averaged (-e variants), the LB A/B table (0.702 / 0.704 / ntl706w / our 0.706s / sanpier 0.709 / this
    round), how the heads were fitted, how it works, credits (sanpier first, lightningv08, estopadilla, jamesliebel,
    bill123987, Built with Llama), and running it.
  - It asserts the scored code cells equal the build. Placeholder-score test pages went to the Trash.
- 00:40 UTC: pre-built the 5th-slot candidates (not committed): **ntl-s702-l320e-w03** (deab15e6; ~2x) and
  **ntl-s702-l320e-w15** (7772b840; ~10x). The first reads choose the side. publish_head.py knows both.
- 01:40 UTC 11-21: committed ntl-s702-l320e-w03 v1 (5th-slot candidate); -w15 was dropped from the queue once exp063
  pointed elsewhere.
- **exp063** (experiments/exp063_cover_strength.py, outputs/exp063/run.log): stage cover x blend strength at L320, out of
  fold (GLM-mass order and Fable routing, revert), vs L320 at cover 0.15 and 6.4x (sanpier's 0.709 recipe).
  - At 1x the cover is flat: 0.15 -> 0.22 gives +0.0011 (soft). This matches the LB, where the earlier 22% / 130k
    versions read the same as their 15% bases.
  - Under a stronger blend the cover pays (soft):

    | strength | cover 0.16 | cover 0.18 | cover 0.20 | cover 0.22 |
    |---|---|---|---|---|
    | 2x | +0.0034 | +0.0049 [+0.0011, +0.0089] | +0.0052 | +0.0056 |
    | 3x | +0.0030 | +0.0052 [+0.0015, +0.0093] | +0.0059 | +0.0063 |
    | 6.4x | +0.0022 | +0.0045 [+0.0015, +0.0078] | +0.0041 | +0.0034 |

    Fable routing gives +0.0026 to +0.0059 at 0.18-0.22. Cover 0.10-0.12 loses at every strength.
  - Work bound: estimated token rows on 4,000 test texts (train lengths, L320):

    | cover | token rows |
    |---|---|
    | 0.15 | ~115k |
    | 0.16 | ~123k |
    | 0.18 | ~136k |
    | 0.20 | ~150k |
    | 0.22 | ~163k |

    The stack writes its logits at ~6.7 h, and the stage costs ~3,170 s + 0.0312 s per row (estopadilla's cost model),
    so 130k ends near 8.8 h. Raising the budget is too close to the 9 h limit. Instead the cover cap goes to 0.20 and
    the proven 130k budget binds first (~17%; as the lv704-gbm-c22 / apex-style-15 runs at 130k, which completed).
- 01:50 UTC: built (build_ntl40.py head_fork(cover=0.20); one changed line each vs its 15% build; earlier builds
  byte-identical):
  - **ntl-s702-l320e-c20** (5f1eb774): #125 + cover cap 0.20.
  - **ntl-s702-l320e-w05-c20** (f62ed745): #127 + cover cap 0.20.
  - **ntl-s702-l320e-w03-c20** (b5360093): -w03 + cover cap 0.20.
  - All three pushed through p78/push_queue.sh (GPU 3,891 / 75,600 s this week). The 5th 11-21 slot goes to the
    c20 variant at the strength #125 / #127 favour.
- 01:56 UTC: v1 commits COMPLETE for ntl-s702-l320e-c20, -w05-c20, -w03-c20 and -w03 (FAST_COMMIT, 25 GLM segments,
  3 rows, no traceback; pulled code == build). The 5th 11-21 slot waits for #125 (6x) vs #127 (3x): the c20 variant
  at the better strength goes in then. Waiting costs nothing, since the next slots open at 00:00 UTC 11-22 anyway.
- 05:39 UTC: **#126 ntl-s702-l320s = 0.709**. That is the soft + our own 320-token head with sanpier's entropy_ref
  (~6x), and it reproduces his 0.709 with an independent train run. So the stronger blend is the lever, not his head's
  noise. It ties the Code-tab top (> 0.709 needed), so nothing is shared. #125, #127 and #128 are still pending;
  watcher re-armed (wait_fewer.sh 6).
- 05:45 UTC: Code tab + LB CSV (p78/lb/0545).
  - New first: **areebbb "0.709 | Fingerprints + Sibling Specialis..."** (20:59 11-20). The **team is at 0.711** (last
    submission 20:43), so the notebook itself may be 0.709 (title) or 0.711. Without the browser the share bar is taken
    as **> 0.711** until it can be read.
  - Second: ozertuu "LoRA + Qwen3.8-27B Starter Notebook" (team 0.709) = sanpier's 0.709 with docstrings rewritten.
  - sanpier, asteriospanoras and orel1986 teams are all at 0.709.
- Static diff (p78/funcdiff.py; visual cells skipped) of areebbb's notebook vs our ntl-lv704-l320e (#128): the same
  0.704 line (Fable routing, penalty 0.15, 130k) with:
  - sanpier's head alone (ours: the mean head);
  - the 0.704's post-stage probabilities for GLM winners removed;
  - a "fable_return" rule (kchuang's tok256 on fable_return): the stage's move to claude-fable-5 is kept, not
    reverted, when the stack's argmax was GLM and the fable-minus-GLM margin rose by >= 0.30 to >= 0.25.
  - Plus visual cells (off in the rerun) and a final format gate.
  #128 reads our near-twin of it. Their 0.711 is probably a variant they have not published.
- 05:55 UTC: **#125 ntl-s702-l320e = 0.708** (mean head, ~6x) vs #126's 0.709 (our head) and sanpier's 0.709 (his
  head). Averaging the two heads did not pay (-0.001, noise level). Built c20 on #126's head as well: the -c20 variant
  then reads the cover against a 0.709 base in one line:
  - **ntl-s702-l320s-c20**: #126 + cover cap 0.20.
  - **ntl-s702-l320s-w05-c20**: our head at W 0.5 (~3x) + cover cap 0.20.
- 06:13 UTC: v1 commits COMPLETE for ntl-s702-l320s-c20 (code sha 04464973) and -l320s-w05-c20 (a66420c3)
  (FAST_COMMIT, 25 GLM segments, 3 rows, no traceback; pulled code == build). publish_head.py knows both.
  Waiting on #127 (3x) for the 5th slot.
- 06:15 UTC: **#128 ntl-lv704-l320e = 0.710**, our best. It is lightningv08's 0.704 (Fable routing, post-stage
  probabilities for GLM winners, penalty 0.15) + the mean 320-token head at ~6x. The soft line with the same head
  scored 0.708 (#125), so the 0.704's stage changes still add +0.002 under the strong blend.
  - 0.710 is above sanpier's 0.709. areebbb's team is at 0.711, and whether their Code-tab-leading notebook (titled
    0.709) scored 0.709 or 0.711 decides whether 0.710 can be shared.
  - The 5th slot now goes to #128 + cover cap 0.20 (one line): ntl-lv704-l320e-c20.
- 06:22 UTC: areebbb's notebook score is still unreadable: the page via WebFetch shows only its "0.709" title, the
  Kaggle SDK has no score field, and the browser extension is not connected. So the share bar stays > 0.711 and the
  0.710 is not published.
  - The 0.710 page is ready: kaggle/nlm/publish/ntl-lv704-l320e/ (publish_head.py from the pulled v1 source; the A/B
    table includes #125 / #126). The ens section now says that the averaging is neutral on the LB.
  - visibility_of.py: 34 inputs public, 10 HTTPError (rate limit; they read public a minute earlier). Re-run before
    any publish.
  - Pushed ntl-lv704-l320e-c20 (ef04e040) and -w05-c20 (d95c4cb2): #128 + cover cap 0.20, at 6x / 3x.
- 06:26 UTC: **#127 ntl-s702-l320e-w05 = 0.707** (mean head, ~3x) vs #125's 0.708 (~6x). On the LB the 3x blend is no
  better than 6x; exp062's OOF had preferred 2-4.5x.
  - Round summary, all at L320 and 130k:

    | submission | base | head | blend | LB |
    |---|---|---|---|---|
    | #127 | soft | mean | 3x | 0.707 |
    | #125 | soft | mean | 6x | 0.708 |
    | #126 | soft | ours | 6x | 0.709 |
    | sanpier | soft | his | 6x | 0.709 |
    | #128 | 0.704 | mean | 6x | **0.710** |

  - The 5th 11-21 slot: **ntl-lv704-l320e-c20** (#128 + cover cap 0.20), queued for a GPU slot since 06:16. Submit
    when the commit completes and verifies.
- 06:28 UTC: dropped the ntl-lv704-l320e-w05-c20 push (3x lost on the LB). Built 11-22 candidates on the 0.710 line
  (each 1-2 cells vs #128):
  - **ntl-lv704-l320s** (fc2c9edd): our head alone.
  - **-l320s-c20** (236dba7f): our head alone + cover cap 0.20.
  - **ntl-lv704-l320e-w15** (6726e643): ~10x.
  - **-w15-c20** (6e98944d): ~10x + cover cap 0.20.
  The -c20 read picks between them. They are pushed after today's c20 commit clears.
- 06:42 UTC: **#129 ntl-lv704-l320e-c20** submitted (sub 58654544) = #128 + cover cap 0.20 (one line). The commit
  completed at 06:41 (FAST_COMMIT, 25 segments, no traceback; pulled == build). 0 slots left on 11-21. If it scores
  > 0.711 (> 0.710 if areebbb's notebook turns out to be 0.709), it gets published with publish_head.py (variant to
  be added).
- 06:43 UTC: publish_head.py knows #129 (ntl-lv704-l320e-c20) and the four 11-22 candidates.
  - The cover section of the routing variants quotes exp063's Fable-routing numbers, keyed by (soft order?, W).
  - A guard stops a never-submitted variant from borrowing a scored submission's number.
  - The 0.710 page (publish/ntl-lv704-l320e) was rebuilt with #127 in its A/B table.
  - Pushing the 11-22 candidates through p78/push_queue.sh (GPU 22,984 / 75,600 s, incl. the shared casmi26 runs).
- 10:05 UTC: the four 11-22 candidates committed (06:43-08:51 pushes; complete by 10:02). Each checks out:
  FAST_COMMIT, 25 GLM segments verified, no traceback, 3 rows, pulled == build.
- 10:06 UTC: **exp064** (experiments/exp064_fable_return.py) scores areebbb's "fable_return" rule out of fold at L320
  under Fable routing. The rule keeps a stage GLM->Fable flip in revert mode when the margin rose >= 0.30 and ends
  >= 0.25. It is compared with plain revert and with no revert (#128's post-stage probs), at covers 0.15/0.20 and
  6.4x/9.6x.
- 10:05 UTC Code tab: **estopadilla's "0.716 | Robust GLM-5.3 Likelihood + User Prefix"** now tops it (his team 0.717
  on the LB CSV); areebbb's notebook is renamed 0.711 (team 0.711). Our team: 0.710. **Share bar now > 0.716.**
  - Pulled to p78/dl_estopadilla_716. The V1 payload (base64 tar, sha 8e955eb2) is saved unchanged in
    kaggle/glmll/v1src716/.
  - It is the 0.701 (alexchilton v29 = kiro v44) with only the V1 cells changed:
    1. The stage keeps the top texts that fit instead of falling back: time planner to 8.8 h, cap 30%, and
       run_pipeline S14 shrinks on an overrun.
    2. GLM reads each text after `[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>Write a single paragraph of about
       {n_words} words, with no title or headings.<|assistant|><think></think>` (prvsiyan's idea). The 160-token member
       was refit on train features under that prefix (C 0.05, W 1.5, entropy_ref 0.569, prefix_rows 30). His OOF:
       0.7028 -> 0.7168.
  - Inputs = our 0.710's plus estopadilla/ntl-glm-prefix-ab (its ntl-segrun build, sha a9e071e1, and the prefix train
    scores). The docker image is the same.
- 10:10 UTC: **exp064** done (outputs/exp064/run.log). Plain revert (#128's apex: the stage's non-GLM calls go back to
  the residual) plus areebbb's fable_return, vs plain revert:
  - 0.15 / 6.4x: +0.0027 [+0.0000, +0.0056]
  - 0.20 / 6.4x: +0.0030 [+0.0004, +0.0059]
  - 0.15 and 0.20 / 9.6x: +0.0019
  - The thresholds barely bind: 27-30 flips, ~40% right, against base GLM calls that were right less often.
  - No revert at all is -0.000 to -0.011 vs revert.
- 10:15 UTC: exp065 (experiments/exp065_user_prefix.py) on ntl-glm-prefix-ab's latest output gave no usable read. The
  output holds only 1,899 train texts, with 0 glm-5.3-flash, 4 glm-5.3 and 2 claude-fable-5: the stage's classes were
  in the earlier 800-text run, and the API serves only the latest output.
  - The script is kept for the full run below.
- 10:12-10:14 UTC: **ntl-glmllp-{glm53,flash}** (build_glmll.py `prefix`): all 2,699 train texts under the 0.716's
  prefix with its run_pipeline.py and ntl-segrun (sha-checked), test-time image, cut 512.
  - glm53 pushed 10:12. flash is queued: the casmi26 kernels hold the other GPU slot.
  - GPU 29,331 / 75,600 s before these two.
- 10:16 UTC: built the port of the 0.716's stage onto #129 (build_ntl40.py `prefix_fork`):
  - What changes: the 0.716's run_pipeline.py (one line so it takes our pinned segment list); its prefix, user turn and
    prefix rows in v1_stage.py; its ntl-segrun (sha assert); its prefix member unchanged (W 1.5).
  - Unchanged: 130k rows, cover cap 20% (on train lengths 130k reaches ~21.6% at 160 tokens + 30 prefix rows, so the
    cap binds at ~121k rows), the 0.704's routing and typography.
  - **ntl-lv704-p160-c20** (code 8211d2ae) and **-fr** (c0f3c17e: + fable_return). Queued for commit.
  - Every cell compiles; the earlier builds are unchanged.
  - The commit's fast path does not run the stage. The prefix path (run_pipeline S14 + binary) runs in the train
    kernels above.
- 12:43 UTC: a DNS outage at 11:48-11:49 failed the pushes of ntl-glmllp-flash, ntl-lv704-p160-c20-fr and -c20 (none
  ran). Requeued in that order with push_queue2.sh, which retries network errors. ntl-glmllp-glm53 is still running.
  GPU 39,034 / 75,600 s.
- 13:05 UTC: **#129 ntl-lv704-l320e-c20 scored 0.705** vs #128's 0.710 (identical but for the stage's cover cap, 0.15
  -> 0.20, ~17% of texts under the 130k budget). exp063 had it +0.003 OOF. The 2% extra texts cannot flip that many
  rows by themselves, so most of it is the GLM stage's LB noise (decode neighbours change with the selection), but it
  is not a gain either. Read for the port candidates (both at cap 0.20): add a 15%-cap hedge. estopadilla's 0.716
  plans its cover from the time left after S10 (8.8 h deadline, cap 30%, his V1_COST constants), so his scored cover
  is unknown, likely well above 20%.
- 13:08 UTC: port hedges at the 15% cap (#128's): **ntl-lv704-p160** (code 439ab513) and **-fr** (f25eaba4), equal
  to the -c20 builds but for --max-cover (nbdiff: one line). Earlier builds unchanged (sha). Queued for commit
  (push_queue2.sh). 00:00 plan: the four ports (2 covers x fable_return), plus one exp065-tuned build if it beats
  the member as is.
- 13:18 UTC: **ntl-glmllp-glm53 COMPLETE** (13:15). All 2,699 train texts were scored under the 0.716's user-turn prefix,
  474,046 rows in 772 s of compute, no errors. Token counts equal the old run's on every text. ntl-glmllp-flash was
  pushed at 13:15 (~1.9 h).
  Preliminary (scratchpad glm53_only.py, old Flash + new GLM-5.3, out of fold; both heads use C 0.05, so the
  "C0.05" rows repeat):
  - GLM-5.3 alone: 160 tokens 0.137 -> 0.151; 320 tokens 0.168 -> 0.172.
  - Flash + GLM-5.3: 160 tokens 0.190 -> 0.200; 320 tokens 0.222 -> 0.226.
  - In the stage vs our 0.710's (old+old 320, cover 0.15, 6.4x, Fable routing, revert):
    - old Flash + new GLM-5.3 at 160: +0.0030 [-0.0019, +0.0078] at 0.15 / 6.4x; +0.0067 at 0.20 / 3x.
    - at 320: +0.0015 at 0.15 / 6.4x.
  - Under the prefix the 160 cut is as good as 320, in line with his choice. Gains are within noise so far; the full
    exp065 waits for Flash.
- 16:27 UTC: ntl-glmllp-flash has been QUEUED on Kaggle since its 13:15 push, and the user's casmi26-om-fw2d10o95
  since 12:00. Nothing of ours is running, and the quota is fine (40,990 / 75,600 s), so the wait is Kaggle's. The two
  queued sessions fill the account's 2-GPU batch, so the four port commits (bd1op5in2, bz65dr00d) cannot push yet;
  both queues keep retrying. The API has no cancel, and deleting a kernel needs the user's confirmation, so Flash
  stays in the queue.
- 20:08 UTC: **ntl-glmllp-flash COMPLETE** (20:04, after ~6 h in Kaggle's queue). **exp065** (outputs/exp065/run.log),
  out of fold by prompt.
  - Token counts equal the old runs'. Under the prefix, lp_mean moves 0.36 nats (Flash) and 0.24 (GLM-5.3).
  - Heads alone: old160 0.190, old320 0.222; new160 0.208, new256 0.231, new320 0.239.
  - His member on our new160 features agrees with our all-train refit on 77.5% of argmaxes (in-sample 0.262 vs
    0.258): it transfers to our run.
  - Vs our 0.710's stage (old320, 0.15, 6.4x, Fable routing, revert; 0.6705):
    - new160 (his recipe), revert: 0.15 +0.004-0.006; 0.20 +0.009-0.010, flat in strength 1.5x-9.6x.
    - new160, fable_return: +0.0015-0.0025 more everywhere (0.20 1.5x +0.0111 [+0.0048, +0.0178]).
    - new320 > new256 > new160 by +0.002-0.004. new320 0.20 3x return +0.0152 [+0.0085, +0.0212]; at 0.18 (where
      130k rows bind at 320 tokens) +0.0134.
    - 3x is new320's peak (1.5x +0.0137, 6.4x +0.0119 at 0.20 return).
    - Old heads: return +0.0027 over revert (old320 0.20 6.4x: +0.0060 vs +0.0033), as in exp064.
  - OOF prefers 0.20-0.25 cover for the new heads (+0.005 over 0.15), but #129 read cover -0.005 on the LB. The 0.716
    (up to 30%) scored 0.716 and 0.715, so the prefix member at wide cover holds on his base.
  - Exported heads/prefix_new160.json and prefix_new320.json (all train, his prefix keys, cut set).
- 20:08 UTC: builds **ntl-lv704-p320-fr** (code 0b7c5262; our new320 refit, W 3, 130k rows, cap 0.20 -> ~18%,
  fable_return) and **-w64** (510e68bc; W 6.4, the 0.710's strength). Only the head JSON and one comment differ from
  -p160-c20-fr (nbdiff); earlier builds unchanged. Queue (b8zq07aho): p320-fr, p160-fr, p320-fr-w64. Dropped p160
  (15%, revert: OOF +0.0045, the weakest). Kaggle: p160-c20-fr queued since 17:20; p160-c20 pushed 20:05. GPU 48,148
  / 75,600 s.
- 20:11 UTC: midnight_1122.sh (b9pfhuqz4) is armed. From 00:01 UTC 11-22 it submits each candidate's v1 once its
  commit is COMPLETE and verify_commit.py passes, best first among those ready:
  - order: p320-fr, p160-c20-fr, p320-fr-w64, p160-c20;
  - verify_commit.py checks that the pulled code sha equals the local build, the log has no traceback and shows
    FAST_COMMIT, and the parquet is 3 x [id, model]. It passed on #129's commit and failed a swapped notebook;
  - at most 4 submissions dated 11-22: the 5th waits for the first scores, with p160-fr (15%) as the cover hedge.
- 20:45 UTC: **ntl-lv704-p160-c20-fr and -c20 commits COMPLETE** (20:43). verify_commit.py OK for both: pulled code
  equals the build, no traceback, FAST_COMMIT, 3 rows. "Verified 25 GLM segments, CUDA runtime and two tokenizers"
  ran with the prefix-ab binary (its sha is asserted in the setup cell). The setup smoke test uses the old 13-row
  prefix, as the 0.716's does; the commit does not run the stage. Static checks of the stage path:
  - the run_pipeline call equals the 0.716's: --prefix model['prefix'], --user-template model['user_template'],
    prefix_rows in the row estimate;
  - the notebook's segio.py and features.py equal the 0.716's byte for byte, and run_pipeline.py differs only by our
    pinned-list --segs;
  - both stages read {tag}_features.csv from run_pipeline (features.text_features).
  ntl-lv704-p320-fr was pushed at 20:08 and p160-fr at 20:21.
- 22:01 UTC: **ntl-lv704-p320-fr (20:44), p160-fr (21:52) and p320-fr-w64 (22:00) commits COMPLETE**; verify_commit.py
  OK for all three. Their smoke tests also cut at 160 (the setup cell's fixed `--max-text-tokens 160` with the old
  prefix, as in the 0.716). The 320 builds' stage reads max_text_tokens 320 from the head and asserts that the test cut
  matches it. midnight_1122.sh submits p320-fr, p160-c20-fr, p320-fr-w64 and p160-c20 from 00:01 UTC.
- 22:04 UTC: **Code tab read.** The top is now dhananjayk2609's "Style Fingerprints + LLM Ensemble" V19 at 0.717, which
  is the 0.716 run verbatim plus EDA. lightningv08 cites it as 0.717, and the LB CSV has the team at 0.717. **Share bar
  now > 0.717.** Other notebooks read statically:
  - mzishran's V6 is the 0.716 plus keeping GLM→Fable moves through the post-processing. That is our fable_return.
  - lightningv08's latest is the 0.716 plus his V27 same-family frequency correction. V27 itself scored 0.711, the same
    as its base, MathleteUTD's 0.711.
  All of them run on the 0.716 base, which uses Kirill's 4404 data, so none is a base for us. Nothing new to port.
- 22:09 UTC: **exp066 (experiments/exp066_prefix_cut.py, outputs/exp066/run.log): longer and multi-cut prefix heads.**
  Train text tokens have a median of 130; 38% are over 160 and 0.7% over 320. So a 512-token head is the 320 head
  (alone 0.2405 vs 0.2390). The row budget (130k on 4,000, scaled to train) reaches an 18.2% cover at both cuts.
  Against the p320-fr stand-in (new320, 18%, 3x, return; 0.6839, +0.0134 over the reference), paired bootstraps by
  prompt at the budget cover:
  - new512 at 3x: +0.0004 [+0.0000, +0.0011];
  - new160 and new320 features in one LR (108 columns), at 2x and at 3x: −0.0004;
  - the same with 512 tokens in place of 320: −0.0007;
  - 4.5x is worse for every head.
  No new build: p320-fr at 3x stays the best of these heads.
  kaggle/nlm/publish_prefix.py drafted (share page for the five prefix builds, used only if one scores > 0.717). A dry
  run with placeholder scores builds all five; the pages were trashed.
  Correction: kirilltym/ntl-spectral-style-heads-paired-4404 is an input of the whole 0.704 line. Our #128, the prefix
  ports and the published 0.706 attach it, and the 0.716's inputs are the same plus ntl-glm-prefix-ab. So a direct fork
  of the 0.716 is possible. Our rule is only not to train our own members on those passages.
- 22:13 UTC: **Built and pushed two forks of estopadilla's 0.716** (kaggle/nlm/build_f716.py,
  upstream_estopadilla_716_v5.ipynb). Our copy is version 5; its code cells equal the scored version 3's (checked with
  pull_version.py). The forks drop its deleted kernel source; dhananjayk2609's copy scored 0.717 without it.
  - **ntl-f716-p320-fr**: one new cell after the V1 setup writes our prefix_new320 head (W 1.5, his strength) over his
    160-token member. His v1_stage reads max_text_tokens from the head, so his time planner counts 320-token rows,
    still up to 30% cover. lumibee's post-processing also keeps V1's GLM→Fable moves: a text the stack called GLM that
    V1 moved to claude-fable-5 is not overwritten by the residual. This is exp065's "return" (+0.0015 to +0.0025 out
    of fold) and mzishran's V6.
  - **ntl-f716-p320**: the head only.
  Out of fold at 25–30% cover with return: new320 at 1.5x scores +0.0145 vs new160's +0.0123. Expected about +0.004
  over the 0.716 in all. These are candidates for the 5th slot / 11-23, next to the 0.704-line ports.
- 22:22 UTC: **ntl-f716-p320-fr and ntl-f716-p320 commits COMPLETE** (22:21, 8 min each). verify_commit.py passes
  both: pulled code = the build, no traceback, FAST_COMMIT, 3 rows. All 35 sources and 9 models are mounted, so
  dropping the deleted kernel source costs nothing. "V1 checks OK: binary sha256 + CUDA libraries, 6 + 19 segments,
  GPU smoke test". Ready to submit (v1) as the 5th slot or on 11-23.
- 00:03 UTC 11-22: midnight_1122.sh submitted #130 ntl-lv704-p320-fr, #131 -p160-c20-fr, #132 -p320-fr-w64 and #133
  -p160-c20 (00:01-00:02, each re-verified first); logged in submissions/INDEX.md. Score watcher bsz0tkm1d armed.
- 00:06 UTC: kaggle/nlm/publish_f716.py drafted: the share page for the 0.716 forks (our header, a note before our
  head cell, then the 0.716's own text and cells; the scored code must equal the build). Dry run with placeholder
  scores built both pages; trashed.
- 00:08 UTC: **Code tab / LB CSV read.** dennis6886's "GLM User Prefix - Guarded Fable Return" (ran 16:32 11-21) now
  heads the score-sorted Code tab; his team is 0.719 on the LB CSV (submitted 16:40). **Share bar now > 0.719.**
  Static read (nbdiff vs the 0.716 v5): the 0.716 plus areebbb's guarded return in lumibee's post-processing (keep a
  stage GLM->Fable move when the Fable-minus-best-GLM margin rose >= 0.30 and ends >= 0.25), computed on post-stage
  logits that his patched v1_stage saves. mzishran's unguarded return on the 0.716: team 0.717. exp064 had the
  guard binding on 1 text in ~28, so 0.719 vs 0.717 is mostly LB noise; the return itself is in both. Our
  ntl-f716-p320-fr = that config (unguarded) + our 320-token head.
- 00:12 UTC: **Does the 320-token head pay on the 0.716?** It depends on whether the 0.716's GLM stage reaches its 30%
  cap on the hidden test or is cut by time. Its planner fits texts into the time left before 8.8 h (after NB_T0)
  with V1_COST (fixed 1,350 + 1,820 s, 0.0113 + 0.0199 s per row) and a 10% margin. A 320 cut costs 19% more rows per
  text (train lengths, his tok_per_char x 1.05, + 30 prefix rows: 183 vs 154).
  - Our ntl-glmllp-glm53 run (474,046 rows) took 10,913 s against the planner's 11,247 s, so the row costs are about
    right at scale; his 360-text rehearsal (actual 908 / 2,057 s vs 1,952 / 2,878 s estimated) says the fixed parts
    are overestimated at small sizes. Not enough points to recalibrate safely: no build.
  - Time left for the stage is unknown (no hidden log): RUN_LIMIT 7.0 h gives >= 1.8 h (planner: 13% cover at 160,
    11% at 320), his S10 note (~6.7 h) ~18% / 15.5%, a linear scale-up of his rehearsal the 30% cap.
  - exp065 (return, 1.5x) at those covers, 320 vs 160: -0.0008, -0.0014, +0.0022. So f716-p320-fr ~= the 0.716 +
    return (0.717-0.719 on the board) +-0.002, not a clear step past 0.719.
  - (Corrected 00:23: an earlier line here said the 0.716 sets NB_T0 after comp_stack.py. It does not: NB_T0 is set
    in the setup cell, so comp_stack's failing ~30+ min comes out of the stack's and V1's time inside the 8.8 h.)
  - GPU 51,545 / 75,600 s (refresh 11-28): no room for a free full-size rehearsal (~9 h).
- 00:23 UTC: **exp067** (experiments/exp067_f716_regimes.py, outputs/exp067/run.log): the f716 forks under the
  0.716's own stage order (GLM mass, no Fable routing), at the covers its planner reaches for a given time left
  (V1_COST, 180 s reserve, 10% margin, train lengths; 4,000 texts). Return at 1.5x, vs dennis6886's config (his
  160-token member + return), paired bootstrap by prompt:

  | time left | covers 160 / 256 / 320 | 256 | 320 |
  |---|---|---:|---:|
  | 1.8 h (RUN_LIMIT) | 13.3 / 11.5 / 11.2% | -0.0015 | -0.0015 |
  | 2.1 h (S10 note) | 18.4 / 15.9 / 15.5% | -0.0007 | -0.0018 |
  | 2.4 h | 23.5 / 20.3 / 19.8% | +0.0015 | +0.0015 |
  | 2.7 h | 28.6 / 24.7 / 24.1% | +0.0018 | +0.0015 |
  | cap (30 / 28%) | | | +0.0022 |

  CIs are about ±0.003. 3x moves these by -0.001 to +0.001. The return alone adds +0.0011 to +0.0015 over the
  0.716's setting at every cover, and Fable routing adds nothing (-0.0004 to +0.0004). So on the 0.716 a longer head
  only pays if the stage gets about 2.3 h or more, which is unknown. ntl-f716-p320-fr is about the 0.716 + return,
  give or take 0.002, not a clear step past 0.719. Still the 5th-slot candidate unless the 11-22 scores argue
  against our 320 head (#130 vs #131).
  - Considered and dropped:
    - Skipping comp_stack.py (it always fails, ~30+ min) frees that time, but infer.py's GSQ gate (start before
      NB_T0 + 4.5 h, up to 1.5 h) might then run where it was skipped, so the stage's time could go either way.
    - A "skip + V1 deadline 9.2 h" build was made and trashed: with NB_T0 early, it could run past 9 h.
- 00:32 UTC: **exp068** (experiments/exp068_prefix_head_c.py, outputs/exp068/run.log): the prefix head's C (his recipe
  0.05; train has 149-150 rows per class, so C is the recipe's one free knob). Out of fold, return:
  - **160 tokens: C 0.3 to 1 beats 0.05 after the stage** by +0.0019 to +0.0033. This holds in GLM-mass order at
    13.3 / 18.4 / 23.5 / 30% cover, in revert mode too, and in Fable-routing order at 18 / 20%. C 0.3 at 18 to 30%:
    +0.0030 [+0.0000, +0.0059]. The head alone is flat (0.208 to 0.210).
  - It is not just a sharper head: at each head's best blend weight, C 0.3 is still +0.0019 (18.4%) and +0.0030 (30%).
  - 320 tokens: flat (-0.002 to +0.001).
  - Exported heads/prefix_new160_c03.json (all train, his prefix keys, cut 160). It reproduces sklearn to 2e-15 and
    agrees with his member on 70% of train argmaxes (our C 0.05 refit: 77.5%).
  - Fixed in passing: exp065's load_prefix read z["scores"] inside the list comprehension, so every text's slice held
    its own decompressed copy of the whole array (12 GB resident; macOS killed exp067/068 twice with swap full).
    It now reads once (364 MB, same values).
- 00:32 UTC: **built ntl-f716-p160c03-fr** (build_f716.py, code d6daedb6): the 0.716 + our 160-token refit at C 0.3
  (W 1.5) + the Fable return. It has the same cut as his member, so it reaches the 0.716's cover whatever time the
  stage has. Out of fold vs dennis6886's config (his member + return): about +0.003 in every regime (exp067/068),
  where the 320 head ranges from -0.0018 to +0.0022. The two earlier f716 builds are unchanged (same file sha).
  Pushed for its commit (push_queue2.sh). It is now the 5th-slot candidate over ntl-f716-p320-fr.
- 00:34 UTC: robustness of exp068's C 0.3 (scratchpad p80/c_robust.py): 4 fold splits of the head (prompt_folds seeds
  default/1/2/3) x 4 stand-ins (core, q14v5 alone, no svc4, equal weights), GLM-mass order, return, 1.5x, at
  13/18/24/30% cover. C 0.3 - C 0.05: 63 of 64 readings >= 0 (one -0.0004), mean about +0.0015. The default split
  (+0.0030) was the high end. So the refit is a small but consistent gain. ntl-f716-p160c03-fr ~ the 0.716 + return
  + 0.0015 out of fold, regime-proof. Its commit was pushed at 00:32. publish_f716c.py drafted (its page); the dry run
  was trashed.
- 00:41 UTC: **#134 ntl-f716-p160c03-fr submitted** (sub 58694728; commit COMPLETE 00:40, verify_commit.py OK, 35
  sources and 9 models mounted, V1 checks OK). 0 submissions left on 11-22. The score watcher (bsz0tkm1d) now covers
  #131-#134 and wakes on the first score.

**06:31 UTC 11-22: #133 ntl-lv704-p160-c20 scored 0.711** (the 0.710 line + estopadilla's 160-token prefix member
unchanged, W 1.5, cover cap 0.20, revert). vs #128 0.710 (old-prefix L320 head, ~6x, 15%) and #129 0.705 (#128 at 20%):
+0.001 on the LB against exp065's +0.009-0.010 out of fold. The prefix member does not carry the 0.716's +0.015 onto our
line; his gain sits in the stage path he runs (the robust V1 stage with its time planner, on kiro v44), so the 0.704-line
ports (#130-#133) are not a route past 0.719. #130/#131/#132/#134 still pending; watcher re-armed on the latest 5.

**06:36 UTC 11-22: #130 ntl-lv704-p320-fr scored 0.714, #132 (-w64) 0.709.** Our 320-token prefix refit on the 0.710
line with the Fable return at 3x is the best 0.704-line port (#133, his 160 member with revert: 0.711), and the same
head at ~6x is 0.005 lower. All three are below the 0.719 bar; #131 (his member + return) and #134 (the 0.716 fork) are
still pending.

**06:42 UTC 11-22: #131 ntl-lv704-p160-c20-fr scored 0.712** (vs #133, the same without the return, 0.711). The four
0.704-line ports: 320 head + return at 3x 0.714 > his member + return 0.712 > his member, revert 0.711 > 320 head +
return at ~6x 0.709. The return and the 320 head at 3x both read slightly positive on this line; none is near 0.719.
#134 (the 0.716 fork) is pending.

- 06:43 UTC: **exp069** (experiments/exp069_single_model_cover.py, outputs/exp069/run.log): could one GLM model buy more
  cover in the same time? Flash alone costs 36% as much per row and 43% of the fixed time, so 2.1 h buys 77% of the
  test instead of 18%. Out of fold (stand-in stack, mass order, return), against his setting at the planner's cover:
  - Flash-only head (24 features): -0.017 to -0.025 at every time left; GLM-5.3-only: -0.021 to -0.030.
  - Hybrid (Flash head on a wide cover + the 54-feature head on its top): -0.004 to +0.003, never above the
    54-feature head alone. The Flash/GLM-5.3 differences carry the stage; the top 30% by GLM mass already holds 98% of
    the GLM texts.
  - The C 0.3 refit stays +0.0019 to +0.0030 at every time left (1.8 to 2.7 h). Dropped.
- 06:43 UTC: **exp070** (experiments/exp070_planner_calibration.py, outputs/exp070/run.log): the 0.716's time planner.
  - V1_COST (glm689's constants, "measured at 160,097 rows"): fixed 1,350 s Flash + 1,820 s GLM-5.3. His own
    rehearsal (360 texts, ~55k rows, same notebook, prefetch off) ran both passes in 2,965 s, under those fixed parts
    alone. Our ntl-glmllp runs (474,046 rows, segments symlinked from the inputs, prefetch off, as his): Flash 6,264 s,
    GLM-5.3 10,915 s (his model: 6,711 / 11,247).
  - A line through both: Flash 199 s + 0.01280 s/row, GLM-5.3 884 s + 0.02116 s/row. At the stage's sizes his model
    is 10% (113k rows) to 18% (81k rows) above it in total, so it plans fewer texts than fit and never grows the
    selection later.
  - Simulated v1_stage.py + run_pipeline S14 (shrink, phi 0.5) on 4,000 train-length texts, sessions 0.8 to 1.6x the
    fit, read through the out-of-fold cover curve (C 0.3, 1.5x, return; it saturates near 20%):

    | time left | his covers (x0.8-1.3 / x1.45 / x1.6) | fit+25% + adaptive re-plan |
    |---|---|---|
    | 1.6 h | 9.7 / 9.7 / 9.7% | 14.5 / 10.7 / 8.3% (13.9% at x1.3) |
    | 1.8 h | 13.2 / 13.2 / 9.8% | 17.1 / 12.9 / 10.1% (16.4% at x1.3) |
    | 2.1 h | 18.4 / 14.4 / 9.5% | 20.8 / 16.1 / 12.8% (20.2% at x1.3) |
    | 2.4 h | 23.4 / 14.7 / 8.8% | 24.5 / 19.3 / 15.4% (23.9% at x1.3) |
    | 2.7 h | 28.6 / 14.6 / 9.2% | 28.3 / 22.4 / 18.1% (27.6% at x1.3) |

    "Adaptive": GLM-5.3 plans with its estimate times Flash's measured / estimated time (clipped to [1, 2]), so a slow
    session sizes GLM-5.3 for its speed instead of shrinking mid-run (his planner falls to ~9-15% at x1.45+).
    fit+25% (+15% on the fixed parts) with the re-plan covers at least his everywhere except >= 2.7 h at <= x1.3
    (-0.3 to -1.0 points, on the flat part). OOF: +0.0055 at 1.8 h, +0.0015 at 2.1 h, ~0 from 2.4 h. infer.py's gates
    (native starts before NB_T0 + 7 h - 1500 s, RUN_LIMIT 7 h) put the hidden run's time left near 1.8-2.3 h.
  - Plain fit constants (no margin) gain more at x<=1 but lose at x1.15+ (7-10% at x1.3); fit+15% is in between.
  - After V1, only lumibee's post-processing runs (a logistic fit on train text features, ~1-2 min), so V1 ending
    nearer its 8.8 h deadline still leaves the 9 h limit ~10 min clear.
- 06:43 UTC: **built ntl-f716-p160c03-fr-t** (build_f716.py, code 2fa37e55): ntl-f716-p160c03-fr (#134) + one cell
  between our head cell and the V1 call. It sets V1_COST to fit+25% (fixed_s_flash 229, row_s_flash 0.0160,
  fixed_s_glm53 1017, row_s_glm53 0.02645) and patches the payload's v1_stage.py in /kaggle/temp/v1 (one line, asserted
  once) so GLM-5.3's re-plan uses Flash's rate. The patch was tested on a copy of the payload file (text edit +
  compile only) and every other code cell equals #134's. The earlier builds are unchanged (sha). Pushed for its
  commit (GPU 52,783 / 75,600 s before it).
- 06:44 UTC: exp070 follow-up (scratchpad p81/sim320.py): the heads under each planner, mean over sessions x0.8-1.45,
  against the 0.716's setting (his member, his planner, x1; all in return mode, so add the return's +0.001 against the
  0.716 itself):

  | time left | his planner: 160 C0.3 / 320 C0.05 / 320 C0.3 (1.5x) | fit+25% adaptive: same |
  |---|---|---|
  | 1.6 h | +0.0011 / -0.0052 / -0.0052 | **+0.0059** / +0.0020 / +0.0016 |
  | 1.8 h | +0.0019 / -0.0007 / -0.0007 | **+0.0063** / +0.0022 / +0.0022 |
  | 2.1 h | +0.0018 / -0.0036 / -0.0037 | **+0.0033** / -0.0004 / +0.0002 |
  | 2.4 h | +0.0016 / +0.0000 / +0.0005 | **+0.0033** / +0.0009 / +0.0016 |
  | 2.7 h | +0.0015 / -0.0004 / +0.0004 | **+0.0030** / +0.0014 / +0.0025 |

  The 160-token C 0.3 member with the refitted planner is best at every time left; 3x is no better. A 320 head stays
  behind even with the extra cover. ntl-f716-p160c03-fr-t is the 11-23 lead candidate; the p320 forks drop.
- 07:37 UTC: **ntl-f716-p160c03-fr-t committed** (pushed 06:43, COMPLETE 07:36). FAST_COMMIT path, no traceback, 3-row
  output; the log prints "V1 planner (ours, exp070): ... + GLM-5.3 re-plan at the Flash rate" after "V1 checks OK", so
  the one-line patch applied to the real payload's v1_stage.py (its assert passed). The pulled code equals the build
  (28 code cells). The patched planner itself only runs in the hidden rerun (FAST_COMMIT skips V1). Lead candidate
  for the first 11-23 slot.
- 07:39 UTC: second-ticket candidates for 11-23, chosen when #134 scores (build_f716.py; earlier builds unchanged):
  - **ntl-f716-p160c1-fr-t** (code a328c345): the lead with the C 1 refit (exp068 --export 1 ->
    heads/prefix_new160_c1.json; exp068 gained an export-only mode, which reproduces prefix_new160_c03.json byte for
    byte). If #134 confirms the C 0.3 refit, a second ticket on the same direction.
  - **ntl-f716-fr-t** (code 817ea661): his member unchanged + return + the planner. The planner without our refit,
    if #134 argues against C 0.3.
  - Dropped: skipping comp_stack.py (fails after ~30 min on 1,200 texts, likely longer on 4,000: glm9b hidden states
    of train + test first). It would free V1 time, but infer.py's GSQ (start gate NB_T0 + 4.5 h) and native (share
    0.40, start gate 6.58 h) could then run where they now may not, so it changes the stack in ways no log shows.
  Both pushed for commits.

**08:34 UTC 11-22: #134 ntl-f716-p160c03-fr scored 0.714.** The 0.716 family: his code 0.716 / 0.715 (author),
dhananjayk2609's verbatim copy 0.717, mzishran's unguarded return team 0.717, dennis6886's guarded return 0.719. Our C
0.3 refit + unguarded return is 0.003-0.005 below the return copies, and the robust stage's identical-code spread looks
small (0.715-0.717), so the refit's +0.003 out of fold probably does not transfer, as with our earlier refits (exp050's
gbm head: +0.006 OOF, +0.000 on the board at #108/#109). His member on our train features scores in sample like our
own refit (0.262 vs 0.258, exp065), so this is not a feature mismatch; our refit is just not better on the test.
- 11-23 lead: **ntl-f716-fr-t** (his member unchanged + return + our planner, exp070). Against the return copies
  (0.717-0.719) only the planner differs. The C 0.3 / C 1 planner forks (p160c03-fr-t, p160c1-fr-t) drop to reserve.
- One caution on the planner: on the 0.704 line, cover 0.15 -> 0.20 read -0.005 on the board (#129 vs #128, OOF
  +0.003), put down to stage noise since it added only ~2% of texts. The planner matters most when the stage is
  short of time (13% -> 17% at 1.8 h left); at >= 2.1 h it adds 1-2 points of cover.
- 08:35 UTC: Code tab + LB CSV read. dennis6886's guarded return still heads the Code tab (team 0.719). Every other
  0.716-family author's team best is 0.717: estopadilla, lightningv08, lumibee (new "0.717 | User-Prefix Likelihood +
  Robust GLM Apex", 07:49), mzishran (new "When GLM and Fable Disagree", 07:48), dhananjayk2609, asteriospanoras,
  areebbb, sanpier, kchuang, mgeljim. So 0.716-family code clusters at 0.716-0.717 and 0.719 is its top draw so far;
  our 0.714 is below the cluster. Bar unchanged: > 0.719. Our team: 0.714 (rank 372).
- 08:39 UTC: **the hidden run's stage time, from #134's timing.**
  - #134 (a 0.716 fork) was submitted at 00:41:21 and scored between 08:28 and 08:33, so the whole rerun, queue
    included, took under 7.9 h. The 0.716's V1 may run until 8.8 h, and under his V1_COST it would end near that
    deadline whenever its planner, not the 30% cap, set the cover. Even our fitted speed (0.7x his estimate) puts the
    end at 8.15 h when the stage starts at 7.0 h. So in that run the stage capped at 30% and stopped early.
  - The 0.704-line ports (fixed 130k rows, ~1.5 h of GLM by the fit) scored in under 6.6 h (00:01 -> 06:31-06:42).
    That puts this stack (kiro v44 + comp_stack's failing ~40 min) at about 5 h, leaving the 0.716's V1 ~3.8 h:
    30% at 160 tokens takes ~2.0 h, and ~1.5 h stays unused.
  - So **the planner refit (exp070) most likely changes nothing on the board**, and ntl-f716-fr-t is just a return
    copy (0.716-0.719). The question becomes how to use the idle hour.
  - Out of fold at the 30% cap (scratchpad p81/ens320.py, return):
    - Our 320-token head, C 0.05 (his C), 1.5x: +0.0022 [-0.0004, +0.0048] over the 160 member. 512 tokens: the same.
    - 160 + 320 mixes add nothing over 320 alone: geometric/arithmetic +0.0007 to +0.0026, cat features +0.0030
      at 1.5x but +0.0011 at 3x.
  - On the board, our 320 refit + return beat his 160 member + return on the 0.704 line (#130 0.714 vs #131 0.712).
    At 320 tokens his planner still reaches ~29-30% with >= 3 h left; the run then ends near 8.2 h.
  - **11-23 lead: ntl-f716-p320-fr** (code 031c2307, committed and verified 11-21 22:22): the 0.716 + our 320-token
    refit at his C and W + the Fable return, using the idle time for twice the context. One submission at 00:00. The
    second waits for its score, per the goal. Reserve: ntl-f716-fr-t (return + planner), the hedge if the stage is
    short of time after all.
- 08:40 UTC: a second GLM pass under the old prefix ("Reasoning Effort: Max", empty user turn) for the idle time?
  (scratchpad p81/twoprefix.py; old-prefix features from exp050's ntl-glmll runs.) Heads on both prefixes'
  features (108) beat the new prefix alone, +0.011 at 160 tokens, +0.010 at 320. In the stage at 30% that is +0.0034
  [-0.0004, +0.0074], but both passes need ~4 h at 30%, more than the ~3.8 h the stage has. At the affordable ~20%:
  +0.0008. Dropped: no better than one 320-token pass (+0.0022), at twice the GPU time.
- 08:40 UTC: ntl-f716-p160c1-fr-t commit verified (OK). Reserve only, after #134.
- 08:41 UTC: armed scratchpad p78/midnight_1123.sh: at 00:01 UTC 11-23 it re-verifies ntl-f716-p320-fr (fresh pull +
  verify_commit.py; a dry run passed now) and submits v1, only if no 11-23 submission exists. One submission; the
  next waits for its score. publish_f716.py updated for it:
  - a "Why there is time for 320 tokens" section (the timing argument above);
  - dennis6886's 0.719 in the A/B table and the credits;
  - our #134 as a labelled row. publish_prefix.py had numbered its unsubmitted 15% hedge 134, so the lookup now skips it.
  Dry run OK, output trashed.
- 09:14 UTC: ntl-f716-fr-t commit verified (OK, planner line in the log). Reserve: the hedge if the stage turns out short
  of time. GPU 54,404 / 75,600 s (refresh 11-28).
- 2026-11-22 22:19 UTC: Code tab + LB CSV read (22:17 UTC). New: areebbb's "0.719 | Preserve GLM-to-Fable Corrections" (team 0.719)
  and hcluo8888's ntl-0719-glm-prefix-fable-gate (team 0.718). Static read: both are the 0.716 plus one rule,
  dennis6886's guarded Fable return. A stack-GLM text the stage moved to claude-fable-5 keeps it only if Fable's
  margin over the best GLM grew by >= 0.30 and ends >= 0.25 (blend units), and the apex step's fallback is turned
  into a raise. Teams with return copies: dennis6886 and areebbb 0.719; hcluo8888, mzishran, feiyu26, goodpjw2008,
  asteriospanoras and uninhibitedscholar 0.718. Plain 0.716 copies stay at 0.717. Bar unchanged: > 0.719. Ours: 0.714.
- 2026-11-22 22:19 UTC: scratchpad p82/guard_cover.py (out of fold, mass order, 1.5x, C 0.05 heads, vs the 160 member at 30% + return):
  - The guard costs OOF: 160 guard -0.0011 [-0.0026, +0.0004] vs the unguarded return; 320 guard +0.0011 vs 320
    return +0.0022. It changes 0.48% of predictions. Our unguarded return (all ntl-f716-*-fr builds) stays.
  - Cover above 30% buys nothing: every head and mode is flat from 35% to 100%, slightly below 30% (320 return: 30%
    +0.0022, 35-100% +0.0015). Beyond the top third by GLM mass the blend no longer moves predictions to GLM, so
    the idle stage time is better spent on context (320 tokens) than on cover.
  - So the 11-23 lead stands: ntl-f716-p320-fr (320 head, 30% cap, unguarded return).
- 2026-11-23 00:32 UTC: #135 ntl-f716-p320-fr submitted 00:01:22 UTC by p78/midnight_1123.sh (sub 58747886, fresh verify OK); score
  watcher armed (p78/wait_fewer.sh 1).
- 2026-11-23 00:32 UTC: blend strength for the 320 head at 25%/30% (scratchpad p82/w320.py; mass order, unguarded return, vs the 160
  member at 30%, 1.5x; 4 fold splits). At 30%:
  - 1x: -0.0015 to -0.0037.
  - 1.5x (his W, = #135): +0.0022 / +0.0019 / +0.0022 / +0.0011; bootstrap +0.0022 [-0.0004, +0.0048] on the
    default split.
  - 2x: +0.0004 to +0.0022. 2.5x: +0.0007 to +0.0030. 3x: -0.0000 to +0.0019.
  - So #135's W 1.5 is at the plateau and positive on every split; no W variant to queue. 25% reads the same.
- 2026-11-23 01:35 UTC: read estopadilla's newer public notebook "0.717 | Robust GLM V1 on Two Bases + What Failed" (the 0.716's stage
  on lightningv08's 0.704 base: 0.716 / 0.717; resubmission noise about +-0.001). Ten measured dead ends there; the
  ones that touch our plans:
  - cover saturates at 25-30% (as p82/guard_cover.py);
  - his 256/320 cuts were measured with the old prefix A only, never with the user-turn member ("someone has refit it
    publicly; its score will say more"): #135 is that test;
  - token-contrast features overfit; pool texts and pseudo-labels for the member hurt; pool sibling specialists on
    the 0.716 scored 0.704 on the board (-0.011);
  - **prefix C** (3.4): the 0.716's prefix with a one-sentence reasoning block in <think> ("The user wants a single
    paragraph with no title or headings, so I will write one focused paragraph.") gives +0.0056 [+0.0008, +0.0104]
    at W 1 on 800 texts (both models), +0.0033 nested. He parked it below his +0.008 rule as "a cheap bet if you have
    quota left: same cost in the test".
- 2026-11-23 01:35 UTC: GPU 58,539 / 75,600 s (refresh 11-28; shared with the user's other kernels). Both models under C would need
  ~18,000 s, so Flash only. build_glmll.py gained a prefixc mode (ntl-glmllpc-flash: Flash under prefix C, cut 512,
  otherwise the same settings and row order as ntl-glmllp-flash; prefix diff checked). Pushed 01:34 UTC
  (~6,300 s expected); waiting on it. exp071_prefix_c_flash.py (heads on Flash C + GLM-5.3 B vs B, 160/320, 4
  splits, 30%, return) sanity-run with B as C: deltas 0.
- 2026-11-23 03:25 UTC: **exp071** (experiments/exp071_prefix_c_flash.py; ntl-glmllpc-flash done 03:24 UTC, 6,554 s, 528,026 rows
  vs 474,046 under prefix B: the longer prefix adds ~20 rows per text). Out of fold, 4 fold splits, 30%, return, vs B
  at the same cut, 1.5x:
  - Flash reads the texts more easily after prefix C (mean log-prob +0.06 per token), but its features barely change
    (B/C correlation median 0.97, min 0.90).
  - 160 tokens: CB +0.0015 / +0.0011 / +0.0026 / +0.0015 (bootstrap +0.0015 [-0.0026, +0.0056]); BCB (both Flash
    views) +0.0011 to -0.0011.
  - 320 tokens (#135's cut): CB +0.0004 / -0.0007 / +0.0004 / +0.0007 (+0.0004 [-0.0033, +0.0041]); BCB the same.
    320 B (0.6854) still beats 160 CB (0.6846).
  - Dropped: no gain at 320, and C costs ~11% more Flash rows in the test. (His +0.0056 was both models at W 1.)
  - GPU now 65,115 / 75,600 s (refresh 11-28): ~10,500 s left this week.
- 2026-11-23 03:41 UTC: **exp072** (experiments/exp072_test_mix.py, outputs/exp072/run.log): test-like draws of train (the stage, its
  temperature match and the Sinkhorn re-run on each drawn set; 600 draws) do not explain #134. Against 160 return:
  - full: revert -0.0015, guard -0.0011, C 0.3 +0.0030, 320 +0.0022;
  - 2 answers per prompt: -0.0021 / -0.0012 / +0.0021 / +0.0016;
  - 1-3 per prompt with class weights exp(N(0, 0.5)): -0.0016 / -0.0011 / +0.0017 / +0.0021.
  So the board's ranking (C 0.3 refit 0.714 below the 0.716 + return) is not a test-composition effect.
- 2026-11-23 03:41 UTC: **GLM-5.3 batch-slot corruption** (scratchpad p82/scaler_cmp.py, glm_outliers.py, slot_bug.py, slot_shift.py):
  - His member's scaler (ll_model.json mean/scale, his train run) vs our ntl-glmllp run at 160 tokens: means agree within
    0.08 sd, Flash sds agree, but GLM-5.3 sds are 10-50% larger in ours (d:lp_mean 0.350 vs 0.245, d:logrank_mean
    0.193 vs 0.128).
  - Cause: ~1% of texts get GLM-5.3 log-probs far below Flash's (mean log p -5 to -8.5 per token where Flash reads -1.5
    to -3). Of the 27 worst (d:lp_mean > median + 6 MAD-sd), 20 sit in the first slot of an 8-text decode batch, 4 in
    the second, 3 in the third; none in slots 3-7.
  - Every GLM-5.3 run shows it: exp050 old prefix (26), exp051 160 cut (8) and its shuffled twin (6, at its own slot-0
    texts), exp053 pool texts (14 of 2,000), ntl-glmllp prefix B (27), and estopadilla's own prefix A/B run (12 of
    1,899; all 10 extreme ones in slot 0). Flash never shows it. Two runs in the same order flag the same texts (23 of 26):
    it follows batch composition, so the hidden run has its own ~1% among its slot-0 texts.
- 2026-11-23 03:41 UTC: **exp073** (experiments/exp073_slot0_clean.py, outputs/exp073/grid.log): flag = d:lp_mean > median + K MAD-sd (train
  constants per cut). Reference "his-level" = the 160-token head with only the 16 mildest of the 27 corrupted rows kept,
  which brings d:lp_mean's sd to his scaler's 0.2445 (his run's corruption level). Out of fold, 30%, 1.5x, return, 4
  fold splits, vs his-level:
  - Our all-rows 320 head (= #135): -0.0004 / +0.0000 / -0.0007 / -0.0030. So #135 should read about his member + return.
    Our earlier refit gains (exp065/068) were measured against our own all-rows 160 head, which sits 0.002-0.004 below
    his-level: that fits #134 (C 0.3) not beating his member on the board.
  - Clean 320 (trained without the K 4 rows, 37; test texts above K 6 skipped): +0.0048 / +0.0037 / +0.0037 / +0.0019,
    bootstrap +0.0047 [+0.0007, +0.0086]. K 3-8 for training are all positive (K 4-6 best). Skipping test rows adds
    +0.0004 on every split. Clean 160: +0.0041 / +0.0037 / +0.0026 / +0.0019 at K 4. C 0.3 is worse than C 0.05
    once clean.
  - Test-like draws vs his-level: clean 320 +0.0051 (k2) / +0.0057 (mix), above zero in 77-79% of draws; dirty 320 +0.0000 /
    +0.0012.
  - Exported heads/prefix_new320_clean.json (2,662 rows, skip_d_lp_mean 1.1418) and prefix_new160_clean.json (2,664,
    1.1993). Our feature code equals the stage's features CSV to 4e-16 (lp_mean, lp_q50, ent_mean, n_tok).
- 2026-11-23 03:41 UTC: **ntl-f716-p320cl-fr** (build_f716.py, code sha 26b43b92): p320-fr with the clean 320 head plus a cell that patches
  the payload's v1_stage.py (one anchor, asserted) so selected texts with d:lp_mean > 1.142 keep the S10 call, logged as
  skipped_corrupt. Patched tail tested locally on our feature CSVs (scratchpad p82/skiptest_run.py): 22 of 22 expected
  rows skipped, kept at S10, parquet written. Pushed 03:40 UTC for its commit run (~440 s GPU; GPU 65,115 / 75,600 s).
  Candidate #136, to be sent after #135 scores (one by one).
- 2026-11-23 03:47 UTC: ntl-f716-p320cl-fr v1 commit COMPLETE (361 s) and verified (verify_commit.py OK on a fresh pull: code = build,
  FAST_COMMIT path, 3-row parquet, no traceback). The log shows the V1 checks (binary, 6 + 19 segments, GPU smoke test)
  and our skip line (d:lp_mean > 1.1418), so the anchor assert passed. GPU 65,476 / 75,600 s. Waiting for #135's score
  before submitting it as #136.
- 2026-11-23 03:48 UTC: slot-aware cleaning (scratchpad p82/slot_aware.py; decode slot = run position mod 8, known in the stage too). Slots
  0-2 hold 36 of the 107 texts with z in (2, 4] (37.6% of texts), so the mild tail is barely slot-related. Lower K in
  slots 0-2 (2.5 / 3 for training, 3 / 4 for skipping), K 3 everywhere, or slot 0 at K 2: all at or below the current
  rule (train K 4, skip K 6) on every split (e.g. lo2.5 +0.0048 / +0.0034 / +0.0041 / +0.0015 vs +0.0048 / +0.0037 /
  +0.0037 / +0.0019). Kept the current rule.
- 2026-11-23 03:49 UTC: publish_f716.py gained the ntl-f716-p320cl-fr variant (title "{score} | GLM-5.3 Corrupted-Rows Fix + 320
  Tokens"): a short note in the summary, the skip cell in "What changed", a "GLM-5.3's corrupted rows" section (scaler
  comparison, the per-run slot table, why it follows the batch), and the evidence table against his-level
  (exp073). Dry run on the committed notebook OK (36 cells, scored code = build); output trashed. Used only if #136
  scores above the Code-tab top.
- 2026-11-23 03:50 UTC: clean 320 head, C x W (scratchpad p82/clean_c.py, vs his-level, 4 splits): C 0.05 / 1.5x (the build)
  +0.0048 / +0.0037 / +0.0037 / +0.0019 is the best or tied on every split; C 0.02 or 0.1 and W 1.25 or 2 are
  0.0005-0.002 lower on average. No change to ntl-f716-p320cl-fr.
- 2026-11-23 07:28 UTC: #135 (ntl-f716-p320-fr, all-rows 320 head + return) scored **0.716**: level with the 0.716 it forks and below
  its return copies (0.717-0.719). exp073 put this head 0.000-0.003 below a head at his member's corruption level, so
  the board agrees with the corruption account (and with #134's 0.714). Submitted ntl-f716-p320cl-fr v1 as #136 at
  07:27 UTC (sub 58766459) after a fresh verify_commit.py OK. If the clean head's +0.004-0.005 out of fold
  carries over, it reads about 0.720-0.721.
- 2026-11-23 07:37 UTC: Code tab / LB: ranjeet258's "Name That LLM | Sibling Odds" (updated 22:22 UTC 11-22) sorts first; team RanJeet Gupta
  0.720 (last submission 22:32 UTC). **Publish bar now > 0.720.** It is the 0.716 with his member unchanged, the stage's
  post log-probs saved, dennis6886's guarded return, and "sibling odds" in lumibee's post-processing: within claude /
  gpt / gemini, the residual gets 0.55 x the stage's centred change in log-odds (clipped +-3), and where the residual's
  top two are within 0.8 nats the adjusted same-family winner is taken.
- 2026-11-23 07:37 UTC: **exp074** (experiments/exp074_sibling_odds.py, outputs/exp074/run.log): the whole post-processing replayed out of
  fold (lumibee's residual transcribed and fitted on the other folds, the GLM / Fable-return mask, the three typography
  invariants), stand-in stack, 30%, 1.5x, 4 fold splits.
  - Sibling odds on #136: 0.55 / 0.8 +0.0000 / +0.0004 / +0.0000 / -0.0011, bootstrap -0.0000 [-0.0022, +0.0019];
    test-like draws -0.0010 (k2) / -0.0004 (mix). Strength 0.3 +0.0004 everywhere (7-11 moves); 1.0 -0.0004 to -0.0019.
  - Sibling odds on the 0.719 line (his-level head + guard): +0.0011 / +0.0007 / 0 / -0.0007, the size of its +0.001 on
    the board. Not a lever.
  - #136's pipeline vs the 0.719 line, both with the full post-processing: +0.0063 / +0.0045 / +0.0052 / +0.0037,
    bootstrap +0.0063 [+0.0023, +0.0101]; draws +0.0066 / +0.0067 (ahead in 82-83%). The guard on the clean head:
    -0.0004 to -0.0011 vs the unguarded return.
- 2026-11-23 07:37 UTC: clean-data head variants (scratchpad p83/clean_heads.py) vs the clean 320 LR, 4 splits: 160 + 320 features in one LR
  -0.0007 / -0.0019 / -0.0011 / 0; LR + exp050's GBM at 0.5 -0.0019 to -0.0052 (0.3: -0.0015 to -0.0022); 160 and 320
  LR heads averaged -0.0011 to +0.0004. The clean 320 LR stays.
- 2026-11-23 07:39 UTC: selection-aware fits of the clean 320 head (scratchpad p83/sel_weight.py; the stand-in's top 30% by GLM mass holds
  145 / 150 glm-5.3 and 150 / 150 glm-5.3-flash texts): weight 2x on the top 30% -0.0007 to 0, 4x -0.0011 to -0.0030; fit
  only on the top 45% / 60% -0.0011 to +0.0007. Cover 0.25-0.50 with the clean head: exactly the 30% score on all 4
  splits (the stand-in's GLM texts are all inside 25%). Nothing to add to #136; its publish page (publish_f716.py) now
  also carries exp074's full post-processing comparison and ranjeet258's 0.720 in the LB table (dry run OK, trashed).
- 2026-11-23 15:42 UTC: **#136 (ntl-f716-p320cl-fr) scored 0.718**: +0.002 on #135 (same code, all-rows head), the direction and about half
  the size of exp073's out-of-fold gain; level with estopadilla's own member + return (copies 0.717-0.719), below
  dennis6886's 0.719 and ranjeet258's 0.720. Not shared (bar > 0.720).
- 2026-11-23 15:42 UTC: follow-ups (scratchpad p83; exp074's full post-processing, 4 splits, vs #136's pipeline):
  - the K 6 skip on the his-level 160 member under the 0.720's recipe (guard + sibling odds): +0.0000 on all splits
    (6 texts in the top 30%), draws +0.0002 / +0.0003: "0.720 + skip" would be a resubmission (p83/his_skip.py).
  - estopadilla's shipped member applied to our run's features (in-sample for him): -0.0026 to -0.0034; averaged with
    our clean 160 head -0.0008 to -0.0030, with our clean 320 head -0.0004 (p83/his_avg.py). No ensemble lever.
  - our train runs use the stage's decode settings (seq-batch 8, f32 state, no pack, the user turn spliced in by a
    second tokenize call, as run_pipeline does): no train/test mismatch on our side.
  - So the same-run OOF ranks our clean head well above his member, and the board puts them level. Next: a
    cross-run check (heads fitted on one GLM-5.3 run, scored on another) on exp051's two old-prefix 160 runs.
- 2026-11-23 15:43 UTC: cross-run check (scratchpad p83/cross_run.py, cross_run.log): old-prefix GLM-5.3 at 160 tokens, run A = exp051 (input
  order), run B = exp051/s1 (shuffled: new decode neighbours), Flash = exp051's; heads fitted on one run's other folds,
  scored on the same run (within) or the other (cross, like the hidden test). 13 K 4 rows in each run, none shared.
  - clean vs dirty (+ skip): within +0.0012 (A) / +0.0011 (B); cross +0.0008 (A->B) / +0.0005 (B->A). The cleaning
    gain halves across runs: the same ratio as #136 on the board (+0.002) against exp073 (+0.004-0.005).
  - cross runs are not worse than within overall (clean A->B minus A->A +0.0008): no general same-run optimism.
  - fitting on both runs vs one (clean, + skip): -0.0005 / -0.0006. A second GLM-5.3 train run is not worth GPU.
  - Reading: the cleaning is real but small on the board (~+0.002); the his-level reference in exp073/074 was too
    weak, since his own member + return reads the same as our clean head (0.717-0.719 vs 0.718).
- 2026-11-23 16:08 UTC: public lines since the 0.720 (LB CSV now: 44 teams at 0.720, 158 at 0.719, the public 0.720 code's band):
  lightningv08's newest = Sibling Odds + 12% Qwen3.8-27B NF4 (their 3% version 0.716; team best 0.717); goodpjw2008 v3 =
  dennis6886 + keep every stage move off GLM (+0.0019 on their replay; team best 0.718); rosswade's stage-everywhere
  0.718; mathleteutd's guard-for-every-model 0.716. No public change lifts the 0.720 line.
  - estopadilla/ntl-glm-likelihood-train's output holds only the segment-runner binaries and bench_seconds.json (no
    per-text train features), so his member cannot be refitted clean. Download trashed.
  - Per-class recall after #136's pipeline (stand-in, p83/per_class.py): glm-5.3 0.287 -> 0.753, glm-5.3-flash 0.400 ->
    0.760, claude-fable-5 0.490 -> 0.510; the largest errors left are outside the stage's reach: gemini-3.7 vs 3.8-flash
    (47 each way), the gpt-5.6 trio, kimi-k3 -> gpt-5.5 (22).
  - Mirror guard (p83/fable_in.py): the stage's 42-46 moves from a stack-Fable call into GLM are 72% right (3-5 are
    Fable); blocking those with a GLM lead under 0.25 / 0.5 / 1.0 costs 0 to -0.0007 / -0.0018 to -0.0026 / -0.007.
    Not a lever.
  - Status: no candidate with a real expected gain over the public 0.720 (the GLM stage and post-processing are at
    their optimum on every check above; the remaining errors are stack territory). No submission sent after #136.
- 2026-11-23 17:13 UTC: **exp075** (experiments/exp075_prompt_distinct.py, outputs/exp075/run.log): one label per prompt after the whole
  pipeline. Texts linked by word TF-IDF cosine > tau; inside a linked component of 2-6, texts sharing a label are
  re-assigned jointly over their top-4 labels by T' x post when that costs < delta. Test-like draws, 300 each:
  - true prompt groups: +0.0051 / +0.0063 (k2 / mix) on #136, +0.0054 / +0.0066 on the 0.720 recipe.
  - tau 0.20, delta 3 (TF-IDF fitted on all train): +0.0033 / +0.0046 clean, +0.0027 / +0.0041 with 3% of texts given
    a random false link, +0.0016 / +0.0022 with 10%; the 0.720 recipe the same. Fixes are mostly claude / gpt /
    gemini (not the GLM pair), so it would add to the stage.
  - Built (not pushed): kaggle/nlm/build_so720.py -> ntl-so720-pd = ranjeet258's Sibling Odds V1 (its only version,
    the 0.720) + so720_src/prompt_distinct.py called at the end of the last cell (try/except) + a commit smoke test.
    The module equals exp075 on 40 draws (links and labels); the injected call runs on stubs in both stage branches.
  - **Rejected.** The link threshold does not carry to the test: with TF-IDF fitted on train + a test-like set (test
    prompts are not in train, 1-3 answers each), the pool's single-source prompt sets (nlm_pool_v5 'pt', 2,000 keys,
    ~3,850 texts; 'seyit' + 'drjcfmd') give pair precision 0.68 / 0.55 at 0.20 and ~0.9 only at 0.40 (recall ~0.33);
    the false links are near-duplicate topics, which a 2,000-prompt test may well have (scratchpad
    p83/link_regime*.py). On the board, grouping tricks were flat or negative for two teams (docs/competition.md)
    and our #110 cap lost 0.003; only dhrubangtalukdar's no-stage cap gained. Not submitted.
- 2026-11-23 21:35 UTC: Code tab / LB (the user said "continue your work" at ~21:20 UTC): zayd88903's "0.721 | Name That LLM" and
  areebbb's "0.720 | Preserve GLM-to-Fable Corrections" are code-identical to ranjeet258's Sibling Odds V1 (code-cell
  diff empty); the LB CSV (21:21) has zayd88903 at 0.721, so that code scores 0.719-0.721 (21 teams at 0.721). Bar for
  sharing: > 0.721. Other new public variants: jiaobinliu's candidate margin (sibling-odds margin on the two candidates),
  mathleteutd's post-GLM typography (GLM winners keep post-stage probabilities in the vetoes), goodpjw2008's v3 (known,
  0.718), alexchilton's 0.719 (= dennis6886), asteriospanoras' error map (analysis only).
- 2026-11-23 21:35 UTC: **exp076** (experiments/exp076_kimi_k3_stage.py, outputs/exp076/run.log): a **Kimi-K3 likelihood stage**.
  - Data: teddybrown414/kimi-k3-likelihood-name-that-llm (11-23): per-token Kimi-K3 scores of 1,934 train texts
    (UD-Q1_0 in xerneas' 23 ntl-segrun segments, 434 GiB; empty user turn + empty think channel; 192 tokens; ~12.7 s
    per text on 2x T4). All 150 kimi-k3 texts, the rest random. Kimi K3 licence: modified MIT (fine for this use).
  - Raw K3 lp_mean does not find kimi-k3 (AUC 0.454, as his notebook says), but lp_mean minus Qwen3-4B-Base does:
    AUC 0.839 kimi vs rest, 0.731 kimi vs gpt-5.5 (exp054's Kimi-Linear / Qwen3.8-27B through the same contrast:
    0.72 / 0.74, the generic chat-model effect). Scratchpad p84/k3/k3_oof.log (exp054's protocol on K3: best +0.0108
    [+0.0058,+0.0166]) and k3_sets.log (cuts: 160 ~ 128 > 96; q4b contrast carries most, q38 adds ~0.002, Flash ~0).
  - Full 0.720 recipe (his-level head + guard + sibling odds + residual + typography), K3 head (exp054 columns at
    160 tokens + contrasts, LR / LR+GBM mix, OOF by prompt on the scored rows) added as zl + W/T' ll before the
    recipe on rows outside the GLM top 30% with P(kimi) > t (unbiased on the scored subset: kimi complete, others
    random). P > 0.05 = 11.5% of rows (66% of kimi texts), P > 0.10 = 7.0% (62%). k3+d(q4b,q38) LR+GBM, W 1:
    t 0.05 +0.0074 [+0.0030,+0.0122] / +0.0085 / +0.0084 / +0.0065 (4 fold seeds); t 0.10 +0.0063 [+0.0027,+0.0104]
    / +0.0065 / +0.0075 / +0.0060. k3+d(q4b) alone: +0.005-0.007 (t 0.05), +0.004-0.005 (t 0.10). kimi recall
    0.44 -> 0.53-0.55. The first lever of this size since the GLM stage; it fixes kimi-k3, which the GLM stage does
    not touch.
  - Cost: ~1,700 s fixed (weights + state IO) + ~9 s per text at 160 tokens (his two chunks) -> ~70 min for ~280
    texts (7%); GSQ off frees ~55 min (GSQ 3% is no lever: 0.689-0.693 runs, 11-14). Next: our own K3 ntl-segrun
    build, a parity check of test-time scores against his train scores on a few texts, then a time-boxed stage in
    a Sibling Odds V1 fork.
- 2026-11-23 21:48 UTC: exp076 build-out (nothing submitted yet):
  - kaggle/glmll/build_k3bin.py -> **ntl-k3bin** pushed 21:37 (CPU session, internet on, the 0.720's docker image fc720c,
    no GPU quota): teddybrown414's build recipe (unsloth llama.cpp dsv41-mxfp8-pin pinned before 11-23 + xerneas'
    ntl-kimi-k3-segrun.patch + his NTL_OT1 option, sm_75, static ggml, cudart/cublas copied). The patch touches model
    code and the ntl-segrun tool only (no network or exec calls).
  - kaggle/nlm/k3_src/k3_stage.py: the stage module (K3 scoring through ntl-segrun with a deadline and his segment-time
    profile, longest-first packing as his run; Qwen3-4B-Base = ntl-refll's code; Qwen3.8-27B NF4 = ntl-q38ll's code;
    features = the GLM stage's one(); head = exp050's LR C 0.05 + HistGBM mixed 0.5, fitted in the notebook on
    outputs/exp076/k3_head_train.npz; candidates / apply = exp076). Unit check (scratchpad p84/k3/k3_unit.py): design
    == exported matrix, apply == exp076, heads fit.
  - kaggle/glmll/build_k3check.py -> ntl-k3check (built, not pushed; ~45 min GPU): the module's GPU path on 64 scored
    train texts (30 kimi), for parity with his scores, the decode noise and the per-text cost.
  - kaggle/nlm/build_k3so.py -> ntl-k3so (built with a dummy sha, not pushed): Sibling Odds V1 + GSQ off + 4 cells before
    the V1 stage (module, head matrix base64, the stage, a commit smoke test). The stage keeps for V1 the time V1's
    own estimate needs for 20% of the test (+ reserve + 5 min), scores at most 400 texts (P(kimi) > 0.05 outside V1's
    queue, most kimi first; disk cap), and on any failure leaves FINAL_LOGITS and the stack's submission untouched.
    Qwen3-4B-Base is already attached upstream; the GLM setup picks its binary by sha256, so ours cannot collide.
    End-to-end stub run of the cell (scratchpad p84/k3/stage_stub.py: 700 scored train texts as the test, GPU calls
    replaced by the train-time scores): applied at stack end 5.6 / 6.6 h, skipped at 7.2 h; new rows == an
    independent recomputation, other rows and the file label order untouched, submission == argmax.
  - Budget: with V1's (pessimistic) cost constants, keeping 20% for V1 on a ~4,000-text test leaves K3 the time until
    ~6.55 h; if the stack (GSQ off) ends at 5.1-5.8 h that is ~40-80 min -> ~60-300 texts at the assumed 1,800 s fixed
    + 9.5 s per text (to be measured by ntl-k3check).
- 2026-11-23 22:28 UTC: exp076 budget and design B:
  - ntl-k3bin COMPLETE (2,529 s, CPU): CUDA 13.0 in the 0.720's image, the fork's head ce078ec (11-19, no commits
    since: the same source his 11-22 build used), patch with fuzz 3; ntl-segrun sha 5324789a. ntl-k3check v1 failed in
    10 s (/kaggle/temp missing in a fresh session; fixed); v2 running since 22:23.
  - The 0.720's page: "After the stack it has about 2.1 h" (stack ends ~6.7 h with GSQ). goodpjw2008's three timing
    points show V1's cost constants reproduce one run (160k rows) and overestimate the others, so V1 plans ~18% on
    2.1 h and usually ends early. With "K3 before V1, keep V1's estimate for 20%" K3 would get only ~40 min.
  - **Design B** (build_k3so.py rewritten): GSQ off; V1 capped at --max-cover 0.20; the K3 stage runs after V1 on the
    time left before 8.75 h, on rows outside V1's queue that V1 did not read, and rewrites FINAL_LOGITS, V1's
    prefix-votes and the submission on its rows (the apex cell's argmax(votes) == submission assertion holds; stub
    run p84/k3/stage_stub.py: applied with V1 applied or in fallback, shrinks at 8.0 h, skips at 8.6 h).
  - OOF gain vs the share of rows K3 reads (outputs/exp076/small_n.log, k3+d(q4b,q38) LR+GBM W 1): 11.5% +0.0074,
    7.0% +0.0063, 5.4% +0.0038-0.0048, 4.3% +0.0022-0.0025, 3.2% +0.0009-0.0012, 2.3% 0. Expected K3 window after V1:
    ~50-80 min -> ~95-285 texts (2.4-7%).
  - GLM cover on the stand-in, 0.720 recipe, 4 seeds (p84/k3/glm_cover.py), vs 0.20: 0.15 -0.0052 to -0.0070, 0.18
    -0.0007 to 0, 0.25 +0.0011 to +0.0019, 0.30 +0.0018 to +0.0030. The board did not confirm extra GLM cover
    (goodpjw2008's clock refit, ~24% cover, 0.718 twice on the 0.719; our 11-21 0.20 vs 0.15 -0.005), so the stand-in
    overrates marginal stage reads (test features are noisier); the same may hold for K3.
- 2026-11-23 22:52 UTC: **ntl-k3check v2** (1,564 s of GPU; GPU now 70,087 / 75,600 s until 11-28):
  - Qwen3-4B-Base: 64 texts in 57 s incl. load (rc 0).
  - Qwen3.8-27B NF4: still loading weights at 15 min (76% of 1,184 tensors): timed out.
  - Kimi-K3: tokenize OK (9,281 rows, prefix 27 tokens, 56 tensors planned onto GPU 1); segment 1 (seg00, 17.5 GB)
    56 s, segment 2 (seg01, 20 GB) 504 s (~40 MB/s from the input mount). The deadline guard then projected ~16,500 s
    for the remaining 21 segments and stopped (as designed).
  - The scoring runs' own I/O: V1 streams 396 GB (GLM-5.3 278 GB + Flash 118 GB) and its measured fixed costs
    (~3,170 s, 0.716 rehearsal ~2,965 s for both models) mean ~125-200 MB/s. K3 streams 466 GB, so 40-60 min of I/O
    before any compute even at that rate, and hours at this session's rate.
  - **Verdict: the K3 stage does not fit the 9 h budget of the 0.720 line.** The stack takes ~6.7 h (~5.8 h with GSQ off)
    and V1 ~1.6-2.1 h for ~20%, leaving K3 50-80 min, which its weight streaming alone uses up: ~0-150 texts (OOF
    +0.000-0.002 at <=4% of rows). The signal is real (+0.006-0.009 OOF at 7-11% of rows) but would need ~1.5-2 h,
    i.e. cutting stack members whose value cannot be measured offline. Nothing pushed for scoring, nothing submitted.
    Kept: build_k3bin.py, build_k3check.py, build_k3so.py, k3_src/k3_stage.py, exp076 (export / noise modes).
- 2026-11-24 10:16 UTC: user asked why there is no Kimi-K3 submission (answered: the 9 h budget; the fork can be submitted, but K3 would
  read ~0-150 texts, so it is expected in the 0.720's band). Added a guard to the stage (k3_stage.plausible): on every
  design column >= 80% of the scored texts must lie in the train rows' [q01, q99] range, else the stage skips (random
  train texts: worst column 0.97; the 150 kimi texts alone 0.89; lp_mean shifted 1.5 nats: 0.39). ntl-k3so rebuilt
  (code sha 5a21f0a6), stub run still consistent. Built, not pushed; waiting for the user's call.
- 2026-11-24 10:20 UTC: **user: "I want you to submit it"** (the K3 fork). First push refused: "The kernel source must be less than 1
  megabytes" (the upstream alone is 1.02 MB, 640 KB of it two documentation cells with embedded images; ours 2.2 MB).
  build_k3so.py now replaces markdown cells over 20,000 characters by a one-line note (code untouched) and ships the head
  matrix compact (x = x_q38 as float32, x_q4b = its first 32 columns; k3_stage.load_head_matrix reads both formats):
  697 KB. float32 fits are a different GBM draw (in-sample argmax agreement 93%) but the same OOF gain (exp076 noise
  mode with EXP076_F32=1, zero gaps: k3+d(q4b,q38) +0.0075 / +0.0059 / +0.0035 at t 0.05 / 0.10 / 0.15 vs float64
  +0.0074 / +0.0063 / +0.0038; k3+d(q4b) identical). Unit and stub runs pass on the compact file.
- 2026-11-24 14:53 UTC: **ntl-k3so v1 commit ERROR** (queued 10:20-~14:40 UTC, ran 565 s). Everything up to our cells passed: prefit
  core smoke, V1 checks (binary sha256, 6 + 19 GLM segments, GPU smoke), 23 K3 segments mounted (434.5 GiB). The K3 smoke
  cell then raised KeyError 'x_q4b is not a file in the archive': it still read the head file's old keys, which the compact
  1 MB-limit file replaced by x (the stage itself goes through k3_stage.load_head_matrix, so a scoring run would not have
  hit this). Fixed (smoke reads via load_head_matrix; code sha f5387a6f) and added p84/k3/smoke_local.py, which runs the
  built settings, stage-definition and smoke cells locally with stubs for the Kaggle-only parts: it reproduces v1's
  KeyError and passes on the fix. v2 pushed 14:53 (GPU 70,653 / 75,600 s before it). Nothing submitted yet.
- 2026-11-24 15:05 UTC: **#137 ntl-k3so v2 submitted** (sub 58836063). v2 commit COMPLETE 15:05 (queued ~10 min this time): verify_commit.py
  OK (pulled code = build f5387a6f, FAST_COMMIT, no traceback, 3 rows), V1 checks OK, K3 smoke test OK. Expected in the
  0.720's band; a score above 0.721 would be shared per the user's rule after rechecking the Code tab and the LB CSV.
- 2026-11-24 23:13 UTC: **#137 ntl-k3so v2 scored 0.719** (sub 58836063): inside the 0.720's identical-code band (0.719-0.721), as
  expected from the budget (K3 reads at most ~150 texts after V1; exp076's gain needs 7-11% of rows). Whether the stage
  applied is unknown (scoring-run outputs are hidden). Not shared (bar > 0.721). K3 stays a dead end on this budget unless
  ~1.5-2 h is cut from the stack first (memory kimi-k3-stage).
- 2026-11-24 23:19 UTC: **exp077** (experiments/exp077_tokenizer_fingerprint.py, outputs/exp077_run.log): tokenizer fingerprints. Token
  counts of each train text under six public tokenizers (Kimi-K3 tiktoken, GLM-5.3, Qwen3, Qwen3.8, Gemma 4 = Gemini's
  family, gpt-oss o200k), centred log counts + log chars, LR, grouped CV. Family signal only: Gemini texts compress
  ~2.5 points better under Gemma's tokenizer (one-vs-rest AUC 0.68-0.79 for the four Gemini classes), everything else
  0.51-0.67; 18-class BA 0.093 (chance 0.056). The stack's confusions are at chance: kimi-k3 vs gpt-5.5 0.542 (Kimi's
  own tokenizer is *less* efficient on kimi-k3 text), gemini-3.7 vs 3.8-flash 0.563, gpt-5.6 trio 0.43-0.52, glm pair
  0.463. **Dropped** (the stack already separates families). Tokenizer files: public HF repos, scratchpad p85.
- 2026-11-24 23:28 UTC: **exp078** (experiments/exp078_pb115_hybrid.py, outputs/exp078/run.log): lumibee's v66 GLM-stage changes (team
  0.721) on exp074's replay of the 0.720 (his 160 member at his corruption level, guard, sibling odds, residual,
  typography; our prefix runs at 160 tokens, saved to outputs/glm_runs/ from the auto-cleaned scratchpad). PB-115 =
  his 54 + 61 token-aligned features (v1_token_features.py transcribed: high/low-entropy, head/tail, paired per-token
  Flash - GLM-5.3 differences), 55% LR18 + 45% 3-seed LightGBM18, and the hybrid update (0.75 W/T' ll18 + 0.25 1.2/T3 m3,
  m3 = the GLM pair's log-odds against the 16 others, from a direct 3-class LR + LGB head). vs the 0.720 replay:
  - 4 fold splits: v66 as shipped (pb115 +h25d) +0.0007 / -0.0015 / +0.0011 / +0.0015 (bootstrap +0.0008 [-0.0044,
    +0.0060]); PB-115 18-class only +0.0008 / -0.0015 / -0.0003 / -0.0011; the hybrid on his head +0.0007 / +0.0015 /
    +0.0007 / 0; the pure marginal update -0.0023 to -0.0049; his head on all rows (no corruption matching) -0.002 to -0.004.
  - test-like draws (exp072, 300 each): pb115 +h25d +0.0051 (k2) / +0.0055 (mix), ahead in 73%; pb115 alone +0.0039 /
    +0.0044; hybrid on his head +0.0019 / +0.0014. Draws and splits disagree (they agreed for #136's head).
  - Prior: exp050's LR + GBM head was +0.006 out of fold and +0.000-0.001 on the board (#108/#109/#114/#117). Cross-run
    check (fit on one GLM-5.3 run, score another) running before anything is built.
- 2026-11-24 23:45 UTC: exp078 cross-run checks (scratchpad p85/cross_pb115.py, lumi_cross.py; logs beside them):
  - old-prefix GLM-5.3 runs A / B at 160 tokens (exp051), heads on all rows, the 0.720 replay: v66's head + hybrid vs his
    recipe within +0.0034 (A) / +0.0018 (B), **cross +0.0020 (A->B) / +0.0025 (B->A)**, 14 / 16 split x run cells >= 0;
    draws A->B +0.0028 / +0.0016. The hybrid on his own head: ~0 cross-run (+0.0001 / +0.0003), so the head carries it.
  - v66 as deployed: lumibee's ntl-prefixb-full-115 (his own run; Flash identical to ours, corr 1.000; GLM-5.3 a separate
    decode, d:lp_mean corr 0.961) fitted on the other folds, scored on our run: pb115 +h25d vs his recipe on his run
    +0.0037 / +0.0015 / +0.0041 / +0.0034, draws +0.0073 / +0.0079 (ahead in 81-83%). Both heads on all rows there, which
    flatters the challenger by ~0.003 (exp078: his recipe at his corruption level beats all rows by 0.002-0.004).
  - Net expectation on the board: about +0.001-0.002 over the 0.720 code (band 0.719-0.721); lumibee's team 0.721 fits.
- 2026-11-24 23:45 UTC: **ntl-sopb** (kaggle/nlm/build_sopb.py, code sha 4149face): ranjeet258's 0.720 + v66's GLM-stage head only (six
  hunks verbatim from kaggle/nlm/upstream_lumibee_v66.ipynb, sha 8eff81b9: both input checks' slug, PB115_DIR, the v1_stage.py
  source, v1_token_features.py, the stage command line with --post-logits / --pb115-dir / --train-csv / --hybrid-alpha
  0.25, v66's commit smoke). Not ported: comp stack off, V1 cost constants, the broader Fable return, sibling odds removal.
  nbdiff vs v66 = exactly those. The APEX cell reads prefix-votes only on status 'applied', which v66's stage writes just
  before it. Docs trimmed for the 1 MB limit (322 KB). Pushed 23:45 for its commit (GPU 71,293 / 75,600 s before it).
- 2026-11-24 23:55 UTC: **#138 ntl-sopb v1 submitted** (sub 58855151, 23:54 UTC 11-24, a leftover 11-24 slot). Commit COMPLETE 23:54 (queued
  ~8 min): verify_commit.py OK (pulled code = build 4149face, FAST_COMMIT, no traceback, 3 rows), V1 checks OK, PB115_DIR
  mounted at /kaggle/input/datasets/lumibee/ntl-prefixb-full-115, "PB115 0.719-base end-to-end smoke ok" (tp18 10.0, w18
  0.150, tp3 5.24, w3 0.229). Expected 0.720-0.722; shared only if > 0.721 after the usual rechecks. Next while it scores:
  v66's post-processing differences (broad return, no sibling odds) on the replay with this head (p85/post_v66.py).
- 2026-11-25 00:02 UTC: v66's post-processing differences on the replay (scratchpad p85/post_v66.py, post_his.py; logs beside them), vs
  guard + sibling odds (the 0.720 / #138), 4 splits, within our run (his-level heads) and cross (old-prefix A -> B):
  - with #138's head (PB-115 + hybrid): broad return (every base-GLM text the stage moves off GLM keeps it) without sibling
    odds +0.0045 within (+0.0026 to +0.0059) / +0.0042 cross (+0.0033 to +0.0052), draws +0.0030-0.0045 (ahead 67-76%);
    broad + so +0.0033 / +0.0038; dropping so alone +0.0011 / +0.0004.
  - with the 0.720's head: broad +0.0020 within / +0.0030 cross; broad + so +0.0022 / +0.0025; dropping so -0.0003 / +0.0005.
  - **The board disagrees with the replay on returns**: goodpjw2008 v3 (dennis6886 + keep every stage move off GLM) team
    best 0.718 vs the 0.719-0.720 it extends; mzishran's unguarded return 0.717 vs dennis6886's guard 0.719; and v66
    (PB-115 + broad + no so, plus comp off and calibrated V1 costs) team best 0.721, where the replay predicts ~+0.006
    over the 0.720. Likely cause: the stand-in stack (0.6465) is weaker than the real one, so reverting to its GLM calls
    looks worse here than it is on the test. Return policy is not tested on the replay any more; nothing built from this.
- 2026-11-25 00:10 UTC: **ntl-ioprobe v1** (kaggle/glmll/build_ioprobe.py; CPU, no GPU quota; scratchpad p85/ioprobe_out_000936): /kaggle/input
  datasets are **gcsfuse** mounts (kkb-production-mirror-us-east1); RAM 31 GB, 4 CPUs. Per file, disjoint ranges:
  - K3 segments, one thread of 8 MiB reads: seg00 372, seg01 163, seg02 132, seg12 288, seg22 405 MB/s; mmap page walk
    227-369 MB/s. GLM mirrors: 410-416 / 384-414 MB/s. So the K3 datasets are not slow per se.
  - 16 threads of scattered 32 MiB preads: **2.6 MB/s** on every file (whole K3 seg05 the same way: 2.5 MB/s): gcsfuse
    collapses on non-sequential access.
  - Reading of ntl-k3check's 504 s for seg01 (~40 MB/s): ntl-segrun / llama.cpp loads that segment's tensors out of file
    order (split-mid + NTL_OT1 placements), where seg00 (no overrides) loaded at ~310 MB/s. #137's stage then most likely
    hit the guard. Fix to test: read each segment sequentially into the page cache (one thread) before / while the
    previous segment computes. v2 pushed (CPU): page cache after a sequential read, scattered re-reads from it, two
    concurrent sequential readers, local disk speed for the inter-segment state (~258 KB per row at f32).
- 2026-11-25 00:16 UTC: **ntl-ioprobe v2** (CPU; scratchpad p85/ioprobe2_out_001615): K3 seg03 cold scattered 4 MiB reads 22.6 MB/s; one
  sequential read of the whole segment 301.5 MB/s (18.75 GiB in 64 s), after which it sits in the page cache (buff/cache
  23 GB) and scattered re-reads run at 5,478 MB/s, a sequential re-read at 4,405 MB/s. Two concurrent sequential readers:
  352 MB/s total. Local disk (/kaggle/temp, overlay): write 211 MB/s with fsync, read 245 MB/s.
  - k3_stage.py: prefetch() now keeps its thread and score_k3 waits for the segment's sequential read
    (wait_prefetched) before ntl-segrun starts; the old code started the next ntl-segrun while that read was still
    going, so both read the same file out of order (seg01's 504 s). Checked locally on a temp file; not run on a GPU.
  - Why K3 stays parked: the inter-segment state is n_embd x 9 floats per row at f32 (258 KB): ~2.4 GB for ntl-k3check's
    64 texts but ~10-15 GB per file at the 200-300 texts that would pay (two files per boundary, plus an 18.75 GB
    segment in a 31 GB page cache), so beyond ~150-200 texts the cached segment is evicted (back to gcsfuse scattered
    reads) or the state moves through a ~230 MB/s disk 22 times. With teddybrown's per-segment profile (~78 s I/O +
    ~0.41 s/text), overlap gives ~1,900 s for 200 texts at best: ~5% of rows, about +0.003 OOF, ~+0.001 on the board,
    less the GSQ-off / V1-cap cost. Not worth the ~1,700 s of GPU a check would take from the ~3,700 s left before 11-28.
- 2026-11-25 00:18 UTC: kaggle/nlm/publish_sopb.py drafted (the page for #138 if it beats the Code-tab top: our header with the
  exp078 / cross-run table, the LB table, credits to ranjeet258, lumibee, dennis6886, estopadilla and the stack authors, a
  note before each of the four changed cells, the scored code byte for byte, 327 KB). Dry run OK on the committed
  notebook (scored code = build); output trashed.
- 2026-11-25 07:38 UTC: #138 (ntl-sopb v1, the 0.720 + lumibee v66's PB-115 head and hybrid 0.25 update) scored **0.722** (07:37 UTC),
  +0.002 over the 0.720 code, as the cross-run checks predicted. Our best so far, but not shared: the Code tab's top is now
  lightningv08's "0.724 | GLM PB115 + Sibling Odds + Qwen3.8-27B" (last run 00:18 UTC, leaderboard CSV 07:37: his team
  0.724 at 00:18:18). The bar for sharing is now > 0.724. CSV: lumibee's team (UJS) 0.721, lbjyang / areebbb / zayd88903 /
  huanansu / lucifer19 / estopadilla 0.721, ranjeet258 / dennis6886 0.720.
- 2026-11-25 07:45 UTC: lightningv08's 0.724 read (kaggle/nlm/upstream_lightning_724.ipynb, sha a5f6adde, pulled 07:38). It is
  lumibee's v66 (PB-115 head, hybrid 0.25 with the direct 3-class head, broad Fable return, comp stack off, v66's V1 cost
  constants) + ranjeet258's sibling odds (0.55 / 0.8) + PB-115's 18-class log-probs pooled with 25% of the legacy
  54-feature head (ll_model.json): ll = logaddexp(log .75 + pb115, log .25 + legacy). The rest is a restructure (pinned
  input paths, every cell under "if not FAST_COMMIT", so its commit checks nothing; the GSQ timeout removed). Board:
  v66 0.721, our #138 (guard + comp stack on) 0.722, the 0.724. Neither v66 nor the 0.724 handles GLM-5.3's slot
  corruption: lumibee's PB-115 train run has 42 rows above median + 4 MAD-sd of d:lp_mean (32 above 6).
  exp079 (experiments/exp079_lv724_clean.py) replays the 0.724 and tests our clean PB-115 fit and the test-time skip;
  kaggle/nlm/build_lv724.py builds the fork (ntl-lv724cs), build_lv724smoke.py a CPU check of the patched stage on
  Kaggle (ntl-lv724smoke v1 pushed 07:45).
- 2026-11-25 07:49 UTC: ntl-lv724smoke v1 COMPLETE (07:48): on Kaggle with lumibee's real PB-115 train features, the patched stage
  (ntl-lv724cs) drops 42 train rows (median 0.1461, MAD-sd 0.1764, skip threshold 1.2044 = exp079's), outputs finite, and
  differs from the unpatched head; "lv724 patch smoke ok". The skip snippet is unit-tested locally on synthetic inputs.
  exp079 after 2 of 4 splits (vs the 0.724 replay): lumi->ours clean +0.0011 / +0.0004, clean + skip +0.0015 / +0.0007,
  skip alone -0.0004 / -0.0004; A->B clean -0.0011 / -0.0007, clean + skip -0.0007 / -0.0004. exp080 (pool-weight
  sweep 0-0.55, with and without clean + skip) queued after it.
- 2026-11-26 19:05 UTC: exp079 done (outputs/exp079/run.log; vs the 0.724 replay). Means over 4 splits: lumi->ours (as deployed) clean
  +0.0009, clean + skip +0.0011, skip alone -0.0004, v66 +0.0013, sopb -0.0031; A->B clean -0.0009, clean + skip
  -0.0006, skip +0.0001. Test-like draws (300 each), clean + skip: lumi->ours k2 +0.0008 (>0 48%, <0 31%), mix +0.0015
  (>0 50%, <0 26%); A->B k2 -0.0005, mix -0.0005. The deployed setup is lumi->ours: lumibee's fitting run has 42 K4 rows,
  the old-prefix run A only 13, so cleaning matters more there. The replay again does not see the 0.724's sibling odds +
  legacy pool (+0.003 on the board), so it is weak on post-processing. exp080 never started: its until-loop waited on
  `pgrep -f exp079_lv724_clean.py`, which matched the loop's own command line (lost ~1 day); started directly at 19:02.
  Board 19:02 (Code tab + LB CSV): areebbb "0.728 | The Model Lineup" (lightningv08's V52 0.724 code packaged in one cell, plus
  notes), lightningv08 "0.727 | Qwen3.8-27B + PB115 Hybrid + Sibling Odds" (mathleteutd V12 = lumibee's PB-115 hybrid at 40%
  GLM cover + sibling odds, 0.725; plus GSQ 3.5% and hybrid alpha 0.40; no legacy pool, m3 from the 18-class head);
  LB counts 0.731 x6, 0.730 x8, 0.729 x2, 0.728 x7, 0.727 x50, 0.726 x56. Bar for sharing: > 0.728.
  kaggle/nlm/build_lv727.py: ntl-lv727cs = the 0.727 + build_lv724's clean + skip patch (stage cell only, 3 hunks; anchors
  and scope checked: feats rows follow sel_ids, delta has one row per selected text); the 0.727's base64 token module
  equals the 0.724's, so build_lv724smoke.py now also builds the smoke for ntl-lv727cs. Smoke (CPU) v2 and the
  ntl-lv727cs GPU commit v1 pushed 19:05.
- 2026-11-26 19:12 UTC: #139 ntl-lv727cs v1 submitted 19:09:42 UTC (sub 58962458; see submissions/INDEX.md). Smoke v2 on the 0.727 stage OK
  (42 rows dropped, skip 1.2044, finite, differs from the unpatched head); commit COMPLETE 19:08, pulled code == build,
  committed prefix_variant_stage.py == build, no traceback, 3 rows. verify_commit.py is gone (it lived in a scratchpad
  folder the 3-day cleaner removed); the same checks were run by hand.
  exp080 (outputs/exp080/run.log), stopped after 3 of 4 splits because the 0.727 has no pool: vs the 0.724 replay (p 0.25),
  no pool + clean + skip lumi->ours +0.0030 / +0.0022 / +0.0011, A->B -0.0026 / +0.0007 / -0.0022; no pool without the
  fix lumi->ours +0.0000 / +0.0007 / +0.0011, A->B -0.0015 / +0.0004 / -0.0015. So on the no-pool head the fix is worth
  +0.0015 as deployed (lumi->ours) and -0.0005 on A->B, the exp079 pattern. Pool weights 0.15-0.55 without the fix: flat.
  exp081 (experiments/exp081_lv727_knobs.py) started: the 0.727 replayed (ll18 only, m3 from ll18, alpha 0.40, cover 0.40,
  broad return, sibling odds) with #139's clean + skip as the reference; sweeps alpha 0.25-0.70 and cover 0.30-0.60.
  Our 11-22 check found cover > 30% flat out of fold, but without sibling odds, which reads the stage's within-family
  evidence on every covered row. The stage's planner caps cover at what fits the time left, so a higher cap is safe.
- 2026-11-26 19:21 UTC: exp081 4-split means vs #139 (alpha 0.40, cover 0.40, clean + skip), lumi->ours / A->B:
  - the 0.727 itself -0.0010 / +0.0002; clean without skip -0.0007 / -0.0004 (the skip helps in both setups here).
  - alpha 0.25 -0.0001 / +0.0002, 0.55 +0.0001 / -0.0003, 0.70 +0.0010 / -0.0018: noise, no lever.
  - cover 0.30 -0.0006 / -0.0005; 0.50 +0.0008 / +0.0002 (per split lumi->ours +7 / +11 / +4 / +11, A->B +11 / +4 / +4 / -11
    x 1e-4); 0.60 +0.0010 / +0.0002 (A->B 2 of 4 splits > 0); alpha 0.55 + cover 0.50 +0.0007 / -0.0005.
  - So with sibling odds, cover rises 0.30 < 0.40 < 0.50 in both setups (the board's 30 -> 40% step agrees), unlike
    our 11-22 no-sibling-odds check. The planner caps the cover at what fits before 8.8 h (reserve 180 s), so a 0.50
    cap gives min(fit, 50%) >= the 0.40 cap's cover; it cannot overrun the budget unless the stage is slower than its
    shrink handles, as for the 0.40 cap.
  build_lv727.py: cover option; ntl-lv727cs rebuilt (code sha unchanged, 9e3d6ca4); ntl-lv727cs-c50 (= #139 with
  --max-cover 0.50 in the stage-run cell; code sha a4f58658) pushed 19:21 as a GPU commit. GPU 71,759 / 75,600 s (the
  #139 commit used ~20 s). Draws pending.
- 2026-11-26 19:22 UTC: exp081 draws (200 each, vs #139; lumi->ours k2 / mix, A->B k2 / mix): cover 0.50 +0.0004 / +0.0001 / +0.0004 /
  +0.0001; cover 0.60 +0.0010 / +0.0002 / +0.0007 / +0.0005; cover 0.30 +0.0002 / -0.0002 / -0.0000 / -0.0002; clean
  without skip -0.0006 / -0.0007 / -0.0004 / -0.0003 (> 0 in 0-9% of draws: the skip is the steadiest piece); the 0.727
  itself -0.0001 / -0.0006 / +0.0005 / +0.0004; alpha: no consistent sign. Cover 0.50 and 0.60 are both small positives;
  on the hidden run both caps likely bind at the same planner-limited cover (est. ~43-50% with this stack's runtime), so
  the committed 0.50 variant (ntl-lv727cs-c50) is the #140 candidate.
- 2026-11-26 19:38 UTC: #140 ntl-lv727cs-c50 v1 submitted 19:23:51 UTC (sub 58962924; commit COMPLETE 19:23, pulled code == build, committed
  stage == build, no traceback, 3 rows). 3 slots left on 11-26, held: the other exp081 knobs are noise (alpha) or the
  same lever (cover 0.60, likely the same planner-limited cover as 0.50 on the hidden run).
  kaggle/nlm/publish_lv727.py: the page for #139 / #140 if one beats the Code-tab top (> 0.728 now). Same kernel made
  public with a new title by quick_save.py (as the 0.706), so the scored version keeps its score. Header: what the
  corruption is (batch-slot pattern, numbers from 11-23), the two-part rule with its code, the board precedent
  (#135 0.716 -> #136 0.718), the exp081 replay numbers vs the 0.727 (as deployed +0.0010; clean without skip +0.0003;
  draws +0.0001 / +0.0006; the A->B check -0.0002 to -0.0005, stated as such), the cover table for -c50, LB table,
  credits (lightningv08, mathleteutd, goodpjw, lumibee, ranjeet258, dennis6886, areebbb, estopadilla, prvsiyan,
  jamesliebel, Llama licence), a note before each changed cell; then the 0.727's own cells and credits. Dry runs on the
  scored v1 pulls: 35 / 36 cells, ~316 KB, code byte for byte; quick_save.py --dry-run OK. visibility_of.py hit a 429
  after 25 inputs (all public); rerun at publish time.
  User (19:2x UTC): commit as soon as the submissions are scored, without waiting for a command, and with no co-author
  trailer (memory commit-sole-author updated).
- 2026-11-26 19:39 UTC: skip threshold from the scored run's own d:lp_mean (self-calibrated) vs the fitting run's constants (shipped): the
  same prefix gives the same constants (lumi 0.1461 / 0.1764 vs ours 0.1448 / 0.1757; A 0.0114 / 0.2009 vs B 0.0113 /
  0.2035), and identical flags at K 4-6 (lumi->ours 35 / 29 / 27, A->B 13 / 7 / 6). No lever; the shipped rule stands.
- 2026-11-26 20:40 UTC: exp082 (experiments/exp082_sib_odds_knobs.py) started while #139 / #140 score: ranjeet258's sibling-odds pass
  on the 0.727 + clean + skip (cover 0.40 = #139, 0.50 = #140), one knob at a time: weight 0.35 / 0.80 (0.55 published),
  clip 2 / 5 (3), refined margin 0.5 / 1.2 (0.8), and the pass off. Same replay, setups and draws as exp081.
- 2026-11-26 20:46 UTC: exp082 done (5 min; outputs/exp082/run.log). Sibling-odds knobs vs #139, 4-split means lumi->ours / A->B:
  clip 2 / 5 and margin 0.5 / 1.2 change no call at all (+0.0000 everywhere, draws 0% > 0); weight 0.35 +0.0008 / -0.0006,
  0.80 -0.0003 / -0.0004; the pass off +0.0000 / -0.0004 (draws +0.0001 to +0.0008, > 0 in 36-46%). cover 0.50 (#140)
  again +0.0008 / +0.0002. The pass sits at its optimum in this replay and moves few rows; no lever, the 3 slots left on
  11-26 stay held.
- 2026-11-27 03:05 UTC: #139 (ntl-lv727cs: the 0.727 + clean + skip) scored **0.720**, -0.007 vs the 0.727 (scored 0.727 for lightningv08;
  its copies show 0.727 / 0.728 as team bests for orel1986, star231, zayd88903, chenghaoge2026, mugundhany). Checks so far:
  (1) no input of the kernel changed after 11-25 07:34 (inputs_of.py: open pool v19 11-25, PB-115 v1 11-24), so not data
  drift; (2) the patched stage re-read: d:lp_mean = flash - glm53 in build_54_matrix (sign right), the skip zeroes delta
  rows aligned with feats.loc[sel_ids], save() JSON fields are plain floats/ints; the patch can move at most the ~1% skipped
  texts plus the 42-row refit, i.e. well under 0.007 of balanced accuracy unless the stage failed outright on the hidden
  run (fallback to the base: about 0.720 is where the 0.727 sits without its stage). No GPU check possible before the 11-28
  quota refresh (~1 h left, pay-to-scale on). #140 (same patch + cover 0.50) decides it: ~0.720 again = the patch breaks
  the hidden run; ~0.727 = #139 was run noise. Board: mathleteutd team 0.730 (19:40 11-26), Code tab sorted by score now
  opens with mathleteutd's "GLM Queue Ramp from Alpha 0.50" (19:38) and jnliang's V90 above the 0.727: bar ~0.730.
- 2026-11-27 03:18 UTC: #140 (ntl-lv727cs-c50: #139 + cover 0.50) scored **0.721**. lightningv08's new notes (V7, 11-27 00:38) say the
  config we forked (GSQ 3.5%, hybrid alpha 0.40) scored **0.726**; the "0.727" was GSQ 3.25% with alpha 0.35; 3.5% / 0.35
  scored 0.724. So the line moves 0.002-0.003 between near-identical runs, but our two runs with clean + skip came in at
  0.720 / 0.721, both 0.005-0.006 under. Two runs that low by chance alone is unlikely. Arithmetic says the patch can only
  do this if it skips far more than the ~1% of covered texts it skipped in our train runs, or if the hidden run's GLM-5.3 pass
  shows no slot corruption, in which case the skipped texts are genuine high-d texts that the head rightly took out of GLM.
  Either way the board says no. **Decision: drop clean + skip on the PB-115 line** (it stays measured +0.002 only on the
  0.716 prefix-head line, #136). cover 0.50 vs 0.40 on the board: +0.001 (one pair, same direction as exp081).
  Board: Code-tab top = mathleteutd "GLM Queue Ramp from Alpha 0.50" (dennis6886's queue calibration: hybrid alpha 0.50 on
  the first 30% of the GLM queue, ramping +0.10 to 0.60 over queue 30-40%; GSQ 3.25%), mathleteutd team 0.730. Board alpha
  trail per mathleteutd: 0.20 / 0.35 / 0.40 / 0.50 = 0.724 / 0.725 / 0.727 / 0.728; flat 0.60 sorts below the 0.727.
- 2026-11-27 03:25 UTC: exp083 (experiments/exp083_queue_ramp_cover.py; outputs/exp083/run.log): the Code-tab top (queue ramp alpha 0.50
  -> 0.60, PB-115 fit on every row, no skip) replayed. 4-split means vs ramp.50 c.40, lumi->ours / A->B: ramp.50 c.50
  +0.0008 / -0.0001, c.60 +0.0006 / +0.0001; draws for c.50 +0.0005 / +0.0002 / +0.0003 / +0.0001 (> 0 in 16-25%, the rest
  mostly ties). The replay does not reproduce the board's alpha trail (flat 0.40 +0.0003 / +0.0010 vs the ramp; flat 0.60
  +0.0014 / -0.0001), so alpha stays a board-only knob here. Cover 0.50 has now come out the same way three times (exp081
  4/4 splits lumi->ours, exp083, board #139 -> #140 +0.001): built ntl-qr-c50 (build_qr730.py: upstream byte for byte
  except '--max-cover' 0.40 -> 0.50, code sha e16fa265) and pushed 03:25 UTC (GPU 71,777 / 75,600 s before the push).
- 2026-11-27 03:27 UTC: #141 ntl-qr-c50 submitted (sub 58979442; commit verified: code == build, stage == build, 36 inputs attached, 3 rows).
  Publish only if it scores above the Code-tab top at score time.
- 2026-11-27 03:29 UTC: Code tab #2 by score, jnliang's "NTL V90 Locked V1 Warm Soup" (team qianzhang 0.730), is a different line: the old
  0.684 stack plus estopadilla's user160 V1 member, sibling residual and typography, with "warm-start model soup" weights
  swapped in for the q8v5 / q14v5 LoRAs, the native_q8 folds and the 27B e152 / e162 adapters. Those weights come from
  jnliang/ntl-hc-v90-warm-soup, which is **private** (GetDataset 403, missing from the kernel's listed inputs), so the soup
  can't be grafted onto the queue ramp. publish_qr730.py written (dry run OK, placeholder score) in case #141 beats the top.
- 2026-11-27 11:10 UTC: **#141 ntl-qr-c50 = 0.729** (the queue ramp at cover 0.50; the queue ramp itself 0.730). Our team best is now
  0.729 (rank 98), not above the Code-tab top (0.730), so not shared. Cover 0.40 -> 0.50 on the board: +0.001 on the
  0.727 + fix line (#139 -> #140), -0.001 here; with 0.001-0.003 run noise that's a null lever, as the small replay gains
  (+0.0008 / -0.0001) allowed. Board 11:10 UTC: Code tab still led by the queue ramp (0.730) and jnliang's V90 (0.730,
  private input); new: areebbb "0.729 | The Model Lineup" (team 0.729), flexonafft "Kiro Reproduction + Residual after
  GLM", mizeroluckygall "PB115 Queue Calibration".
- 2026-11-27 11:14 UTC: areebbb's "0.729 | The Model Lineup" (lightningv08 V52 + hybrid alpha 0.45, cover 0.40) reports a one-change board
  pair on V52: cover 0.30 -> 0.40 at alpha 0.25 = 0.724 -> 0.724, because only ~22% of the test fits the stage's time
  (fixed 1,350 + 1,820 s + ~0.031 s per token, ~2.1 h after the stack), so the cap never binds. If that holds on the 0.727
  line too, the queue ramp's 30-40% band never switches on (the 0.730 = alpha 0.50 flat, 0.728 elsewhere: draws of
  one config, mean ~0.729) and #141's 50% cap changed nothing (0.729 = another draw). Their other pairs: alpha 0.25 ->
  0.35 +0.004; 0.35 -> 0.45 +0.001 twice (noise level); GSQ 3.5% -> 4.0% -0.005 twice. dennis6886 now tests alpha
  0.55 -> 0.65 on the queue ramp. exp084 started (experiments/exp084_pb115_seed_draws.py): the PB-115 head's own draw
  (LightGBM seed triplets, a 15-seed mean, refits on a random 99% of train like #139's) through the queue-ramp replay at
  cover 0.40 and 0.22. PB-115 train features copied to outputs/pb115_lumibee (scratchpad copy ages out).
- 2026-11-27 11:47 UTC: **exp084 (PB-115 head draws) = no lever** (outputs/exp084/run.log). Through the queue-ramp replay, 4 splits:
  - LightGBM seed triplets: sd within a split 0.0004-0.0005, spread 0.0010-0.0013; they change 2-8 of 2,699 final calls.
  - 15-seed mean vs the triplet mean: +0.0000 / +0.0001 (2 of 4 splits > 0 in every setup and cover).
  - refits on a random 99% of the train rows (#139's size): |d| 0.0008-0.0010 vs the stage's triplet, mean -0.0002 to +0.0008.
  So the head's own draw is a small noise source and can't explain #139 / #140's -0.005 (as the earlier drift checks
  found, the board rejected that change, or its draw was bad). More seeds would not move the expected score.
  The replay prefers the 0.40 cover to 0.22 (+0.0018 on split 0), but the board never confirmed extra cover from time.
  exp085 (flexonafft's close-call queue, experiments/exp085_close_call_queue.py) started after it.
- 2026-11-27 12:18 UTC: **exp085 (flexonafft's close-call queue) = no lever** (outputs/exp085/run.log). Same token budget as the
  mass queue, queue ramp on the new positions; 4-split means vs the mass queue, lumi->ours / A->B:
  cover 0.15 -0.0008 / -0.0016 (0/4 both); 0.22 -0.0004 (0/4) / +0.0010 (4/4); 0.30 +0.0004 / +0.0000; 0.40 -0.0001 /
  +0.0001. Test-like draws at 0.22: -0.0002 to -0.0006 in all four. The two setups disagree in sign at 22% and both lose
  at 15%; mass x sqrt(closeness) reads the same. As exp051 (11-14) found for other selection rules, the queue is
  saturated: the extra close calls are rows the stage rarely fixes.
- 2026-11-27 12:21 UTC: board: dennis6886's "[Mod-3] GLM Queue Ramp 0.55-0.65" (the queue ramp with hybrid alpha 0.55, submitted 04:40)
  = **0.729** (team 奶龙 0.727 -> 0.729, no other submission since). Alpha 0.50 draws: 0.728 / 0.730 / our 0.729; 0.55:
  0.729; flat 0.60 (mathleteutd) sits below the 0.727s on the score-sorted Code tab. The blend share has plateaued at
  0.50-0.55: no lever there. Watching the board (p88/watch_board.sh) for flexonafft's close-call queue (submitted 11:06).
- 2026-11-27 12:42 UTC: ozertuu's "0.728 | Residual Sibling Gating + PB115 Hybrid" (updated 11:01) jumped to #1 of the score-sorted Code
  tab, but his team (llmcini) is at 0.725 (last submission 11-26 22:17) on a CSV that already shows dennis6886's 0.729, so
  the position is a listing artefact of the fresh version, not a score above 0.730. Its config is lightningv08's 0.724
  line (alpha 0.35, cover 0.40, GSQ 3.5%, comp_w 0.15): nothing new to take.
- 2026-11-27 19:06 UTC: board (watcher fired 19:05): **flexonafft's close-call queue = 0.730** (team Igor Zharov 0.727 -> 0.730, submitted
  11:07; the notebook is still listed as "NTL | Kiro Reproduction + Residual after GLM", its cells are "GLM Queue Ramp |
  Prioritize Close Calls" = the queue ramp + GLM mass x closeness queue order). It ties its base (the queue ramp 0.730),
  as exp085 predicted: no lever. **llmcini (ozertuu, amonstream) 0.725 -> 0.730** from a submission at 07:39. The public
  notebook (16:37, retitled "0.730+ | Residual Sibling Gating + Dual-27B NF4 + PB115 Tri-Head Hybrid") now adds a
  "Stage 1.5": two public Qwen3.8-27B NF4 LoRA classifiers (nischaydnk/ntl-27b-adapters-pub e162 + e152,
  nischaydnk/ntl-27b-nf4-shard1-4, takasuh168/qwen38-27b-nf4-name-that-llm; the jnliang V90 lineage) for top-4 close calls,
  a tri-head PB-115 stage (44% LR + 36% LightGBM + 20% RBF-SVC) and the queue ramp, with the native / GSQ deadlines cut
  to 5.5 h / 4.6 h for time. Which version scored at 07:39 is not visible; either way it ties 0.730. Board: four teams
  at 0.730 (Rohan, qianzhang, llmcini, Igor Zharov), nothing above; ours 0.729.
  The 27B stage in that merge is the public e162 / e152 adapters, not jnliang's private warm soup (V90's 0.730 needs the
  soup), and they were fitted on the train passages, so no OOF check is possible. With the merge tying the queue ramp,
  nothing shows it adds on top: no lever, slots held (19:08 UTC).
- 2026-11-28 07:34 UTC: the board watcher was blind from 11-27 20:29 to 11-28 07:31: GenerateAccessToken returned 429 because
  kglrun.py and kgl.py each generated a token on every call (two per leaderboard read). New kaggle/tools/kgltoken.py
  (shared by kglrun.py, kgl.py, kernel_logs.py) reuses KAGGLE_API_TOKEN or the token cached in credentials.json while
  valid (credentials.json still never written). Board at 07:33: unchanged (Rohan, qianzhang, llmcini, Igor Zharov 0.730;
  ours 0.729). New since: goodpjw2008 "Paired LB Ablations | LB 0.728" (16 scored pairs on the 0.716-0.728 line: same
  code twice 0.718 -> 0.718, 0.720 -> 0.719, 0.726 -> 0.728; best single change +0.001, the 25% legacy pool on the 0.728
  code; it confirms the 0.001-0.003 noise floor, no lever); mizeroluckygall "GLM Queue Ramp & Sibling Residuals" = the
  queue ramp verbatim (only the input check and report fields differ). No lever, slots held.
- 2026-11-28 08:15 UTC: board: lightningv08's "0.728 | Qwen3.8-27B + PB115 Queue Ramp" (team 0.727 -> 0.728; slug renamed from
  0-727-qwen3-8-27b-pb115-hybrid-sibling-odds) = mathleteutd's queue ramp with one change, GSQ share 0.0325 -> 0.04:
  0.730 -> 0.728. Third negative read for GSQ 4% (areebbb -0.005 twice); the peak stays at 3.25-3.5%. No lever.
- 2026-11-28 09:49 UTC: user: "continue experimenting, you have MPS here and Kaggle GPU on the platform, use as much as you can, try
  to beat it". GPU quota reset (0 / 75,600 s, TPU 0 / 72,000 s, refresh 12-05); deadline 2027-01-13.
  - Where the Code-tab top still loses (queue-ramp replay, lumi->ours, default folds; scratchpad p89/errors.py):
    stack 0.6465 -> 0.6883. Gemini flash 3.7 <-> 3.8 47 each way + 3.7 -> 3.6 27 (~145 in the trio); the GPT-5.5 / 5.6
    block ~150; claude-fable-5 <-> the GLM pair ~65; kimi-k3 -> gpt-5.5 22. 511 errors within a family, 330 across.
  - **#137's Kimi-K3 stage most likely ran** (new reading of the score timing): wait_scores polls every 300 s and saw
    0.719 at 23:13, so the hidden rerun took 8.05-8.15 h with queue; #138 (the same 0.720 base, no K3) took 7.7 h
    although #137 had GSQ off and a 20% GLM cap. The ~1.5 h extra is the K3 stage reading its ~400 texts (~10%). So K3
    at exp076's +0.006-0.009 OOF coverage read 0.719 on the board (the base's band 0.719-0.721): no lever.
  - **exp086** (experiments/exp086_sibling_ll_blocks.py, outputs/exp086/run.log): does any likelihood we hold separate
    the confused siblings? Oracle-family test: rows of one block, prompt folds, an LR on the stack's own block
    log-probs vs the same LR with a source's per-text features added (C 0.05 / 0.3). Sources: GLM-5.3 + Flash under
    prefix B (PB-115 columns), Flash old prefix, Qwen3-4B-Base, Qwen3.8-27B, Kimi-Linear, gpt-oss-20b, Kimi-K3.
    - Gemini flash trio / 3.7 vs 3.8, GPT-5.5 / 5.6 block, GPT-5.6 trio, Claude 5: every source -0.07 to +0.02,
      mostly < 0 (intervals across 0 or below); sources alone 0.30-0.58 within the block (3.7 vs 3.8 at 0.51-0.58).
    - claude-fable-5 vs the GLM pair: the GLM pair +0.28 (0.50 -> 0.78), Flash old prefix +0.06, the rest ~0.
    - kimi vs gpt-5.5: K3 +0.023 [-0.015, +0.069] at C 0.05, -0.003 at 0.3.
    So no open model's likelihood carries non-GLM sibling evidence (a Gemma likelihood for the flash trio is not
    worth the GPU); the GLM pair's own block is the only place conditioning can pay.
  - **exp087 started: prefix R**, a request-conditioned GLM likelihood. The prompts are topic + tone requests ("a
    poetic paragraph about the Voyager Golden Record"); prefix B gives GLM only the length. kaggle/glmll/build_promptrec.py
    -> ntl-promptrec (pushed 09:46): Qwen3-8B (the instruct model the public pipeline attaches, so a test-time stage can
    use it), thinking off, greedy, reconstructs each train passage's request from the passage alone. build_glmll.py
    prefixr -> ntl-glmllpr-flash (Flash under "<request> Write a single paragraph of about N words, with no title or
    headings.", the runner's per-text user turn patched to fill {rec}; the prefix / prefixc kernels rebuild
    byte-identical). experiments/exp087_prefix_r.py: heads ours -> ours on B / CB (prefix C, the null control) / RB /
    RR, head alone and the queue-ramp replay. MPS note: batched left-padded generation breaks on MPS (rows decode to
    "!!!"); CPU fp32 is fine, so the kernel redoes any such row unpadded.
- 2026-11-28 12:10 UTC: **exp087 prefix R (Flash) = negative** (outputs/exp087/rb.log). ntl-promptrec: 2,699 requests in 1,065 s (Qwen3-8B,
  0 empty, 0 redone); ntl-glmllpr-flash COMPLETE 11:58 UTC (~1.9 h T4). Same-run heads (ours -> ours), 4 splits:
  - B: head 0.226-0.235, trio block BA 0.748-0.766, GLM pair AUC 0.902-0.906, replay 0.6898-0.6942.
  - CB (prefix C control): replay -0.0012 (0/4); k2 -0.0019, mix -0.0008.
  - **RB: head 0.217-0.224, trio 0.699-0.715, pair AUC 0.881-0.887, replay -0.0121 (0/4); k2 -0.0130 (<0 in 91%),
    mix -0.0108 (86%).**
  Why: alignment is fine (n_tok identical to B, the surprising tokens sit at the same positions), but under a specific
  request GLM-Flash is very peaked on the opening: the first 3 text tokens average lp -8.9 / -6.8 / -6.3 under B and
  -5.4 / -2.6 / -3.0 under R, and many openings go to p ~ 1 ("Explain the importance of data science communities ..."
  -> "Data science communities" at rank 0). A request reverse-engineered from the passage explains every model's
  opening, and the opening is where the GLM pair is told from the rest. RR (ntl-glmllpr-glm53) still queued; exp088
  tests R and the old prefix as extra columns next to B instead of replacements.
- 2026-11-28 12:24 UTC: **exp088 (experiments/exp088_prefix_stack.py, outputs/exp088/run.log): extra Flash readings as added
  columns = positive on every split.** Same-run heads (ours -> ours), PB-115 + a second reading's 24 columns (+ its
  diff-feature contrasts against B's Flash), queue-ramp replay vs B over 4 splits / 200 test-like draws (k2, mix):
  - B+R (Flash prefix R): +0.0026 (4/4); k2 +0.0013 (>0 56%), mix +0.0010 (50%).
  - B+O (Flash old prefix, the stage's own "Reasoning Effort: Max" prefix, no user turn): +0.0026 (4/4); k2 +0.0020
    (56%), mix +0.0018 (56%).
  - B+OG (Flash + GLM-5.3 old prefix): +0.0031 (4/4); k2 +0.0028 (66%), mix +0.0018 (59%).
  - B+R+O: +0.0033 (4/4); k2 +0.0036 (76%), mix +0.0033 (62%).
  GLM pair AUC 0.902-0.906 -> 0.913-0.928 in every case; the 18-class head moves little. Flash is deterministic
  across runs (lumibee's prefix-B Flash features = ours, correlation 1.0 on all 24 columns), so a second Flash
  reading only carries the GLM-5.3 run noise B already has. Open: does it survive a new run (exp088b: heads fitted on
  lumibee's B run + exp050's old-prefix run, scored on ours + exp051's, with nulls: B's Flash columns duplicated and
  a row-permuted view), and how short can the second reading be (160 / 64 / 32 tokens). Test-time cost of view O at
  cover 0.40 (cost model): ~4,300 s for a full 160-token Flash pass, ~2,100 s at 64 tokens. ntl-glmllpo-flash
  (build_glmll.py prefixo: view O read with the deployed stage's binary, sha a9e071..., and runner, cut 160) waits for
  a GPU slot (2 batch sessions max; ntl-glmllpt-flash and ntl-glmllpr-glm53 both QUEUED since 12:12 / 10:06).
- 2026-11-28 12:44 UTC: **exp088b (experiments/exp088b_prefix_stack_xrun.py, outputs/exp088b/run.log): view O survives a new run.**
  Heads fitted on lumibee's prefix-B run + exp050's old-prefix run, scored on our prefix-B run + exp051's (its own
  decode), as deployed; replay vs B over 4 splits / k2 / mix draws:
  - nulls: B+dup (B's Flash columns twice) -0.0006 (1/4), -0.0003 / -0.0000; B+perm160 (view rows permuted) +0.0012
    (3/4; +0.0037 on split 0 alone), -0.0011 / -0.0008 in the draws. Adding columns alone moves the replay by up to
    +-0.004 on a split, so single-split readings are not enough here.
  - B+O160 +0.0027 (4/4), +0.0015 / +0.0024; B+OG160 +0.0037 (4/4), +0.0033 / +0.0030 (needs a second GLM-5.3 pass:
    too slow at test time).
  - B+O64 +0.0020 (4/4), +0.0024 / +0.0027 (k2 > 0 in 57%, mix 63%); B+OG64 +0.0020 (4/4).
  - B+O32 +0.0002 (2/4), ~0 in the draws: 32 tokens are too few.
  GLM pair AUC: B 0.901-0.907, perm 0.900-0.905, O160 0.915-0.920, O64 0.911-0.915. A 64-token second Flash pass at
  cover 0.40 costs ~2,100 s by the stage's cost model. exp088c (running): the same with every head scaled to B's
  mean entropy, to rule out a softer head as the cause. kaggle/nlm/build_qro.py: the queue-ramp fork with view O (a
  third stage pass after GLM-5.3 when 1.25x its estimate fits before the deadline, else PB-115 alone; train features
  shipped in the notebook from ntl-glmllpo-flash); the patched fit_and_predict_pb115 runs locally on a held-out fold
  (scratchpad p90/test_stage_vo.py: 145 columns, fold 0 GLM pair AUC 0.930 -> 0.942).
- 2026-11-28 13:07 UTC: **exp088c (exp088b with every head scaled to B's mean entropy; outputs/exp088c/run.log): the gain is
  information, not a softer head.** View O makes the head sharper, not softer (mean entropy B 2.311-2.316, O160
  2.267-2.268, O64 2.291-2.295, perm 2.310-2.314). Entropy-matched, vs B: O160 +0.0025 (4/4), k2 +0.0015, mix +0.0018;
  **O64 +0.0020 (4/4), k2 +0.0023 (>0 56%), mix +0.0025 (60%)**; OG160 +0.0035 (4/4); perm160 +0.0012 (3/4), -0.0011 /
  -0.0008; dup -0.0006. Decision: candidate = the Code-tab top (queue ramp, 0.730) + view O at 64 tokens
  (build_qro.py 64), the only change. Expected on the board: about half the replay gain (~+0.001; the GLM-5.3
  corruption skip read +0.002 for +0.004 OOF), so a draw above 0.730 is likely but not certain. Waiting for
  ntl-glmllpo-flash (train features with the deployed binary); both batch GPU slots are held by QUEUED kernels.
- 2026-11-28 13:14 UTC: build_qro.py checked end to end (experiments/exp088_e2e/: the patched stage's main() on a held-out prompt fold,
  fake_pipeline.py serving our real prefix-B readings and exp051's independent old-prefix Flash run, heads on the
  other folds with exp050's view O at 64 tokens; the commit run never reaches this code because of FAST_COMMIT).
  Paths: view O on (third pass, 145 columns, report 'view_o': 'done'), off (byte-identical behaviour to upstream),
  skipped when 1.25x its estimate exceeds the time left, failed pass (exit 1) -> PB-115 alone; all exit 0. The new
  setup cell round-trips the shipped train features (max |diff| 5e-8). Stage-only BA (no post-processing), off -> on,
  folds 0-4: 0.7000 -> 0.7056, 0.6619 -> 0.6563, 0.7000 -> 0.7000, 0.7204 -> 0.7222, 0.6648 -> 0.6722 (mean +0.0019,
  as the replay's +0.0020). The view O pass is capped at 2x its estimate.
- 2026-11-28 13:25 UTC: exp088d (experiments/exp088d_view_pair.py, outputs/exp088d/run.log; cross-run, entropy-matched): exp078's
  31-column paired block between the B and O Flash readings (first 64 tokens). B+O64 +0.0022 (4/4), k2 +0.0021, mix
  +0.0027; B+O64+P +0.0027 (4/4), +0.0024 / +0.0027; B+P alone +0.0019 (4/4), +0.0006 / +0.0009. The block adds
  +0.0005 on the splits and nothing in the draws: not taken; the candidate stays build_qro.py 64.
- 2026-11-28 14:53 UTC: does view O fit the hidden run's time? The stage's planner (stage_qr.py) takes cover = min(what fits 1.1x
  Flash + GLM-5.3 before 8.8 h less 180 s, max_cover x N), so at the queue ramp's cap 0.40 any slack is left over after
  GLM-5.3. #141 (this pipeline, cap 0.50) went from submission 03:27 to score 11:10 (7.7 h including queue and the
  300 s poll), so its stage stopped >= 1.1 h before the deadline: cover-capped, not time-limited, even at 0.50. At cap
  0.40 the slack is that plus 0.10 x N texts of both passes (~0.6 h at N 4,000), ~1.7 h in all, against 1.25 x ~2,100 s
  (~0.7 h) for view O at 64 tokens; at N 8,000 the pass needs ~1.2 h of a ~2.3 h slack. The upstream payload's
  run_pipeline.py, segio.py, features.py and v1_stage.py are byte-identical to v1src716/ (sha256), so ntl-glmllpo-flash
  also runs the exact invocation of the third pass (binary, runner, prefix O) before any submission depends on it.
  Kaggle has started no GPU session for this account since ~12:08 (ntl-glmllpr-glm53 and ntl-glmllpt-flash QUEUED;
  GPU used 7,709 s, unchanged). exp088e (exp088b reverse: fitted on ours + exp051's run, scored on lumibee's + exp050's,
  entropy-matched) running.
- 2026-11-28 15:16 UTC: **exp088e (exp088b reverse, entropy-matched; outputs/exp088e/run.log): view O at 64 tokens holds the other way
  round.** Fitted on our prefix-B run + exp051's old-prefix run, scored on lumibee's + exp050's; replay vs B over 4
  splits / k2 / mix: **B+O64 +0.0022 (4/4), +0.0021 (>0 61%), +0.0020 (57%)**; B+O160 +0.0021 (4/4), +0.0013 / +0.0011;
  B+OG64 +0.0017 (4/4), +0.0026 / +0.0013; B+O32 -0.0001 (2/4); nulls B+dup -0.0001 (2/4), +0.0000 / -0.0001,
  B+perm160 +0.0003 (3/4), -0.0013 / -0.0011. O64 is the steadiest design in both directions (forward +0.0020 /
  +0.0023 / +0.0025), so the candidate stays build_qro.py 64.
- 2026-11-28 18:51 UTC: the T4 queue moved: ntl-glmllpr-glm53 RUNNING since ~16:30, ntl-glmllpt-flash since ~18:00. GPU quota 20.5k s
  used + 41.4k s reserved by the two running sessions (Kaggle reserves each session's remaining max runtime) of
  75.6k. kaggle/tools/push_when_free_q.sh = push_when_free.sh + a guard: it pushes only while total - used - reserved
  >= MIN_FREE_S (default 4 h), so a new session cannot reach pay-to-scale even if every session runs long. It now
  pushes ntl-glmllpo-flash (the old loop gave up after 4 h of "Maximum batch GPU session count of 2 reached").
- 2026-11-28 19:20 UTC: **exp087 RR (outputs/exp087/rr.log; ntl-glmllpr-glm53 COMPLETE ~19:10, ~2.7 h T4): both models under prefix R
  = positive**, where Flash R alone (RB) lost 0.012. Same-run heads (ours -> ours), 4 splits: RR head 0.216-0.229,
  trio block BA 0.775-0.790 (B 0.748-0.766), GLM pair AUC 0.919-0.922 (B 0.902-0.906), replay **+0.0025 (4/4)**,
  k2 +0.0021 (>0 62%), mix +0.0019 (52%). With both readings conditioned on the same request the Flash - GLM-5.3
  contrasts carry the pair again. Deploying it means a test-time Qwen3-8B request pass (~0.4 s per text on T4 x2:
  ~650 s at cover 0.40), longer user turns (prefix 39-67 tokens) in both passes, and a head fitted on our RR train run;
  no cross-run check exists (one RR run). exp088f (RR + view O, B + RR, same run) running. ntl-glmllpo-flash pushed
  by push_when_free_q.sh and RUNNING (GPU 24.0k used + 42.6k reserved of 75.6k).
  Board: LB CSV teams at 0.731-0.734 today (young1028 0.734, YutaOzaki 0.733, kwa 0.733, Kevin Arvai 0.731, BoW
  0.731); ozertuu/0-730-residual-sibling-gating-pb115-hybrid (18:48, titled "0.731+ | Residual Sibling Gating + PB115
  Tri-Head (Alpha 0.55 -> 0.65)": LR + LGB + Platt RBF-SVC head, sibling residual, all-GLM-out guard; restructured
  cells). The API returns no Code-tab scores and the browser is not connected, so the share bar is taken as > 0.731
  until it can be read.
- 2026-11-28 19:34 UTC: **exp088f (experiments/exp088f_rr_view_o.py, outputs/exp088f/run.log; same run, entropy-matched)**: replay vs B
  over 4 splits / k2 / mix: B+O64 +0.0019 (4/4), +0.0022 / +0.0022; RR +0.0026 (4/4), +0.0021 / +0.0019; RR+O64 +0.0022
  (4/4), +0.0022 / +0.0022 (view O adds nothing on top of RR: both are a second conditioning of the same text);
  **B+RR (PB-115 under B and under R side by side, 230 columns) +0.0059 (4/4), k2 +0.0073 (>0 78%), mix +0.0073
  (75%)**, GLM pair AUC 0.932-0.935 (B 0.902-0.906). The largest head lever of the GLM stage so far, but it needs a
  Qwen3-8B request pass plus a second Flash and GLM-5.3 pass at test time (~3.3 h at cover 0.40, more than the ~1.7 h
  slack), and it has no cross-run check (one GLM-5.3 R run; GLM-5.3 moves with its decode neighbours, Flash does not).
  Next: a shuffled GLM-5.3 R run (decode neighbours as on the test) for a cross-run check, and a replay where R is read
  only on the top of the queue that fits the slack (B+RR head there, PB-115 elsewhere).
- 2026-11-28 19:43 UTC: **exp088g (experiments/exp088g_rr_partial.py, outputs/exp088g/run.log): R read only on the top f of the GLM queue
  (B+RR head there, PB-115 under B on the rest of the 40% queue), same run, vs the upstream replay:**
  f 0.05 +0.0007 (4/4), draws +0.0010 / +0.0008; f 0.10 +0.0025 (4/4), +0.0025 / +0.0024; **f 0.15 +0.0056 (4/4), k2
  +0.0054 (>0 76%), mix +0.0049 (70%); f 0.20 +0.0058 (4/4), +0.0063 / +0.0062**; f 0.30 +0.0059, f 0.40 +0.0059.
  The gain sits in the top 15-20% of the queue. Cost at f 0.15 (~600 texts) by the stage's cost model: Qwen3-8B
  requests ~400 s, Flash R 638 + ~1,340 s, GLM-5.3 R 1,326 + ~2,220 s, ~5,900 s as separate passes; ~4,400 s if the R
  rows join the B passes (one fixed cost per model: the runner's user turns would have to be per row, not per text).
  The hidden run's slack after the B passes at cover 0.40 is uncertain (#141 finished <= 7.7 h with cap 0.50; the
  cost model may be pessimistic, ozertuu's notebook refits it to "free ~22 min"), so a deployment must plan the R
  share from the time left. exp088h (the same with the B cover lowered to make room) running.
- 2026-11-28 19:51 UTC: **exp088h (exp088g grid, outputs/exp088h/run.log): B cover traded for R reads**, vs the upstream (cover 0.40,
  no R), 4 splits / k2 / mix: cover 0.25 / 0.30 / 0.35 without R -0.0013 / -0.0007 / -0.0002; with R on the top f:
  c 0.25 f 0.15 +0.0043 / +0.0048 / +0.0033, f 0.20 +0.0045 / +0.0057 / +0.0047; **c 0.30 f 0.15 +0.0048 / +0.0052 /
  +0.0043, f 0.20 +0.0050 / +0.0061 / +0.0057**; c 0.35 f 0.20 +0.0056 / +0.0063 / +0.0062; all 4/4 splits. R on the
  top 15-20% is worth ~7x the last 10-15% of B cover. Deployment sketch (exp090, if the shuffled GLM-5.3 R run confirms
  the gain across runs): a Qwen3-8B request pass on the top of the queue, R rows appended after the B rows in the same
  Flash and GLM-5.3 passes (one fixed cost per model; the runner's shrink then drops R rows first), the B cover cap
  lowered to make room, and a B+RR head (lumibee's B + our RR train runs) on the rows read both ways.
- 2026-11-28 20:03 UTC: **exp090 built: kaggle/nlm/build_qrr.py -> ntl-qrr20c25** (the queue ramp + R rows on the top of the queue).
  Stage patches: plan (R rows for the top k <= 20% of the test before B cover above 25%, B then up to 40%, all by the
  stage's 1.1x cost model plus a Qwen3-8B request pass at 240 s + 0.45 s per text); the request pass
  (/kaggle/temp/v1_promptrec.py = ntl-promptrec's prompt and decoding, subprocess, 2x time limit); R rows (id + '#r')
  after the B rows in the same Flash and GLM-5.3 passes (NTL_REC_ROWS: a per-row request before the 0.716's length
  instruction; the run_pipeline.py patch is inert without it); R rows that do not fit GLM-5.3 dropped first; the
  runner's shrink keeps a prefix, so it drops R rows first; the B+RR head (lumibee's PB-115 train features + our RR
  runs at cut 160, shipped gzip+base64 with sha256) on rows read both ways, entropy-matched on those rows to PB-115.
  The payload's v1_token_features.py on our B runs cut at 160 equals the replay's extra61 exactly (max |diff| 0.0), so
  the shipped R train features are the replay's.
  experiments/exp090_e2e/ (fake runner serving our B / R runs and checking every row's user turn; fake request pass
  serving ntl-promptrec's requests): stage-only BA, upstream -> exp090 (R on 107-108 texts, B 0.40), folds 0-4:
  0.7000 -> 0.7093, 0.6619 -> 0.6563, 0.7000 -> 0.7056, 0.7204 -> 0.7278, 0.6648 -> 0.6796 (mean +0.0063; replay +0.0058
  at c 0.40 f 0.20). Fold 1 paths: too little time -> 'off', upstream result; request pass exit 1 -> upstream; Flash
  drops 30 rows -> R on 77 texts (0.6601); GLM-5.3 drops every R row -> upstream; all exit 0.
  kaggle/nlm/build_qrrcheck.py -> ntl-qrrcheck (GPU, the upstream's image and binary): Qwen3-8B requests on 48 train
  texts vs ntl-promptrec's, and a merged Flash pass (24 B + 24 R rows) vs the train runs. Queued before the shuffled
  GLM-5.3 R run (cross-run check), both by push_when_free_q.sh.
- 2026-11-28 20:16 UTC: exp089 prefix T (outputs/exp087/tb.log; ntl-glmllpt-flash COMPLETE): Flash told only the request's tone, GLM-5.3
  under B (TB): head 0.214-0.224, trio 0.744-0.748, pair AUC 0.893-0.900, replay **-0.0043 (0/4)**, k2 -0.0039, mix
  -0.0033. Negative, like RB: a conditioning that only one of the two models gets breaks the Flash - GLM-5.3 contrasts.
  Conditioning pays only when both read it (RR), and most as extra columns (B+RR, exp090).
- 2026-11-28 20:40 UTC: ntl-glmllpo-flash COMPLETE (2,699 texts, 362,706 rows, 5,212 s): view O read with the deployed binary and
  runner is bit-identical to exp051's 160-cut old-prefix Flash run (first 64 tokens: 100% of token scores identical,
  feature |gap|/sd max 0.00) and close to exp050's 512-cut run (80% identical, p90 0.13 nats, the decode shape). So the
  train features ntl-qro64 ships are exactly exp088e's fitting side (+0.0022 reverse cross-run). ntl-qro64 built
  (build_qro.py 64, code sha 82a07972; shipped train features 2,699 x 25, sha-checked); its commit waits for a GPU slot
  (ntl-qrrcheck and ntl-glmllpr160s1-glm53 queued in both). kaggle/tools/verify_commit.py: the pre-submit checks
  (pulled code == build, submission.parquet, committed stage == build, no traceback); checked on #141's kernel: ALL OK.
- 2026-11-28 22:44 UTC: **ntl-qrrcheck COMPLETE** (outputs/glm_runs/dl_ntl_qrrcheck; the upstream's image, Qwen3-8B mounted at
  /kaggle/input/models/qwen-lm/qwen-3/transformers/8b/1). (a) the fork's request pass on 48 train texts: exit 0 in 80 s
  including the model load (the plan budgets 240 s + 0.45 s per text, ~2.4x this); **46 / 48 requests identical** to
  ntl-promptrec's, the two others paraphrases of it (batch neighbours). (b) the patched runner, 24 B + the same 24 texts
  as R rows in one Flash pass at cut 160: exit 0, token counts equal to the train runs for every row; B rows vs
  ntl-glmllp-flash |lp diff| median 0.0098, p90 0.17, first token median 0.018; **R rows vs ntl-glmllpr-flash median
  0.0084, p90 0.14, first token median 0.009**: the request lands in each R row's user turn as in the train run (a
  missing or misplaced request moves every token, the first ones most), and R rows are no noisier than B rows. Flash
  moves with its decode neighbours too (p90 0.14-0.17 nats); the cross-run check covers that. 1,244 s for the pass,
  mostly the cold read of the segments (seg 0 474 s). #142 (ntl-qro64, view O cut 64) submitted 22:41 UTC.
  experiments/exp090x_rr_xrun.py written for the shuffled GLM-5.3 R run (running).
- 2026-11-28 22:50 UTC: ntl-qrr20c25's first push was refused (SaveKernel 400): the notebook was 2.4 MB with the RR train CSVs
  embedded (largest pushed before: 1.04 MB; float32 + xz still 1.25 MB). The CSVs now ship as the private dataset
  omerfarukmerey/ntl-rr-train (3 files, sha256 pinned in the notebook; RR off if any is missing or differs; lookup
  tested on a fake input tree with both mount layouts, a stray flash_features.csv and a corrupted copy). Notebook
  331 KB, only the setup cell differs from the earlier build. Commit COMPLETE 22:50 (code sha b61482dd):
  verify_commit.py ALL OK, log "RR train files found: 3 / 3". Ready to submit once exp090x (the shuffled GLM-5.3 R
  run) holds.
- 2026-11-29 01:25 UTC: **exp090x cross-run: partial R holds on new GLM runs** (outputs/exp090x/{fwd,rev}.log). Shuffled R runs
  ntl-glmllpr160s1-flash (5,700 s) and -glm53 (11,353 s), all 2,699 texts; vs the first R runs only 0.7% of Flash
  token scores identical (p90 0.18 nats), R design median |diff| 0.015. Forward (fitted on lumibee's B + our first R
  runs, scored on our B + the shuffled R runs, as deployed) vs the upstream's c 0.40 / f 0: **c 0.40 f 0.20 +0.0060,
  c 0.25 f 0.20 +0.0050, f 0.15 +0.0043-0.0053, f 0.10 +0.0021, f 0.40 +0.0073, every cell 4/4 splits**; k2 draws
  +0.0046-0.0059 (>0 69-74%), mix +0.0045-0.0071. Reverse: c 0.40 f 0.20 +0.0063, c 0.25 f 0.20 +0.0052, all 4/4;
  k2 +0.0050-0.0072, mix +0.0035-0.0065. = the same-run exp088h (+0.0058 / +0.0045), so the B+RR head's gain is not
  the fitting run's GLM noise. ntl-qrr20c25 v1 submitted as #143 (01:25 UTC).
- 2026-11-29 01:47 UTC: exp090y (outputs/exp090y/{fwd,rev}.log): a shorter R reading for more R texts, cross-run as exp090x. An R
  row (prefix with request ~47 tokens + text, mean 121 tokens) cut at 96 / 64 / 48 costs 0.80 / 0.66 / 0.56 of one
  at 160. At equal time vs the deployed R160 f 0.20 (+0.0060 fwd / +0.0063 rev): R64 f 0.30 +0.0062 / +0.0046, R48
  f 0.40 +0.0067 / +0.0055, R96 f 0.30 (1.2x the time) +0.0086 / +0.0048: no cut wins both ways, R160 is the robust
  one. f above the B cover adds nothing (c 0.25: f 0.30 = f 0.40; R rows outside the cover are unused). R160 f 0.30 vs
  f 0.20 +0.0012 / +0.0011 at c 0.40: a larger R share pays a little if the hidden run has the time.
- 2026-11-29 02:03 UTC: exp090z (outputs/exp090z/{fwd,rev}.log): RR (#143) and view O (#142) do not stack. Cross-run, cover 0.40,
  f 0.20: RR +0.0060 / +0.0063; B+RR on the top + B+O64 on the rest +0.0061 / +0.0062; B+RR+O64 on the top + B+O64 on
  the rest +0.0057 / +0.0071 (draws +0.0002 to +0.0008 over RR). O64 alone +0.0020 / +0.0022 on the whole queue, so
  view O's gain sits in the top of the queue, which RR covers. A combined notebook would spend R time for ~+0.0003:
  not built.
- 2026-11-29 02:21 UTC: exp090w (outputs/exp090w/{fwd,rev}.log): the reread needs both models. Cross-run, cover 0.40: B+RR f 0.20
  +0.0060 / +0.0063; extra columns from one model's reread only: R Flash (24 + contrasts vs B Flash) f 0.20 +0.0020 /
  +0.0019, f 0.40 +0.0025 / +0.0022, draws +0.000 to +0.001; R GLM-5.3 f 0.40 +0.0029 / +0.0025, draws +0.002 to
  +0.003. A Flash-only reread (~37% of the cost, so ~2.5x the texts) is worth less than half of B+RR at f 0.20: the
  gain is in the paired Flash / GLM-5.3 contrasts under the request.
- 2026-11-29 04:24 UTC: exp090x grid2 (outputs/exp090x/grid2_{fwd,rev}.log): the planner's R cap 0.30 vs the deployed 0.20, cross-run. Time per
  test text ~ 4.8 c + 5.7 f s (B read, R read + request). Replay fwd / rev vs the upstream c 0.40: (0.40, 0.20) +0.0060 /
  +0.0063 (#143); at about its time (0.30, 0.30) +0.0065 / +0.0069, (0.35, 0.25) +0.0066 / +0.0075; with more time
  (0.40, 0.30) +0.0072 / +0.0074; at (0.35, 0.20)'s time (0.27, 0.27) +0.0063 / +0.0070 vs +0.0058 / +0.0061. All 4/4,
  k2 / mix draws agree (+0.0005-0.0016 over (0.40, 0.20)). With FMAX 0.30 the planner would land near (0.29, 0.29) on
  #143's budget: about +0.0005 OOF, ~+0.0003 on the board. Below run noise; not built until #143 scores.
- 2026-11-29 04:56 UTC: exp090v (experiments/exp090v_rr_gain.py, outputs/exp090x/v_{fwd,rev}.log): per-token request gain does not add. PB-115's
  35 paired-token columns computed between each model's R and B readings of the same text tokens (70 columns; our B
  run's tokens on both sides, B / R columns cross-run as exp090x). Cover 0.40, fwd / rev: B+RR f 0.20 +0.0060 / +0.0063,
  B+RR+G f 0.20 +0.0065 / +0.0055, f 0.30 +0.0080 / +0.0072 vs B+RR f 0.30 +0.0072 / +0.0074; draws B+RR+G below B+RR
  both ways (k2 -0.001, mix -0.0004 to -0.0008). Gain columns alone (B+G) +0.0042 / +0.0027: they carry part of RR's
  signal, nothing beyond it.
- 2026-11-29 05:09 UTC: exp090u (experiments/exp090u_rr_stack_runs.py, outputs/exp090x/u_{fwd,rev}.log): heads fitted on two GLM runs stacked
  (each training text twice; LR penalty per text kept, LightGBM min_child_samples x2) do not help. Scored on our B +
  shuffled R runs (rev: lumibee B + first R runs), vs the upstream B head fitted on the other side, cover 0.40, R f 0.20:
  B head fitted on the scored run +0.0013 / -0.0018, on both runs -0.0002 / -0.0012 (draws ~0); B+RR fitted on the other
  side (as deployed) +0.0060 / +0.0063, on the scored run +0.0078 / +0.0058, on both +0.0069 / +0.0050 (draws +0.0075 /
  +0.0063 vs deployed +0.0058-0.0071 / +0.0065-0.0072). No systematic run shift (same-run fitting is not better both
  ways), so #143's head should not lose on the hidden run; a third train run for stacking is not worth GPU.
- 2026-11-29 05:17 UTC: exp090t (experiments/exp090t_rr_which.py, outputs/exp090x/t_{fwd,rev}.log): which passages get the R reading (decided
  from the stack before the GLM passes), cover 0.40, f 0.20, cross-run fwd / rev: top of the queue (#143) +0.0060 /
  +0.0063; the stack's most uncertain 3-way GLM split in the cover (99% the same rows) +0.0067 / +0.0070, draws equal;
  queue positions shifted down 5% +0.0062 / +0.0066, 10% +0.0051 / +0.0053, 15% +0.0020 / +0.0013; the bottom f of the
  cover +0.0013 / +0.0010; the closest glm-5.3 vs Flash odds in the top 0.30 +0.0038 / +0.0035. The reread pays in the
  most GLM-like passages only; #143's rule stays.
- 2026-11-29 05:34 UTC: where the reread pays (scratchpad p92/rr_confusion.py, fwd, folds None): the top 0.20 of the queue holds 122 of 149
  claude-fable-5 passages, 129 glm-5.3, 136 Flash, ~110 other Claude, 33 kimi-k3. Recall B -> B+RR: fable 0.463 ->
  0.517 (base pipeline 0.470), opus-4-8 0.687 -> 0.720 (base 0.727), glm-5.3 0.753 -> 0.787, Flash 0.773 -> 0.787; 72
  rows change, 35 fixed (20 that B called GLM), 13 broken. The reread mostly undoes the B head's false GLM calls on Claude.
- 2026-11-29 05:34 UTC: exp090s (experiments/exp090s_rr_ref.py, outputs/exp090x/s_{fwd,rev}.log): Qwen3-4B-Base (attached to the notebook;
  ntl-refll's train run) as a third reader in the heads, 61 columns (its PB-115 single-model + extra columns, GLM - ref
  contrasts on 8 features). Cover 0.40, fwd / rev: B+Q on the cover +0.0008 / +0.0001; RR f 0.20 +0.0060 / +0.0063;
  B+RR+Q +0.0062 / +0.0035; B+RR+Q on the top + B+Q on the rest +0.0072 / +0.0040 (draws +0.0069-0.0076 / +0.0057-0.0060
  vs RR +0.0058-0.0071 / +0.0065-0.0072). Unstable across sides and below RR in reverse: dropped (as exp050 found
  outside the GLM rows).
- 2026-11-29 05:43 UTC: exp090r (experiments/exp090r_rr_strength.py, outputs/exp090x/r_{fwd,rev}.log): the update's strength on the reread rows
  only (cover 0.40, f 0.20, cross-run): hybrid alpha 0.30-0.60, blend W 1.2-2.1, B+RR entropy target x0.8 / x0.9 of
  PB-115's, all within +-0.0005 of #143's settings (alpha 0.50, W 1.5, x1.0: +0.0060 / +0.0063) in replay and draws,
  no direction consistent across sides. #143 sits on the plateau.
- 2026-11-29 05:49 UTC: **exp091 prefix X started**: R with the request's tone / style clause cut (kaggle/glmll/build_glmll.py prefixx;
  "Describe dark energy in a poetic and philosophical tone." -> "Describe dark energy."). 88% of Qwen3-8B's requests name a
  tone, which is the request model's reading of the passage's own style; topic-only requests are closer to what every
  author of a prompt answered (2,485 of 2,699 changed; 2,316 -> 1,801 distinct requests). Both models must read it
  (exp089: one-model conditioning breaks the contrasts). ntl-glmllpx160-glm53 and -flash pushed (cut 160, train order,
  ~17k s of the ~25.5k s free GPU quota by the internal quota API), QUEUED. Plan: B+RX vs B+RR (each R run fitted and
  scored on itself, B cross-run), and B+RR+RX; a fork only if RX beats RR both ways and #143 transfers.
- 2026-11-29 09:22 UTC: **#142 (ntl-qro64, view O cut 64) scored 0.726**, -0.004 vs the upstream's 0.730 (and -0.003 vs #141's 0.729). exp088's +0.002 cross-run (fwd and rev) did not reach the board; a third GLM pass on the selected rows is out. #143 (B+RR reread) pending. exp091's topic-only runs (ntl-glmllpx160-*) completed 09:21 UTC; exp091 forward / reverse running.
- 2026-11-29 10:06 UTC: **exp091 (outputs/exp091/{fwd,rev}.log): topic-only reread ties the full request within run noise.** X (tone / style clause cut) moves the GLM features far more than a reshuffle of R (median |diff| 0.063 vs 0.015), but the heads gain the same. Replay vs B, f 0.20, forward / reverse (4/4 splits each): RR a +0.0061 / +0.0060, RR s1 +0.0069 / +0.0070, RX +0.0076 / +0.0078, RR+RX +0.0077 / +0.0069; k2 draws RR a +0.0044 / +0.0060, RR s1 +0.0076 / +0.0081, RX +0.0076 / +0.0076; mix RR a +0.0060 / +0.0055, RR s1 +0.0080 / +0.0073, RX +0.0070 / +0.0066. RX beats the run it was built against (RR a) both ways, but the second R run (s1) matches it: the R-vs-R spread (0.001-0.003) is as large as RX-vs-R. Two rereads (RR+RX) add nothing over one. RX moves the same classes (Fable +0.06, Opus-4.8 +0.01-0.03, GLM pair). Verdict: the request's tone clause is neither the signal nor a leak; no topic-only fork (expected <= +0.001 over #143, a near tie). f 0.30 stays +0.001 over 0.20 for every variant (time-capped in the stage, grid2).
- 2026-11-29 10:08 UTC: **#143 (ntl-qrr20c25, B+RR reread on the top 20% of the GLM queue) scored 0.723**: -0.007 vs the upstream's 0.730, against +0.0060 / +0.0063 cross-run, +0.0063 e2e through the patched stage, and a request pass checked on the scoring image (46 / 48 requests identical, R rows as in the train runs). With #142 (view O, 0.726, -0.004 vs +0.002 OOF) that is two stage additions in a row whose replay sign was wrong on the board. A rerun of the upstream's code scores 0.728-0.730 (star231's mirror 0.728, our cover-0.50 0.729), so #142 is within ~0.002 of noise, #143 is not. Not visible offline: the hidden run's timing (a Qwen3-8B load between the GLM passes can push the GGUF segments out of the page cache, so the passes run cold and the runner's shrink cuts B rows at the tail of the cover) and the real stack's queue (stronger than the replay's 4-member blend, so its top holds fewer of the Claude passages the reread rescued offline). exp092 (ozertuu's quad PB-115 head) running.
- 2026-11-29 10:15 UTC: **exp092 (ozertuu's quad PB-115 head; outputs/exp092/fwd.log) = no lever.** ozertuu's "0.730+ | Residual Sibling Gating + PB115 Hybrid" (re-run 11-29 02:31, cell 0 says 0.731+, team still 0.730) fits PB-115 as 28% LR C=0.04 + 14% shrinkage LDA + 34% 5-config LightGBM + 24% 2-seed Platt RBF-SVC C=2 (raw, no entropy match). Head alone: BA 0.228-0.233 vs B 0.229-0.232; entropy 2.304-2.309 vs 2.311-2.315. Forward cross-run replay vs B, 4 splits: Q +0.0012 (4/4), Qm (entropy-matched) +0.0012, Q without SVC +0.0009; k2 draws +0.0002 (>0 33%), mix +0.0009 (45%). Reverse stopped (forward already flat, CPU to exp093). Also checked: #143's inputs (inputs_of.py) last changed 11-25 07:34 (open pool v19), before the upstream's 0.730 run, so no data drift; every R-side failure in #143's patch falls back to the upstream's PB-115 path (a crash would read ~0.729, not 0.723).
- 2026-11-29 10:15 UTC: **the replay overweights the GLM stage ~5x.** Split 0, cross-run lumi->ours: stack argmax 0.6465, pipeline without the stage 0.6457, with it (cover 0.40) 0.6883: **+0.043**, vs ~+0.007 on the board (the 0.727 line sits ~0.720 without its stage). The 4-member OOF stack confuses GLM with Fable: the top 20% of its GLM queue is 49% GLM and 23% claude-fable-5, and #143's reread gained mostly Fable / Opus-4.8 recall there. The real stack (GSQ-27B, ATLAS, more LoRAs, Fable routing) leaves far fewer such rows, so stage levers read too large here and can flip. exp093 (experiments/exp093_stack_strength.py) re-measures RR and cover 0.50 under stronger stand-in stacks (z + beta * onehot(y)) up to where the stage's gain matches the board.
- 2026-11-29 10:27 UTC: **exp093 (outputs/exp093/{fwd,rev}.log): a stronger stand-in stack does not flip the reread.** z + beta * onehot(y), 4 splits, forward / reverse: beta 0 stack 0.6465, stage gain +0.044 / +0.046, RR +0.0060 / +0.0063, cover 0.50 +0.0008 / +0.0005; beta 0.5 stack 0.797, stage +0.0144, RR +0.0027 / +0.0053, c0.50 -0.0002 / +0.0001; beta 1.0 stack 0.892, stage -0.0093 / -0.0077 (the stage now overrides right calls), RR +0.0048 / +0.0039; beta 1.5-2.5 stack 0.948-0.989, stage -0.020 to -0.022, RR +0.0051 to +0.0082 (all 4/4). The queue top barely changes (GLM 49% -> 56%, Fable 23% -> 18%): a uniform pull fixes easy rows everywhere, not the GLM / Fable confusion. So the reread beats PB-115 on the rows it rereads in every regime of this replay, and the cover change stays ~0. At the real stack's strength (~0.72, beta ~0.2) the replay's stage still gains ~+0.03 vs the board's ~+0.007: the stage's GLM heads work far less well on the hidden test than out of fold, and that gap is not a stack effect. What it is (test-time GLM readings vs train-time ones beyond what two train runs show, the public split's class mix, or board noise on ~a third of 4,000 rows) cannot be told apart offline. Verdict: offline gains for GLM-stage changes are not evidence for the board; no stage submission without a board-side signal.
- 2026-12-21 17:35 UTC: **the board after three weeks away: Code-tab top 0.757 (14 notebooks), all on lightningv08's 0.756** ("0.756 | Qwen3.8-27B + Kimi + Cross-Family ATLAS": 27B NF4 e162 reader at 2.20, GLM-5.3 / Flash PB-115 stage, Kimi-K3 probe, GPT class-tag reader, paired ATLAS 0.44, wellkilo's cross-family review). LB CSV teams reach 0.844 (private methods); we are 3181st with 0.730-line scores. Scored versions read in the browser ("Best Score X Vn") and pulled by version (kaggle/tools/pull_version.py), then diffed cell by cell: (1) **the 0.756 code is deterministic on the board**: lightningv08 V22 (cross review 0.32, no 0.20 challenger weight), his V26 (0.30 + 0.20) as bigbag1983's forka V1 and ozertuu V48, areebbb V55 (= V22's review) and ztyz11's probe7 V3 (= V26) all read 0.756, ztyz11's probe4 (sibling odds 0.55 -> 0.45) 0.755. (2) **evereschen's Flash Morphology Gate** (one cell after the cross review: same-prompt reciprocal TF-IDF partners both labelled Gemini 3.7 / 3.8 Flash, two fixed style views, at most one moves) reads 0.757 in about ten identical copies (maratsaratov V11, matterhorn3838, bigbag1983 forkb, csvyyds, dulnithliyanage, fhjzwh, mizeroluckygall) and in hhhhhhyc's three knob variants: +1 public row, knob-flat. (3) **a lower Kimi-K3 probe weight** (kimi_plan.py PROBE_WEIGHT 0.10, which enters the Kimi vote and the paired ATLAS margin): banany338 V32 0.07 on V26 = 0.757; kozykappa V45 0.08 on V22 = 0.757 (his title's "probe calibration"; the peer-review cell came later in V49, not shown as scored); wellkilo V1 0.08 on V22 restructured = 0.757. Nobody public has combined (2) and (3); mzishran's flash + distinct-pair completion (V37) is not his best (0.755 V33), so not used. With one public row worth ~0.001 and a deterministic board, two levers on different rows (Flash duplicates vs Kimi votes and ATLAS margins) should add: kaggle/nlm/build_fg757.py builds maratsaratov V11 (sha256-pinned) + probe 0.07 (ntl-fg-p07 = banany V32 + the gate cell), + kozykappa V45's probe 0.08 and review (ntl-fg-p08c = V45 + the gate cell), + 0.08 alone (ntl-fg-p08), + 0.07 and kozykappa V49's prompt-peer review (ntl-fg-p07-peer; at most 8 Claude / Gemini rows, unscored lever), + 0.05 (ntl-fg-p05, the probe direction extended). Every build was diffed against its two scored parents: only the intended lines differ. Pushed for FAST_COMMIT runs (GPU quota 0 / 21 h used, refresh 12-26).
- 2026-12-21 22:03 UTC: **exp094 started: the 0.771 team's public Bi-Cluster readers.** Board check through the API (browser extension not connected): the score-sorted Code tab still starts with the 0.757 copies (matterhorn3838, maverickss26 v6 = maratsaratov V11 + a stage ledger, the gate copies, kozykappa, banany338, wellkilo, bigheadjr probe 0.08), LB CSV: 438 teams >= 0.757, 188 >= 0.758 (wellkilo's team 0.758), top 0.844. A read-only survey of 20 new public notebooks (scratchpad survey/) found no lever scored above 0.757: lightningv08's "Gemini Flash Pairs V5" = our #144 (gate + probe 0.07), csvyyds / bigheadjr / bigbag1983 push the same gate + probe 0.08 combinations as #145 / #148 (all unscored), mzishran's distinct-pair completion ties at best, gatewood measured yurimizuki99's Claude class-LM blend at 0.749 on the 0.754 base (-0.005). prvsiyan's practice run puts the 0.754 recipe at 6.74 h for 4,000 passages (base ensemble incl. 27B 4.39 h, GLM 5.61 h, Kimi 6.65 h, ATLAS 6.74 h). New public material nobody in the Code tab uses: (1) **stupidxie/ntl-e11b-audit-oofs** (rank-75 team "Yang Kuang Ou", public LB 0.771): full pipeline spec, deployed config and end-to-end OOF (0.816 at 2-4 answers per prompt) of a pipeline whose stage 1 is five "Bi-Cluster cross-attention" readers (Phi-4, Qwen3-14B, Mistral-24B, Gemma-4-31B, OLMo-32B; LoRA r32 on every linear, bidirectional over a prompt cluster of up to 4 passages, EOS + mean states at 8 layers, plain + centred heads); (2) their deployed weights in **stupidxie/ntl-v24-assets** and **ntl-v20-models** (CC0, since 12-03/04; also a Gemini-Flash 3-way specialist, Claude-5 specialists and a v23 generation incl. Qwen-32B), without inference code; (3) **kirderf/ntl-proxy-gens**: 17.5k exact generations of 12 closed classes through Kaggle's model proxy, 2,570 of them from 12-19..21, after every public reader was trained. The public L24 readers in infer.py (LayerNorm'd mean states at 8 layers, plain + centred "twin" heads) are the same design, so the forward can be rebuilt from meta.json. kaggle/bicluster/build_probe.py -> ntl-bicl-probe-phi4 (GPU): merges the Phi-4 reader's LoRA, runs clusters under four attention / position variants (bidirectional, causal, no cross-passage attention, per-passage positions; an SDPA override sets the mask, checked by a self-test) and saves raw pooled states for 306 in-sample train rows, 899 train rows and 2,000 fresh rows; experiments/exp094_bicluster_recipe.py searches block order / last-layer norm / mean span / L2 / scale / centring against in-sample accuracy and the fresh rows. v1 ran out of memory at the first forward (14 GiB of weights on one T4); v2 keeps the embedding table on the CPU and 20 layers per GPU.
- 2026-12-21 23:18 UTC: **exp094 result: the Bi-Cluster readers run from meta.json alone.** ntl-bicl-probe-phi4 v3 (2,283 s; Phi-4 fp16 loads from the Kaggle model mount in 58 s, LoRA merged in 26 s, ~600 tok/s one cluster per forward). Self-test of the attention override: changing the last token of passage 2 moves passage 1's states only without the causal mask (bi 31.0, causal 0.0, no-cross 0.0). In-sample train rows (305 rows, 17 prompts, clusters of 2-4, the published `plain` head alone, 18 classes): bidirectional over the whole cluster **0.833** (NLL 0.51), bidirectional without cross-passage attention 0.76, one passage per sequence 0.78, causal 0.65, positions restarting per passage 0.15; block order [eos..., mean...] 0.83 vs interleaved 0.77. 899 train rows, clusters of 1-4: 0.819. **Fresh rows** (kirderf 12-19..21, 2,000 rows, 12 closed classes, argmax over 18): clusters of 1-3 **0.732** (0.784 within the 12 classes), one passage per sequence 0.68: the cluster context is worth +0.05 on unseen prompts. experiments/exp094_bicluster_recipe.py (160 recipes per set on the saved states, scratchpad probe_phi4/): best = LayerNorm per block, no L2, x block_scale 0.25, mean over the passage's own tokens, last layer after the final norm (in-sample NLL 0.525 vs 0.543 before it; fresh 0.814 vs 0.813), centring with the Bessel factor sqrt(k/(k-1)) (centred-head NLL 0.552 vs 0.665 without it in sample, 0.819 vs 0.921 fresh; centred head 0.744 on fresh rows in clusters). `l2_last` changes nothing after a LayerNorm. kaggle/bicluster/bicl_reader.py is the reader module (packs of clusters with a block-diagonal mask = one cluster at a time to 2e-7 on a tiny model; two threads, one gate per GPU, identical to sequential; out-of-memory packs are read in halves; local end-to-end test with stubs).
- 2026-12-21 23:18 UTC: **exp095 started: the public base ensemble and the readers on the same fresh rows.** kaggle/bicluster/build_fresheval.py keeps maratsaratov V11's cells up to the base-ensemble run (byte for byte), points DATA at a fresh test file and saves every member's weighted log-probabilities, the readers' plain / centred log-probabilities, the pipeline's own prompt groups and the native-q8 fold outputs. ntl-fresheval-s1 / -s2: two draws of kirderf's 12-12..21 rows (623 prompts none of the members saw, 1-4 answers per prompt; 1,403 and 1,440 rows, 12 classes). s1: the Phi-4 reader ran out of memory on a 2,048-token pack inside the pipeline process (1.8 GiB free per T4; packs now 1,280 tokens with a halving fallback, in s2), Qwen3-14B reader fine (683 s for 1,403 rows incl. a 96 s load, ~400 tok/s: the two T4s work in turn, hence the two-thread reader). ntl-fresheval-c1 (queued behind s1): coltondowning/ntl-passages-non-claude-classes (12-17, 1,076 rows, 90 prompts x 12 non-Claude classes incl. gemini-3.7-flash, both GLMs and kimi-k3), every row used, each prompt's answers split into groups of 1-4 that infer.py reads instead of inferring (NTL_GROUPS_FILE). experiments/exp095_fresh_blend.py replays blend -> Sinkhorn -> native mix with the readers at share s; kaggle/bicluster/build_bicl757.py builds the submission forks (readers after the upstream members, time guard, fail-safe to the upstream, commit-run smoke test on train rows).
- 2026-12-22 00:27 UTC: **exp095: ntl-fresheval-s1 lost at the 27B reader; readers moved to a subprocess.** s1 ran its members (Qwen3-14B reader 683 s; q14v5 1,905 s for 1,403 rows = 6 adapter passes of 226 s + a 437 s train pass for the Gaussian head, so ~77 min at 4,000 rows; q8v5 587 s, ll8v5 534 s, n14b_clean 508 s, q25_14 266 s), then the 27B worker (a subprocess) died in transformers' allocator warm-up: "Tried to allocate 7.69 GiB ... Process 49 has 13.50 GiB memory in use" while infer.py reported 0.0 GB allocated. Cause: transformers 5.x pre-allocates one block per GPU when a model loads with a device map; with the readers loaded in infer.py's process something small stays inside that block and torch.cuda.empty_cache() cannot return it, so the parent keeps 13.5 GiB per GPU that later in-process members reuse but a subprocess cannot. A failed session leaves no output files, so the whole run was lost (~87 min of GPU). Fixes: (1) kaggle/bicluster/bicl_worker.py: every reader runs in its own process (as the upstream does for the 27B reader, native q8 and the prompt groups) and returns its log-probabilities in an npz; infer.py only loads the result, after the upstream members; (2) the evaluation notebook saves the member terms after every member and no longer stops on a member failure; (3) the API cannot cancel a running session (no session id is exposed; a re-push while two sessions run is refused: "Maximum batch GPU session count of 2 reached"), so ntl-fresheval-s2 (slow-disk session: setup 1,700 s vs 215 s) and the first ntl-fresheval-c1 push keep running with in-process readers; a watcher pushes the fixed ntl-fresheval-s3 / -c1 if they fail the same way. Also added to c1: the team's Gemini-Flash 3-way specialist (cluster_gemflash_phi4_soup3_v22_v18r_final, stupidxie/ntl-v20-models) on rows whose blend gives the three Flash classes >= 0.06, clustered among themselves; exp095_fresh_blend.py applies it as a mass-preserving within-family update.
- 2026-12-22 02:33 UTC: **#144-#148 all scored 0.758** (gate + Kimi probe 0.07 / 0.08 / 0.05, with either cross review, with the prompt-peer review): the two public 0.757 levers add once (+0.001) and nothing else moves; csvyyds published the same recipe at 0.758 the same night (first on the Code tab; LB CSV 209 teams >= 0.758, 140 >= 0.759), so the tie is not shared and the bar is > 0.758. Scoring-run time of this line, same code within minutes of each other: 7 h 29 m (#148), 7 h 59 m, 8 h 02 m, 8 h 11 m and 8 h 49 m (#146): session speed moves the run by more than an hour and the slowest ended 11 min inside the 9 h limit. Anything added to this pipeline must free at least as much time as it uses. The commit-run smoke test of the subprocess readers passed on the scoring image (ntl-bicl-test v1, 7 min: bicl_phi4 0.849 and bicl_q14 0.887 on 53 train rows, 2 threads, ~630 tok/s on those short packs; in the evaluation run 772-781 tok/s over 1,076 rows = 1.8x the one-thread 425 tok/s). ntl-fresheval-s3 and the fixed -c1 are running.
- 2026-12-22 03:56 UTC: **exp095 result (ntl-fresheval-s3, 7,400 s, COMPLETE): the two readers beat the whole public base ensemble on fresh rows.** 1,460 rows of kirderf's 12-12..21 generations (623 unseen prompts, 12 closed classes, the pipeline's own groups: 171 singletons, 212 / 167 / 81 groups of 2 / 3 / 4), balanced accuracy over the 12 classes with the argmax over all 18. Members alone: svc4 0.608, tfidf 0.481, distort 0.346, q14v5 0.650 (twin 0.590, Gaussian head 0.554), q8v5 0.630, ll8v5 0.619, n14b_clean 0.644, q25_14 0.580, deb 0.539, **r27 (Qwen3.8-27B e162) 0.716**; **bicl_phi4 0.745, bicl_q14 0.737** (plain head; +0.15 twin 0.749 / 0.738; both 0.758). Pipeline: base blend 0.735, + Sinkhorn 0.721 (the prior mix pulls towards the six absent classes), final after native q8 **0.728**. Readers mixed into the blend at share s (experiments/exp095_fresh_blend.py, final decision): 0.1 0.740, 0.2 0.751, 0.3 0.755, 0.4 0.759, **0.5 0.763**, 0.6 0.765, 0.7 0.766, 0.8 0.765, 1.0 0.762; one reader alone at 0.5: Phi-4 0.760, Q14 0.758. s 0.5 vs base: +0.035, prompt bootstrap 95% [+0.021, +0.049], P(>0) 1.000; 138 decisions differ, 82 fixed, 28 broken; gains at every group size (singletons 0.713 -> 0.760, groups of 2-4 0.725-0.737 -> 0.747-0.776); mass on the six absent classes unchanged (0.113 -> 0.100 total), final argmax in an absent class 11.0% -> 8.9%; sharpness alike (max p 0.795 -> 0.811). Per class at s 0.4: every class up 0.02-0.07 except gemini-3.6-flash (0.632 -> 0.598; 3.8-flash 0.442 -> 0.478). Twin weight flat (0.759-0.765 from 0 to 1). Member drops, s 0 / 0.5: none 0.728 / 0.763; ll8v5 + q25_14 0.733 / 0.766; + q14v5 0.741 / 0.765; + q8v5 0.747 / 0.774; + n14b_clean 0.744 / 0.779; + deb 0.743 / 0.789: on these classes the five L24 members (2.9 h of the 4.5 h base at 4,000 rows) add nothing next to r27, the n-gram core and the readers. Timing at 1,460 rows, fast session: q14v5 1,735 s, q8v5 513, ll8v5 486, n14b_clean 466, q25_14 249, r27 1,168, deb 58, native q8 1,394; the readers through the worker 417 s (Phi-4, 881 tok/s) and 364 s (Q14, 906 tok/s) incl. loads = ~31 min for both at 4,000 rows, against ~36 min for ll8v5 + q25_14 plus the Llama copy (186-1,500 s). The 27B stage ran normally after the l24 members (subprocess fix confirmed). Submitted #149 (share 0.5) and #150 (share 0.3), both without ll8v5 / q25_14.
- 2026-12-22 05:18 UTC: **exp095 on the second fresh source and exp096 (a third reader); #151-#153 submitted.** ntl-fresheval-c1 (coltondowning 12-17: 1,076 rows, 90 prompts x 12 non-Claude classes, ~100 words each, generated at minimal reasoning effort; groups of 1-4 given to infer.py): a much harder set for everything (r27 0.491, q14v5 0.418, svc4 0.346, public final **0.459**; kimi-k3 recall 0.07, gemini-3.7-flash 0.19, glm-5.3 0.24), but the same picture as s3: readers alone 0.486 / 0.484 (both 0.509), mixed at share 0.3 / 0.5 / 0.6 / 0.7 0.483 / 0.494 / 0.503 / 0.499; per class at 0.5 nothing falls (glm-5.3 0.24 -> 0.32, glm-5.3-flash 0.41 -> 0.44, kimi 0.07 -> 0.11, gpt-5.6-sol 0.26 -> 0.35, gemini-3.7-flash 0.19 -> 0.19); all 180 GLM rows stay in the top-40% GLM queue in every configuration. Member drops with the readers at 0.5, s3 / c1: none 0.763 / 0.494; ll8v5 + q25_14 (#149) 0.766 / 0.494; + q14v5 0.765 / 0.505; + q8v5 0.774 / 0.500; **lean (+ n14b_clean) 0.779 / 0.515**; sharpness of the blend alike (s3 max p 0.80-0.84). The Gemini-Flash specialist (225 rows with family mass >= 0.06, 0.535 inside the family on the rows it read) moves the three Flash classes by one or two rows at any weight: not used. exp096 (kaggle/bicluster/build_readereval.py -> ntl-readereval-mistral, the s3 rows and groups): the Mistral-24B reader in NF4 with a run-time LoRA (bitsandbytes 0.50.2 from the public 27B assets' wheel; the image has none) reads 0.887 in sample and **0.744** on the fresh rows, like Phi-4 (0.745) and Q14 (0.737), at 499 tok/s on two threads; the three readers alone 0.766 (two: 0.758), but in the mix it adds nothing (s 0.5: 0.757 vs 0.766 for two; s 0.7: 0.765 vs 0.767; lean base 0.775 vs 0.779), and its base loaded in 2,030 s (47 GB read at ~25 MB/s and quantised on the fly): not used. Today's slate: #149 / #150 / #153 = shares 0.5 / 0.3 / 0.7 without ll8v5 and q25_14; #151 / #152 = lean base at 0.5 / 0.7 (commit smoke tests 0.849 / 0.887 again). GPU quota ~13 of 21 h used (three evaluation runs died at the 27B stage before the subprocess fix; a session cannot be cancelled through the API).
- 2026-12-22 05:32 UTC: **exp096 follow-ups on the s3 rows (all offline or ~10 min of GPU): nothing more to add today.** (1) The team's Claude 5-way specialists (stupidxie/ntl-v20-models, cluster_claude5_{phi4,q14}_v23_soup_final; ntl-readereval-claude5phi4-claude5q14, 574 rows with Claude mass >= 0.06 in the saved base blend): accuracy inside the family on the 550 Claude rows 0.856 (Phi-4) / 0.849 (Q14) against 0.847 for the base blend's own split: not used. The v23 18-class soups are 0.5 / 0.55 weight-space mixes of the checkpoints already in use: not read. (2) Knobs of the lean configuration at share 0.5, s3 / c1: r27 weight x0.5-x1.5 flat (0.781 / 0.502 to 0.779 / 0.514), x3 0.766 / 0.526; reader weights flat; share 0.4 / 0.5 / 0.6 / 0.7 = 0.777 / 0.779 / 0.788 / 0.777 and 0.507 / 0.515 / 0.514 / 0.509; without DeBERTa 0.789 / 0.517, without svc4 0.770 / 0.514, without r27 0.772 / 0.481; blend argmax 0.781 / 0.514 vs + Sinkhorn + native 0.779 / 0.515 (native q8 adds nothing here; restricted to the classes present Sinkhorn gives +0.007 / +0.014). (3) The pipeline's prompt groups on s3: ARI 0.959 against the true prompts, 92.4% of rows in exactly their prompt's group, 3.4% in an impure group; nothing to gain from the team's prompt embedder. kaggle/bicluster/publish_bicl.py is the publication page (header with the method, the fresh-row tables, the leaderboard A/B and credits; scored code cells byte for byte), dry-run on the committed ntl-bicl-lean-s50. ntl-readereval-phi4r-q14r (a second reading with each cluster's passages in reverse order) is running.
- 2026-12-22 05:56 UTC: exp096, a second reading (ntl-readereval-phi4r-q14r: each cluster's passages in reverse order, same rows and groups as s3): Phi-4 0.753 (forward 0.745), Q14 0.739 (0.737); 78 / 88 of 1,460 decisions differ between the two orders; averaged with the first reading the two readers stay at 0.757 (0.758), and the lean mix at 0.765 / 0.780 / 0.784 / 0.779 for shares 0.3 / 0.5 / 0.6 / 0.7 (one reading 0.768 / 0.779 / 0.788 / 0.777). No gain from reading twice: not used. GPU quota ~13.2 of 21 h.
- 2026-12-22 08:18 UTC: **exp097 (kaggle/bicluster/build_stageeval.py -> ntl-stageeval-s3, 71 min): the lean notebook's later stages on the fresh rows.** #151's notebook end to end on the s3 rows with the GLM and Kimi stages off, the submission scored after every later cell. (1) Base stage: **0.7792**, exactly the offline replay's number for the lean base at share 0.5, so exp095's replay is the notebook's arithmetic ("bicl mix ... 194 / 1460 blend decisions change"; native q8 moves 110 more). The lean path (no L24 member in infer.py's process, 27B stage, DeBERTa, two reader workers at 369 s each, native q8) ran clean; setup 4 s without the Llama copy. (2) Sibling residual + typography rules: 0.7476 (63 changed, 4 fixed, 38 broken; 53 by the typography rules). Not a pipeline fault: the rule "an em dash excludes Gemini" forbids the true class on 0.04% of train rows but on 13-19% of the Gemini rows of kirderf's generations (4% of coltondowning's rows, all Gemini); curly quotes and spaced dashes behave as in train (< 0.2%). The fresh sources differ from the competition's data in Gemini's punctuation, so rule stages cannot be judged on them. (3) GPT class-tag reader (CLM_W 0.60; 501 rows routed): 48 changed, **16 fixed, 25 broken** (-0.007): on top of the reader blend, which already lifts the GPT 5.6 trio by 0.04-0.07, the tag reader overrides more right answers than wrong ones here. (4) Paired ATLAS: 27 changed, 13 fixed, 12 broken (neutral). (5) Flash gate: 1 row (gemini-3.7-flash is absent from these rows). For tomorrow: CLM_W lower / off on the best of #149-#153 is the one later-stage change with offline support; the cross-family review and the GLM / Kimi stages cannot be measured here. GPU quota ~14.4 of 21 h.
- 2026-12-22 08:19 UTC: exp097 follow-up, the GPT class-tag reader's weight replayed offline from the saved tag probabilities (501 routed rows, 98% truly one of the four GPT classes; the replay at CLM_W 0.60 reproduces the notebook's 48 changes exactly). The tag reader alone is right on 64.1% of those rows, the lean blend with readers on 76.1%. CLM_W 0 / 0.1 / 0.3 / 0.6 / 1.0 on the reader blend: 0.763 / 0.761 / 0.753 / 0.743 / 0.735 (fixed / broken 2/1, 8/8, 12/16, 16/25, 19/32): every weight loses here. But on the **public** base's own final logits the same tag probabilities give 0.737 -> 0.743 at 0.3 and 0.727 at 0.6 (14 fixed, 19 broken), while the board paid for 0.60 on that base (0.754 vs 0.753 at 0.50). So these fresh rows understate the tag reader (it was fitted on the competition's own passages), and its weight has to be read on the board: a CLM_W 0.30 variant of the best reader fork is a candidate for 12-23, not a conclusion.
- 2026-12-22 12:51 UTC: **#152 (ntl-bicl-lean-s70: lean base + the two Bi-Cluster readers at share 0.7) scored 0.764** in 6 h 37 m: +0.006 over the 0.758 plateau of the public line (ours and the Code tab's), LB rank 199 -> 116. The fresh-row gain (+0.05 on 12 classes for the lean mix) reached the board at about an eighth of its size: the later stages (GLM / Kimi likelihood, sibling odds, reviews) already fix part of what the readers fix, six classes were unmeasured, and the fresh sources are not the competition's distribution (exp097). Published at 12:49 UTC as omerfarukmerey/0-764-bi-cluster-readers-from-public-weights (title '0.764 | Bi-Cluster Readers from Public Weights'): header with the method, the forward-variant table, the fresh-row tables, the leaderboard A/B, engineering notes, what did not help, credits (stupidxie's team first, lightningv08, Marat Saratov, evereschen, kozykappa, banany338, wellkilo, csvyyds, kirderf, coltondowning); scored code cells byte for byte. top_check.py: it is first on the score-sorted Code tab (next: 0.758 x many). #149 / #150 / #151 / #153 still scoring.
- 2026-12-22 13:07 UTC: **#149 and #150 (readers on the base that keeps q14v5 / q8v5 / n14b_clean) exceeded the 9 h runtime**: no score. The public line already runs 7 h 29 m to 8 h 49 m; dropping only ll8v5, q25_14 and the Llama copy did not buy the readers' half hour on those two sessions. #153 (same base, share 0.7) will probably go the same way; the lean #152 ran in 6 h 37 m, #151 (lean, share 0.5) is at 7 h 50 m. Lesson: reader forks are built on the lean base only; the share on the board is known at 0.7 (0.764), 0.5 pending.
- 2026-12-22 17:53 UTC: **12-22 slate complete.** Readers on the lean base: share 0.5 **0.762** (#151, 8 h 13 m), share 0.7 **0.764** (#152, 6 h 37 m); on the base that keeps q14v5 / q8v5 / n14b_clean: share 0.7 **0.764** (#153, 8 h 38 m), shares 0.5 and 0.3 exceeded the runtime (#149, #150). So on the board the three large L24 members add nothing next to the readers (as on the fresh rows), a larger share is better up to 0.7 at least (+0.002 from 0.5), and the lean run itself ranges from 6 h 37 m to 8 h 13 m with the session. New user goal (~13:10 UTC): score above the highest public score, now our own published 0.764, and **publish nothing until told** (no update of the public notebook either). Code tab at 17:53 UTC: ours first at 0.764, then the 0.758 group; GPU quota 14.2 of 21 h.
- 2026-12-22 18:42 UTC: **exp098: levers for the lean reader line (0.764), offline on s3 / c1, and the 12-23 slate (private; nothing is published).** (1) One author per prompt: the notebook's own prompt_dp.distinct_marginals (exact marginals over injective assignments) applied to the mixed blend inside every prompt group of 2+, weight g: s3 at share 0.7 0.7770 -> 0.7775 / 0.7773 / 0.7779 / **0.7786** for g 0.25 / 0.45 / 0.7 / 1.0 (17 decisions change, 6 fixed, 2 broken; duplicate labels inside groups 15 -> 2); c1 0.5085 -> 0.5094 / 0.5104 / 0.5113 / 0.5113 (41 change, 11 fixed, 9 broken); the same on the final decision. Small (+0.001-0.003) and in the right direction on both sets: the readers already see their cluster, so duplicates are rare. In build_bicl757.py as --bicl_distinct (the notebook's function reproduces 0.7786 on s3; any failure keeps the blend). (2) The Gemini-Flash specialist on the s3 rows (ntl-readereval-gemflash, 223 rows with family mass >= 0.06): 0.560 inside the family on the 193 Flash rows it read against 0.617 for the blend's own split: worse, dropped for good (with exp095's c1 result). (3) Slate for 12-23, each one knob away from the scored 0.764 (ntl-bicl-lean-s70; every other code cell equal, the added functions inert at their defaults): share 0.85 and 1.0 (the board gave +0.002 from 0.5 to 0.7; fresh rows flat 0.6-0.8), CLM_W 0.30 (exp097: the tag reader loses on the reader blend offline, with the caveat that the fresh rows understate it), distinct authors at 1.0, native q8 share 0.20 (the readers' own team gives that expert 0.12-0.20; neutral offline). kaggle/bicluster/commit_verify_submit.sh commits them one by one (Kaggle's GPU queue took 30 min this evening), verifies each commit and submits at 00:00:20 UTC.
- 2026-12-22 19:55 UTC: **exp099: a private NF4 copy of Mistral-Small-24B makes the third reader affordable** (kaggle/bicluster/build_nf4.py -> ntl-mistral-nf4, private kernel, 2,625 s of which ~2,300 s the one-time load from the Kaggle model). The saved copy (bitsandbytes NF4, fp16 embeddings and norms, tokenizer files) reloads in 51 s, and the Mistral reader on it gives the same in-sample accuracy as on the fly (0.887 on 53 train rows; 187 s for the worker including the load). bicl_reader.load_model_4bit reads a checkpoint that already carries a quantization_config as is. Slate change for 12-23: the share-1.0 variant (offline 0.762 vs 0.777 at 0.7) gives its slot to **ntl-bicl-lean-s70-m3** = the 0.764 notebook + the Mistral reader at the published weights (0.118 / 0.154 / 0.299), base read from the NF4 copy attached as a kernel source; about +25 min, so the lean run's 6 h 37 m - 8 h 13 m becomes roughly 7 h - 8 h 40 m. Offline the third reader is a wash in the mix (exp096: 0.772 vs 0.777 on s3, readers alone 0.766 vs 0.758), so the board decides whether the team's larger readers are worth more of the budget. Also offline (s3 / c1, lean, all flat): a smaller share for passages read alone (0.7 / 0.5: 0.779 / 0.510 vs 0.777 / 0.509), reader temperature 0.6-1.6 (0.773-0.782 / 0.506-0.515), mixing probabilities instead of log-probabilities (0.776 / 0.495). Commits so far on a slow evening (queue 20-30 min per kernel; d100's smoke test 0.849 / 0.887 with a 930 s Phi-4 load): s85, d100, c30 COMPLETE.
- 2026-12-23 06:46 UTC: **12-23 slate submitted late; #154 (share 0.85) = 0.763.** The Mac slept on battery with the lid closed from ~20:30 UTC: caffeinate -is does not prevent that, and the job's first submit call went out in a maintenance wake at 00:22 UTC and then hung on its socket across the next sleep (no timeout in the kaggle CLI), so the other four waited until the Mac was opened at 06:20 UTC; the hung call had to be killed (its submission had gone through) and the rest went out at 06:44 UTC, 6 h 45 m of the day lost. Share on the lean base: 0.5 / 0.7 / 0.85 = 0.762 / 0.764 / **0.763**: the peak is near 0.7, as the fresh rows said (flat 0.6-0.8, lower at 1.0). Pending: #155 distinct authors, #156 CLM_W 0.30, #157 third reader (Mistral, NF4 copy), #158 native share 0.20. Code tab at 20:22 UTC 12-22: ours first at 0.764, the rest 0.757-0.760. GPU quota 15.9 of 21 h.
- 2026-12-23 20:18 UTC: **12-23 results: third reader 0.769, native share 0.20 0.766; distinct authors 0.753, CLM_W 0.30 0.762, share 0.85 0.763.** One knob each on the scored 0.764: (#157) the Mistral-24B reader from the NF4 copy **+0.005**, although it was a wash in the mix on the fresh rows (0.772 vs 0.777): more of the team's readers is the lever, and the offline mix cannot see it at +-0.01; (#158) native q8 at 0.20 **+0.002** (neutral offline); (#156) the class-tag reader at 0.30 -0.002 (offline said lower is better: the fresh rows understate it, as its behaviour on the public base suggested); (#155) exact distinct-author marginals **-0.011** against +0.002 offline on both sets: the fresh sets were built with one answer per model per prompt, the hidden test evidently is not (or its inferred groups merge prompts), which matches the old finding that hard one-author-per-prompt decoding loses on the board. The Mac slept from 09:50 to 20:05 UTC, so the scores were read late. Board at 20:17 UTC: our published 0.764 has been forked widely (1,114 teams >= 0.760, was 201) and improved: areebbb '0.768 | Who Wrote It?', ozertuu, dennis6886 'GLM review and sibling odds', csvyyds 'ntl-766-bicl-clm-members' (teams at 0.768), lightningv08 '0.767 | Adaptive Bi-Cluster'. Public top 0.768; ours 0.769, private (rank 165). Nothing published since the 12-22 instruction. Next: m3 + native 0.20, and what the public forks added.
- 2026-12-23 20:26 UTC: **The 0.769 is public at the user's request** (message ~20:20 UTC: "publish 0.679 with a good descripotion and a title please", twice; read as 0.769, our best, there being no recent 0.679): omerfarukmerey/0-769-three-bi-cluster-readers-mistral-nf4, title '0.769 | Three Bi-Cluster Readers + Mistral NF4'. The write-up (kaggle/bicluster/publish_bicl.py header3) covers what changed from the 0.764 (third reader, NF4 loading with a run-time LoRA, the NF4 copy), the reader design in brief, the fresh-row table with the caution that the mix could not see the third reader's gain, the board reads that led here (shares 0.5 / 0.7 / 0.85, full base, CLM_W 0.30, distinct authors), engineering notes, what did not help and credits. Left out on purpose: the native-share 0.20 result (0.766), which belongs to the still-private next step (m3 + native 0.20). The private kernel ntl-mistral-nf4 had to become public for the notebook to be runnable: pushed as version 2 with is_private false and a description (Apache 2.0 base, NF4 settings, the 0.887 check), same three code cells, re-running (~45 min of GPU) so the version carries its output. visibility_of.py: the notebook, its 2 kernel sources, 20 datasets and 21 models are all public; top_check.py: first on the Code tab (0.769; next 0.768 x4). Everything else stays private (user, 12-22).
- 2026-12-23 20:29 UTC: **exp100: what the public forks of the 0.764 did, and the 12-24 slate.** A read-only survey (11 forks pulled, latest versions only) found: none uses a Mistral, Gemma or OLMo cluster reader, none states >= 0.769; almost all sit on lightningv08's V5 (equal Phi-4 / Qwen3-14B weights 0.1362 / 0.1362, long answers split into extra windows instead of cut, DeBERTa overflow windows, 0.766). Stated board reads: share 0.5 = 0.760, share 0.6 on our exact code = 0.766 (banany338 V39) but 0.765 on V5's edits, V5 + Kimi probe 0.07 = 0.767, V5 + Phi-4 / Qwen 55 / 45 (0.14982 / 0.12258) + probe 0.08 = **0.768** (dennis6886 V47, copied by areebbb and ozertuu), + Flash gate 0.20 / 1.10 and an own tie-break = 0.768 (no gain). The surveyor's reading, not a controlled test: the whole public +0.004 is the Phi-4 share of the pair going 43.5 -> 50 -> 55%; the full-reply edits are neutral or slightly negative. Not checked (titles only): zehaozhao all5, zihangpku / rahulkrttty 'v23 specs', youdai0429. **Slate for 12-24** (all private, built from the 0.769 code with build_bicl757.py, which gained a `weights` override for the readers' average; each differs from the 0.769 build only in the cells named): (1) ntl-bicl-m3-n20-p55: native q8 share 0.20 (+0.002 on two readers, #158) + Phi-4 / Qwen 55 / 45 with the pair's sum kept at 0.2724, so Mistral's share of the readers' vote is unchanged; (2) ntl-bicl-m3-n20: native 0.20 alone; (3) ntl-bicl-m3-n20-p70: the ratio pushed on to 70 / 30; (4) ntl-bicl-m3-n20-p55-k07: (1) + Kimi probe 0.07; (5) ntl-bicl-m3-n10: native 0.10. Sequencing: kaggle/bicluster/commit_verify_submit.sh, now with a 150 s hard timeout on every Kaggle call and a look at the submission list before any retry (the 12-23 hang). Since the 0.769 is public the bar is now > 0.769.
- 2026-12-23 20:45 UTC: **exp101 started: a fourth reader, Gemma-4 31B (private).** Four forks the survey had not opened were pulled (scratchpad survey3): zehaozhao's 'all5' lists all five v24 readers with on-the-fly NF4 loads of Mistral, Gemma-4 31B and OLMo-32B (no score stated; three such loads alone are ~2 h), rahulkrttty / zihangpku use the v23 Phi-4 / Qwen soups and the Gemini-Flash / Claude-5 specialists (0.767 / 0.766 stated, no better than V5 + probe 0.07), youdai0429 is V5 at share 0.65. So nobody has a fourth reader working. The team's own weights put Gemma-4 second (Mistral 0.2987, Gemma 0.2652, OLMo 0.1637, Qwen 0.154, Phi-4 0.1184) and its deploy config runs it in fp16 + 4-bit. What the checkpoint tells: LoRA trained on `Gemma4TextModel` (adapter keys `layers.N...`), read layers 5..60 of 60, passages up to 448 tokens, training attention 'flex_attention'; it does not tell whether the 50 sliding-attention layers (window 1024) kept a window inside a cluster. Kernel **ntl-gemma-nf4** (build_nf4.py gemma, pushed 20:43 UTC): copies the 62 GB base to /tmp with 12 parallel readers, loads the multimodal wrapper in NF4, checks the reader on 8 train prompts with three masks on the sliding layers (whole cluster, window 1024, window 512) and with the 1,280-token cluster cap, saves the text model alone in NF4 (so it loads exactly like the Mistral copy: plain `layers`, `embed_tokens`, `norm`) and reads it again through the worker; a watchdog ends the session after 100 min. bicl_reader.py: every pack now checks that each layer's attention went through the override (a model that attends another way would be read causally, silently), optional window masks, a preloaded base for several readings, a class fallback when AutoModel does not map a text-only config, `fast_copy` (parallel chunked copy from a mount) and an optional pre-copy for 4-bit readers; tests/test_bicl_reader.py covers these on a tiny random model (packs == single clusters, preloaded == loaded, wide window == none, eager attention is refused). A local simulation on a tiny Gemma-3 wrapper passed (device map from a weightless skeleton, text-only save and AutoModel reload, reader on the text model). build_bicl757.py knows `bicl_gemma` (cluster cap 1,900, pre-copy) and `smoke_only`. **Time is the open question**: a fourth reader adds roughly 40 min to a run that took 6 h 37 min to 8 h 13 min with two readers and ~27 min more with three, so two of the five 12-24 slots are held back until the three-reader run times are read from tomorrow's submissions (submitted at 00:00: m3-n20-p55, m3-n20, m3-n20-p55-k07; m3-n20-p70 and m3-n10 are built and wait).
- 2026-12-23 20:47 UTC: **exp101, the time budget: native q8 is the hour to trade.** Base-stage times of the fresh-row run (ntl-fresheval-s3, 1,460 rows; the hidden test has ~4,000, factor 2.74): setup 215 s, Qwen groups 194 s, the five dropped LoRA members 3,449 s together, r27 1,141 s, DeBERTa 58 s, bicl_phi4 417 s (84 s load, 881 tok/s), bicl_q14 364 s, and **native q8 5 folds x 260 s = ~1,350 s, i.e. about 62 min on the hidden test**. infer.py runs that step only when `--native_share` > 0. On the board native 0.40 -> 0.20 was +0.002 with two readers (#158), and on the fresh rows it added nothing after the reader blend (exp098). So a run without it is both a score candidate and what pays for a fourth reader (~35-40 min). **00:00 UTC slate changed to**: A = ntl-bicl-m3-n20-p55 (native 0.20, Phi-4 / Qwen 55 / 45), B = ntl-bicl-m3-n00 (no native), F = ntl-bicl-m3-n00-p55 (no native, 55 / 45; built with `reader_from` so that its reader module is the scored 0.769 notebook's byte for byte; differs from A only in the native argument, from B only in the two weights). Reads: 55 / 45 = F - B, native 0 vs 0.20 = F - A, native 0 vs 0.40 = B - 0.769. Two slots stay for the four-reader notebook (m4-n00-p55, and m4-n20-p55 if its time allows) once the Gemma copy is verified; otherwise for m3-n20 / -p70 / -k07.
- 2026-12-23 21:20 UTC: **exp101 result: the Gemma-4 31B reader works from a text-only NF4 copy.** Kernel ntl-gemma-nf4 (private, 2,000 s of work + the output upload): the 58.3 GiB base copied to /tmp in 939 s (64 MB/s with 12 readers), loaded and quantised from there in 249 s (Mistral's 47 GB took 2,030 s straight from the mount), `Gemma4Model` -> text model `Gemma4TextModel`, 60 layers, attention 'sdpa' (the new per-pack check confirms every layer goes through the override), 410 LoRA pairs. Reader `cluster_gemma4_31b_soup3_v21r_final` on 143 train rows of 8 prompts (in-sample, as for the other readers: Phi-4 0.849, Qwen3-14B 0.887, Mistral 0.887 on 53 rows): **accuracy 0.839, nll 0.539; with the centred head 0.839, nll 0.501**. The mask on the sliding layers does not matter on passages of this length (whole cluster 0.5389, window 1024 0.5389, window 512 0.5404; cluster cap 1,280 = 1,900: no cluster of these passages is longer), so the whole-cluster mask stays. 343-348 tok/s (Mistral 500): about 33 min of reading on the hidden test. The text model saved alone in NF4 is 18.0 GiB (saved in 60 s), reloads through AutoModel as Gemma4TextModel (load 209 s from local disk) and reads identically through the worker (0.839, 0.5389). Peak memory [13.1, 9.2] GiB with half of the layers per GPU: GPU 0 also holds the 2.8 GiB embedding table, so the pipeline spec puts 26 of the 60 layers there (`gpu0_layers`), copies the 18 GiB from the kernel mount with parallel readers first (`precopy`, falls back to the mount) and lifts the cluster cap to 1,900 tokens. **Candidates** (private, build_bicl757.py): D = ntl-bicl-m4-n00-p55 (four readers, published weights with Phi-4 / Qwen 55 / 45: 0.150 / 0.123 / 0.299 / 0.265, share 0.7, no native q8; its commit run exercises the Mistral and Gemma readers through the worker with the new reader module; differs from F = m3-n00-p55 in the reader list, the reader module and the label) and E = ntl-bicl-m4-n20-p55 (the same with native 0.20: about an hour longer, may not fit a slow session). Both are queued behind the three m3 ones for 00:00 UTC. Reads: Gemma = D - F and E - A.
- 2026-12-23 21:47 UTC: **The kernel ntl-mistral-nf4 was deleted on Kaggle, about an hour after it became public; every queued notebook had to be committed again.** Sequence (UTC, 12-23): 20:24 pushed as public version 2 (same code, for the published 0.769 notebook); 21:14:51 that run COMPLETE; 21:15-21:21 commits of A / B / F (m3-n20-p55, m3-n00, m3-n00-p55) passed with it mounted; 21:21:47-21:34:51 commit of D (m4-n00-p55) passed, its smoke read the Mistral copy at ~21:27 (bicl_mistral 0.887 with the new reader module; bicl_gemma 0.868 on 53 rows: 18.0 GiB copied from the kernel mount in 76 s = 244 MB/s with 8 readers, load 261 s in all, 9.3 / 8.7 GiB on the two GPUs); 21:34:58 and 21:38:32 commits of E (m4-n20-p55) failed at the reader-spec cell: no `mistral-nf4/config.json` under /kaggle/input. The API now answers 'Cannot access kernel' for omerfarukmerey/ntl-mistral-nf4, it is gone from the account's kernel list, and the stored sources of the published 0.769 notebook and of A / B / F / D read `deleted/154164752`. No tool or script of ours calls a delete (checked: none in kaggle/tools or kaggle/bicluster), so it was removed on the site, by the account owner or by Kaggle; not known which. **Consequences**: (1) the public 0.769 notebook can no longer be run by others (its scored version is unaffected); putting that right means publishing something, which waits for the user. (2) a deleted source is not mounted in later runs (as with avazaku's Llama cache on 10-29), and our reader-spec cell stops the notebook when a base is missing, so the committed versions of A / B / F / D would have failed in scoring: both submission jobs were stopped before 00:00. **Repair**: the same copy built again as a second, private kernel `ntl-mistral-nf4-p` (build_nf4.py mistral -p; now copies the base to /tmp with 12 readers before quantising; output folder still `mistral-nf4`, so no notebook code changes), pushed 21:45; the five builds' kernel-metadata.json now name it (their notebooks are byte for byte the same); kaggle/bicluster/recommit_submit.sh waits for it, pushes each notebook again, notes the new version number, verifies the latest version and its stored sources (the new kernel present, nothing 'deleted/'), and submits those versions at 00:00:20: A, B, F, D, E.
- 2026-12-23 22:33 UTC: **Repair done: the five candidates are committed again and verified.** ntl-mistral-nf4-p (private) COMPLETE at 22:08 UTC: the model folder (87.8 GiB with its extra files) copied in 411 s (219 MB/s, 12 readers), quantised by 644 s, 12.93 GiB saved, reader check 0.887 on 53 train rows as on the deleted copy; 848 s of work where the first build took about 45 min. recommit_submit.sh pushed A / B / F as version 2 (22:08-22:14), D as version 2 (22:14-22:26; its smoke on the rebuilt copy: bicl_mistral 0.887, bicl_gemma 0.868, Gemma copy 18.0 GiB in 73 s) and E as version 3 (22:26-22:30; versions 1 and 2 are the two failed runs). verify_commit.py ALL OK for all five; the sources Kaggle stores for them are estopadilla/ntl-glm-prefix-ab + omerfarukmerey/ntl-mistral-nf4-p (+ omerfarukmerey/ntl-gemma-nf4 for D and E), nothing 'deleted/', and all five are private (pulled metadata). Waiting for 00:00:20 UTC. GPU quota 64,876 s of 75,600 s. The API answered 429 (too many requests) to a burst of visibility checks at 22:33: keep calls sparse before the submit time.
- 2026-12-24 00:01 UTC: **12-24 slate submitted on time (#159-#163, all private).** recommit_submit.sh sent the five re-committed versions at 00:00:37-00:01:04 UTC (the Mac stayed awake): A ntl-bicl-m3-n20-p55 v2 (sub 60359314), B ntl-bicl-m3-n00 v2 (60359359), F ntl-bicl-m3-n00-p55 v2 (60359401), D ntl-bicl-m4-n00-p55 v2 (60359449), E ntl-bicl-m4-n20-p55 v3 (60359485). Reads planned against the public 0.769 (#157): native q8 0 vs 0.40 = B - 0.769; 55 / 45 = F - B; native 0 vs 0.20 = F - A; the Gemma-4 31B reader = D - F and E - A. E keeps native q8 next to four readers and may exceed 9 h. The bar for the goal is > 0.769 (our own published notebook tops the Code tab). Scores expected ~07:00-09:30 UTC.
- 2026-12-24 00:08 UTC: **exp102 started: a fifth reader, OLMo-3.1 32B Instruct (private), while #159-#163 score.** The team's last large reader (`cluster_olmo32b_v22clean_448_final`, published weight 0.1637, temperature 0.9433; 64 layers, read at 6 / 12 / 18 / 26 / 34 / 44 / 54 / 64, passages up to 448 tokens, LoRA r 32 on the seven projections, trained on `Olmo3Model`). Base: the public Kaggle model esthermaria/olmo-3-1-32b-instruct (14 shards, 64.5 GB bf16). OLMo-3 is a plain decoder (norms after attention and MLP, normalised queries and keys, 3 of 4 layers 'sliding' with a 4,096-token window, wider than any cluster, so the whole-cluster mask is exact) and attends through the same attention interface as the others: tests/test_bicl_reader.py::test_olmo3_decoder builds a tiny random Olmo3Model and checks that every layer goes through the override, packs equal single clusters, the run-time LoRA equals the merged one and outputs depend on the other passages of a cluster (4 passed). Changes: bicl_reader.load_model_4bit's device map names OLMo-3's `rotary_embs`, predict() logs the peak GPU memory; build_nf4.py checks the copy with the settings a submission would use (`CHECK_SPEC`, clusters up to 1,900 tokens); build_bicl757.py knows `bicl_olmo` (kernel source omerfarukmerey/ntl-olmo-nf4, `OLMO_SPEC`; a four-reader build rebuilt with the new builder differs from the committed ntl-bicl-m4-n00-p55 only in its name and the two reader-module changes). Kernel ntl-olmo-nf4 (private) pushed 00:06 UTC: copy to /tmp, NF4 with half of the layers per T4, save, reader check through the worker on 53 train rows. A five-reader notebook is only built if today's board shows the Gemma reader paying (D - F, E - A) and the run time leaving room (~40 min for OLMo). GPU quota before the push: 18.0 of 21 h.
- 2026-12-24 00:34 UTC: **exp102, first run: the OLMo copy builds, but its reader check is low (0.717).** ntl-olmo-nf4 v1 (private, 937 s): 60.0 GiB copied to /tmp in 286 s (215 MB/s, 12 readers), loaded and quantised in ~276 s (load report clean: only `lm_head.weight` unused), saved as 5 shards, reloaded through the worker in 106 s; half of the 64 layers per T4 gives [9.13, 8.17] GiB loaded and a peak of [9.97, 8.96] GiB on 1,900-token clusters; 448 LoRA pairs; 318 tok/s. **In-sample accuracy 0.717 on the 53 train rows** where Phi-4 / Qwen3-14B / Mistral / Gemma give 0.849 / 0.887 / 0.887 / 0.868, so the kernel stopped at its 0.8 gate (its output, the copy, was kept). 38 of 53 against ~46 expected is about 2.7 sd: a weaker checkpoint (a single run, no soup) or a reading that does not match its training. Ruled out from the log and the code: missing or re-initialised weights (none), the attention override (every layer counted), non-finite states, the recipe (the five meta.json files agree key for key except layers and lengths), the team's deploy settings (fp16 + 4-bit, as here). Note: the scoring image's transformers has no `rotary_embs` child in Olmo3Model (accelerate: device-map key unused), so its OLMo-3 code differs from the local 4.57 one the tiny-model test ran against. Version 2 pushed 00:33 UTC with `build_nf4.py olmo '' diag` (RUN_DIAG, dry-run locally on a tiny Olmo3Model): prints the image's OLMo-3 source and config, saves the copy again, then reads the 53 rows with no LoRA, as is, as single passages, with the 1,280-token cap, and with the block mask made causal on all / sliding / full layers, and the plain reading on 8 prompts (143 rows; Gemma 0.839 there); nothing asserted.
- 2026-12-24 01:15 UTC: **exp102 result: the OLMo-3.1 32B reader is read correctly and is simply the weakest of the five in-sample.** ntl-olmo-nf4 v2 (private, COMPLETE, 2,254 s, of which 1,550 s the copy of the base at 40 MB/s: the first run had 215 MB/s on the same mount, session speed again). Scoring image: transformers 5.16.1; config: 64 layers, 48 sliding (window 4,096, wider than any cluster) / 16 full, yarn RoPE, one `rotary_emb` module for both layer types; the image's OLMo-3 forward is the local one otherwise. Readings on the 53 train rows of the first check (accuracy / NLL of the `plain` head): no LoRA 0.113 / 3.42; **as is (whole-cluster, bidirectional) 0.717 / 0.544**; single passages 0.736 / 0.668; 1,280-token cap identical to as is; block mask causal on all layers 0.679 / 0.908, on the sliding layers only 0.736 / 0.745, on the full layers only 0.698 / 0.695. So the LoRA is applied, the passages of a cluster inform each other (NLL 0.544 vs 0.668), and every causal variant is worse: the reading matches the training. On 8 prompts (143 rows): **0.769 / 0.606** (plain + 0.15 centred 0.776 / 0.576), against Gemma's 0.839 / 0.539 on the same rows; the first three prompts are just its hard ones (0.717 there in both runs, fresh model and reloaded copy). The copy (17.32 GiB, 5 shards) is now the output of a completed kernel; peak GPU [9.99, 8.97] GiB with half of the layers per T4; ~320-385 tok/s, so about 35-45 min on the hidden test including the load. Usable as a fifth reader at the published weight 0.1637; whether it pays is for the board (the offline mix could not see Mistral's +0.005), and only if today's four-reader runs leave the time. GPU quota 18.9 of 21 h (68,082 s; refresh 12-26 00:00 UTC).
- 2026-12-24 09:14 UTC: **12-24 board: the four-reader notebook scores 0.773, above every public notebook (top 0.769, our own published one).** All five private submissions of 00:00 UTC are done (job output read 09:12 UTC; times are when the poll first saw the score, 240 s cadence): **#162 D (four readers with Gemma-4 31B, native q8 off, Phi-4 / Qwen 55 / 45) 0.773**, seen 05:14 UTC; #161 F (three readers, native off, 55 / 45) 0.767, seen 06:27; #159 A (three readers, native 0.20, 55 / 45) 0.763, seen 05:55; #160 B (three readers, native off, published weights) and #163 E (four readers, native 0.20) exceeded the 9 h runtime. Reads: **Gemma reader = D - F = +0.006** (Mistral was +0.005 on #157), so the team's large readers pay on the board although the fresh rows showed a wash; native q8 off vs 0.20 at 55 / 45 = F - A = +0.004; native off with 55 / 45 against native 0.40 with the published weights = F - #157 = -0.002, and the 55 / 45 read itself is lost with B, so whether 55 / 45 costs on our line is open (#158 gave +0.002 for native 0.40 -> 0.20 on two readers, here native 0.20 with 55 / 45 is -0.006 against #157). Run time: D finished in under 5 h 14 m with four readers, while B, an hour shorter on paper than the scored 0.769, ran out of 9 h: the session lottery (mount 40 vs 215 MB/s) decides more than a reader does, so one timeout in a slate is to be expected and says little about the code. Code tab read 09:12 UTC (top_check.py): the best public notebooks sit at team score 0.769 (matterhorn3838, ozertuu, youdai0429, our 0.769), then 0.768; our rank 126. Nothing published. GPU quota unchanged, 18.9 of 21 h (68,082 s; refresh 12-26 00:00 UTC).
- 2026-12-24 09:17 UTC: **exp103: the 12-25 slate, a 2 x 2 around the scored 0.773 (all private).** Board differences of 0.002-0.004 between near-identical notebooks are within noise here (one test row is about 0.0005 of balanced accuracy, and such variants differ in a few dozen decisions), so small-knob variants are not worth slots; the two reads that are: (1) **the fifth reader**, OLMo-3.1 32B (exp102), since each large reader of the team paid on the board (+0.005 Mistral, +0.006 Gemma) whatever the fresh rows said; (2) **the Phi-4 / Qwen3-14B weights**: 55 / 45 came from public forks of the two-reader notebook, and on our three-reader line the two 55 / 45 notebooks sit 0.002 and 0.006 below the 0.769 with the published weights, although less native q8 helped both times it was isolated (+0.002 #158, +0.004 #161 - #159), which hints that 55 / 45 costs; the direct read was lost with #160's timeout. Builds (build_bicl757.py, lean base, share 0.7, probe 0.08, native q8 off): **ntl-bicl-m5-n00-p55** = #162 + `bicl_olmo` (published weight 0.1637, T 0.9433, NF4 copy from the private kernel ntl-olmo-nf4, copied to /tmp, clusters up to 1,900 tokens, half of the layers per T4), code sha 342508d5, commit run checks the Mistral, Gemma and OLMo readers through the worker; **ntl-bicl-m5-n00** = the same with the published Phi-4 / Qwen weights (0.1184 / 0.154, the team's five-reader weights), sha 6a8918e9, no reader check in its commit (same module and inputs as the first); **ntl-bicl-m4-n00** = #162 with the published weights, reader module of the scored #162 byte for byte, sha 6d6147b9. Against #162 the notebooks differ only in the reader table, the OLMo base line and spec, the two reader-module lines of exp102 (device-map name, peak-memory log) and the name. Reads: OLMo = m5-p55 - 0.773 and m5 - m4; 55 / 45 = 0.773 - m4 and m5-p55 - m5. The five-reader 55 / 45 notebook is submitted twice (two of five runs hit the 9 h limit on 12-24 for no reason in the code, and the board is deterministic, so the copy only insures the session lottery); one slot stays unused. commit_verify_submit.sh started 09:17 UTC: commits one by one, verify_commit.py, submit at 00:00:20 UTC 12-25. GPU quota before the commits: 68,082 of 75,600 s.
- 2026-12-24 09:53 UTC: **exp103: the three 12-25 candidates are committed and verified (private).** commit_verify_submit.sh: ntl-bicl-m5-n00-p55 v1 COMPLETE 09:37 UTC (commit run ~16 min: the three large readers through the worker on 53 train rows, **bicl_mistral 0.887** (load 243 s, peak GPU [8.75, 7.38] GiB), **bicl_gemma 0.868** (18.0 GiB copied in 92 s, load 287 s, peak [11.34, 10.37]), **bicl_olmo 0.717** (17.3 GiB copied in 73 s at 244 MB/s, load 276 s, 448 LoRA pairs, 380 tok/s, peak [9.97, 8.96]): the copy kernel's numbers, now inside the full notebook; the /tmp copies are removed after each reader); ntl-bicl-m5-n00 v1 COMPLETE 09:43; ntl-bicl-m4-n00 v1 COMPLETE 09:49; verify_commit.py ALL OK for the three (pulled code == build, 3 rows, no traceback). Pulled metadata: `is_private` true on all three, kernel sources estopadilla/ntl-glm-prefix-ab + our private ntl-mistral-nf4-p / ntl-gemma-nf4 (/ ntl-olmo-nf4), no `deleted/` input. The job now waits for 00:00:20 UTC 12-25 and submits m5-n00-p55, m5-n00, m4-n00 and m5-n00-p55 again. GPU quota 69,164 of 75,600 s (the three commits cost 1,082 s; 1.79 h left until the refresh on 12-26 00:00 UTC).
- 2026-12-24 19:44 UTC: **The 0.773 (#162) is public, at the user's request of this evening**, as [0.773 | Four Bi-Cluster Readers + Gemma-4 31B NF4](https://www.kaggle.com/code/omerfarukmerey/0-773-four-bi-cluster-readers-gemma-4-31b-nf4) (19:42 UTC, publish_bicl.py `header4`, quick_save.py; version 3 of ntl-bicl-m4-n00-p55, renamed). Checked after publishing: `is_private` false, pulled code cells equal the scored version, first on the score-sorted Code tab (0.773; next artkoo's 0.770 "groups of 6", then 0.769 x 4). The request named this notebook only, so its two model copies (ntl-mistral-nf4-p, ntl-gemma-nf4) stay private; the page says at the top that a fork does not run as it is and how to rebuild the copies. Not on the page: the OLMo reader, tonight's slate, the native-share 0.20 read of #158. New standing goal from the same message: get the highest score possible with Kaggle GPU experiments and further submissions, and publish no code until told. Leaderboard 19:44 UTC: 92 teams at 0.780 or more, 220 at 0.770 or more, ours rank 139.
- 2026-12-24 20:53 UTC: **What separates 0.77 from the top (survey, read-only).** Leaderboard: 0.850 first, 92 teams at 0.780 or more. Forum (read through the API: topics by id, search by query): host rules (752084) allow public Kaggle datasets and public LoRA weights; the free Benchmarks proxy quota must not be used to generate training data (not used here). Nearly every team above 0.79 attaches the weights of all four open candidates (GLM-5.3, Flash, Kimi-K3, Qwen3.8-2.4T = qwen3.8-max), but a team with all four and weaker readers reads 0.737 (766982), and switch-off probes on the public 0.744 line give GLM -0.048, Kimi -0.009, ATLAS -0.009, class-tag reader -0.007 (769677). Single dense 27B readers reach 0.69-0.71; mixture-of-experts bases read worse. The 0.771 team's own out-of-fold predictions (e11b bundle, 0.81) lose most inside the closed families: gemini-3.7-flash 0.57, claude-fable-5 0.65, 3.8-flash 0.72, the GPT-5.6 trio 0.73-0.78. Conclusion: readers and their training data, not one more likelihood stage.
- 2026-12-24 20:53 UTC: **exp105 (experiments/exp105_qwen24t_stage.py, outputs/exp105): a Qwen3.8-max likelihood stage is worth about +0.002 and is not built.** The 0.771 team published the 2.4T model's per-passage scores of the 2,699 train passages (stupidxie/ntl-v24-assets, qwen24t_train_2699.parquet). Head per prompt fold (LR + HGB, references Phi-4, Qwen3-14B, Kimi, GLM-5.3, Flash): AUC 0.934, AP 0.667 for qwen3.8-max. On top of the e11b out-of-fold log-probabilities (0.8101 over four test-like regimes) the added log-odds give +0.0014 to +0.0026 (recall 0.878 -> 0.917): 580 GB of weights and 1-2 h of run time for that.
- 2026-12-24 20:53 UTC: **exp104 (build_nf4.py qwen32 '' fresh -> ntl-qwen32-nf4; experiments/exp104_sixth_reader.py, outputs/exp104): a sixth public reader, Qwen3-32B, is the best of all.** stupidxie/ntl-v20-models (their earlier dataset) holds `cluster_qwen32b_v23_soup_final`, used by no public notebook and with no published weight. NF4 copy of qwen-lm/qwen-3 32b (61 GiB copied at 95 MB/s, quantised in 295 s, 17.8 GiB, private kernel), 448 LoRA pairs, peak [13.0, 11.3] GiB on 2,048-token packs, ~250 tok/s (~48 min on the hidden test with its load). In-sample 0.811 on 143 train rows. **Fresh rows (1,460 of ntl-fresheval-s3): 0.756 alone** (0.758 with the centred head) against Phi-4 0.745, Qwen3-14B 0.737, Mistral 0.744. In the lean mix of three readers at share 0.7: 0.7809 -> 0.7879 / 0.7917 / 0.7903 at weight 0.2 / 0.3 / 0.4 (+0.007 to +0.011, 90% prompt bootstrap above 0; NLL 0.594 -> 0.577); readers alone 0.7665 -> 0.778. The first reader with a visible gain there (Mistral showed none and gave +0.005 on the board). Used at weight 0.30, temperature 0.98 (its best temperature on these rows relative to the others').
- 2026-12-24 20:53 UTC: **Builder: groups of 6, a watchdog, GLM-stage arguments.** (1) `max_k` 6: artkoo's public A/B of our 0.764 / 0.769 notebooks (+0.002 / +0.001 on the board, +0.008 on their fresh rows, no extra time). (2) `watchdog`: the public line has no time limit on any stage, so a slow session (mounts at 40 instead of 200 MB/s) loses the submission (4 of ours so far); a thread now stops the GLM stage at 8.55 h, Kimi at 8.62 h (not started after 7.9 h), the class-tag reader and ATLAS at 8.80 h; every stage's own error path then keeps the last checked file. Tested on the scoring image in a CPU kernel (ntl-wd-test), self-test in every commit run. (3) `glm`: arguments of the likelihood stage; the reader team's own values are alpha 0.60, marginal weight 0.72, cover 0.42 against the line's 0.55 / 1.2 / 0.40.
- 2026-12-24 20:53 UTC: **12-25 slate (all private), replacing the one committed this morning:** ntl-bicl-m5q-k6 (0.773 + Qwen3-32B + groups of 6 + watchdog), ntl-bicl-m6q-k6 (+ OLMo), ntl-bicl-m5q-k6-s80 (readers' share 0.8), ntl-bicl-m5q-k6-g72 (GLM stage with the reader team's values), ntl-bicl-m5-n00-p55 (0.773 + OLMo, committed 09:37 UTC, no watchdog). Reads: Qwen3-32B with groups of 6 = first - 0.773; OLMo = second - first and last - 0.773; share and GLM values against the first.
- 2026-12-24 21:27 UTC: **exp106 started: training a Bi-Cluster reader on Kaggle's free TPU v5e-8 (private; kaggle/bicluster/tpu_cluster.py, tpu_run.py, build_tpu_reader.py; tests/test_tpu_cluster.py).** A JAX port of the reader (Mistral and Qwen3 decoders, bidirectional clusters, eight depths, plain + centred heads) with a trainable LoRA, tensor-parallel over the 8 chips; it equals bicl_reader.py to 2e-4 on tiny models of both kinds, gradients checked numerically, and the exported checkpoint loads in bicl_reader.py unchanged. Run: the published Mistral-24B reader as the start, one long stage on the pool, a short one on the official passages, EMA weights; it first has to reproduce the reader's known fresh-row accuracy. Data: oporstone/ntl-clean-pool-v1 (published today, 436,769 label-checked passages of about 70 public sources) without the sources of the evaluation sets = 423,639; the prompt ids that pool lost for adisak's 102,947 and markbarney's 12,940 passages are joined back by text (100%: 9,012 prompts x 11 models, 2,000 x 6.5), so only 9,525 passages stay without a prompt. adisak's set is of 12-03, i.e. newer than the readers' own pool, and has the best fidelity ratio of the large sources (1.20). Evaluation: the 1,460 fresh rows and jamesweatherhead's 2,700-passage exam (18 classes, evaluation only: CC BY-NC-SA). Full rehearsal on a CPU session with the real data and a tiny model COMPLETE (ntl-tpu-mistral-dry); ntl-tpu-mistral is in the TPU queue since 20:55 UTC (such queues took about a day before).
- 2026-12-24 21:27 UTC: **exp107 (experiments/exp107_skip_confident.py): the slow readers need not read decided prompts.** On the fresh rows a passage above probability 0.8 in the mix is never turned by a further reader, so Mistral and Qwen3-32B read only prompt groups that hold a passage below 0.8: 59% and 54% of the tokens, 1 of 1,460 decisions differs (BA 0.7923 against 0.7917). In the builder as `open_below` (a passage's readers are averaged over those that read it; the generated cell equals the offline arithmetic to 4e-16 and was run with the real worker on a tiny model). Saves about 55 min with six readers. Also offline: without DeBERTa +0.002 (again), without the 27B reader -0.002 at share 0.7, without the n-gram core -0.018 on these rows.
- 2026-12-24 21:27 UTC: **exp108 (experiments/exp108_ngram_core.py): a refitted n-gram core is no lever.** The four-view SVM on the new pool reads 0.485 / 0.529 on the fresh rows with 90k / 210k passages (coltondowning's rows 0.29 / 0.33, the exam 0.34 / 0.37) against 0.608 / 0.346 for the pre-fitted core of the 0.666 recipe (pool v13, a third of it from the fresh rows' own generation route). In the mix it changes nothing reliable (+0.002 / -0.006) and raises the NLL on both sets; on coltondowning's rows even dropping the old core is neutral, so its 0.018 above is mostly route match.
- 2026-12-24 21:27 UTC: **exp110 (experiments/exp110_glm_refs.py, outputs/exp110): Kimi-K3's likelihoods belong in the GLM head.** Base: a nested stack of siddhantrajhans' six honest out-of-fold readers (0.690). In the notebook's own update rule the head on today's 115 GLM features gives +0.0513; with Phi-4 and Qwen3-14B as reference models +0.0528; **with Kimi-K3's features (e11b bundle) +0.0606**: AUC of either GLM 0.938 -> 0.966, GLM against claude-fable-5 0.866 -> 0.918. The difference stays with sharper bases (0.0205 -> 0.0324 on one at 0.81, 0.0179 -> 0.0285 at 0.84). The team behind the 0.771 has this; the public line does not. Sharper bases also want a smaller marginal weight: 0.72 / alpha 0.60 against 1.2 / 0.55 is +0.004 and +0.002 there (tonight's ntl-bicl-m6q-k6-g72-o8). To use it, the notebook's Kimi build (INT3) has to score the train passages (about 2-3 GPU hours, after the quota refresh of 12-26) and its pass at test time has to include the GLM queue.
- 2026-12-24 21:27 UTC: **12-25 slate final (committed 21:02-21:08 UTC, verify_commit.py ALL OK, private): ntl-bicl-m5q-k6, ntl-bicl-m6q-k6-o8, ntl-bicl-m6q-k6-nd-o8 (no DeBERTa), ntl-bicl-m6q-k6-s80-o8 (share 0.8), ntl-bicl-m6q-k6-g72-o8 (GLM weights).** The last three each change one thing against m6q-k6-o8 (five readers + OLMo, groups of 6, skipping, watchdog). Correction to exp096: the v23 soups of stupidxie/ntl-v20-models are not re-mixes of the readers in use; 40-45% of each is a newer run (`..._v23_448_reg`). exp109 reads Phi-4, Qwen3-14B and Mistral v23 on the fresh rows (running).
- 2026-12-24 21:55 UTC: **exp109 (experiments/exp109_v23.py, outputs/exp109; kernel ntl-readereval-phi4v23-q14v23-mistralv23, private): the v23 soups are no better in the mix.** On the 1,460 fresh rows, alone: Phi-4 0.747 (in use 0.749), Qwen3-14B 0.741 (0.738), Mistral 0.749 (0.744); they agree with the versions in use on 94-96% of the rows. Swapped into the mix (share 0.7, with Qwen3-32B): 0.7910 against 0.7910, NLL +0.001; both versions at half weight 0.7905; v23 only for Phi-4 and Mistral 0.7926 [-0.003, +0.007]. The readers in use stay. GPU quota 73,995 of 75,600 s.
- 2026-12-24 21:55 UTC: **exp110b / exp110c (experiments/exp110b_coverage.py, exp110c_uncertain.py; outputs/exp110): how much Kimi reading the GLM head needs.** (b) Stage gain by the share of passages with Kimi features, four splits: at 12 / 20 / 40% coverage +0.0541 / +0.0555 / +0.0576 on the 0.69 base (today +0.0502), +0.0255 / +0.0282 / +0.0304 on the sharper one (+0.0213) and +0.0231 / +0.0256 / +0.0268 on the sharpest (+0.0191); alpha 0.60 / marginal weight 0.72 is better than today's 0.55 / 1.2 on both sharper bases, with and without Kimi (+0.002 to +0.004). (c) A cheaper form: today's update first, then only the least certain GLM decisions get Kimi's means and a new 3-way term (GLM-5.3 / Flash / other). **Kimi on 8% of the test passages keeps +0.0026 to +0.0036 over the 0.60 / 0.72 stage**, also when that head is fitted on 1,080 train passages only, i.e. on what one INT3 pass can read (99.6% of the GLM and Fable passages are among them); with an 18-class head from all train passages (2.5 passes) +0.0047 to +0.0050 at 8% and +0.0050 to +0.0059 at 20%.
- 2026-12-24 21:55 UTC: **exp111 prepared (kaggle/bicluster/build_kimi_train.py -> ntl-kimi-train, private): Kimi-K3 INT3 on 1,081 train passages** (150,000 positions: all of GLM-5.3, Flash, Kimi-K3 and claude-fable-5, then the rows with the most GLM / Fable / Kimi mass out of fold), with the notebook's own reader modules. CPU rehearsal COMPLETE (ntl-kimi-dry: inputs verified, 3,180 tensors, tokenisation, mount 814 MB/s in that session = 24 min of reading). Waits for the quota refresh on 12-26 00:00 UTC.
- 2026-12-24 21:55 UTC: **exp112 (experiments/exp112_centred.py, outputs/exp112): the readers' centred head stays at 0.15.** On rows in clusters it is not better than the plain head (Phi-4 0.752 against 0.745, Qwen3-14B 0.747 / 0.743, Mistral 0.738 / 0.746, Qwen3-32B 0.749 / 0.761; NLL worse for all four); in the mix every other weight from 0 to 2 is 0.001 to 0.007 lower.
- 2026-12-24 22:37 UTC: **exp113 (experiments/exp113_group_structure.py, exp113b_reader_distinct.py; outputs/exp113): the hidden test repeats authors inside its prompt groups, and every cluster reader assumes that it does not.** (1) #155 applied the exact "all authors of a group differ" rule and lost 0.011, against +0.002 on fresh rows whose groups really hold one answer per model. Replayed on honest out-of-fold posteriors with groups of 1-4: distinct authors +0.0065, authors drawn independently (a repeat with chance 1/18 per member) **-0.0127**; pairs only -0.0073, fours only -0.0219. The board's loss is what independent authors give (about 145 same-author pairs in 4,000 passages, i.e. 1-3 passages per prompt); it also explains the flat or negative group tricks of others and our group cap (-0.003). (2) On the fresh rows two passages of a group get the same label 1.2-1.5 times as often as independent errors would make them when they are read one by one (27B reader 1.23, base blend 1.21), but only 0.26-0.39 times when a cluster reader reads them together (Phi-4 0.32, Qwen3-14B 0.39, Mistral 0.26, Qwen3-32B 0.30): the readers have learned the rule from training groups with one answer per model.
- 2026-12-24 22:37 UTC: **exp114 (kaggle/bicluster/build_pairs.py -> ntl-bicl-pairs, experiments/exp114_same_author.py; outputs/exp114): a mate of the same author costs a cluster reader 0.187 of accuracy** [-0.226, -0.148]. The Phi-4 reader on 310 unseen passages (kirderf 12-12..21, kaanefekeles 12-06), each read alone and with one mate from another prompt: mate by another model +0.010 against alone (nothing), mate by the same author -0.124 against alone; accuracy 0.779 / 0.595 (kirderf) and 0.717 / 0.525 (kaanefekeles). A mate from the passage's own prompt by another model: +0.047 [+0.013, +0.079]. Equal labels for the two members: 0.287 of the same-author pairs, 0.013 of the others. Dividing the rule out of the probabilities afterwards (log P_i - gamma log(1 - P_j)) lifts the same-author pairs (0.545 -> 0.645 at gamma 1) but loses as much on the others: no gain in accuracy, NLL 0.887 -> 0.861. The session's disk was slow (Phi-4 loaded in 662 s instead of 84), so it took 1,300 s of quota.
- 2026-12-24 22:37 UTC: **exp115 (experiments/exp115_split.py; build_bicl757.py `split_above`, bicl_worker.py --plan): passages of one author are kept out of the same cluster.** The chance that two passages share their author is S = sum_c P_i(c) P_j(c) under independent authors, with P from the mix so far (base blend at temperature 1.6 before the first reader, 1.15 afterwards). S > 0.35 flags 52-62% of same-author pairs and 2-5% of the pairs of two authors; expected +0.003 per mate. In the notebook: a prompt group with a flagged pair is split so that no flagged pair is read together, a passage left alone gets one other passage as context (its extra reading is dropped), all other groups stay as they are, any failure reads the groups as before. Checked on the generated cells (rules hold on real posteriors and random large groups, the real worker on a tiny model, the fallback): on a test-like draw 412 -> 144 same-author pairs are read together, +1.8% tokens. **ntl-bicl-m6q-k6-o8-sp** (m6q-k6-o8 + split at 0.35; committed 22:32 UTC, verify_commit.py ALL OK, private) replaces -s80-o8 in tonight's slate: read = its score - m6q-k6-o8's.
- 2026-12-24 22:37 UTC: **exp116 (experiments/exp116_class_bias.py, outputs/exp116): fixed per-class offsets are no lever.** Fitted on other prompts they change the 0.771 team's end-to-end out-of-fold balanced accuracy by -0.002 to +0.001 in all four regimes. That bundle's 0.80-0.816 against 0.771 on the board also fits exp113: its test-like draws have distinct authors.
- 2026-12-24 22:37 UTC: **exp106, the trainer corrected before its first run (tpu_cluster.py, tpu_run.py, build_tpu_reader.py; tests/test_tpu_cluster.py, 4 passed).** It drew every cluster with one answer per model, i.e. it would have taught the wrong rule again. Now authors are drawn with replacement where a prompt has several answers of a model (6,751 prompts, 125,407 passages; 9.4% same-author pairs there, 5,300 per pass, all 18 classes), and where it has one answer per model the classes of the other members leave the softmax of the loss, so nothing is gained by pushing them down. Random foreign mates 5% -> 10%. exp114's 2,520 rows are a fourth evaluation set (their texts are held out). One session now trains several readers in turn: **ntl-tpu-mistral-qwen32-q14** (rehearsals on CPU sessions running). It cannot be queued yet: the old ntl-tpu-mistral (wrong sampling) still waits in the TPU queue, only one TPU session may wait, and the API has no way to cancel it without its session id.
- 2026-12-24 22:37 UTC: **exp117 prepared (kaggle/bicluster/build_exameval.py -> ntl-exam-full, private): the complete submission notebook on an exam with all 18 classes**, for the first hours of the new quota (12-26 00:00 UTC, ~4.5 h of GPU): jamesweatherhead's 2,700 passages (evaluation only) in 1,077 groups of 1-6 with independent authors (147 of 3,011 pairs share one), scored after every stage; members, readers, GLM features and Kimi's raw values are kept for offline tuning, and the Kimi pass also reads the passages with the least certain GLM decision (exp110c). Its Kimi worker equals the submission's on a stand-in model when nothing is added.
- 2026-12-24 22:48 UTC: **exp118 prepared (bicl_reader.py `cross` / `content`, build_pairs.py cross phi4 -> ntl-bicl-cross-phi4, private): can the readers' "all authors differ" be switched off at inference?** The rule needs a comparison of the passages inside the network. `cross` 0.5 lets the passages of a cluster see each other only in the first half of the layers, `content` hides the other passages' markers and <eos> from them. exp114's same-author / other-author / own-prompt rows are read once per variant (five variants, one model load, ~40 min of GPU after the refresh). Wanted: same-author mates at the level of reading alone (0.745) and the +0.047 of a mate from the own prompt kept. Off by default; tests/test_bicl_reader.py covers both options (masks, packs, no leak at `cross` 0).
- 2026-12-24 22:48 UTC: **exp119 (experiments/exp119_pair_overlap.py, outputs/exp119): shared wording does not reveal repeated authors.** 15,261 same-prompt pairs of one model against 30,522 of two models from the pool (5,120 prompts): twelve overlap features (words, word pairs and triples, characters, openings, lengths, punctuation) reach AUC 0.713, 0.74 against other families and only 0.58 against sibling models; at the prior of 1/18 average precision 0.16. The class posteriors already carry that much (S separates 0.62 at 4.6% false alarms). No detector on top of S.
- 2026-12-24 22:48 UTC: **exp120 (kaggle/bicluster/glm_second.py, build_bicl757.py `second_look`, experiments/exp120_second_look.py; outputs/exp120): the second look at uncertain GLM decisions, ready but for its train features.** On the offline replica with the head fitted on the 1,081 passages of exp111's list and public Kimi features as a stand-in: +0.0044 / +0.0054 / +0.0044 on the three bases at 8% of the passages with today's stage weights (20 fixed, 8 broken per 2,699), +0.0037 / +0.0036 / +0.0029 with 0.60 / 0.72; more than 8% adds nothing. The generated cells were run end to end on the replica (they reproduce the stage's own update to 1e-6 before they touch it, write through validate_submission, any failure keeps the decisions): over the five folds of one split 54 decisions change, 24 fixed, 15 broken, so the gain is real but noisy. The Kimi pass grows from 104,000 to 150,000 positions; exp111's run tests that size. Needs ntl-kimi-train (12-26).
- 2026-12-24 22:48 UTC: **exp121 (experiments/exp121_sinkhorn.py, outputs/exp121): the base blend's Sinkhorn step (0.30, target 35% uniform) is neutral on strong ensembles** whatever the class counts (test-like draws with class weights exp(N(0, 0-0.8))): +0.0005 to +0.002 on a 0.69 stack, 0 to +0.0006 after the GLM stage, +0.0002 to -0.0011 on the 0.771 team's end-to-end posteriors; stronger pulls to equal counts lose up to 0.05 when the counts are unequal, which the competition page says they are. Left as it is.
- 2026-12-24 23:19 UTC: **exp106: the trainer reads five of the six readers now (tpu_cluster.py; tests/test_tpu_cluster.py 7 passed).** Added the decoders of Phi-4 (phi3: q / k / v and gate / up fused, their LoRA shares its A) and OLMo-3 (norms after attention and MLP, queries and keys normalised over all heads, the full-attention layers with yarn-rescaled rotary frequencies, equal to transformers' to 1e-7): the JAX forward equals bicl_reader.py on tiny models of all four kinds, checkpoints survive a round trip tensor by tensor. Gemma-4 is still missing. The time reserve for the second stage now comes from the measured evaluation time (a rehearsal had left it no steps). Rehearsals on CPU sessions with the real data: ntl-tpu-mistral-dry COMPLETE with the new sampling, ntl-tpu-mistral-qwen32-q14-dry in its second reader. Next sessions: mistral + qwen32 + q14, then olmo + phi4.
- 2026-12-24 23:19 UTC: **exp122 prepared (kaggle/bicluster/build_borrow.py): borrowed mates for passages that are alone in their group.** ntl-borrow-prep (CPU, COMPLETE): for 600 fresh passages the most similar pool prompt with answers of 4+ models (27,423 prompts, TF-IDF; mean similarity 0.36) and the most similar one below 0.25 (0.19, what official passages find), one or three answers of the models the base blend holds least likely. ntl-bicl-borrow (GPU, ~30 min, after the refresh) reads each passage alone and with these mates. Wanted: a part of the +0.047 that a mate from the own prompt gives.
- 2026-12-24 23:25 UTC: **exp123 / exp124 (experiments/exp123_cheap_distinct.py, exp124_false_merges.py): exp113's conclusion was too strong. "Authors repeat inside a prompt" is one of two explanations.** (1) New public notebook romantamrazov/name-that-llm-who-am-i-2, 0.773 (ties ours, sorts first): our published three-reader 0.769 notebook on another Docker image plus one last step: passages of a prompt group with the same label get different labels of that family when that costs at most 0.55 in log-probability and they share wording. Replayed: it changes 5-8 of 1,460 fresh rows (+0.002, distinct authors) and 4 of 2,699 on official passages with independent errors (0.000), so the step alone hardly explains +0.004; with same-author pairs it would lose 0.0007. (2) The official passages show how likely **false merges** are: among 150 prompts two pairs are on nearly the same topic (mycelium networks twice, the "pale blue dot" twice), i.e. about 1.8e-4 per pair of prompts; with 2,000 prompts in the hidden test that is ~0.4 near-twins per prompt, and some 40% of the pairs inside the pipeline's groups could come from different prompts. Authors are independent there whatever the host did. (3) So #155's -0.011 fits both **A** (authors repeat inside a prompt: -0.013 expected) and **B** (distinct inside a prompt, many false merges: about -0.003 expected, the board's noise is ~0.005): roughly even odds, given that the train set has one answer per model and prompt. What holds either way: the readers assume distinct authors in everything they read together, the pipeline's groups contain same-author pairs, a same-author mate costs 0.187 (exp114). The split of suspected pairs and the trainer without the distinctness reward help under both; a rule that forces distinct authors is safe only where two passages surely share a prompt.
- 2026-12-24 23:32 UTC: **exp125 (kaggle/bicluster/build_near.py -> ntl-pool-near, CPU, COMPLETE; pool_keys.py): near-twin prompts are the rule in the public pool, and the trainer now sees them.** For each of 67,724 prompts of the pool the ten closest others (TF-IDF averaged over a prompt's passages): 86% have one above 0.3, which in the examples means the same subject (the Mona Lisa theft, the raven paradox, Mendel's hawkweed, hydrogen embrittlement), 59% above 0.5. Prompt lists written by language models return to the same topics, so with ~2,000 test prompts false merges of different prompts are likely (explanation B of exp124). In training, 30% of the clusters now take one to half of their members from such a near twin (similarity 0.3 or more; a passage on its own gets such a mate; authors independent, nothing excluded from the loss between the two prompts), random foreign mates 3%. tests/test_tpu_cluster.py 7 passed; the final notebooks ntl-tpu-mistral-qwen32-q14 and ntl-tpu-olmo-phi4 are built (private), ntl-tpu-olmo-phi4-dry rehearses this version on a CPU session. Also good news for exp122: official passages find pool passages about as similar (0.19) as two answers to one official prompt are (0.22).
- 2026-12-24 23:34 UTC: **exp126 (experiments/exp126_same_prompt.py, outputs/exp126): "same prompt" and "near-twin prompt" can only be told apart in part.** 19,896 same-prompt pairs of the pool against 16,972 pairs from near-twin prompts (two different models each): word overlap alone AUC 0.67, 33 text features with LightGBM 0.747; a cut that keeps 74% of the true pairs keeps 39% of the twins, one that keeps 42% still keeps 13%. On the official passages the two mycelium prompts and the two "pale blue dot" prompts score like one prompt, merely related ones (Rule 110 / Game of Life, the two Gödel prompts) do not. So cleaner groups cannot remove the false merges; the readers have to cope with them (exp125's training clusters, the split of suspected pairs). Forum evidence for explanation B: topic "test-time prompt grouping", first comment: with two answers per prompt a cut that looks right on train has pair precision 0.59 and "a one-author-per-group constraint then forbids correct labels" (joint one-per-author -0.019 with one answer per prompt, +0.015 with two).
- 2026-12-24 23:35 UTC: **exp114 follow-up: the centred head makes repeated authors worse and helps nothing else.** The same readings without the 0.15 centred term: a same-author mate costs 0.089 [0.055, 0.124] against reading alone (with it 0.124), a mate from the own prompt gives +0.050 (with it +0.047), equal labels in 0.36 of the same-author pairs (0.29). On the fresh rows (distinct authors) the mix loses 0.002 without the term, inside the noise, at a better NLL (0.572 against 0.576, exp112). Candidate for 12-26: `--bicl_twin 0`.
- 2026-12-25 00:04 UTC: **Plan for 12-25 / 12-26.** Tonight's scores (#164-#168) are expected around 05:00-09:30 UTC. GPU quota of this week is used up (75,371 of 75,600 s); at the refresh (12-26 00:00 UTC) kaggle/bicluster/gpu_queue.py starts ntl-bicl-cross-phi4 (exp118), ntl-kimi-train (exp111) and ntl-bicl-borrow (exp122), private, then the slate of 12-26 is committed and submitted the same day: the best of tonight with split and without the centred head (ntl-bicl-m6q-k6-o8-sp-t0, built), the second GLM look (needs exp111), limited attention if exp118 supports it; ntl-exam-full (exp117) with the winning configuration. TPU: ntl-tpu-mistral-qwen32-q14 goes into the queue as soon as the old ntl-tpu-mistral is out of it.
- 2026-12-25 01:36 UTC: **exp106: all rehearsals of the corrected trainer are through.** On CPU sessions with the real data and tiny models: ntl-tpu-mistral-qwen32-q14-dry (three readers in turn), ntl-tpu-mistral-q14-dry and ntl-tpu-olmo-phi4-dry (the final version with near-twin mates in 30% of the clusters) COMPLETE, every reader exits 0, stage 2 gets its steps (51), checkpoints `stage1` / `final` are written in the published layout, the four evaluation sets are read. The accuracies there are chance level (tiny random models) and say nothing about the readers. Both real notebooks (ntl-tpu-mistral-qwen32-q14, ntl-tpu-olmo-phi4) are built, private and not pushed: the old ntl-tpu-mistral is still QUEUED and holds the only TPU slot (four and a half hours so far). Submissions #164-#168 PENDING at 01:35 UTC.
- 2026-12-25 02:14 UTC: **exp127 (kaggle/bicluster/build_dspeek.py -> ntl-ds-peek, ntl-ds-peek2, CPU, private): public passages our training pool does not have.** 31 public datasets compared by text with oporstone/ntl-clean-pool-v1. New and useful: **jessieyang22/name-that-llm-generated-passages** (CC0, published 12-18, i.e. after the readers were trained): 370 prompts, each answered by all 18 models in one paragraph, none of it in the pool = the first fresh set with all 18 classes whose licence allows fitting on it (jamesweatherhead's exam is non-commercial, evaluation only). Also with prompt ids: ghazarosbarseghyan91 v5 (GPT-5.6 trio in the host's format, 1,101 new prompts x 3), enaimaan (GPT trio + Astra, 2,068 prompts), dhananjayk2609 (gaps of the pool's own panels, 2,103), alisheryusufov (13k with provenance, 1,973 prompts), c0nn1e (Qwen3.8-max, 439), leotang09 (GPT trio, 810). Not used: jamesadamsondsds/ntl-reader-train-v1 (220k rows without prompts, partly chats and code; contains 2,490 of the exam author's passages and 8,764 of kirderf's), quarantined or rejected leftovers of the older pools. Rule check (topic 752084): public Kaggle datasets are fine to train on, proxy-generated ones included; what is forbidden is spending the Benchmarks quota ourselves.
- 2026-12-25 02:14 UTC: **exp128 (experiments/exp128_learned_stack.py, outputs/exp128): weights learned on fresh passages are a small lever, and the 12-class rows overstate it.** Prompt-grouped cross-validation on the 1,460 fresh rows, five base members + four readers: published weights 0.7917; one learned weight per member 0.798 (+0.006); one per member and family 0.807 (+0.015, 39 fixed / 21 broken, also with a nested choice of the penalty). But inside the 12 classes that occur the gain is only +0.003 / +0.004 (0.8315 -> 0.8342 / 0.8357, NLL 0.434 -> 0.426 / 0.419): most of the rest is learned avoidance of the six absent classes (above all gemini-3.7-flash) and would not transfer. Leave-one-out with learned weights: the 27B reader (another team's, single passages) is worth most by far (NLL +0.026 without it, BA -0.007), then the SVM (-0.006), Mistral (-0.004), Phi-4 (-0.003), Qwen3-14B and Qwen3-32B (-0.001 each); tfidf, distort and DeBERTa nothing; the five members dropped for their run time add nothing back. So: independent readers of other teams are worth more than one more reader of the same team, and weights need fresh rows of all 18 classes.
- 2026-12-25 02:14 UTC: **exp129 (kaggle/bicluster/build_extra.py -> ntl-extra-prep, CPU, private, COMPLETE): the two tables made from exp127's finds.** stack_rows.parquet: jessieyang22's 6,594 passages in test-like groups of 1-6. Their raw lengths give the author away (Claude 157-203 words, GPT and Qwen 63-89; official medians 84-116), so the version cut at the sentence end nearest 100 words is the one to use; 105 of the 370 prompts are near twins of official training prompts and have to go (the readers know those answers). extra_pool.parquet: 20,841 new passages with prompt ids and the pool author's fidelity check per source and label (GPT sets 0.65-1.2 of the pool's rate; alisheryusufov mixed: 0.1-0.4 for Claude Opus / Sonnet, Gemini 3.7 / 3.8, Sol, Qwen, 0.6-1.2 elsewhere).
- 2026-12-25 02:14 UTC: **exp130 prepared (kaggle/bicluster/build_newreaders.py -> ntl-newreaders, private; r27_multi.py, pair_reader.py; experiments/exp130_new_readers.py): two independent public readers on the fresh rows.** tarunnn123 (team at 0.778): LoRA on Qwen3.8-27B, 0.711 on a held-out fold, 0.648 alone on the board; generalsubhra: Qwen3-14B that reads a passage after another answer to the same prompt, 0.695 out of fold (0.655 without a partner). Both Apache-2.0. pair_reader.py equals the author's code to 1e-5 on a tiny model; a CPU rehearsal (ntl-newreaders-dry, COMPLETE) resolved every input and fitted all 993 / 393 adapter tensors to their bases. GPU run (~80 min) goes first at the refresh. If they help, they would read only the third of the passages that is still open (~25 min each on the hidden test).
- 2026-12-25 02:29 UTC: **exp106: the training recipe changed once more before its first run.** (1) exp129's extra passages: 17,080 with a fidelity of at least 0.6 from 6,004 prompts (GPT trio and Astra from enaimaan, ghazarosbarseghyan91 and leotang09; 2,100 rows that fill gaps in the pool's own prompt panels; Qwen3.8-max; the trustworthy cells of alisheryusufov): 440,036 passages in all, 172,833 from sources newer than the published readers. (2) The older sources are read in 30% of the passes (was 50%): these readers have already seen them. (3) Two readers per session instead of three (about one pass over a pass-worth of data each): ntl-tpu-mistral-qwen32, then ntl-tpu-phi4-q14, later ntl-tpu-olmo. (4) At the end the published and the new weights are averaged tensor by tensor, evaluated and exported too (`soup`). (5) The 18-class set of exp129 is an evaluation set (published, final and averaged weights), which gives those readers' log-probabilities for the ensemble's weights without any GPU time. Local simulation (tiny Mistral and Phi-3 models, all sets): exit 0, exported checkpoints equal in bicl_reader.py to 1e-5, the average exact. The rehearsal on a CPU session with the real data (ntl-tpu-q14-dry) is past the new data code. kaggle/bicluster/tpu_queue.py pushes the runs as soon as the old ntl-tpu-mistral leaves the only slot (still QUEUED).
- 2026-12-25 02:29 UTC: **exp131 prepared (kaggle/bicluster/build_stack.py -> ntl-stack-a, ntl-stack-b; stack_mix.py; experiments/exp131_fit_stack.py; build option `stack`): weights for the whole base ensemble from fresh passages of all 18 classes.** The two runs read exp129's 4,721 passages with every base member and all six readers (about 2.7 h of GPU each, side by side, first in the schedule for 12-26 00:00 UTC). The fit is cross-validated by prompt and then judged on kirderf's 1,460 passages (other prompts, other route). In the notebook a passage read by all readers gets the full part, one the large readers skipped the small part (base members + Phi-4 + Qwen3-14B); a missing reader or any error leaves the hand-set mix. Checked offline: the generated code gives the fitted scores exactly, all fallbacks work (tests/test_stack_mix.py; scratchpad stack_check.py).
- 2026-12-25 02:29 UTC: **GPU schedule for 12-26 (gpu_queue.py, inside the free quota):** ntl-stack-a, ntl-stack-b, ntl-newreaders (exp130), ntl-kimi-train (exp111), ntl-bicl-cross-phi4 (exp118), ntl-bicl-borrow (exp122); then ntl-exam-full (exp117) with the winning configuration.
- 2026-12-25 02:54 UTC: **exp132 (kaggle/bicluster/tpu_hybrid.py, r27_context.py, build_tpu_reader.py q38; tests/test_tpu_hybrid.py 4 passed): the Qwen3.8-27B reader can now be retrained on the free TPU, with the other answers to the prompt in view.** Why: it is worth most in the learned mix (exp128), yet its adapter (nischaydnk e162) is of 11-09, before most of today's pool existed, and reads single passages; a partner from the same prompt was worth +0.04 to generalsubhra's 14B reader. What: a JAX port of transformers' qwen3_5 text model (three gated-delta layers, then one gated attention layer, 16 times; chunked delta rule solved by block doubling, state, convolution, attention and positions restart with every packed sequence), LoRA on all 496 matrices, warm start from a published adapter; sequences "passage <sep> passage ...", every passage judged at its own last token; inference reads a group forwards and backwards. Checks: equal to transformers up to float32 rounding (both are equally far from a float64 reference), packed sequences do not leak, training learns, the exported adapter reads the same in transformers and in the T4 module r27_context.py (same command line as bicl_worker.py); all 1,199 tensors of the real base (keithtyser/ntl-base-qwen38-27b-bf16, Apache-2.0) and all five public adapters fit, every number used. Rehearsal with the real data on a CPU session (ntl-tpu-q38-dry) running. For the first real session: q38 from e162, about 1.6 passes over the pool in 8.3 h (estimate).
- 2026-12-25 02:54 UTC: **exp130, what goes into the run:** nischaydnk's e142 / e152 / e162 are unrelated runs (cosine 0), so they cannot be averaged, but e152 is a further independent reader for the same base; tarunnn123's two adapters are 0.07-0.15 apart and average cleanly (error of averaging the factors 0.003-0.016). ntl-newreaders now reads the average, the "closest" one and e152 (22 min each) and three folds of the pair reader; rehearsal COMPLETE.
- 2026-12-25 03:00 UTC: **TPU order (tpu_queue.py, private, free quota, waits for the old ntl-tpu-mistral to leave the slot):** ntl-tpu-q38-phi4 (the 27B reader 5.6 h, then Phi-4 2.7 h; if the hybrid decoder fails on the real chips, Phi-4 gets its time), ntl-tpu-mistral-qwen32 (3.7 / 4.6 h), ntl-tpu-q14-olmo (2.9 / 5.4 h). Both CPU rehearsals with the real data are past all new code (ntl-tpu-q14-dry in stage 2, ntl-tpu-q38-dry in stage 1, losses falling, no non-finite step). bf16: the port's rounding error equals transformers' own on a well-conditioned toy model (0.016 against 0.017 in log-probability; gradient cosine to float32 0.998); the badly conditioned toy of the unit tests is chaotic in bf16 for both. build_bicl757.py takes our checkpoints (`own`) and the retrained 27B reader (`q38`: reads the prompt groups that are still open, both orders).
- 2026-12-25 03:35 UTC: **exp106 / exp132: the last two rehearsals are through.** On CPU sessions with the real data and tiny models: ntl-tpu-q14-dry (cluster readers with the extra passages and the 18-class set; its code dates from before the averaged checkpoint) and ntl-tpu-q38-dry (the 27B reader's hybrid decoder, including the averaged checkpoint) COMPLETE, exit 0, both stages trained, adapters written. Their accuracies are chance level (tiny random models). The real runs wait for the TPU slot: ntl-tpu-mistral still QUEUED (6 h 40 m). Submissions #164-#168 PENDING after 3 h 35 m.
- 2026-12-25 07:34 UTC: **#164, #166 and #168 scored 0.773 each, the score of #162** (#165 and #167 still running). A fifth reader (Qwen3-32B), a sixth (OLMo), groups of 6, the team's GLM weights and dropping DeBERTa all leave the board where the four-reader notebook put it, although the fifth reader alone gave +0.007 to +0.011 on the fresh rows. More readers of the same family (same team, same training data, same recipe) are exhausted; what is left to gain has to come from new training data / recipe (TPU retraining) or from a signal the readers do not have. Public leaderboard at 07:32 UTC: top 0.857, 39 teams >= 0.80, 101 >= 0.78, 270 >= 0.773; we are rank 197. Several teams above 0.82 needed few submissions (7, 28, 39, 47, 46), which points to one strong model with an honest offline check rather than to blending. Best public notebooks: still 0.773.
- 2026-12-25 07:56 UTC: **The TPU queue no longer freezes the recipe (kaggle/bicluster/build_tpu_launch.py).** The old ntl-tpu-mistral (wrong sampling, 11 h in the queue, never started) was stopped on its notebook page ("Stop Session"; the notebook and its code stay). In its place waits ntl-tpu-a (private, QUEUED since 07:55 UTC), a launcher that fetches its training code from the private dataset ntl-tpu-code when it starts: kagglehub may not attach a new dataset in a batch session, but with DISABLE_KAGGLE_CACHE=true it downloads a private one through the session's own token (0.6 s, checked on CPU sessions); should that or the code fail, the copy inside the notebook runs. So the recipe can be improved until the session starts; new code goes into the dataset only after a rehearsal.
- 2026-12-25 07:56 UTC: **Survey for what separates 0.77 from 0.85.** The forum gives no trick; the numbers point to data and scale (Shilbii: the same 27B reader 0.596 with 29k generated passages, 0.711 with 250k, one point more with 330k; Jacob Rudolph 0.706 out of fold with 400k = 0.670 on the board). Two finds for our trainer: tarunnn123's run6a_closest never saw 540 official passages (fold 0), i.e. a start that allows an honest check on the official distribution, and its last pool stage of 10,800 official-looking passages was worth +0.024 on that fold (0.687 -> 0.711). Public notebooks: siemmebrahtu's blend (our four readers + groups of 6 + romantamrazov's sibling assignment on Dennis6886's 0.768) belongs to a team at 0.775; its extra steps are worth 0.002 at most. Our errors on the fresh rows: the vendor is right in 97%; recall 0.59 gemini-3.6-flash, 0.62 gemini-3.8-flash, 0.63 terra, 0.69 sol; 0.655 for passages under 60 words, 0.90 above 180.
- 2026-12-25 08:28 UTC: **exp133 (experiments/exp133_official_style.py, outputs/exp133), first seed: pool passages drawn by their official style teach official passages better.** A domain classifier that sees function words, punctuation and shapes only (topic words masked; fitted on one half of the official prompts, judged on the other) tells official from pool passages with AUC 0.73-0.75. A linear authorship classifier trained on 3,000 pool passages per label reads the official passages at 0.446 with a uniform draw, 0.438 with the trainer's present weights (source fidelity, clip 0.7-1.3), 0.453 fidelity squared, 0.464 style^0.5, **0.469 style^1 (clip 4)**, 0.468 clip 10, 0.462-0.463 style x fidelity, 0.464 the best quarter only. The pool-like test sets do not see it (exam 0.32 -> 0.31, fresh 0.467 -> 0.455, stack 0.334 -> 0.336): only official passages can judge this lever, hence the held-out official fold in the next TPU run.
- 2026-12-25 08:28 UTC: **exp134 (experiments/exp134_topic_twins.py, outputs/exp134): labelled answers on the same subject are a new signal.** For a passage the pool prompts on its subject are looked up (39,833 prompts with 3+ models) and each model gets the similarity of its answers minus the prompt's mean, weighted by the prompt's closeness. Plain TF-IDF, no training: alone 0.172 on official passages (18 classes; inside Claude 0.354 / GPT 0.304 with chance 0.2), 0.181 stack, 0.100 exam (hardly any twins), 0.343 on the fresh rows (12 classes; inside Claude 0.562, GPT 0.362, Gemini 0.460). **Added to the submissions' mix on the fresh rows: BA 0.7917 -> 0.8004, NLL 0.5773 -> 0.5637** (weight 0.3; flat between 0.2 and 0.5). Closest prompt (median similarity): fresh 0.48, stack 0.36, official 0.25, exam 0.16; the official figure is low because the pool's author removed what is near official train topics, which cannot have happened for the hidden prompts. Next: better similarity views and weights (exp134b), then a check on the 18-class stack rows with all members' predictions.
- 2026-12-25 08:54 UTC: **#165 scored 0.771, #167 (suspected same-author pairs read apart) 0.764: exp113's and exp115's reading of the hidden test was wrong.** The three explanations again, with rough likelihoods from both board reads (noise about 0.0045 each): **A** authors repeat inside a prompt at chance: #155 expected -0.013 (seen -0.011), split expected +0.003 (seen -0.007); **B** authors differ inside a prompt, but the pipeline's groups merge near-twin prompts: about -0.003 and -0.001; **D** authors differ and the groups are right: +0.005 and -0.004. The train set holds exactly one answer per model and prompt, so A starts as unlikely; the posterior is about B 0.9, A 0.1. Consequences: (1) `split_above` is dropped; (2) the TPU trainer goes back to different authors inside a prompt, with that knowledge rewarded in the loss (it is true under B and D and is what lets two siblings of one prompt be told apart), and keeps 30% of the clusters with members of a near-twin prompt whose authors are independent, so that the reader learns when the rule holds; (3) steps that force different authors stay limited to passages that surely share a prompt.
- 2026-12-25 08:54 UTC: exp133, both seeds: official accuracy with draws by official style 0.4635 (style^1, clip 4), 0.4645 (x fidelity), 0.4623 (x fidelity^2) against 0.4462 uniform and 0.4445 with the source fidelity alone: +0.017. In the trainer: prompts are drawn by their passages' mean worth (style x fidelity), a late stage of about 30,000 passages by style^2. Extra rows for the trainer (build_tpu_data.py): 14,218 of kirderf's proxy generations on 2,782 prompts outside the evaluation and not on its subjects.
- 2026-12-25 09:15 UTC: **The fresh rows are not all fresh: 250 of kirderf's 623 evaluation prompts (582 of the 1,460 rows) stand word for word in other sources of the pool, with answers by the same models** (found by prompt_canon while checking exp134; other people's prompt lists were reused). The mix reads both parts alike (BA 0.791 / 0.785), so earlier comparisons of readers stand, but anything that looks passages up must be judged on the other 878 rows (373 prompts; scratch fresh_known.npy). exp134's first gain there: BA 0.7853 -> 0.7954, NLL 0.6089 -> 0.6011 at weight 0.3, all of it from passages whose closest prompt has a similarity above 0.35.
- 2026-12-25 09:15 UTC: **How close are the twins of hidden prompts?** Every public pool has thrown out prompts near official train topics (the Open Pool too: similarity to a train prompt cut at 0.40), so official passages show a closest prompt of 0.26 at best (ntl-twin-official, exp134d). The counts below the cut (2,554 prompts at 0.20-0.30, 919 at 0.30-0.35, 593 at 0.35-0.40) extrapolate to about 1,000 above it, i.e. seven close pool prompts per official prompt; the official set itself has two near-twin pairs among its 150 prompts, which gives the same rate. Hidden prompts were never purged, so they should look like kirderf's prompts that the pool does not hold (closest 0.46), not like the train prompts.
- 2026-12-25 09:15 UTC: **exp134b / c (outputs/exp134/vote.log): votes in seven similarity views and weights learned on the pool.** On the 878 clean rows, coefficient cross-validated by prompt: single views BA 0 to +0.012, NLL -0.0001 to -0.0097 (best: two- and three-word phrases; then words + pairs + triples). **A conditional logit over all views, fitted on 12,000 pool passages with their own prompt left out: BA +0.0111, NLL 0.6089 -> 0.5945 (-0.0144)**, better at every closeness (below 0.3: 0.5737 -> 0.5718). The masked-style view helps (without it -0.0119): against the siblings' answers on the same subject even function words tell something. No GPU needed. Next: kaggle/bicluster/twins.py (index, votes, model), weights learned across sources (a hidden passage never comes from a pool source), then the submission.
- 2026-12-25 10:20 UTC: **exp134e / g (experiments/exp134e_model.py, exp134g_official.py; outputs/exp134/fit2.log, official.log): the twin votes with learned weights, honestly judged.** Nine views, six kinds of vote (compared with the whole prompt or with the siblings only), fitted on 48,000 pool passages with their own prompt and source left out and every author counting the same. On the 878 clean fresh rows (coefficient cross-validated by prompt): linear NLL -0.0121, trees -0.0147, both together **-0.0152 (se 0.0065), BA +0.012**; without balancing the authors -0.019, partly an artefact (the pool's rare authors are the ones missing from these rows). Lower bound on official passages, whose close twins every pool has thrown out, on top of the 0.771 team's end-to-end out-of-fold predictions (0.810): NLL -0.0038 (se 0.0012) at weight 0.2, BA +0.001 to 0.000; above 0.45 it loses. Weight for the submissions: **0.3**.
- 2026-12-25 10:20 UTC: **Submission side of the votes** (twins_worker.py, build_bicl757.py option `twins`, build_twins_index.py -> ntl-twins-index, CPU, running: 435,376 passages, 57,884 prompts): the votes are computed in a process of their own after the readers and added to the finished mix; any failure keeps the mix. Checked on the generated notebook with a small index: equal to the direct computation to 1e-8, three failures survived. First candidate for 12-26: ntl-bicl-m5q-tw30 (five readers, groups of 6, large readers on open groups only, no DeBERTa, the reader team's GLM weights, votes at 0.3), code sha b8731e52, private.
- 2026-12-25 10:20 UTC: **Where the points are (e11b out of fold, official passages, 18 classes): Claude, Gemini and GPT lose 0.050-0.053 of the mean each, GLM 0.017, Kimi 0.011, Qwen 0.007;** weakest: gemini-3.7-flash 0.565 (to 3.8: 0.29), claude-fable-5 0.647 (to the GLMs 0.18), gemini-3.8-flash 0.719, gpt-5.6-sol 0.733; passages under 60 words 0.67, above 180 0.91.
- 2026-12-25 10:20 UTC: **exp135 (tpu_hybrid.py show_twins / predict_shown, tpu_run.py, build_tpu_data.py refs; tests/test_tpu_hybrid.py 6 passed; sim/sim_tpu_hybrid.py): the 27B reader learns to read labelled answers on the same subject.** Sequences hold up to seven answers to near-twin prompts in front of the passages to judge, mostly siblings and mostly from other sources; after each passage a one-token marker names its author (a letter) or not (a question mark), and since every passage is judged at its own last token, before the marker, the ones in front are learned from as well: no training time is lost. Half of the clusters get them. The judged sets are read without and with the answers a submission would look up (the family from the first reading, closest prompts first; none for fresh rows whose own prompt is in the pool). Rehearsal on a CPU session: ntl-tpu-launch-dry5. The live recipe (ntl-tpu-code, without twins) was rehearsed by dry3 / dry4 and is what ntl-tpu-a would fetch now.
- 2026-12-25 10:51 UTC: **exp136 (kaggle/bicluster/build_extra2.py -> ntl-extra2-prep, CPU, COMPLETE): new public passages of 12-25.** r0cking's harvest (CC0): 2,604 passages by GLM-5.3-Flash, GLM-5.3, Qwen3.8-max and Kimi-K3, 86% on prompts the pool knows, so they complete its panels (rows on jamesweatherhead's prompts left out); from jnliang's pair pool 1,057 Gemini passages of colajia's Vertex set, 1,009 of them gemini-3.7-flash, which the official-only classifier recognises 1.8 times as often as the pool's usual 3.7 passages (the best source of our weakest class so far). With kirderf's rows the trainer's extra file now holds 17,594 passages. Hygiene for the held-out official fold: the extra files are filtered against official topics too (34 prompts of these, 36 prompts / 192 passages of exp129's go).
- 2026-12-25 10:51 UTC: **The stack set is the right judge for the twins:** none of its 265 prompts stands in the pool's 60,267 word for word (ntl-stack-known), yet many have a natural twin there (birthday paradox, Doppler effect, four-colour theorem); closest prompt 0.36 in the median. Style: official passages against it AUC 0.70, against the exam 0.76, against the fresh rows 0.78 (exp133b): of the three it is the closest to the official passages. exp129's unpurged sets touch official train topics with 36 of 6,004 prompts; at that rate the pool's 57,884 prompts hold about two close twins per hidden prompt.
- 2026-12-25 10:51 UTC: **T4 side of exp135 (r27_context.py `--refs`):** the labelled answers are chosen and arranged as in the trainer; the extended test compares both implementations without and with labelled twins (equal to float32 rounding), the weighting of the two readings and the cheaper mode that skips the reading without them. All simulations and tests pass; rehearsals of the bundle with labelled twins (dry5) and with the new passages (dry6) are running.
- 2026-12-25 12:08 UTC: **exp133c (experiments/exp133c_typography.py, outputs/exp133/typo_*.log): the style weight had a flaw, author by author punctuation repairs it.** Official Gemini passages have no em dash (0-1%), the pool's have one in 8-29%; exp133's domain classifier does not know the author, takes a dash for a sign of official text and raised exactly these passages (mean score +0.12; the author-specific ratio says -6.0). New factor: official over pool rate of dash type, quote type, semicolon, colon and length class per author (150 official passages each, leaning on the family); the common style is read without those marks. Linear classifier trained on pool passages only, official accuracy over two seeds: uniform 0.447, style as before 0.454, author-specific marks alone 0.455, plain style 0.461, both 0.460, both at power 0.7 0.460: every weighting gains 0.7 to 1.4 points and they are not told apart; both at 0.7 (clip 0.15-5) goes into the trainer because it is right about the dashes.
- 2026-12-25 12:08 UTC: **exp134h (outputs/exp134/style_fit.log):** fitting the vote model on official-looking pool passages changes nothing (official NLL at weight 0.3: -0.0036 / -0.0037 / -0.0038 for style power 0 / 0.5 / 1; fresh -0.015 / -0.014 / -0.014): left as it is. **ntl-twins-index v1** (435,376 passages): held-out pool NLL 2.254 (trees), 2.303 (with the linear part) against 2.320 for the smaller local index; twins_worker.py on a CPU session: 200 s and 7.7 GiB for 4,000 passages (ntl-twins-test). v2 with exp136's passages and the stored texts is being built.
- 2026-12-25 12:08 UTC: **T4 side:** r27_context.py reads two batches at once on the two GPUs (each GPU serves one at a time), after a check that the scores are the same; ntl-newreaders uses it tonight, then the public 27B stage can (`fast27`, about 25 minutes less per submission). twins_refs.py looks up the labelled answers for the retrained reader inside the notebook (option `q38` with "twins"); generated code checked with a small index and a stand-in reader, including the way without them.
- 2026-12-25 12:08 UTC: **Schedule (private, inside the free quota):** 00:00:08 UTC 12-26 commit, check and submission of ntl-bicl-m5q-tw30-cd (code sha d9be97b6: five readers, votes at 0.3, Roman Tamrazov's sibling step); 00:00:40 ntl-stack-a, ntl-stack-b, ntl-kimi-train, ntl-newreaders, ntl-twin-pmi. No test set shares the official punctuation (Gemini without dashes, Claude and GLM with dashes in 80%), so the rule-based late stages cannot be judged offline.
- 2026-12-25 12:46 UTC: **exp138 prepared (experiments/exp138_pmi_votes.py): the analysis of tonight's likelihood votes** (ntl-twin-pmi: how much better Qwen3-4B predicts a passage after a sibling's answer on its subject, and the reverse; hidden-state similarity), judged like exp134 on the 878 clean rows and on top of exp134's votes. Tested on the rehearsal's real output.
- 2026-12-25 12:46 UTC: **exp139 prepared (kaggle/bicluster/build_company.py -> ntl-company-rows, ntl-company, private; experiments/exp139_company.py): labelled topic twins as company for the published cluster readers, no training.** (a) `own2` / `own4`: every prompt group of the clean fresh rows (391 groups, 878 passages) gets two / four answers to its closest prompt (median closeness 0.42) by models the mix rules out for every member, so that the readers' "all authors differ" does no harm (a mate from the own prompt was worth +0.047, one from an unrelated prompt +0.010, exp114). (b) `hyp`: each of 417 open passages is read once per candidate author next to the *other* candidates' answers to one twin prompt; only for the true author are all authors of that cluster different (the true author is among the candidates in 0.89). 1.35M tokens for the Phi-4 reader, about 30 min of GPU, third in tonight's queue. It replaces exp122, whose mates came partly from the passages' own prompts (250 of the 623 prompts stand in the pool).
- 2026-12-25 12:46 UTC: **ntl-twins-index v2** COMPLETE: 438,257 passages, 58,243 prompts, held-out NLL 2.248 (trees) / 2.295 (with the linear part) against 2.254 / 2.303 for v1, texts stored for the references of the retrained reader. v3 adds the 2,699 official passages (a hidden prompt has a near twin among the 150 in about one case of forty); running.
- 2026-12-25 12:46 UTC: **TPU launcher:** a new version of the private code dataset was listed as ready with all files, but its archive (what a launcher downloads) stayed a 404; rehearsals 8 and 9 therefore ran the embedded copy and the previous version. `build_tpu_launch.py upload` now ends only when the archive is served and equals the local folder byte for byte (second upload: after 33 s), and later launchers fall back to the version before. ntl-tpu-a, already in the queue, cannot do that: the live dataset must be verified after every upload.
- 2026-12-25 12:46 UTC: GPU queue for 12-26 00:00:40 UTC: ntl-stack-a, ntl-stack-b, ntl-company, ntl-kimi-train, ntl-newreaders, ntl-twin-pmi (45,500 s at most of 75,600 s).
- 2026-12-25 14:19 UTC: **The recipe ntl-tpu-a will fetch is final and live** (ntl-tpu-code, build 12:18 UTC, uploaded 13:45 UTC, archive served and equal to the local folder): the 27B reader from run6a_closest with labelled twins in front of half of its clusters, exp136's passages, exp133c's weights, held-out official fold. Rehearsal 10 (this very bundle) and rehearsal 7 went through every stage, q38c exit 0.
- 2026-12-25 14:19 UTC: **exp134i (experiments/exp134i_family_loss.py, outputs/exp134/family.log): twin votes fitted inside the author's family.** The mix names the vendor in 97% of the cases, so the vote model only has to choose between siblings; exp134e's softmax ran over all 18 models. With the loss restricted to the true author's family (GLM, Kimi, Qwen together): held-out pool passages, loss inside the family 1.368 against 1.409 (chance 1.510; accuracy 0.391 against 0.378); official passages on the 0.771 team's out-of-fold predictions NLL -0.0059 (se 0.0021) at weight 0.4 against -0.0038; clean fresh rows a tie (-0.013 against -0.015, se 0.006). Used as: choice inside a family 2/3 family-fitted trees + 1/3 18-way trees, choice between vendors as before. Learning curve: every doubling of the training passages still gains 0.007 to 0.009.
- 2026-12-25 14:19 UTC: **exp134j (kaggle/bicluster/build_twins_model.py, twins_fit.py -> ntl-twins-model, CPU, private, running): the vote model in a kernel of its own** on the finished index v3 (440,000 passages, the official ones included), 192,000 training passages instead of 48,000, plus honest votes for all judged sets (their own source left out). Submission option `"twins": {"b": .., "which": "family"}`; without the kernel's output the index's own model votes, without the index the mix stays (all paths checked on generated notebooks). exp137 compares both kinds of votes on tonight's stack predictions.
- 2026-12-25 14:19 UTC: **exp140 (experiments/exp140_local_ridge.py, exp140b_judge.py, outputs/exp140): a ridge classifier per passage, fitted on the labelled answers to its closest prompts, is a much better vote alone and adds little to the mix.** Inside the family, pool passages: words + phrases 1.404 (60 prompts) against 1.449-1.460 for the best similarity votes; four views summed 1.398 / 1.375 / 1.344 with 60 / 120 / 240 prompts, accuracy 0.41. On top of the ensemble with exp134i's votes: official -0.0059 -> -0.0074, fresh -0.0132 -> -0.0150 (120 prompts). The ensemble already knows what word-count classifiers know. Kept as an extra for tonight's 18-class test, not in the submissions.
- 2026-12-25 14:19 UTC: **exp141 (tpu_cluster.py, tpu_run.py, bicl_reader.py `known`; tests/test_tpu_cluster.py 11 passed, sim/sim_tpu_cluster.py): labelled topic twins for the cluster readers.** Half of the training clusters get up to four answers to a near-twin prompt, mostly by siblings, whose text ends with a tag naming the author (" [author: ...]", ids stored in meta.json); they belong to the cluster like any answer but nothing is learned from their own reading. Trainer and T4 reader read such clusters alike (tiny Mistral and Phi-3 models). Second TPU session (`build_tpu_launch.py code b`): Mistral, Phi-4, Qwen3-32B, Qwen3-14B, 1.6 to 2.8 h each, in rehearsal (ntl-tpu-launch-dry11).
- 2026-12-25 14:19 UTC: **exp142 prepared (experiments/exp142_retrained.py):** the TPU's evaluation reads the same 4,721 stack passages in the same groups as tonight's ntl-stack-a / -b, so the retrained readers' place and weight in the mix are fitted (cross-validated by prompt) without GPU time.
- 2026-12-25 15:09 UTC: **The TPU trainer reads and trains Gemma-4 31B now (tpu_cluster.py, kind gemma4_text; tests under transformers 5: 19 passed).** Two layer shapes (local: 32 heads of 256, 16 key heads; global: 32 of 512, 4 key heads whose keys are the values too, positions in a quarter of the numbers), norms before and after both blocks, a factor on every layer's output, scaled embeddings; layers are stacked in runs that end where the shape changes or a depth is read. Against transformers on a tiny random model 0.0004 in log-probability; against a float64 reading the port is off by 0.0002, transformers in float32 by 0.0003, so the rest is rounding; breaking any of its special parts moves the result by 1.2 to 2.6. The simulated session (sim_tpu_cluster.py gemma4) trains, exports, and bicl_reader.py reads the export alike.
- 2026-12-25 15:09 UTC: **Second TPU session (b), private, to be queued when ntl-tpu-a has ended (tpu_next.py):** Mistral-24B 1.95 h, Gemma-4 31B 2.4 h, Qwen3-32B 2.5 h, Phi-4 1.4 h, each from its published checkpoint on the passages that are new to it, with labelled twins in half of the clusters. Rehearsal 12 (Mistral, Phi-4, Qwen3-32B, Qwen3-14B) is through stage 1 and the close stage of its first reader, rehearsal 13 has Gemma in it.
- 2026-12-25 15:09 UTC: **T4 side ready for both sessions:** bicl_reader.py reads open groups a second time beside their labelled answers (options shown_w, shown_only), chosen and tagged as in the training (equal to the trainer's own evaluation on a tiny model); build_bicl757.py `own` takes {"from": "<kernel>:<folder>", "twins": true, ...}; one cached look-up serves all readers (twins_refs.py; same answers as before but for ties in length). Checked on generated notebooks with the real worker and a tiny model.
- 2026-12-25 15:09 UTC: **exp143 prepared (kaggle/bicluster/build_embed.py -> ntl-embed-pool, experiments/exp143_embed_twins.py):** twins by meaning: Qwen3-Embedding-0.6B vectors (512 numbers) of all 440,956 index passages and the judged sets, about 30 min of GPU, fourth in tonight's queue; judged by exp140's per-passage classifiers, which need no fitting. The rehearsal on 300 passages: the nearest other passage is of the same prompt in 0.86.
- 2026-12-25 15:09 UTC: **No punctuation evidence is left** in the 0.771 team's out-of-fold predictions on official passages: of 1,052 passages with an em dash none is called Gemini, of 607 with curly quotes none Claude or GLM; 18 markers with class rates by prompt fold change NLL by -0.0007 at best.
- 2026-12-25 15:09 UTC: exp137 / exp131 can weight the stack passages by their official style (exp133b) when they fit the ensemble's weights; both ways are compared tonight.
- 2026-12-25 16:11 UTC: **exp134j result (ntl-twins-model COMPLETE, 2 h 30 m; experiments/exp134k_model_votes.py): fitted on 168,000 passages the votes are much stronger alone, and on the mix as far as the sets tell.** Held-out pool passages inside the family 1.318 (accuracy 0.417; the local model 1.368 / 0.391). Stack passages, votes alone, inside the family 0.399 against 0.353 (local, family-fitted) and 0.347 (the kind scheduled so far). On the mix: clean fresh rows NLL -0.026 (se 0.008), BA +0.015, against -0.015; official passages -0.0040 at weight 0.3 against -0.0036 (18-way) and -0.0059 (local family model). The fresh rows flatter: none of their prompts is in the full index (0 of 878), but other passages of the same author's generation route are. Sum over both sets at weight 0.4: -0.025 against -0.017 for the 18-way votes. Tonight's 18-class test decides about more.
- 2026-12-25 16:11 UTC: **The submission of 12-26 00:00 UTC is now ntl-bicl-m5q-tf40-cd** (code sha a677c830: as ntl-bicl-m5q-tw30-cd, but the votes of ntl-twins-model at 0.4; without that kernel's output the index's own votes, without the index none). ntl-bicl-m5q-tf40-cd-k2 (e75d9bf4) adds the second Kimi look and waits for ntl-kimi-train.
- 2026-12-25 16:11 UTC: **Rehearsal 13: Mistral exit 0 through all stages with labelled answers; Gemma stopped at the start** because the tiny stand-in's config, written by that image's transformers, lacks `global_head_dim` (the real config.json has it). The stand-in now writes the real file's keys; Gemma is rehearsed alone (ntl-tpu-launch-dry15). Rehearsal 14 ran an old bundle by mistake.
- 2026-12-25 16:11 UTC: exp144 prepared (experiments/exp144_stack_shapes.py): do the best ensemble weights follow the passage's length, its company or the mix's certainty? Cross-validated on tonight's stack predictions.
- 2026-12-25 16:34 UTC: **Session b is frozen and queues itself (kaggle/bicluster/tpu_next.py, running):** when ntl-tpu-a has run for 20 minutes its bundle goes into ntl-tpu-code (archive checked), when ntl-tpu-a has ended ntl-tpu-b is pushed, if the free TPU quota covers it (a and b take at most 62,000 of 72,000 s). Mistral-24B, Gemma-4 31B, Qwen3-32B, Phi-4; learning rates 5e-5 / 1.5e-4 (head) for about half a pass each, labelled twins in half of the clusters, the average with the published weights exported too. Rehearsals: Mistral and Phi-4 (12), Gemma alone (15) through every stage, exit 0. The three checkpoints on the way are written in half precision (15 -> 10 GB of output). Rehearsal 16 runs the frozen bundle once more.
- 2026-12-25 16:34 UTC: **exp145 prepared (kaggle/bicluster/build_q38_check.py -> ntl-q38-check, GPU, about 25 min):** the retrained 27B reader on two T4s in 4 bits against the TPU's own evaluation of 499 stack passages, with and without labelled answers; also the first timing of two batches at once. Everything around the model tested locally with a rehearsal's real evaluation file.
- 2026-12-25 16:34 UTC: The per-passage ridge classifiers (exp140) still add a little to the new votes: official -0.0040 -> -0.0059 / -0.0069 (240 prompts, weight 0.3 / 0.6), stack inside the family 0.399 -> 0.420 / 0.427, fresh unchanged. With 120 prompts about 30 min of CPU on a scoring machine: only worth it beside the GPU stages; decided on tonight's stack predictions.
- 2026-12-25 17:31 UTC: **exp147 (experiments/exp147_panel_loss.py, outputs/exp147): a passage should partly be compared only with the models that answered its prompt too.** Occasion: Aryan Awasthi's forum post 772520 (matched prompts +0.02 at the same number of passages). In our pool the median prompt has answers of 4 of the 18 models, 30% of the passages sit in prompts of one vendor, 8% in full panels, so a softmax over all 18 also learns which subjects belong to which model. Panel loss: the softmax runs over the models with an answer to the passage's prompt. Logistic regression on 53,000 pool passages in whole prompts, official accuracy without / with a share of 0.3 / 0.5 / 0.7: 0.4390 / 0.4482 / 0.4493 / 0.4556 and 0.4456 / 0.4516 (penalties 1 and 3, second draw), first draw 0.4301 -> 0.4334 and 0.4171 -> 0.4283 at 0.5; stack 0 to +0.010, exam +0.002 to +0.013; the panel loss alone loses the vendors. Price: per step it teaches less (the simulated 27B session, which has no such bias, reads its fresh rows at 0.48 instead of 0.72 with a share of 0.5). In the TPU trainer now at **0.3** (tpu_cluster.make_steps `panel`, tests/test_tpu_cluster.py); session a's bundle with it is in rehearsal (18) and goes live only if that passes, session b's has it too.
- 2026-12-25 17:31 UTC: **Kaggle's dataset versions break in about one of four uploads** (the archive is never served); build_tpu_launch.py upload goes up again after 200 s until the served archive equals the local folder. Forum, 12-25: Jacob Rudolph's team is at 0.823 (0.79 the day before; no method given), Aryan Awasthi's public 0.774 has four readers in under 5 h 30 m; new public set aryanawasthiteykik/ntl-answer-groups (5,214 prompts with 12 to 18 models each, drawn from the Open Pool): none of its 65,831 passages is new to our index (ntl-ds-peek4).
- 2026-12-25 17:31 UTC: Rehearsals 12 (Mistral, Phi-4, Qwen3-32B, Qwen3-14B) and 13 (Mistral, Qwen3-32B, Phi-4; Gemma see 15) COMPLETE: all five cluster readers have been through the whole session code with labelled answers, exit 0.
- 2026-12-25 17:43 UTC: **exp134l (experiments/exp134l_panel_votes.py, outputs/exp134/panel.log): the vote model does not want the panel loss.** Fitted only against the siblings that answered the training passage's prompt it reads official passages worse inside the family (0.355 against 0.373; stack 0.344 / 0.353), without its counts of who answered nearby prompts the same (0.375 / 0.357). The counts carry no harmful bias; the votes stay as they are.
- 2026-12-25 17:43 UTC: **exp147, the price of the panel loss at 0.3:** the simulated sessions learn nearly as fast as without it (27B stand-in, fresh rows after stage 1: 0.69 against 0.72, at a share of 0.5 only 0.48; cluster reader no slower).
- 2026-12-25 18:43 UTC: **Session a's recipe is live with the panel loss at 0.3** (ntl-tpu-code, build 17:15 UTC, uploaded 18:43 UTC, archive served and equal to the local folder; the only setting that differs from the recipe of 13:45 UTC). Rehearsal 18 ran this bundle through every stage, q38c exit 0. ntl-tpu-a still QUEUED (10 h 48 m).
- 2026-12-25 18:43 UTC: **exp146 (experiments/exp146_plan.py): reading plans.** For a list of (reader, reading, threshold) the tool gives cross-validated accuracy on the stack passages, with learned weights over exactly the readers that read a passage, and the time on two T4s for 4,000 passages from the measured speeds (Phi-4 881 tokens/s, Qwen3-14B 906, Mistral 499, Gemma 337, Qwen3-32B 248, the 27B reader about 380 with two batches at once). Labelled answers for every passage would take the 27B reader over two hours; for the groups still open below 0.6 about 40 minutes.
- 2026-12-25 18:58 UTC: **exp148 (tpu_run.py NEAR_OFFICIAL, `bank`): official passages are trained beside labelled answers too, in every stage.** Until now official clusters never had any, and the two last stages (official passages only) none at all, although the hidden passages are official in style and will be read beside them. Each of the 150 official prompts gets the ten pool prompts its passages find most often (the evaluation's own look-up table, similarity 0.15 or more; closer ones were purged from every pool); half of the official clusters show some, and in the official-only stages they are read, not learned from. The stages get more steps so that the number of passes over the official passages stays. Simulations of the 27B and of two cluster readers pass; the bundle for session a is in rehearsal (20).
- 2026-12-25 18:58 UTC: **No bug behind the toy's poor reading beside labelled answers:** in the simulated 27B session accuracy falls with the number of passages ahead in the sequence (0.78, 0.54, 0.42, 0.28 ...), the same with and without labelled ones among them; the four-layer stand-in cannot keep later passages apart. The real sessions report the reading alone, in the group and beside labelled answers separately.
- 2026-12-25 19:18 UTC: **exp149 prepared: the late stages measured on all 18 classes** (kaggle/bicluster/build_stack_late.py -> ntl-stack-late, ntl-stack-glm, private; experiments/exp149_late_stages.py). Everything after the base mix was tuned by the public line on a base of about 0.70-0.75 and never measured on the present one; on 12 classes the GPT tag reader broke more answers than it fixed (exp097). The submission notebook runs on the 4,721 stack passages with the members' terms of ntl-stack-a / -b and the saved votes in place of the readers, so only the late stages cost GPU time: about 20 minutes without GLM and Kimi, about three hours with them. The answer file is scored after every cell; base, refined and post-GLM scores, the GLM member's 18 classes, Kimi's reply, the tag reader's probabilities and the ATLAS votes are kept, and the script replays each stage's weight with prompt bootstraps (noise: 0.002 to 0.004 for a stage that changes 100 to 400 answers). Checked here: the patched infer.py gives the independently computed mix on every passage, the new cells run against a pretended input tree, the replay finds planted effects.
- 2026-12-25 19:18 UTC: **The weight fits (exp131, 137, 142, 144, 146) now leave out `deb` and `bicl_olmo`**, which the submissions no longer read: stack_mix.apply skips a part with a missing term, so learned weights fitted with them would silently have fallen back to the hand-set mix. STACK_ALL=1 keeps them, to measure what they would add.
- 2026-12-25 19:18 UTC: **GPU queue rewritten** (gpu_queue.py reads kaggle/bicluster/gpu_queue.txt, which may be edited while it runs; runs can wait for others; a `pause` line leaves the sessions to a submission's commit). Order for 12-26 00:00:40 UTC: ntl-stack-a, ntl-stack-b, ntl-stack-late, ntl-company, ntl-embed-pool, ntl-kimi-train, ntl-stack-glm, ntl-newreaders, ntl-twin-pmi: at most 65,000 of the week's 75,600 free seconds.
- 2026-12-25 19:18 UTC: exp140's per-passage ridge classifiers are an option of the vote worker (twins_ridge.py, twins_worker.py --ridge), equal to the experiment's numbers on 300 official passages; used only if the stack passages support them.
- 2026-12-25 20:19 UTC: **exp148 is live for session a** (ntl-tpu-code, build 18:52 UTC, uploaded 19:36 UTC, archive equal to the local folder; rehearsal 20 ran it through every stage, q38c exit 0): panel loss 0.3 and official passages beside labelled answers. ntl-tpu-a still QUEUED (12 h 30 m).
- 2026-12-25 20:19 UTC: **exp150 (experiments/ngram_model.py, exp150_ngram_data.py, exp150_ngram_fit.py, exp150b, exp150c): an n-gram model on the whole pool, 45 s a fit on the Mac.** Hashed character 2-5-grams, words 1-2, "shapes" 1-5 (function words, endings, marks, line breaks); logistic regression by lock-free parallel Adagrad (numba). **The amount of passages is the lever:** official passages (none in the training) 0.485 / 0.500 / **0.550-0.561** with 20 / 30 / 100% of the pool's prompts, stack 0.365 / 0.369 / 0.422, exam 0.347 / 0.366 / 0.396. The same model on 54,000 passages gave 0.45 in exp133 and exp147. Official passages of the other prompt folds in the training add 0.003 (weight 3 or 10). A loss inside the vendor, sentence-rhythm marks and 3-4-word phrases add nothing, larger hash tables 0.002. Fresh rows without any passage of kirderf's in the training, inside their 12 classes: 0.690 against the public svc4's 0.647. In the mix there: in place of the public core (svc4, tfidf, distort) at 0.4 BA +0.002 to +0.003 (se 0.004), NLL -0.0086 (plain) / -0.0029 (style weights). The stack passages decide tonight (exp150c takes the stack folders).
- 2026-12-25 20:19 UTC: **exp151 (experiments/exp151_style_budget.py): style-weighted draws still pay at the sessions' budgets.** The trainer's own sampling replayed with the n-gram model, two seeds, official accuracy / NLL for style power 0 / 0.35 / 0.7 / 1: 60,000 passages 0.460 / 0.469 / 0.475 / 0.473 (1.624 / 1.600 / 1.599 / 1.603), 150,000: 0.502 / 0.517 / 0.517 / 0.516 (1.447 / 1.416 / 1.414 / 1.416), 300,000: 0.526 / 0.539 / 0.546 / 0.544 (1.335 / 1.308 / 1.309 / 1.315). The other sets lose a little (stack NLL +0.01 to +0.03). Only when every passage is read does the gain vanish. The recipe's 0.7 stays.
- 2026-12-25 20:35 UTC: **exp152 (experiments/exp152_label_noise.py): the pool's labels are good enough, nothing is removed.** The n-gram model cross-fitted over the pool by prompt: 0.546 right, vendor 0.822; the label's vendor gets less than 0.5% probability on 201 of 465,048 passages, less than 10% on 3.0% (Kimi-K3 and Qwen3.8-max nearly everywhere: hard classes, not wrong labels). Fits without them, official accuracy / NLL: all 0.552 / 1.271 (again: 0.551 / 1.272), without the 0.5% cut 0.556 / 1.266, 2% 0.551 / 1.267, 10% 0.547 / 1.279, 30% 0.542 / 1.347; with style weights the same picture. Two equal fits differ by 0.001.
- 2026-12-25 20:35 UTC: **Session b's line-up becomes `fast`: Phi-4 and Qwen3-14B, half a session each** (build_tpu_launch.py; Mistral only if both fail). On the fresh rows the published readers are equally good whatever their base (inside the 12 classes 0.789 / 0.784 for the two 14B ones, 0.792 / 0.808 for Mistral-24B and Qwen3-32B), the 14B ones read two to four times as many tokens per second on the T4s and train twice as fast, and exp150 shows what the share of the pool that is seen is worth. Bundle built 20:34 UTC with session a's driver, in rehearsal (21).
- 2026-12-25 21:21 UTC: **exp150e (experiments/exp150e_ngram_official.py): the own n-gram model is the best addition in days, on official text.** On top of the 0.771 team's out-of-fold predictions for the official passages (0.810 over four test-like regimes), with the n-gram model out of fold by prompt as well: at weight 0.2 / 0.3 **BA +0.0043 / +0.0043, positive in all four regimes, NLL -0.0165 / -0.0182 (se 0.002 / 0.003)**; the twin votes there -0.004. Inside the vendors +0.0035 BA, between them +0.001. Jointly with the votes the best is votes 0.1-0.2 + own 0.3 (these passages have no close twins, so the votes are understated). Fresh rows whose prompt is not in the pool (878), own model at 0.4 in place of the public core and votes at 0.3 / 0.4: BA +0.0051 / +0.0068, NLL -0.0131 / -0.0143 (votes alone +0.0022 / +0.0052, -0.0086 / -0.0101).
- 2026-12-25 21:21 UTC: **exp150d and the submission option `ngram`** (build_bicl757.py, ngram_own.py, private dataset ntl-ngram-own, 157 MB): fitted on 465,048 pool passages (style power 0.35) and the 2,699 official ones (weight 3), mean of three runs, 4.5 million columns as float16, 99% of the full fit's decisions. On the scoring image 4,000 passages take 28 s and 1.1 GiB, numbers equal to the Mac's to 1e-6. A missing or broken model leaves exactly the mix without the step (checked on the generated notebook).
- 2026-12-25 21:21 UTC: **Tonight's two submissions (private, 00:01 UTC): ntl-bicl-m5q-tf40-cd (code sha a677c830) and ntl-bicl-m5q-tf30-ng (fa3ae65d):** the same with the votes at 0.3 and the own n-gram model at 0.4 in place of svc4, tfidf and distort. The GPU queue leaves one session free until both are committed.
- 2026-12-25 21:21 UTC: Two runs of the n-gram fit filled the Mac's memory (np.bincount copies a billion indices to 64 bit: 32 GB of swap, 0.4 GB of disk left); fixed with compiled loops, every n-gram script now stops itself above 17 GB.
- 2026-12-25 22:05 UTC: **exp150f / exp150g (experiments/exp150f_ngram_search.py, exp150g_ngram_leak.py): settings, and a check for leaks.** Every variant fitted on the pool alone and judged at its own best weight on top of the official out-of-fold mix. Base (tonight's settings) NLL -0.0281 / -0.0276 (two seeds), BA +0.005; words x1.5: -0.0298, stack 0.434 instead of 0.423, exam 0.406; words x2 and characters x1.5: -0.0283; a view of sentence openings and rhythm at x0.25 / x0.5: -0.0295 / -0.0293 (official alone 0.561, exam 0.412); 1-3-word phrases, more passes, other penalties: no change. The linear model is at its ceiling; next build: words x1.5, openings x0.25. **No leak:** without the extra passages flagged as close to official topics -0.0276, without every pool prompt that an official passage finds at 0.35 / 0.25 / 0.20 or closer -0.0269 / -0.0260 / -0.0260 (BA +0.0044 / +0.0041 / +0.0037), without as many prompts at random -0.0281 / +0.0040. The per-passage ridge classifiers (exp140) add nothing beside it (-0.002) and are dropped.
- 2026-12-25 22:05 UTC: Rehearsal 21 (session `fast`): phi4 exit 0, q14 exit 0. The bundle (built 20:34 UTC) is in place for ntl-tpu-b; tpu_next.py uploads it 20 minutes after ntl-tpu-a starts and pushes ntl-tpu-b when that has ended.
- 2026-12-25 22:20 UTC: **exp153 prepared: ModernBERT-large on the whole pool** (kaggle/bicluster/enc_pool.py, build_enc_pool.py -> ntl-mbert-pool, private; data set ntl-pool-own, private: the 464,856 pool passages of exp150 without those flagged as close to official topics). Reason: with the same 120,000 passages ModernBERT-large read unseen official prompts at 0.579 where the n-gram SVC got 0.465 (exp015), the n-gram model has gained about 0.06 from the four times larger pool since, and nobody has given the encoder that pool; its inference costs a minute, every further reader 10 to 50. Two T4s, packed batches of 4,096 tokens each (November: batch 8 at 24 passages/s), class balance, style power 0.35, panel loss 0.3, moving average, three hours; then three epochs on the official passages, out of fold and in full. Rehearsal on CPU with a two-layer stand-in: both stages, folds, saving; the reloaded model gives the same answers.
- 2026-12-25 22:20 UTC: GPU order for 12-26: ntl-stack-a, (two commits), ntl-stack-b, ntl-stack-late, ntl-mbert-pool, ntl-stack-glm, ntl-embed-pool, ntl-kimi-train, ntl-company, ntl-newreaders, ntl-twin-pmi; the last ones only if the free quota covers them.
- 2026-12-25 22:36 UTC: **The learned mix can hold the n-gram model and the votes as members** (exp131 --lp ngram=... --votes ...; build_bicl757.py `stack` with `ngram` and twins `inside`), instead of three additions with hand-set weights; the file carries the parts without them behind, so a missing member falls back (generated notebook checked against an independent computation, 1e-9). On kirderf's fresh rows (1,460, 12 classes, too few to fit so many weights) learned weights are no better than hand-set ones: n-gram model and votes simply added -0.019 NLL / +0.003 BA, one learned weight per member -0.027 / +0.006, weights per vendor -0.018 / +0.005; on the 878 whose prompt the pool lacks -0.009 / -0.004 / +0.001 NLL. The stack passages (4,721, 18 classes) decide tonight: kaggle/bicluster/stack_night.sh fetches ntl-stack-a / -b and runs every analysis.
- 2026-12-25 22:36 UTC: Switches for the late stages (`late`: residual, odds, atlas, cross, gate, glm; config CLM_W, USE_KIMI, USE_ATLAS) and for an own encoder (`encoder`: exp153's model beside the n-gram model, checked with the rehearsal's small model) are ready.
- 2026-12-25 22:36 UTC: Board, 22:25 UTC: best public notebooks 0.775-0.776 (lightningv08's 0.776: four readers with equal 14B weights, groups of six, the assignment step); 908 teams at 0.770 or more, 109 at 0.780 or more; ours 0.773, rank 568. No new public passages today (Answer Groups by aryanawasthiteykik is a selection from the pool: 0 of its passages are new).
- 2026-12-25 22:57 UTC: **exp150, version 2 of the n-gram model** (words x1.5, sentence openings x0.25; NGRAM_V2=1; private data set ntl-ngram-own2, the builder's default from now on, tonight's notebook keeps version 1): official passages in the mix NLL -0.0303 / BA +0.0043 against -0.0286 / +0.0033, stack alone 0.428 (0.422), exam 0.410 (0.405), fresh 0.630 (0.609). Tonight's joint fits use its out-of-fold predictions.
- 2026-12-25 22:57 UTC: exp155 (experiments/exp155_official_fold.py) is ready for session a: the retrained 27B reader on its 540 held-out official passages, alone and on top of the official out-of-fold mix, checkpoint by checkpoint.
- 2026-12-25 23:36 UTC: **exp156 (experiments/exp156_cnn.py, exp156b_together.py): a convolutional network from scratch adds nothing beside the n-gram model.** Deep pyramid network, 23.8 million parameters, words with shape and character hashes, six passes over the whole pool on the Mac's GPU (1,300 passages/s, 36 min). Official passages 0.496 / 0.538 / **0.548** / 0.546 / 0.522 / 0.515 after passes 1 to 6 (training accuracy 0.28 -> 0.73: it memorises from the fourth pass on), in the official mix at best NLL -0.023. Cross-validated by prompt on top of the official out-of-fold mix: n-gram model -0.0302, network (last pass) -0.0178, both -0.0309, both and votes -0.0310. Dropped. exp156b compares any own members this way.

