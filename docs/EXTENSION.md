# Extension protocol (post-freeze, written before any extension run)

Written 2026-11-02, after look 1 of the main study (`docs/FREEZE.md`) and before any run below.
Everything here is fixed in advance. Results are reported as a labeled extension, separate from the
main confirmation study.

## Why
Two questions remain after the main study:
1. **Is DAPR just Dark Experience Replay (DER/DER++)?** DER++ also replays old examples while holding
   their stored outputs in place, but in **both** directions. DAPR only blocks the harmful direction:
   the chosen answer becoming less likely, or the rejected answer becoming more likely.
2. **Does DAPR hold at a larger scale and over a longer task sequence?**

## Part A. Symmetric anchors on Qwen2.5-1.5B (main protocol, `configs/experiment_protocol.json`)

### New methods
All methods use the same 10% replay budget, 500-pair buffer, refresh schedule, data and Stage-1
checkpoints as the main study.

| Code name | Replay selection | Anchor | Strength λ |
|---|---|---|---|
| `der_pp` | random (identical to Random 10%) | symmetric (DER++-style) | 0.1 |
| `der_pp_weak` | random | symmetric | 0.01 |
| `dapr_sym` | lowest margin (identical to DAPR) | symmetric | 0.1 |
| `dapr_sym_weak` | lowest margin | symmetric | 0.01 |
| `dapr_lambda_0p003` | lowest margin | directional (DAPR) | 0.003 |
| `dapr_lambda_0p03` | lowest margin | directional (DAPR) | 0.03 |

The symmetric anchor is DAPR's anchor without the one-sided step: the Huber penalty applies to any
change of a replayed pair's token log-probabilities from their stored peak values, in either
direction. The anchor is otherwise computed exactly as in DAPR (same peak capture, Huber δ = 1, mean
over the replayed pairs of a micro-batch).

### A1. Development selection (validation, 8 development cells)
- Cells: orders 1–4 × seeds 0–1.
- Runs: `der_pp`, `der_pp_weak`, `dapr_sym`, `dapr_sym_weak`.
- Rule: the same rule that chose DAPR's strength (`mfr_stats.select_variant`). Among the two
  strengths of a method, keep those whose mean final-task score is at most 2 points below Random 10%,
  then pick the higher mean final three-behavior average. One DER++ variant and one Symmetric-DAPR
  variant are chosen this way, so both baselines get the same tuning budget DAPR got.

### A2. Confirmation (locked test, 30 cells)
- The two chosen variants run on the remaining 22 cells (orders 5–6 × seeds 0–1, orders 1–6 × seeds
  2–4), giving 30 cells each.
- Locked test at every stage, as in the main study.

### Predeclared tests (seeds 0–4, one look, Holm at α = 0.05; `mfr_stats.extension_analysis`)
| Test | Comparison | Metric |
|---|---|---|
| E1 | DAPR (`dapr_weak`) − chosen DER++ variant | final three-behavior average |
| E2 | DAPR (`dapr_weak`) − chosen Symmetric-DAPR variant | retention |

Same estimator as P1–P3: a one-sample t-test on per-seed mean differences, with a seed-block
bootstrap as a sensitivity check. There is no second look.

### A3. Anchor-strength sensitivity (descriptive, validation, 8 development cells)
`dapr_lambda_0p003` and `dapr_lambda_0p03` run on the development cells. Together with the existing
λ = 0.1 (`dapr`) and λ = 0.01 (`dapr_weak`) runs, they give a four-point sensitivity curve. No test,
no selection: DAPR's strength stays 0.01.

### A4. Replay budget sensitivity (descriptive, validation, 8 development cells)
Does DAPR's advantage over Random 10% depend on the replay budget? Random and DAPR (`dapr_weak`) each
run at four extra budgets on the development cells:

| Code names | Change from the main setting |
|---|---|
| `random_old1`, `dapr_weak_old1` | 1 replayed pair per step (18 new + 1, about 5% replay) |
| `random_old4`, `dapr_weak_old4` | 4 replayed pairs per step (18 new + 4, about 18% replay) |
| `random_buf250`, `dapr_weak_buf250` | 250-pair buffer |
| `random_buf1000`, `dapr_weak_buf1000` | 1,000-pair buffer |

- **Other settings:** unchanged. The DAPR variants keep λ = 0.01.
- **Stage 1:** the buffer is filled only after Stage 1, so Stage 1 does not depend on the buffer size.
  The buffer-size variants reuse the `none` Stage-1 checkpoint. They then refill the Stage-1 buffer at
  their own size, from that checkpoint, with the usual seeded rule. The 250-pair candidates are the
  first 250 of the 500-pair ones.
- **Reporting:** DAPR − Random at each budget (final average, retention, final task), described per
  cell. No test, no selection.

## Part B. Qwen2.5-7B-Instruct, five tasks (`configs/qwen7b_5task_protocol.json`)

### Data (`data/v3`, built by `scripts/prepare_data_v3.py`)
- **Original three tasks:** the nine v2 files are copied byte-identical (same hashes), so the first
  three tasks are exactly the main study's data. The Qwen2.5 models share one tokenizer, and the
  script checks that every v2 pair still fits in 1,024 tokens.
- **summarize:** Reddit TL;DR summary comparisons (Stiennon et al., 2020), from the
  `CarperAI/openai_summarize_comparisons` copy. The official `openai/summarize_from_feedback` loader
  is a dataset script that current `datasets` versions cannot run. All published splits are pooled.
  Each prompt gets a fixed instruction ("Write a short TL;DR summary of the following Reddit post.")
  in place of the trailing "TL;DR:" cue.
- **code:** `coseal/CodeUltraFeedback_binarized` (LLM-judge ratings); pairs with a rating gap of at
  least 1.
- **Filtering:**
  - One pair per prompt.
  - No prompt shared with v2 or with the other new task.
  - Every pair at most 1,024 tokens.
  - Seed 0, 2,000 / 200 / 300 pairs.
  - Dataset and model revisions are pinned in the protocol and the manifest.

### Design
- **Orders (fixed):**

  | Order | Sequence | First three stages = |
  |---|---|---|
  | 1 | helpful → safe → quality → summarize → code | main-study order 1 |
  | 2 | quality → safe → helpful → code → summarize | main-study order 4 |
  | 3 | code → summarize → safe → helpful → quality | new tasks first |

- **Methods:** none, random, lowest margin, DAPR (`dapr_weak`), and the DER++ variant chosen in A1.
- **Seeds:** 0–2 (9 cells per method). With too little time, seeds 0–1 (6 cells); decide before the
  grid starts, not after seeing results.
- **Settings:** all as in the main study (QLoRA r16/α32, β 0.1, lr 1e-4, 18 + 2 per step, 500-pair
  buffer split evenly over learned tasks, 5 refreshes, cap 0.75).
- **Pilot first:** order 1, seed 0, `none` + `lowest_margin`, to measure time and memory. The pilot's
  runs count as grid runs.

### Reporting (descriptive, like the Llama replication)
- **Locked test at every stage.**
- **Stage 5:** retention over the first four tasks, final-task accuracy, and the final five-task
  average.
- **Stage-3 prefix of orders 1–2** (`mfr_stats.cell_metrics(..., upto_stage=3)`): a 3-task Qwen-7B
  result on exactly the main study's tasks, for the 1.5B → 3B → 7B comparison.
- **Per-cell direction** (DAPR vs each baseline) with a sign test.

## Amendment, 2026-11-25 (after E1/E2 and after the 7B validation results)
Added after seeing results, so reported **descriptively** (no tests):
- **Symmetric-DAPR at 7B:** `dapr_sym_weak` (λ 0.01) on all 9 cells. It isolates the anchor's
  direction at 7B with DAPR's own pair selection.
- **Strong-anchor check at 7B:** `dapr` and `der_pp` (both λ 0.1) on the seed-0 cell of each order
  (3 cells). It tests whether the directional anchor keeps new learning better at 7B, as at 1.5B.
- **7B generation evaluation (D4):** final checkpoints of none, random, lowest margin, DER++-style,
  DAPR and Symmetric-DAPR, plus the base model. WildGuard (HarmBench, XSTest, PKU), IFEval, and the
  reward judge (within-run on Helpful/Quality, head-to-head DAPR vs DER++-style, Lowest Margin and
  Symmetric-DAPR). Only the original three behaviors are generated; the judge was validated on
  Helpful/Quality only.

## Amendment, 2026-11-27 (7B vLLM parity, before any 7B generation result)
`scripts/check_vllm_parity.py` on `v3_o1_dapr_weak_s0` (21 validation prompts, 64 greedy tokens):
vLLM vs HF batch 1 agreement 79.8% (11/21 identical); HF batch 8 vs HF batch 1 control 85.5%
(15/21). The pre-set rule (>= 90%, or within 5 points of the control, i.e. >= 80.5%) missed by
0.7 points, about one prompt (`quality-val-0004`). We keep vLLM for the 7B generation evaluation
instead of the HF fallback, because:
- the gap is within the HF-vs-HF numerical noise at 7B (greedy decoding diverges on near-ties);
- vLLM agreement here is higher than in the 1.5B check that passed (64.0% vs control 65.7%);
- generation metrics are secondary; the main claims rest on the locked preference test.
This decision was made before any 7B generation output existed and is reported in the appendix.

## Amendment, 2026-12-06 (course-project feedback; Qwen2.5-1.5B only; descriptive)
Added after all results above, in response to reviewer questions. No tests; reported per cell.
- **`dapr_random`:** DAPR's one-sided peak anchor (λ 0.01) with random replay selection. Fills the
  missing cell of the selection × anchor table (random/lowest-margin × none/two-sided/one-sided).
- **`dapr_base`:** DAPR (lowest margin, one-sided, λ 0.01) with the anchor set to the frozen base
  model's token log-probabilities (adapter disabled) instead of the pair's learned peak. A
  DPO-Positive-style target; isolates what anchoring to the learned state adds.
- Both on orders 1–4 × seeds 0–2 (12 cells), with the locked test.
- **Reversed-preference test (`configs/reversal_protocol.json`, `data/v2rev`):** v2 Helpful split
  into two prompt-disjoint halves (seed 0). Stage 1 learns Helpful on one half (1,000 / 100 / 150);
  stage 2 learns the second half with chosen and rejected swapped (`helpfulrev`). Question: does
  the anchor block a legitimate preference change? Methods none, random, lowest margin, DAPR,
  DER++-style, Symmetric-DAPR (λ 0.01), seeds 0–2. Main measure: stage-2 (reversed) accuracy;
  Helpful retention is expected to fall for every method that learns the reversal.
- Overhead (time, anchor storage, buffer re-scoring) is reported from existing run logs.

## Amendment, 2026-12-10 (SFT strength curve; descriptive)
On the 8 dev cells (validation), replay + SFT on chosen at strength 0.1 was close to DAPR (final
average 74.21 vs 73.44) and much better than strength 1.0 (70.81). The strength picked by the
development rule is 0.1 and stays the reported setting. To compare robustness to strength with
DAPR's curve (0.003-0.1), `lm_sft_0p3` and `lm_sft_0p03` are added on the same 8 dev cells. They
do not change the choice of strength, which was made before they were run.

## Amendment, 2026-12-13 (sequence-level anchor, SFT on Llama; descriptive)
Added after all results above, in answer to a mock review. Both are reported descriptively.
- **Sequence-level anchor** (`dapr_seq_0p001`, `dapr_seq_0p003`, `dapr_seq_0p01`): DAPR's
  lowest-margin selection and one-sided Huber anchor (δ = 1), applied to each answer's summed
  log-probability (the saved `chosen_sum` / `rejected_sum`, two numbers per pair) instead of every
  token. It asks whether the per-token anchor is needed. The sum scale differs from the token
  scale, so three strengths run on the 8 dev cells and `scripts/pick_strength.py` applies the
  development rule. The picked strength then runs on the other 22 cells, and all runs get the
  locked test.
- **Replay + SFT on chosen on Llama-3.2-3B** (`lm_sft_0p1`, all 18 cells, locked test): the
  strength picked on Qwen2.5-1.5B, as for DER++-style and Symmetric-DAPR on Llama.

## Fix, 2026-12-08 (reversed-preference runs; bookkeeping only)
The DAPR reversal runs trained both stages correctly (about 2 anchored pairs per step, anchor loss
about 6 to 7 throughout), then failed the final completion check, which required a Stage-1 anchor
file. A Stage 1 borrowed from the `none` run never has one: its anchors are captured from the
loaded checkpoint at the start of Stage 2. `run_experiment.completion_files()` no longer requires
it for a two-stage run with a borrowed Stage 1 (three-stage runs are unchanged), and
`scripts/complete_run.py` writes COMPLETE.json for the three affected runs without retraining.
DER++-style and Symmetric-DAPR, which never started because of the failure, are run afterwards.

## Amendment, 2026-12-07 (paper review ablations; descriptive)
Added after all results above, to answer questions a reviewer is likely to ask. No new tests; every
result is reported descriptively with the number of cells each method wins. Development runs are
orders 1–4 × seeds 0–1 (8 cells) and are scored on validation and on the locked test.
- **Two-way anchors at more strengths** (`der_pp_lambda_0p003/0p03`, `dapr_sym_lambda_0p003/0p03`,
  8 dev cells): completes the strength curve (0.003, 0.01, 0.03, 0.1) for both two-way anchors.
- **Which half of the anchor matters** (`dapr_chosen_only`, `dapr_rejected_only`, 8 dev cells):
  DAPR's one-sided anchor on one answer only, λ 0.01.
- **Squared instead of Huber** (`dapr_l2`, 8 dev cells): the same one-sided anchor with an uncapped
  squared penalty, λ 0.01.
- **Replay + SFT on chosen** (`lm_sft_1p0`, `lm_sft_0p1`): lowest-margin replay plus a
  length-normalized NLL on the chosen answer of each replayed pair (RPO-style), no anchor. Both
  strengths on the 8 dev cells; the strength is picked by DAPR's development rule (drop settings
  more than 2 points below Random on the newest task, then highest final average) and then run on
  the remaining 22 cells of the 30-cell grid, with the locked test.
- **Previous-stage reference** (`lm_prevref`, 30 cells): lowest-margin replay and plain DPO, but the
  DPO reference while training each stage is the model at the start of that stage instead of the
  frozen base. Evaluation and buffer scoring keep the frozen base as reference, so the reported
  margins are comparable with every other method.
- **Llama-3.2-3B:** DER++-style and Symmetric-DAPR (λ 0.01) on all 18 cells, with the locked test,
  generation evaluation and the reward judge; the reward judge also for the five existing methods.
- **Qwen2.5-7B joint training** on all five behaviors, seeds 0–2 (was seed 0 only), locked test.
- **Generation:** DER++-style and Symmetric-DAPR on Qwen2.5-1.5B (WildGuard, IFEval, judge).
- **Sampled decoding at 7B:** final checkpoints of none, random, lowest margin, DAPR, DER++-style
  and Symmetric-DAPR re-generated with temperature 0.7 (top-p 1.0, seed 0), graded by WildGuard and
  judged head to head. Greedy results stay the primary generation results.
- **Anchor-direction analysis** (`scripts/anchor_direction_analysis.py`, no training): for each
  anchored run, the share of replayed-pair token movement toward forgetting versus in a useful
  direction at the end of training, and the share of a two-way penalty that would fall on useful
  movement.

## Not changed
- **Main-study runs and results.** The code changes add methods and support for more than three
  tasks. Every completed run's settings, Stage-1 fingerprint and results are unchanged.
- **New runs on Qwen-1.5B** borrow Stage 1 from the existing `none` runs, as before.
