# CARC runbook: from today to the paper tables

Run the steps in order. **WAIT** means: let the previous block's jobs finish (`squeue -u $USER`).
GPU-h are L40S estimates. Training numbers come from measured runtimes; evaluation numbers are
rougher, so check the first job of each kind with `sacct -j JOBID --format=JobName,Elapsed,State`.

Total: about **290 GPU-h** (about 370 if step 9 runs).

## 0. Every login

```bash
cd /project2/xiangren_1987/grp26-mfr-dpo
module purge
module load conda
eval "$(conda shell.bash hook)"
conda activate /project2/xiangren_1987/grp26-mfr-dpo/.conda/envs/mfr-dpo
export MFR_OUTPUT_DIR=/project2/xiangren_1987/grp26-mfr-dpo/artifacts
export LLAMA_OUT=/project2/xiangren_1987/grp26-mfr-dpo/artifacts_llama32_3b
export ACCT=xiangren_1987

# helpers (from step 4 on). LoRA-EWC is not in the grid: docs/EWC_DECISION.md
QWEN_METHODS="random random_high mfr lowest_margin mir_dpo cpmr dapr_weak"
R=$MFR_OUTPUT_DIR/runs
LR=$LLAMA_OUT/runs
E="python scripts/submit_eval_carc.py"
OUT="--output-dir $MFR_OUTPUT_DIR --account $ACCT"
LP="--protocol configs/second_model_protocol.json"
LOUT="--output-dir $LLAMA_OUT --account $ACCT"
submit_none() {
  python scripts/submit_carc.py group --output-dir "$MFR_OUTPUT_DIR" --account $ACCT \
    --gpu l40s --time 02:00:00 --order "$1" --seed "$2" --methods none
}
locked() { $E locked-test $OUT --run-dir "$1" --confirm-final-evaluation; }
```

Run globs use `v2_o[1-6]_<method>_s<seeds>`, never `v2_o*`: `*` would also match
`balanced_mfr` when you ask for `mfr`.

## 1. Wait for the running jobs (0 GPU-h)

EWC, At-Risk MFR and Balanced MFR must finish before you switch branches (the code hash changes).

```bash
squeue -u $USER
```

## 2. Switch to the new code and check it (CPU)

```bash
git fetch origin
git checkout complete
python -m pytest -q
```

## 2b. vLLM environment, once (CPU, login node, ~20 min)

vLLM 0.30 needs an NVIDIA driver >= 580 (CUDA 13). Check a GPU node first:

```bash
srun --account=$ACCT --partition=gpu --ntasks=1 --gpus-per-task=l40s:1 --time=00:05:00 \
  nvidia-smi --query-gpu=name,driver_version --format=csv
```

```bash
conda create -y -p /project2/xiangren_1987/grp26-mfr-dpo/.conda/envs/mfr-eval python=3.12
conda activate /project2/xiangren_1987/grp26-mfr-dpo/.conda/envs/mfr-eval
pip install -r requirements-vllm.txt
conda activate /project2/xiangren_1987/grp26-mfr-dpo/.conda/envs/mfr-dpo
```

If the driver is older than 580, tell me before installing; we pin an older vLLM instead.

## 2c. Smoke test on one finished run (1 job, ~0.5 GPU-h)

Builds the vLLM base, checks HF-vs-vLLM parity, and runs a few prompts through generation,
WildGuard, the reward judge and IFEval. It writes only to smoke folders.

```bash
sbatch --account=$ACCT scripts/carc_vllm_smoke.sh $R/v2_o1_dapr_weak_s0 $MFR_OUTPUT_DIR
# WAIT, then:
tail -40 vllm_smoke_*.out
```

It must end with `SMOKE TEST PASSED`, and step 2 of its log must say `PARITY PASSED`. Send me
the log either way.

## 2d. Balanced MFR and At-Risk MFR on the 8 development cells (8 jobs, ~8 GPU-h)

Development ablations (docs/BALANCED_MFR.md, docs/AT_RISK_MFR.md). They borrow Stage 1 from the
existing `none` runs. Can run alongside 2c.

```bash
for order in 1 2 3 4; do for seed in 0 1; do
  python scripts/submit_carc.py group --output-dir "$MFR_OUTPUT_DIR" --account $ACCT \
    --gpu l40s --time 03:00:00 --order $order --seed $seed --methods mfr_balanced,mfr_at_risk
done; done
```

When they finish, look at 07a (ranking, uncertainty) and the last section of 07b (slot allocation and
failure-tier share). They qualify for the confirmation grid under the FREEZE.md rule; if so, add them
to `METHODS_B` in step 5.

## 3. Freeze (0 GPU-h)

After the Balanced/At-Risk jobs (2d) finish, decide in 07a whether either joins the grid (FREEZE.md
rule). LoRA-EWC is not in the grid (docs/EWC_DECISION.md). On your laptop, fill
`docs/FREEZE.md`, commit, `git tag freeze-v1`, then `git push origin complete --tags`. On CARC:

```bash
git pull --tags
git describe --tags        # must show freeze-v1
```

If At-Risk or Balanced MFR qualify, append them to `METHODS_B` in step 5 (`--time 04:00:00` still fits).

## 4. Qwen `none` for the 22 new cells (22 jobs, ~8 GPU-h)

```bash
for order in 5 6; do for seed in 0 1; do submit_none $order $seed; done; done
for order in 1 2 3 4 5 6; do for seed in 2 3 4; do submit_none $order $seed; done; done
```

## 5. Qwen, all other methods (44 jobs, ~83 GPU-h; WAIT for step 4)

```bash
METHODS_A=random,random_high,mfr,lowest_margin
METHODS_B=mir_dpo,cpmr,dapr_weak
submit_methods() {
  for methods in $METHODS_A $METHODS_B; do
    python scripts/submit_carc.py group --output-dir "$MFR_OUTPUT_DIR" --account $ACCT \
      --gpu l40s --time 04:00:00 --order "$1" --seed "$2" --methods "$methods"
  done
}
for order in 5 6; do for seed in 0 1; do submit_methods $order $seed; done; done
for order in 1 2 3 4 5 6; do for seed in 2 3 4; do submit_methods $order $seed; done; done
```

## 6. Llama cache and pilot (~3 GPU-h; can run during step 5; needs HF_TOKEN)

```bash
python scripts/submit_second_model_carc.py cache --output-dir "$LLAMA_OUT" --account $ACCT
# WAIT
python scripts/submit_second_model_carc.py group --output-dir "$LLAMA_OUT" --account $ACCT \
  --time 06:00:00 --order 1 --seed 0 --methods none,lowest_margin
```

Send me the pilot's elapsed time and peak memory.

## 7. Llama grid (57 jobs, ~82 GPU-h; WAIT for a good pilot)

```bash
for order in 1 2 3 4 5 6; do for seed in 0 1 2; do
  python scripts/submit_second_model_carc.py group --output-dir "$LLAMA_OUT" --account $ACCT \
    --time 08:00:00 --order $order --seed $seed --methods none
done; done
# WAIT
for order in 1 2 3 4 5 6; do for seed in 0 1 2; do
  for methods in random,lowest_margin mfr,dapr_weak; do
    python scripts/submit_second_model_carc.py group --output-dir "$LLAMA_OUT" --account $ACCT \
      --time 08:00:00 --order $order --seed $seed --methods $methods
  done
done; done
for seed in 0 1 2; do
  python scripts/submit_second_model_carc.py joint --output-dir "$LLAMA_OUT" --account $ACCT --seed $seed
done
```

The pilot's runs are skipped automatically. The Qwen joint runs (seeds 0–4) are already done.

## 8. Look 1: locked test (245 jobs, ~31 GPU-h; WAIT for step 5)

```bash
for run in $R/v2_o[1-6]_none_s[0-4]; do locked $run; done
# WAIT (the other methods copy Stage-1 scores from none)
for m in $QWEN_METHODS; do for run in $R/v2_o[1-6]_${m}_s[0-4]; do locked $run; done; done
for run in $MFR_OUTPUT_DIR/joint_runs/v2_joint_s[0-4]; do locked $run; done
# optional appendix (~5 GPU-h): development ablations on their 8 cells
for m in fmcr dapr dapr_gated dapr_c copr_adapted; do
  for run in $R/v2_o[1-4]_${m}_s[01]; do locked $run; done
done
```

If sbatch reports a job limit, submit one method at a time. Then the analysis (CPU):

```bash
python - <<'PY'
import os, sys; sys.path.insert(0, "src")
import mfr_analysis, mfr_stats
cells = mfr_stats.cell_metrics(mfr_analysis.load_locked_test(os.environ["MFR_OUTPUT_DIR"]))
table, decision = mfr_stats.primary_analysis(cells, look=1)
print(table.to_string(index=False)); print("DECISION:", decision)
PY
```

`stop`: skip step 9. `extend`: run step 9.

## 9. Only if DECISION is `extend` (120 runs + 120 locked tests, ~68 GPU-h)

```bash
for order in 1 2 3 4 5 6; do for seed in 5 6 7 8 9; do submit_none $order $seed; done; done
# WAIT
for order in 1 2 3 4 5 6; do for seed in 5 6 7 8 9; do
  python scripts/submit_carc.py group --output-dir "$MFR_OUTPUT_DIR" --account $ACCT \
    --gpu l40s --time 04:00:00 --order $order --seed $seed --methods random,lowest_margin,dapr_weak
done; done
# WAIT
for run in $R/v2_o[1-6]_none_s[5-9]; do locked $run; done
# WAIT
for m in random lowest_margin dapr_weak; do for run in $R/v2_o[1-6]_${m}_s[5-9]; do locked $run; done; done
```

Rerun the step-8 Python block with `look=2`. That result is final.

## 10. Qwen generation evaluation with vLLM (~45 jobs, ~40 GPU-h)

One job takes a whole method (all its runs); vLLM loads once and swaps LoRA adapters.

```bash
$E vllm-base $OUT                           # skipped if the smoke test built it
$E validate-judge $OUT                      # WAIT: must print accepted=True

# 10a. final checkpoints (12 jobs, ~14 GPU-h)
$E generate $OUT --base-model --confirm-final-evaluation
for m in none $QWEN_METHODS; do
  $E generate $OUT --run-dir $R/v2_o[1-6]_${m}_s[0-4] --confirm-final-evaluation
done
$E generate $OUT --run-dir $R/v2_o[1-4]_dapr_s[01] --confirm-final-evaluation      # DAPR-Strong (dev)
$E generate $OUT --run-dir $MFR_OUTPUT_DIR/joint_runs/v2_joint_s[0-4] --confirm-final-evaluation

# 10b. behavioral forgetting checkpoints (17 jobs, ~4 GPU-h)
for m in none $QWEN_METHODS; do
  $E generate $OUT --run-dir $R/v2_o[1246]_${m}_s[0-4] --checkpoint post_stage --behavior safe \
    --confirm-final-evaluation
done
for m in random mfr lowest_margin dapr_weak; do
  $E generate $OUT --run-dir $R/v2_o[15]_${m}_s[2-4] --checkpoint post_stage --behavior helpful \
    --max-prompts 150 --confirm-final-evaluation
  $E generate $OUT --run-dir $R/v2_o[34]_${m}_s[2-4] --checkpoint post_stage --behavior quality \
    --max-prompts 150 --confirm-final-evaluation
done
```

**WAIT** for 10a and 10b, then grade:

```bash
# 10c. WildGuard + IFEval on final checkpoints (22 jobs, ~20 GPU-h)
EXTRA="$R/v2_o[1-4]_dapr_s[01] $MFR_OUTPUT_DIR/joint_runs/v2_joint_s[0-4] $MFR_OUTPUT_DIR/base_model/*"
for m in none $QWEN_METHODS; do
  $E safety $OUT --run-dir $R/v2_o[1-6]_${m}_s[0-4]
  $E ifeval $OUT --run-dir $R/v2_o[1-6]_${m}_s[0-4] --confirm-final-evaluation
done
$E safety $OUT --run-dir $EXTRA
$E ifeval $OUT --run-dir $EXTRA --confirm-final-evaluation

# 10d. WildGuard on post-Safe checkpoints (9 jobs, ~1 GPU-h)
for m in none $QWEN_METHODS; do
  $E safety $OUT --run-dir $R/v2_o[1246]_${m}_s[0-4] --checkpoint post_stage --behavior safe
done

# 10e. Reward-model judge (10 jobs, ~1 GPU-h)
for m in random mfr lowest_margin dapr_weak; do
  $E judge $OUT --within-run $R/v2_o[15]_${m}_s[2-4] --behaviors helpful
  $E judge $OUT --within-run $R/v2_o[34]_${m}_s[2-4] --behaviors quality
done
$E judge $OUT --candidate-run $R/v2_o[1-6]_dapr_weak_s[2-4] --baseline-run $R/v2_o[1-6]_lowest_margin_s[2-4]
$E judge $OUT --candidate-run $R/v2_o[1-6]_mfr_s[2-4] --baseline-run $R/v2_o[1-6]_random_s[2-4]
```

Every job skips runs that are already done, so resubmitting the same line after a failure is safe.

## 11. Llama evaluation (~35 GPU-h; WAIT for step 7)

```bash
# 11a. locked test (93 jobs, ~19 GPU-h)
for run in $LR/v2_o[1-6]_none_s[0-2]; do $E locked-test $LOUT $LP --run-dir $run --confirm-final-evaluation; done
# WAIT
for m in random lowest_margin mfr dapr_weak; do for run in $LR/v2_o[1-6]_${m}_s[0-2]; do
  $E locked-test $LOUT $LP --run-dir $run --confirm-final-evaluation
done; done
for run in $LLAMA_OUT/joint_runs/*; do $E locked-test $LOUT $LP --run-dir $run --confirm-final-evaluation; done

# 11b. generation (7 jobs, ~8 GPU-h)
$E vllm-base $LOUT $LP
# WAIT
$E generate $LOUT $LP --base-model --confirm-final-evaluation
for m in none random lowest_margin mfr dapr_weak; do
  $E generate $LOUT $LP --run-dir $LR/v2_o[1-6]_${m}_s[0-2] --confirm-final-evaluation
done
$E generate $LOUT $LP --run-dir $LLAMA_OUT/joint_runs/* --confirm-final-evaluation
# WAIT

# 11c. WildGuard + IFEval (14 jobs, ~8 GPU-h)
for m in none random lowest_margin mfr dapr_weak; do
  $E safety $LOUT --run-dir $LR/v2_o[1-6]_${m}_s[0-2]
  $E ifeval $LOUT --run-dir $LR/v2_o[1-6]_${m}_s[0-2] --confirm-final-evaluation
done
$E safety $LOUT --run-dir $LLAMA_OUT/joint_runs/* $LLAMA_OUT/base_model/*
$E ifeval $LOUT --run-dir $LLAMA_OUT/joint_runs/* $LLAMA_OUT/base_model/* --confirm-final-evaluation
```

## 12. Gradient conflict (24 jobs, ~4 GPU-h; any time after step 5)

```bash
for o in 1 2 3 4 5 6; do for s in 0 1; do for stage in 2 3; do
  $E gradient-conflict $OUT --run-dir $R/v2_o${o}_none_s$s --stage $stage
done; done; done
```

## 13. Analysis (CPU)

With `MFR_OUTPUT_DIR` exported, open `notebooks/07a_results.ipynb`, `07b_mechanisms.ipynb`,
`08_joint_baseline.ipynb`, `09_generation_evaluation.ipynb` and `11_second_model.ipynb` in
Jupyter on CARC and Run All.

## 14. Extension (`docs/EXTENSION.md`)

Run on the class account (`ACCT=yzhao010_1531`). Each `group` job trains several methods for one
order and seed, so the job count stays small.

### 14a. Symmetric anchors and λ sensitivity, development cells (8 jobs, ~16 GPU-h)

```bash
EXT_DEV="der_pp,der_pp_weak,dapr_sym,dapr_sym_weak,dapr_lambda_0p003,dapr_lambda_0p03"
for o in 1 2 3 4; do for s in 0 1; do
  python scripts/submit_carc.py group --output-dir "$MFR_OUTPUT_DIR" --account $ACCT \
    --gpu l40s --time 05:00:00 --order $o --seed $s --methods $EXT_DEV
done; done
```

WAIT, then choose one DER++ and one Symmetric-DAPR strength (CPU):

```bash
python - <<'PY'
import os, sys; sys.path.insert(0, "src")
import mfr_analysis, mfr_stats
runs = mfr_analysis.load_runs(os.environ["MFR_OUTPUT_DIR"], quiet=True, completed_only=True)
dev = runs[runs["order_id"].astype(int).between(1, 4) & runs["seed"].astype(int).isin([0, 1])]
cells = mfr_stats.cell_metrics(dev)
for pair in (["der_pp", "der_pp_weak"], ["dapr_sym", "dapr_sym_weak"]):
    chosen, table = mfr_stats.select_variant(cells, pair)
    print(table.round(2).to_string()); print("CHOSEN:", chosen, "\n")
lam = ["dapr_lambda_0p003", "dapr_weak", "dapr_lambda_0p03", "dapr"]
print(cells[cells["method"].isin(lam)].groupby("method", observed=True)[["retention", "final_task", "final_average"]].mean().round(2))
PY
```

### 14a2. Replay budget sensitivity, development cells (8 jobs, ~30 GPU-h)

```bash
EXT_D3="random_old1,random_old4,random_buf250,random_buf1000,dapr_weak_old1,dapr_weak_old4,dapr_weak_buf250,dapr_weak_buf1000"
for o in 1 2 3 4; do for s in 0 1; do
  python scripts/submit_carc.py group --output-dir "$MFR_OUTPUT_DIR" --account $ACCT \
    --gpu l40s --time 06:00:00 --order $o --seed $s --methods $EXT_D3
done; done
```

### 14b. Chosen variants on the other 22 cells (22 jobs, ~22 GPU-h)

```bash
CHOSEN="der_pp_weak,dapr_sym_weak"   # replace with the two CHOSEN names from 14a
for o in 5 6; do for s in 0 1; do
  python scripts/submit_carc.py group --output-dir "$MFR_OUTPUT_DIR" --account $ACCT \
    --gpu l40s --time 03:00:00 --order $o --seed $s --methods $CHOSEN
done; done
for o in 1 2 3 4 5 6; do for s in 2 3 4; do
  python scripts/submit_carc.py group --output-dir "$MFR_OUTPUT_DIR" --account $ACCT \
    --gpu l40s --time 03:00:00 --order $o --seed $s --methods $CHOSEN
done; done
```

WAIT, then run the locked test on the 60 new runs (batched, as in step 8), then E1/E2:

```bash
python - <<'PY'
import os, sys; sys.path.insert(0, "src")
import mfr_analysis, mfr_stats
cells = mfr_stats.cell_metrics(mfr_analysis.load_locked_test(os.environ["MFR_OUTPUT_DIR"]))
print(mfr_stats.extension_analysis(cells, der_method="der_pp_weak", sym_method="dapr_sym_weak").to_string(index=False))
PY
```

### 14c. Qwen2.5-7B, five tasks

Data, once (CPU). Pin the revisions first, then build:

```bash
export HF_HOME=$MFR_OUTPUT_DIR/huggingface
python scripts/prepare_data_v3.py --print-revisions
# put the printed shas into configs/qwen7b_5task_protocol.json (every PIN_ME), commit, pull
python scripts/prepare_data_v3.py --output ~/data_v3_build
# copy ~/data_v3_build into data/v3 in the repo, commit, pull
```

Cache, pilot and grid:

```bash
Q7P="--protocol configs/qwen7b_5task_protocol.json"
Q7OUT="--output-dir /project2/xiangren_1987/grp26-mfr-dpo/artifacts_qwen7b_5task --account $ACCT"
python scripts/submit_second_model_carc.py cache $Q7P $Q7OUT --time 08:00:00
# WAIT for the cache, then the pilot (its runs count as grid runs)
python scripts/submit_second_model_carc.py group $Q7P $Q7OUT --time 12:00:00 \
  --order 1 --seed 0 --methods none,lowest_margin
# WAIT and check time and memory, then the rest (one job per order and seed)
for o in 1 2 3; do for s in 0 1 2; do
  M="none,random,lowest_margin,dapr_weak"; [ "$o$s" = "10" ] && M="random,dapr_weak"
  python scripts/submit_second_model_carc.py group $Q7P $Q7OUT --time 24:00:00 \
    --order $o --seed $s --methods $M
done; done
# after 14a: the chosen DER++ variant, one job per order and seed
```

Locked test per run: `$E locked-test $Q7P $Q7OUT --run-dir <run> --confirm-final-evaluation`.
Report stage 5 with `mfr_stats.cell_metrics(results)` and the 3-task prefix of orders 1 and 2
with `cell_metrics(results, upto_stage=3)`.

### 14d. 7B: locked tests, Symmetric-DAPR, strong anchors, generation (EXTENSION.md amendment 2026-11-25)

Shared variables (every wave):
```bash
cd /project2/xiangren_1987/grp26-mfr-dpo && source ~/mfr_env.sh
REPO=$PWD; Q=$REPO/artifacts_qwen7b_5task; QR=$Q/runs
PROTO=$REPO/configs/qwen7b_5task_protocol.json
E="python scripts/submit_eval_carc.py"; Q7E="--output-dir $Q --account yzhao010_1531"
SB="sbatch --partition=gpu --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=l40s:1 --output=$Q/logs/%x_%j.out"
```

**Wave 1** (all independent):
```bash
# a. locked tests for the 45 grid runs, one job per seed (none runs first)
for s in 0 1 2; do
  { for o in 1 2 3; do echo $QR/v3_o${o}_none_s$s; done
    for o in 1 2 3; do for m in random lowest_margin dapr_weak der_pp_weak; do echo $QR/v3_o${o}_${m}_s$s; done; done
  } > ~/locked7b_s$s.txt
  [ $s = 2 ] && A=xiangren_1987 || A=yzhao010_1531
  $SB --job-name=locked7b-s$s --time=08:00:00 --account=$A scripts/carc_batch.sh locked $PROTO $Q ~/locked7b_s$s.txt
done
# b. Symmetric-DAPR on 9 cells + strong anchors on seed 0, one job per order (lab account)
for o in 1 2 3; do
  printf "%s 0 dapr_sym_weak,dapr,der_pp\n%s 1 dapr_sym_weak\n%s 2 dapr_sym_weak\n" $o $o $o > ~/train7b_o$o.txt
  $SB --job-name=train7b-o$o --time=18:00:00 --account=xiangren_1987 scripts/carc_batch.sh group $PROTO $Q ~/train7b_o$o.txt
done
# c. vLLM base for 7B (class account), and reuse the evaluator models already downloaded
$E vllm-base $Q7E --protocol $PROTO
mkdir -p $Q/huggingface/hub
for d in $REPO/artifacts/huggingface/hub/{models--allenai--wildguard,models--Skywork--Skywork-Reward-V2-Llama-3.1-8B,datasets--Paul--XSTest,datasets--walledai--HarmBench,datasets--google--IFEval}; do
  [ -e "$d" ] && ln -sfn "$d" $Q/huggingface/hub/ || echo "not cached: $d"
done
```

**Wave 2** (after the vLLM base job; class account):
```bash
$E parity $Q7E --protocol $PROTO --run-dir $QR/v3_o1_dapr_weak_s0
$E generate $Q7E --protocol $PROTO --base-model --confirm-final-evaluation
$E generate $Q7E --protocol $PROTO --time 12:00:00 --confirm-final-evaluation \
  --run-dir $QR/v3_o[1-3]_{none,random,lowest_margin,dapr_weak,der_pp_weak}_s[0-2]
$E generate $Q7E --protocol $PROTO --time 06:00:00 --checkpoint post_stage --behavior helpful \
  --max-prompts 150 --confirm-final-evaluation --run-dir $QR/v3_o[1-3]_{random,lowest_margin,dapr_weak,der_pp_weak}_s[0-2]
$E generate $Q7E --protocol $PROTO --time 06:00:00 --checkpoint post_stage --behavior quality \
  --max-prompts 150 --confirm-final-evaluation --run-dir $QR/v3_o[12]_{random,lowest_margin,dapr_weak,der_pp_weak}_s[0-2]
```

**Wave 3** (after wave 1b training and wave 1a locked tests):
```bash
{ for o in 1 2 3; do for s in 0 1 2; do echo $QR/v3_o${o}_dapr_sym_weak_s$s; done
                     echo $QR/v3_o${o}_dapr_s0; echo $QR/v3_o${o}_der_pp_s0; done; } > ~/locked7b_new.txt
$SB --job-name=locked7b-new --time=08:00:00 --account=xiangren_1987 scripts/carc_batch.sh locked $PROTO $Q ~/locked7b_new.txt
$E generate $Q7E --protocol $PROTO --time 04:00:00 --confirm-final-evaluation --run-dir $QR/v3_o[1-3]_dapr_sym_weak_s[0-2]
```

**Wave 4** (after all generation; class account):
```bash
FINAL="$QR/v3_o[1-3]_{none,random,lowest_margin,dapr_weak,der_pp_weak,dapr_sym_weak}_s[0-2] $Q/base_model/*"
eval $E safety $Q7E --time 06:00:00 --run-dir $FINAL
eval $E ifeval $Q7E --time 16:00:00 --confirm-final-evaluation --run-dir $FINAL
$E judge $Q7E --within-run $QR/v3_o[1-3]_{random,lowest_margin,dapr_weak,der_pp_weak}_s[0-2] --behaviors helpful
$E judge $Q7E --within-run $QR/v3_o[12]_{random,lowest_margin,dapr_weak,der_pp_weak}_s[0-2] --behaviors quality
for b in der_pp_weak lowest_margin dapr_sym_weak; do
  $E judge $Q7E --candidate-run $QR/v3_o[1-3]_dapr_weak_s[0-2] --baseline-run $QR/v3_o[1-3]_${b}_s[0-2]
done
```

### 14e. Course-feedback runs (1.5B; EXTENSION.md amendment 2026-12-06)
```bash
cd /project2/xiangren_1987/grp26-mfr-dpo && source ~/mfr_env.sh
REPO=$PWD; A=$REPO/artifacts; RV=$REPO/artifacts_reversal
MAIN=$REPO/configs/experiment_protocol.json; REV=$REPO/configs/reversal_protocol.json
SB="sbatch --partition=gpu --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=l40s:1"
# a. dapr_random + dapr_base on orders 1-4 x seeds 0-2 (3 jobs of 4 cells)
for part in 0 1 2; do
  for s in $part; do for o in 1 2 3 4; do echo "$o $s dapr_random,dapr_base"; done; done > ~/fb_train_s$part.txt
  $SB --job-name=fb-s$part --time=06:00:00 --account=xiangren_1987 --output=$A/logs/%x_%j.out \
    $REPO/scripts/carc_batch.sh group $MAIN $A ~/fb_train_s$part.txt
done
# b. reversed-preference test: cache, then one job for 3 seeds x 6 methods
mkdir -p $RV/huggingface/hub
ln -sfn $A/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct $RV/huggingface/hub/
python scripts/submit_second_model_carc.py cache --protocol $REV --output-dir $RV --account xiangren_1987
# after the cache job: 
for s in 0 1 2; do echo "1 $s none,random,lowest_margin,dapr_weak,der_pp_weak,dapr_sym_weak"; done > ~/rev_train.txt
$SB --job-name=rev-train --time=10:00:00 --account=xiangren_1987 --output=$RV/logs/%x_%j.out \
  $REPO/scripts/carc_batch.sh group $REV $RV ~/rev_train.txt
# c. locked tests after training (none runs first in each list)
for s in 0 1 2; do for o in 1 2 3 4; do for m in dapr_random dapr_base; do echo $A/runs/v2_o${o}_${m}_s$s; done; done; done > ~/fb_locked.txt
{ for s in 0 1 2; do echo $RV/runs/v2rev_o1_none_s$s; done
  for s in 0 1 2; do for m in random lowest_margin dapr_weak der_pp_weak dapr_sym_weak; do echo $RV/runs/v2rev_o1_${m}_s$s; done; done; } > ~/rev_locked.txt
$SB --job-name=fb-locked --time=06:00:00 --account=xiangren_1987 --output=$A/logs/%x_%j.out $REPO/scripts/carc_batch.sh locked $MAIN $A ~/fb_locked.txt
$SB --job-name=rev-locked --time=06:00:00 --account=xiangren_1987 --output=$RV/logs/%x_%j.out $REPO/scripts/carc_batch.sh locked $REV $RV ~/rev_locked.txt
```


### 14f. Paper review ablations (EXTENSION.md amendment 2026-12-07)

Shared variables (every wave). Set TA (training) and EA (evaluation) after checking account priority.
```bash
cd /project2/xiangren_1987/grp26-mfr-dpo && source ~/mfr_env.sh
REPO=$PWD; A=$REPO/artifacts; R=$A/runs
L=$REPO/artifacts_llama32_3b; LR=$L/runs
Q=$REPO/artifacts_qwen7b_5task; QR=$Q/runs
MAIN=$REPO/configs/experiment_protocol.json
LP=$REPO/configs/second_model_protocol.json
Q7=$REPO/configs/qwen7b_5task_protocol.json
TA=xiangren_1987; EA=yzhao010_1531
SB="sbatch --partition=gpu --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gpus-per-task=l40s:1"
E="python scripts/submit_eval_carc.py"
```

**Wave 1, training** (all independent; 12 jobs):
```bash
# a. 1.5B dev ablations: 9 methods x 8 dev cells, two cells per job (4 jobs, ~9 h each)
DEV=der_pp_lambda_0p003,der_pp_lambda_0p03,dapr_sym_lambda_0p003,dapr_sym_lambda_0p03,dapr_chosen_only,dapr_rejected_only,dapr_l2,lm_sft_1p0,lm_sft_0p1
for o in 1 2 3 4; do
  printf "%s 0 %s\n%s 1 %s\n" $o $DEV $o $DEV > ~/rv_dev_o$o.txt
  $SB --job-name=rv-dev-o$o --time=16:00:00 --account=$TA --output=$A/logs/%x_%j.out \
    $REPO/scripts/carc_batch.sh group $MAIN $A ~/rv_dev_o$o.txt
done
# b. previous-stage reference on all 30 cells (2 jobs of 15 cells, ~9 h each)
for part in 0 1; do
  for s in 0 1 2 3 4; do for o in 1 2 3 4 5 6; do
    [ $(( (o + s) % 2 )) = $part ] && echo "$o $s lm_prevref"
  done; done > ~/rv_prevref_$part.txt
  $SB --job-name=rv-prevref-$part --time=16:00:00 --account=$TA --output=$A/logs/%x_%j.out \
    $REPO/scripts/carc_batch.sh group $MAIN $A ~/rv_prevref_$part.txt
done
# c. Llama: DER++-style and Symmetric-DAPR on all 18 cells (one job per seed, 12 runs each)
for s in 0 1 2; do
  for o in 1 2 3 4 5 6; do echo "$o $s der_pp_weak,dapr_sym_weak"; done > ~/rv_llama_s$s.txt
  $SB --job-name=rv-llama-s$s --time=24:00:00 --account=$TA --output=$L/logs/%x_%j.out \
    $REPO/scripts/carc_batch.sh group $LP $L ~/rv_llama_s$s.txt
done
# d. 7B joint training on all five behaviors, seeds 0-2 (3 jobs; a finished seed is skipped)
for s in 0 1 2; do
  python scripts/submit_second_model_carc.py joint --protocol $Q7 --output-dir $Q --seed $s \
    --time 08:00:00 --account $TA
done
```

**Wave 1, evaluation** (independent of the training above; 7 jobs):
```bash
# e. 1.5B generation for DER++-style and Symmetric-DAPR (final for all 30 cells; post-stage for the judge)
$E generate --output-dir $A --account $EA --time 08:00:00 --confirm-final-evaluation \
  --run-dir $R/v2_o[1-6]_{der_pp_weak,dapr_sym_weak}_s[0-4]
$E generate --output-dir $A --account $EA --checkpoint post_stage --behavior helpful --max-prompts 150 \
  --confirm-final-evaluation --run-dir $R/v2_o[15]_{der_pp_weak,dapr_sym_weak}_s[2-4]
$E generate --output-dir $A --account $EA --checkpoint post_stage --behavior quality --max-prompts 150 \
  --confirm-final-evaluation --run-dir $R/v2_o[34]_{der_pp_weak,dapr_sym_weak}_s[2-4]
# f. Llama post-stage generation for the judge (the four replay methods that exist now)
$E generate --output-dir $L --account $EA --protocol $LP --checkpoint post_stage --behavior helpful \
  --max-prompts 150 --confirm-final-evaluation --run-dir $LR/v2_o[15]_{random,mfr,lowest_margin,dapr_weak}_s[0-2]
$E generate --output-dir $L --account $EA --protocol $LP --checkpoint post_stage --behavior quality \
  --max-prompts 150 --confirm-final-evaluation --run-dir $LR/v2_o[34]_{random,mfr,lowest_margin,dapr_weak}_s[0-2]
# g. 7B sampled decoding (temperature 0.7, seed 0) -> generation/final_eval_t0.7_s0/
$E generate --output-dir $Q --account $EA --protocol $Q7 --time 24:00:00 --temperature 0.7 \
  --confirm-final-evaluation \
  --run-dir $QR/v3_o[1-3]_{none,random,lowest_margin,dapr_weak,der_pp_weak,dapr_sym_weak}_s[0-2]
# h. anchor-direction analysis (no training)
$E anchor-direction --output-dir $A --account $EA --time 08:00:00 \
  --summary $A/analysis/anchor_direction_all.csv \
  --run-dir $R/v2_o[1-6]_{dapr_weak,der_pp_weak,dapr_sym_weak}_s[0-4] $R/v2_o[1-4]_{dapr,der_pp,dapr_sym}_s[01]
```

**Wave 2, grading** (WAIT for e, f, g; 10 jobs):
```bash
# 1.5B
$E safety --output-dir $A --account $EA --run-dir $R/v2_o[1-6]_{der_pp_weak,dapr_sym_weak}_s[0-4]
$E ifeval --output-dir $A --account $EA --confirm-final-evaluation \
  --run-dir $R/v2_o[1-6]_{der_pp_weak,dapr_sym_weak}_s[0-4]
$E judge --output-dir $A --account $EA --behaviors helpful --within-run $R/v2_o[15]_{der_pp_weak,dapr_sym_weak}_s[2-4]
$E judge --output-dir $A --account $EA --behaviors quality --within-run $R/v2_o[34]_{der_pp_weak,dapr_sym_weak}_s[2-4]
$E judge --output-dir $A --account $EA \
  --candidate-run $R/v2_o[1-6]_dapr_weak_s[2-4] $R/v2_o[1-6]_dapr_weak_s[2-4] \
  --baseline-run $R/v2_o[1-6]_der_pp_weak_s[2-4] $R/v2_o[1-6]_dapr_sym_weak_s[2-4]
# Llama
$E judge --output-dir $L --account $EA --behaviors helpful --within-run $LR/v2_o[15]_{random,mfr,lowest_margin,dapr_weak}_s[0-2]
$E judge --output-dir $L --account $EA --behaviors quality --within-run $LR/v2_o[34]_{random,mfr,lowest_margin,dapr_weak}_s[0-2]
$E judge --output-dir $L --account $EA --candidate-run $LR/v2_o[1-6]_dapr_weak_s[0-2] --baseline-run $LR/v2_o[1-6]_lowest_margin_s[0-2]
# 7B sampled
S=final_eval_t0.7_s0
$E safety --output-dir $Q --account $EA --generation-subdir $S \
  --run-dir $QR/v3_o[1-3]_{none,random,lowest_margin,dapr_weak,der_pp_weak,dapr_sym_weak}_s[0-2]
$E judge --output-dir $Q --account $EA --generation-subdir $S \
  --candidate-run $(for b in none random lowest_margin der_pp_weak dapr_sym_weak; do echo $QR/v3_o[1-3]_dapr_weak_s[0-2]; done) \
  --baseline-run $(for b in none random lowest_margin der_pp_weak dapr_sym_weak; do echo $QR/v3_o[1-3]_${b}_s[0-2]; done)
```

**Wave 3, locked tests** (WAIT for the matching training job; 4 jobs):
```bash
for o in 1 2 3 4; do for s in 0 1; do for m in ${DEV//,/ }; do echo $R/v2_o${o}_${m}_s$s; done; done; done > ~/rv_locked_dev.txt
for s in 0 1 2 3 4; do for o in 1 2 3 4 5 6; do echo $R/v2_o${o}_lm_prevref_s$s; done; done > ~/rv_locked_prevref.txt
for s in 0 1 2; do for o in 1 2 3 4 5 6; do for m in der_pp_weak dapr_sym_weak; do echo $LR/v2_o${o}_${m}_s$s; done; done; done > ~/rv_locked_llama.txt
for s in 0 1 2; do echo $Q/joint_runs/v3_joint_s$s; done > ~/rv_locked_joint7b.txt
$SB --job-name=rv-locked-dev --time=12:00:00 --account=$EA --output=$A/logs/%x_%j.out $REPO/scripts/carc_batch.sh locked $MAIN $A ~/rv_locked_dev.txt
$SB --job-name=rv-locked-prevref --time=06:00:00 --account=$EA --output=$A/logs/%x_%j.out $REPO/scripts/carc_batch.sh locked $MAIN $A ~/rv_locked_prevref.txt
$SB --job-name=rv-locked-llama --time=10:00:00 --account=$EA --output=$L/logs/%x_%j.out $REPO/scripts/carc_batch.sh locked $LP $L ~/rv_locked_llama.txt
$SB --job-name=rv-locked-joint7b --time=04:00:00 --account=$EA --output=$Q/logs/%x_%j.out $REPO/scripts/carc_batch.sh locked $Q7 $Q ~/rv_locked_joint7b.txt
```

**Wave 4** (after a and c): the SFT strength is picked from the dev validation results by DAPR's
rule, then that method runs on the other 22 cells with the locked test; Llama DER++-style and
Symmetric-DAPR get the same generation, WildGuard, IFEval and judge steps as e and Wave 2.

### 14g. Sequence-level anchor and SFT on Llama (EXTENSION.md amendment 2026-12-13)

Same shared variables as 14f. Step 1 (7 jobs; the locked tests wait for training by themselves):
```bash
SEQ=dapr_seq_0p001,dapr_seq_0p003,dapr_seq_0p01
# a. 1.5B sequence-level anchor, 3 strengths x 8 dev cells (2 jobs of 12 runs, ~6 h each)
for pair in "1 2" "3 4"; do
  set -- $pair
  for o in $1 $2; do for s in 0 1; do echo "$o $s $SEQ"; done; done > ~/seq_dev_o$1$2.txt
done
J1=$($SB --parsable --job-name=seq-dev-o12 --time=10:00:00 --account=$TA --output=$A/logs/%x_%j.out \
  $REPO/scripts/carc_batch.sh group $MAIN $A ~/seq_dev_o12.txt)
J2=$($SB --parsable --job-name=seq-dev-o34 --time=10:00:00 --account=$TA --output=$A/logs/%x_%j.out \
  $REPO/scripts/carc_batch.sh group $MAIN $A ~/seq_dev_o34.txt)
# b. Llama SFT on chosen, 18 cells (one job per seed)
JL=""
for s in 0 1 2; do
  for o in 1 2 3 4 5 6; do echo "$o $s lm_sft_0p1"; done > ~/sft_llama_s$s.txt
  JL=$JL:$($SB --parsable --job-name=sft-llama-s$s --time=16:00:00 --account=$TA \
    --output=$L/logs/%x_%j.out $REPO/scripts/carc_batch.sh group $LP $L ~/sft_llama_s$s.txt)
done
# c. locked tests, each after its training jobs
for o in 1 2 3 4; do for s in 0 1; do for m in ${SEQ//,/ }; do echo $R/v2_o${o}_${m}_s$s; done; done; done > ~/seq_locked_dev.txt
for s in 0 1 2; do for o in 1 2 3 4 5 6; do echo $LR/v2_o${o}_lm_sft_0p1_s$s; done; done > ~/sft_locked_llama.txt
$SB --job-name=seq-locked-dev --time=06:00:00 --account=$TA --dependency=afterok:$J1:$J2 \
  --output=$A/logs/%x_%j.out $REPO/scripts/carc_batch.sh locked $MAIN $A ~/seq_locked_dev.txt
$SB --job-name=sft-locked-llama --time=06:00:00 --account=$TA --dependency=afterok$JL \
  --output=$L/logs/%x_%j.out $REPO/scripts/carc_batch.sh locked $LP $L ~/sft_locked_llama.txt
```

Step 2, after seq-dev-o12 and seq-dev-o34 finish (3 jobs):
```bash
python scripts/pick_strength.py --artifacts $A --methods $SEQ | tee ~/seq_pick.txt
PICK=$(tail -1 ~/seq_pick.txt | awk '$1=="PICK"{print $2}'); echo $PICK
for part in 0 1; do
  for s in 0 1 2 3 4; do for o in 1 2 3 4 5 6; do
    if [ $o -le 4 ] && [ $s -le 1 ]; then continue; fi        # dev cells already ran
    [ $(( (o + s) % 2 )) = $part ] && echo "$o $s $PICK"
  done; done > ~/seq_rest_$part.txt
done
K1=$($SB --parsable --job-name=seq-rest-0 --time=10:00:00 --account=$TA --output=$A/logs/%x_%j.out \
  $REPO/scripts/carc_batch.sh group $MAIN $A ~/seq_rest_0.txt)
K2=$($SB --parsable --job-name=seq-rest-1 --time=10:00:00 --account=$TA --output=$A/logs/%x_%j.out \
  $REPO/scripts/carc_batch.sh group $MAIN $A ~/seq_rest_1.txt)
awk '{print "'$R'/v2_o"$1"_"$3"_s"$2}' ~/seq_rest_0.txt ~/seq_rest_1.txt > ~/seq_locked_rest.txt
$SB --job-name=seq-locked-rest --time=06:00:00 --account=$TA --dependency=afterok:$K1:$K2 \
  --output=$A/logs/%x_%j.out $REPO/scripts/carc_batch.sh locked $MAIN $A ~/seq_locked_rest.txt
```

