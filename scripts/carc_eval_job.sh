#!/bin/bash
set -euo pipefail

ACTION="$1"
REPO_DIR="$2"
OUTPUT_DIR="$3"
CONDA_ENV="$4"
EXPECTED_GPU="$5"
shift 5

module purge
module load conda
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

PYTHON_BIN="$CONDA_ENV/bin/python"
export PATH="$CONDA_ENV/bin:$PATH"   # lm-eval and vLLM workers come from the same env
# vLLM: use PyTorch top-k/top-p instead of FlashInfer's sampler, which JIT-compiles CUDA code and
# needs nvcc (CARC GPU nodes have no /usr/local/cuda). If another FlashInfer kernel still needs nvcc,
# point CUDA_HOME at the nvcc that pip installed into the env.
export VLLM_USE_FLASHINFER_SAMPLER=0
if [[ -z "${CUDA_HOME:-}" ]]; then
  NVCC_BIN=$(find "$CONDA_ENV/lib" -path '*/site-packages/nvidia/*' -name nvcc -type f 2>/dev/null | head -1 || true)
  if [[ -n "$NVCC_BIN" ]]; then
    export CUDA_HOME="$(dirname "$(dirname "$NVCC_BIN")")"
    export PATH="$(dirname "$NVCC_BIN"):$PATH"
  fi
fi
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 1
fi
export HF_HOME="$OUTPUT_DIR/huggingface"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "$HF_HOME" "$OUTPUT_DIR/logs/evaluation"
cd "$REPO_DIR"

"$PYTHON_BIN" - "$EXPECTED_GPU" <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    raise RuntimeError("evaluation job started without a visible CUDA GPU")
name = torch.cuda.get_device_name(0)
if sys.argv[1].upper() not in name.upper():
    raise RuntimeError(f"Expected {sys.argv[1]}, received {name}")
print(f"GPU: {name}; PyTorch: {torch.__version__}; CUDA: {torch.version.cuda}", flush=True)
PY

# Every action forwards its remaining arguments to the Python script unchanged; the submit helper
# (scripts/submit_eval_carc.py) validates them first.
case "$ACTION" in
  vllm-base)
    "$PYTHON_BIN" -u scripts/prepare_vllm_base.py --output-dir "$OUTPUT_DIR" "$@"
    ;;
  parity)
    "$PYTHON_BIN" -u scripts/check_vllm_parity.py "$@"
    ;;
  generate)
    "$PYTHON_BIN" -u scripts/generate_final_responses.py "$@" --confirm-final-evaluation
    ;;
  safety)
    "$PYTHON_BIN" -u scripts/run_safety_eval.py "$@"
    ;;
  ifeval)
    "$PYTHON_BIN" -u scripts/run_ifeval.py "$@" --confirm-final-evaluation
    ;;
  judge)
    "$PYTHON_BIN" -u scripts/run_pairwise_judge.py "$@"
    ;;
  validate-judge)
    "$PYTHON_BIN" -u scripts/validate_judge.py --output-dir "$OUTPUT_DIR" "$@"
    ;;
  gradient-conflict)
    "$PYTHON_BIN" -u scripts/gradient_conflict.py "$@"
    ;;
  anchor-direction)
    "$PYTHON_BIN" -u scripts/anchor_direction_analysis.py "$@"
    ;;
  locked-test)
    "$PYTHON_BIN" -u scripts/final_test.py "$@" --confirm-final-evaluation
    ;;
  *)
    echo "Unknown evaluation action: $ACTION" >&2
    exit 2
    ;;
esac
