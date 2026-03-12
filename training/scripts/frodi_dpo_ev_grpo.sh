#!/bin/bash
#SBATCH -A berzelius-2026-50
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH -J frodi-dpo-ev-grpo
#SBATCH -o $HOME/lagom/scripts/logs/frodi_dpo_ev_grpo_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_dpo_ev_grpo_%j.err
# Send SIGTERM 90 s before the hard kill so Python can write emergency checkpoint
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRÓÐI: DPO → EuroEval GRPO  (400 iterations)
# ============================================================================
# Student start: DPO fine-tuned Qwen3-1.7B (full weights)
# Judge:         Qwen/Qwen3-32B (4-bit NF4, cuda:1)
# Task source:   EuroEval Swedish training sets (6 benchmarks)
#                + adaptive self-play once accuracy >= 70%
#
# CHECKPOINTS (all under $OUTPUT_DIR):
#   current_checkpoint/     — rolling, overwritten every 100 iterations
#   checkpoints/iter_N/     — persistent copy at each 100-iteration boundary
#   best_model/             — best by training reward
#   final_model/            — end of training
#   emergency_checkpoint/   — written by Python SIGTERM handler (90 s warning)
#
# RESUME:
#   RESUME_CHECKPOINT="/path/to/checkpoint" sbatch frodi_dpo_ev_grpo.sh
#
# MONITORING:
#   tail -f scripts/logs/frodi_dpo_ev_grpo_*.out
# ============================================================================

# ── Paths ───────────────────────────────────────────────────────────────────
FRODI_PROJECT_DIR="$HOME/lagom"
DATA_DIR="$PROJECT_DIR/frodi_data"
APPTAINER_ENV="$PROJECT_DIR/env.sif"
LOGS_DIR="${FRODI_PROJECT_DIR}/logs"
OUTPUT_DIR="${DATA_DIR}/dpo_model/dpo_ev_grpo"
EUROEVAL_DIR="$PROJECT_DIR/euroeval/train_sets/sv"

DPO_MODEL_PATH="${DATA_DIR}/dpo_model/dpo_base"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

# ── Environment ──────────────────────────────────────────────────────────────
export PYTHONPATH="${PYTHONPATH:-}:${FRODI_PROJECT_DIR}"
export HF_HOME="$PROJECT_DIR/.huggingface_cache"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"
export TRANSFORMERS_VERBOSITY="info"
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDNN_V8_API_ENABLED=1
export FRODI_SWEDISH=1

if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARNING: HF_TOKEN is not set — gated model access may fail"
fi

mkdir -p "$LOGS_DIR" "$OUTPUT_DIR" "${FRODI_PROJECT_DIR}/scripts/logs"

# ── Pre-flight checks ────────────────────────────────────────────────────────
echo "=================================================="
echo "FRÓÐI: DPO → EuroEval GRPO"
echo "=================================================="
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $SLURMD_NODENAME"
echo "Start time:  $(date)"
echo "Container:   $APPTAINER_ENV"
echo "Output dir:  $OUTPUT_DIR"
echo ""

if [ -n "$RESUME_CHECKPOINT" ]; then
  echo "Mode: RESUME from $RESUME_CHECKPOINT"
  if [ ! -d "$RESUME_CHECKPOINT" ]; then
    echo "ERROR: Resume checkpoint not found: $RESUME_CHECKPOINT"
    exit 1
  fi
  echo "✓ Resume checkpoint exists"
else
  echo "Mode: FRESH START"
  echo "DPO model: $DPO_MODEL_PATH"
  if [ ! -d "$DPO_MODEL_PATH" ]; then
    echo "ERROR: DPO model not found: $DPO_MODEL_PATH"
    echo "Wait for rsync to complete or check the path."
    exit 1
  fi
  echo "✓ DPO model found"
fi

# Check for existing emergency checkpoint (unfinished previous run)
if [ -z "$RESUME_CHECKPOINT" ] && [ -d "${OUTPUT_DIR}/emergency_checkpoint" ]; then
  echo ""
  echo "NOTE: Found an emergency_checkpoint from a previous interrupted run."
  echo "      To resume from it, run:"
  echo "      RESUME_CHECKPOINT=${OUTPUT_DIR}/emergency_checkpoint sbatch scripts/frodi_dpo_ev_grpo.sh"
  echo "      Continuing with fresh start as requested (set RESUME_CHECKPOINT to override)."
fi

# EuroEval data check
echo ""
echo "Checking EuroEval training data..."
if [ -d "$EUROEVAL_DIR" ]; then
  JSON_COUNT=$(ls "${EUROEVAL_DIR}"/*.json 2>/dev/null | wc -l)
  echo "✓ EuroEval dir found: ${JSON_COUNT} JSON files in ${EUROEVAL_DIR}"
  for f in swerec scala-sv suc3 scandiqa-sv hellaswag-sv mmlu-sv; do
    [ -f "${EUROEVAL_DIR}/${f}_train.json" ] \
      && echo "  ✓ ${f}_train.json" \
      || echo "  WARNING: ${f}_train.json not found"
  done
else
  echo "ERROR: EuroEval training data not found at $EUROEVAL_DIR"
  exit 1
fi

# Monolingual data (optional, only for pretraining loss)
echo ""
echo "Checking monolingual data (optional, for pretraining loss)..."
[ -f "${DATA_DIR}/swedish_monolingual.txt" ] \
  && echo "✓ swedish_monolingual.txt" \
  || echo "NOTE: swedish_monolingual.txt not found (pretraining loss will be disabled)"

echo ""
echo "GPU information:"
nvidia-smi || true

# GPU monitoring (background)
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi dmon -s pucmt -d 10 -o DT \
    -f "${LOGS_DIR}/gpu_dmon_dpo_ev_grpo_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

# ── Training command ─────────────────────────────────────────────────────────
echo ""
echo "=================================================="
echo "Starting training"
echo "=================================================="

cd "$FRODI_PROJECT_DIR"

PYTHON_CMD="python run_pipeline_dpo_ev_grpo.py --dpo-model-path ${DPO_MODEL_PATH}"
if [ -n "$RESUME_CHECKPOINT" ]; then
  PYTHON_CMD="${PYTHON_CMD} --resume-from ${RESUME_CHECKPOINT}"
fi

srun apptainer exec --nv \
  --env HF_TOKEN="${HF_TOKEN:-}" \
  --env HF_HOME="$HF_HOME" \
  --env HF_DATASETS_CACHE="$HF_DATASETS_CACHE" \
  --env PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" \
  --env PYTHONPATH="$PYTHONPATH" \
  --env CUDA_LAUNCH_BLOCKING="$CUDA_LAUNCH_BLOCKING" \
  --env TORCH_CUDNN_V8_API_ENABLED="$TORCH_CUDNN_V8_API_ENABLED" \
  --env FRODI_SWEDISH="$FRODI_SWEDISH" \
  "$APPTAINER_ENV" \
  $PYTHON_CMD

EXIT_CODE=$?

# ── Post-run summary ─────────────────────────────────────────────────────────
echo ""
echo "=================================================="
echo "Training finished"
echo "=================================================="
echo "Exit code:  $EXIT_CODE"
echo "End time:   $(date)"

if [ $EXIT_CODE -eq 0 ]; then
  echo "✅ Training completed successfully"
  echo ""
  echo "Saved models:"
  echo "  Best model:   ${OUTPUT_DIR}/best_model/"
  echo "  Final model:  ${OUTPUT_DIR}/final_model/"
  echo ""
  echo "Persistent checkpoints:"
  ls -d "${OUTPUT_DIR}/checkpoints/iter_"* 2>/dev/null \
    | sort -t_ -k2 -n \
    || echo "  (none found)"
  echo ""
  echo "Metrics:"
  echo "  ${OUTPUT_DIR}/metrics/iteration_metrics.csv"
  echo "  ${OUTPUT_DIR}/metrics/euroeval_task_accuracy.csv"
  echo "  ${OUTPUT_DIR}/metrics/training_progress.csv"
else
  echo "❌ Training failed (exit $EXIT_CODE)"
  echo "Logs: ${FRODI_PROJECT_DIR}/scripts/logs/frodi_dpo_ev_grpo_${SLURM_JOB_ID}.err"
  echo ""
  if [ -d "${OUTPUT_DIR}/emergency_checkpoint" ]; then
    echo "Emergency checkpoint found — resume with:"
    echo "  RESUME_CHECKPOINT=${OUTPUT_DIR}/emergency_checkpoint \\"
    echo "    sbatch scripts/frodi_dpo_ev_grpo.sh"
  elif [ -d "${OUTPUT_DIR}/current_checkpoint" ]; then
    echo "Rolling checkpoint found — resume with:"
    echo "  RESUME_CHECKPOINT=${OUTPUT_DIR}/current_checkpoint \\"
    echo "    sbatch scripts/frodi_dpo_ev_grpo.sh"
  fi
fi

# Stop GPU monitoring
if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE
