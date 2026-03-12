#!/bin/bash
#SBATCH -A berzelius-2026-50
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH -J frodi-dpo-sp-grpo-100
#SBATCH -o $HOME/lagom/scripts/logs/frodi_dpo_sp_grpo_100_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_dpo_sp_grpo_100_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRÓÐI: DPO → Self-Play GRPO  (100 iterations only)
# Saves final checkpoint to dpo_sp_grpo/current_checkpoint_100/
# ============================================================================

FRODI_PROJECT_DIR="$HOME/lagom"
DATA_DIR="$PROJECT_DIR/frodi_data"
APPTAINER_ENV="$PROJECT_DIR/env.sif"
LOGS_DIR="${FRODI_PROJECT_DIR}/logs"

DPO_MODEL_PATH="${DATA_DIR}/dpo_model/dpo_base"
# Training writes its working files here (reuses the main sp-grpo output dir)
WORKING_OUTPUT_DIR="${DATA_DIR}/dpo_model/dpo_sp_grpo"
# Final destination for the 100-iteration checkpoint
TARGET_CHECKPOINT="${WORKING_OUTPUT_DIR}/current_checkpoint_100"

export PYTHONPATH="${PYTHONPATH:-}:${FRODI_PROJECT_DIR}"
export HF_HOME="$PROJECT_DIR/.huggingface_cache"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"
export TRANSFORMERS_VERBOSITY="info"
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDNN_V8_API_ENABLED=1
export FRODI_SWEDISH=1

if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARNING: HF_TOKEN is not set"
fi

mkdir -p "$LOGS_DIR" "$WORKING_OUTPUT_DIR" "${FRODI_PROJECT_DIR}/scripts/logs"

echo "=================================================="
echo "FRÓÐI: DPO → Self-Play GRPO (100 iterations)"
echo "=================================================="
echo "Job ID:     $SLURM_JOB_ID"
echo "Node:       $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "DPO model:  $DPO_MODEL_PATH"
echo "Target:     $TARGET_CHECKPOINT"
echo "=================================================="

if [ ! -d "$DPO_MODEL_PATH" ]; then
  echo "ERROR: DPO model not found: $DPO_MODEL_PATH"
  exit 1
fi
echo "✓ DPO model found"

nvidia-smi || true

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi dmon -s pucmt -d 10 -o DT \
    -f "${LOGS_DIR}/gpu_dmon_dpo_sp_grpo_100_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

echo ""
echo "Starting training (100 iterations)..."

cd "$FRODI_PROJECT_DIR"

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
  python run_pipeline_dpo_sp_grpo.py \
    --dpo-model-path "$DPO_MODEL_PATH" \
    --iterations 100

EXIT_CODE=$?

echo ""
echo "=================================================="
echo "Training finished (exit $EXIT_CODE) — $(date)"
echo "=================================================="

if [ $EXIT_CODE -eq 0 ]; then
  FINAL_MODEL="${WORKING_OUTPUT_DIR}/final_model"
  if [ -d "$FINAL_MODEL" ]; then
    echo "Copying final_model → current_checkpoint_100..."
    cp -r "$FINAL_MODEL" "$TARGET_CHECKPOINT"
    echo "✅ Checkpoint saved: $TARGET_CHECKPOINT"
  else
    echo "WARNING: final_model not found at $FINAL_MODEL"
    # Fall back to current_checkpoint if final_model is missing
    if [ -d "${WORKING_OUTPUT_DIR}/current_checkpoint" ]; then
      cp -r "${WORKING_OUTPUT_DIR}/current_checkpoint" "$TARGET_CHECKPOINT"
      echo "✅ Saved from current_checkpoint: $TARGET_CHECKPOINT"
    fi
  fi
else
  echo "❌ Training failed — checkpoint not saved"
  echo "Logs: ${FRODI_PROJECT_DIR}/scripts/logs/frodi_dpo_sp_grpo_100_${SLURM_JOB_ID}.err"
fi

if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE
