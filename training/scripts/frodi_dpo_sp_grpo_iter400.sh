#!/bin/bash
#SBATCH -A berzelius-2026-50
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH -J frodi-dpo-sp-grpo-iter400
#SBATCH -o $HOME/lagom/scripts/logs/frodi_dpo_sp_grpo_iter400_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_dpo_sp_grpo_iter400_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRÓÐI: DPO → Self-Play GRPO  (iter 300 → iter 400)
#
# Resumes from current_checkpoint_300 and runs 100 more iterations.
# ALL output is written to iteration-400-storage/ — nothing in the main
# dpo_sp_grpo/ directory is touched.
# ============================================================================

FRODI_PROJECT_DIR="$HOME/lagom"
DATA_DIR="$PROJECT_DIR/frodi_data"
APPTAINER_ENV="$PROJECT_DIR/env.sif"
LOGS_DIR="${FRODI_PROJECT_DIR}/logs"

RESUME_CHECKPOINT="${DATA_DIR}/dpo_model/dpo_sp_grpo/current_checkpoint_300"
OUTPUT_DIR="${DATA_DIR}/dpo_model/dpo_sp_grpo/iteration-400-storage"

export PYTHONPATH="${PYTHONPATH:-}:${FRODI_PROJECT_DIR}"
export HF_HOME="$PROJECT_DIR/.huggingface_cache"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"
export TRANSFORMERS_VERBOSITY="info"
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDNN_V8_API_ENABLED=1
export FRODI_SWEDISH=1
export HF_HUB_OFFLINE=1

if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARNING: HF_TOKEN is not set"
fi

mkdir -p "$LOGS_DIR" "$OUTPUT_DIR" "${FRODI_PROJECT_DIR}/scripts/logs"

echo "=================================================="
echo "FRÓÐI: DPO → Self-Play GRPO (iter 300 → 400)"
echo "=================================================="
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $SLURMD_NODENAME"
echo "Start time:  $(date)"
echo "Resume from: $RESUME_CHECKPOINT"
echo "Output dir:  $OUTPUT_DIR"
echo "=================================================="

if [ ! -d "$RESUME_CHECKPOINT" ]; then
  echo "ERROR: Resume checkpoint not found: $RESUME_CHECKPOINT"
  exit 1
fi
echo "✓ Resume checkpoint found"

# Verify checkpoint_metadata.json exists and shows iteration 300
META="${RESUME_CHECKPOINT}/checkpoint_metadata.json"
if [ -f "$META" ]; then
  echo "Checkpoint metadata:"
  cat "$META"
else
  echo "WARNING: checkpoint_metadata.json not found — iteration count may be wrong"
fi

nvidia-smi || true

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi dmon -s pucmt -d 10 -o DT \
    -f "${LOGS_DIR}/gpu_dmon_dpo_sp_grpo_iter400_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

echo ""
echo "Starting training (100 iterations: 301 → 400)..."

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
  --env HF_HUB_OFFLINE="$HF_HUB_OFFLINE" \
  "$APPTAINER_ENV" \
  python run_pipeline_dpo_sp_grpo.py \
    --dpo-model-path "$RESUME_CHECKPOINT" \
    --resume-from "$RESUME_CHECKPOINT" \
    --iterations 400 \
    --output-dir "$OUTPUT_DIR"

EXIT_CODE=$?

echo ""
echo "=================================================="
echo "Training finished (exit $EXIT_CODE) — $(date)"
echo "=================================================="

if [ $EXIT_CODE -eq 0 ]; then
  echo "✅ Training completed successfully"
  echo ""
  echo "Saved models:"
  echo "  Best model:   ${OUTPUT_DIR}/best_model/"
  echo "  Final model:  ${OUTPUT_DIR}/final_model/"
  echo ""
  echo "Persistent checkpoints:"
  ls -d "${OUTPUT_DIR}/checkpoints/"* 2>/dev/null \
    | sort \
    || echo "  (none found)"
else
  echo "❌ Training failed (exit $EXIT_CODE)"
  echo "Logs: ${FRODI_PROJECT_DIR}/scripts/logs/frodi_dpo_sp_grpo_iter400_${SLURM_JOB_ID}.err"
  echo ""
  if [ -d "${OUTPUT_DIR}/emergency_checkpoint" ]; then
    echo "Emergency checkpoint found — resume with:"
    echo "  RESUME_CHECKPOINT=${OUTPUT_DIR}/emergency_checkpoint \\"
    echo "    sbatch scripts/frodi_dpo_sp_grpo_iter400.sh"
  fi
fi

if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE
