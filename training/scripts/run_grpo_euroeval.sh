#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH -J frodi-grpo-eval
#SBATCH -o $HOME/lagom/scripts/logs/frodi_grpo_eval_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_grpo_eval_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRÓÐI GRPO Post-Training EuroEval Evaluation
# ============================================================================
# This script runs EuroEval Swedish validation on GRPO training models.
# Must be run AFTER GRPO training completes (frodi_grpo_swedish.sh).
#
# Uses euroeval.sif container (separate from env.sif used for GRPO training).
#
# STORAGE-EFFICIENT MODE:
#   - Only evaluates best_model and final_model (not all checkpoints)
#   - Updates model metadata with EuroEval scores
#   - Compares training-reward-best vs final to confirm best choice
#
# OUTPUT:
#   - EuroEval scores added to best_model/best_model_metadata.json
#   - EuroEval scores added to final_model/model_metadata.json
#   - Progress tracking in euroeval_grpo_progress.jsonl
#   - CSV results for easy analysis
# ============================================================================

# Configuration
DATA_DIR="$PROJECT_DIR/frodi_data"
GRPO_OUTPUT_DIR="${DATA_DIR}/self_play_rl_swedish"
METRICS_DIR="${GRPO_OUTPUT_DIR}/metrics"
EUROEVAL_CACHE="$PROJECT_DIR/euroeval/.euroeval_cache"
EUROEVAL_CONTAINER="$PROJECT_DIR/euroeval.sif"
FRODI_PROJECT_DIR="$HOME/lagom"

# EuroEval parameters
NUM_ITERATIONS="${NUM_ITERATIONS:-1}"  # 1 for speed, 3 for stability
BATCH_SIZE="${BATCH_SIZE:-16}"

# Environment
export HF_HOME="${EUROEVAL_CACHE}/model_cache"
export HF_DATASETS_CACHE="${EUROEVAL_CACHE}/datasets"
export EUROEVAL_CACHE_DIR="$EUROEVAL_CACHE"
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export PYTORCH_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"

if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARNING: HF_TOKEN is not set; access to private/gated models may fail."
fi

mkdir -p $HOME/lagom/scripts/logs

echo "=================================================="
echo "FRÓÐI GRPO Post-Training EuroEval Evaluation"
echo "=================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Container: $EUROEVAL_CONTAINER"
echo "GRPO Output: $GRPO_OUTPUT_DIR"
echo "Metrics directory: $METRICS_DIR"
echo "EuroEval iterations: $NUM_ITERATIONS"
echo "Batch size: $BATCH_SIZE"
echo "=================================================="

# Check if GRPO training has completed
PENDING_FILE="${METRICS_DIR}/pending_eval_checkpoints.jsonl"
if [ ! -f "$PENDING_FILE" ]; then
  echo "ERROR: No pending checkpoints found at $PENDING_FILE"
  echo "Run GRPO training first: sbatch scripts/frodi_grpo_swedish.sh"
  exit 1
fi

CHECKPOINT_COUNT=$(wc -l < "$PENDING_FILE")
echo "Found $CHECKPOINT_COUNT checkpoints to evaluate"

echo ""
echo "GPU Information:"
nvidia-smi || true

echo ""
echo "=================================================="
echo "Starting EuroEval Evaluation"
echo "=================================================="

cd "$FRODI_PROJECT_DIR"

apptainer exec --nv \
  --pwd "$FRODI_PROJECT_DIR" \
  --env HF_TOKEN="${HF_TOKEN:-}" \
  --env HF_HOME="$HF_HOME" \
  --env HF_DATASETS_CACHE="$HF_DATASETS_CACHE" \
  --env EUROEVAL_CACHE_DIR="$EUROEVAL_CACHE" \
  --env HF_HUB_OFFLINE="$HF_HUB_OFFLINE" \
  --env TRANSFORMERS_OFFLINE="$TRANSFORMERS_OFFLINE" \
  --env PYTORCH_ALLOC_CONF="$PYTORCH_ALLOC_CONF" \
  --env PYTHONPATH="$FRODI_PROJECT_DIR" \
  "$EUROEVAL_CONTAINER" \
  python scripts/evaluate_grpo_checkpoints.py \
    --metrics-dir "$METRICS_DIR" \
    --output-dir "$GRPO_OUTPUT_DIR" \
    --cache-dir "$EUROEVAL_CACHE" \
    --num-iterations "$NUM_ITERATIONS" \
    --batch-size "$BATCH_SIZE"

EXIT_CODE=$?

echo ""
echo "=================================================="
echo "EuroEval Evaluation Completed"
echo "=================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
  echo "✅ Evaluation completed successfully!"
  echo ""
  echo "Models evaluated:"
  echo "  - Best model: ${GRPO_OUTPUT_DIR}/best_model"
  echo "  - Final model: ${GRPO_OUTPUT_DIR}/final_model"
  echo ""
  echo "Results:"
  echo "  - Progress: ${METRICS_DIR}/euroeval_grpo_progress.jsonl"
  echo "  - CSV: ${METRICS_DIR}/euroeval_progress.csv"
  echo ""
  echo "Check model metadata for EuroEval scores:"
  echo "  cat ${GRPO_OUTPUT_DIR}/best_model/best_model_metadata.json"
  echo "  cat ${GRPO_OUTPUT_DIR}/final_model/model_metadata.json"
  echo ""
  echo "Generate plots (if you have training_progress.csv from multiple iterations):"
  echo "  python /home/YOUR_USERNAME/evaluation/scripts/plot_grpo_progress.py \\"
  echo "    --results-dir $METRICS_DIR \\"
  echo "    --output-dir /home/YOUR_USERNAME/evaluation/results/grpo_progress"
else
  echo "❌ Evaluation failed with exit code: $EXIT_CODE"
  echo "Check error logs: $HOME/lagom/scripts/logs/frodi_grpo_eval_${SLURM_JOB_ID}.err"
fi

exit $EXIT_CODE

