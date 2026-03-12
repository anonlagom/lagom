#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
# NOTE: Config is set for 40GB GPUs (batch_size=4). For 80GB GPUs, increase to batch_size=8
#SBATCH -J frodi-grpo-euroeval
#SBATCH -o $HOME/lagom/scripts/logs/frodi_grpo_euroeval_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_grpo_euroeval_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRÓÐI Phase 2: GRPO Self-Play RL for Swedish (EuroEval-Aligned)
# ============================================================================
# This script runs Phase 2 (GRPO) using EuroEval training data as the primary
# task source, with adaptive self-play integration based on per-task mastery.
#
#   - Student: Qwen/Qwen3-1.7B base model
#   - Judge: mistralai/Mistral-Small-3.1-24B-Instruct-2503
#   - Primary data: EuroEval Swedish training sets (sentiment, NER, acceptability,
#     reading comprehension, commonsense, knowledge)
#   - Secondary data: Self-play tasks for mastered EuroEval types (corpus-based)
#   - Container: env.sif (for GRPO training)
#
# ADAPTIVE CURRICULUM:
#   - EuroEval tasks always >= 50% of task buffer
#   - Self-play unlocks after 70% overall EuroEval accuracy
#   - Per-task mastery at 80% accuracy gates which types get self-play
#   - Self-play ratio = (n_mastered_core / 5) * 50%
#   - EuroEval sampling weighted 3x toward unmastered task types
#
# CHECKPOINTS (persistent every eval_interval iterations):
#   outputs/.../checkpoints/iter_100/
#   outputs/.../checkpoints/iter_200/
#   ...
#   outputs/.../best_model/          # Best by training reward
#   outputs/.../final_model/         # End of training
#
# METRICS (CSV, suitable for paper plots):
#   metrics/iteration_metrics.csv     # Per log_interval: reward, KL, mastery, etc.
#   metrics/euroeval_task_accuracy.csv # Per-task accuracy & mastery transitions
#   metrics/training_progress.csv     # Per eval_interval checkpoint summary
#
# MONITORING:
#   tail -f scripts/logs/frodi_grpo_euroeval_*.out
# ============================================================================

# Environment
export PYTHONPATH="${PYTHONPATH:-}:$HOME/lagom"
export HF_DATASETS_CACHE="$PROJECT_DIR/.huggingface_cache/datasets"
export HF_HOME="$PROJECT_DIR/.huggingface_cache"

if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARNING: HF_TOKEN is not set; access to private/gated models may fail."
fi

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"
export TRANSFORMERS_VERBOSITY="info"
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDNN_V8_API_ENABLED=1

export FRODI_SWEDISH=1

APPTAINER_ENV="$PROJECT_DIR/env.sif"
FRODI_PROJECT_DIR="$HOME/lagom"
DATA_DIR="$PROJECT_DIR/frodi_data"
LOGS_DIR="${FRODI_PROJECT_DIR}/logs"
OUTPUTS_DIR="${FRODI_PROJECT_DIR}/outputs"

# Path to base model for GRPO training
BASE_MODEL_PATH="${DATA_DIR}/Qwen/Qwen3-1.7B"

# Optional: Resume from checkpoint
# Example: RESUME_CHECKPOINT="/path/to/checkpoints/iter_300" sbatch frodi_grpo_swedish_euroeval.sh
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

mkdir -p "$LOGS_DIR" "$OUTPUTS_DIR" $HOME/lagom/scripts/logs

echo "=================================================="
echo "FRÓÐI Phase 2: Swedish GRPO (EuroEval-Aligned)"
echo "=================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Container: $APPTAINER_ENV"
echo "Project directory: $FRODI_PROJECT_DIR"
echo "Data directory: $DATA_DIR"
echo "KD Model: $BASE_MODEL_PATH"
if [ -n "$RESUME_CHECKPOINT" ]; then
  echo "Resume Checkpoint: $RESUME_CHECKPOINT"
fi
echo "=================================================="
echo ""
echo "Training Configuration:"
if [ -n "$RESUME_CHECKPOINT" ]; then
  echo "  Mode: RESUMING from checkpoint"
  echo "  Resume from: $RESUME_CHECKPOINT"
else
  echo "  Mode: Starting fresh"
  echo "  Base Model: $BASE_MODEL_PATH"
fi
echo "  Judge Model: mistralai/Mistral-Small-3.1-24B-Instruct-2503"
echo "  Primary data: EuroEval Swedish training sets"
echo "  Self-play: adaptive (unlocks at 70% overall, per-task at 80%)"
echo "=================================================="

# Check checkpoint/model availability
if [ -n "$RESUME_CHECKPOINT" ]; then
  if [ ! -d "$RESUME_CHECKPOINT" ]; then
    echo "ERROR: Resume checkpoint not found at $RESUME_CHECKPOINT"
    exit 1
  fi
  echo "Found resume checkpoint at $RESUME_CHECKPOINT"
else
  if [ ! -d "$BASE_MODEL_PATH" ]; then
    echo "ERROR: Base model not found at $BASE_MODEL_PATH"
    echo "Set BASE_MODEL_PATH to a valid model directory or HuggingFace model ID"
    exit 1
  fi
  echo "Found base model at $BASE_MODEL_PATH"
fi

# Check EuroEval training data
EUROEVAL_DIR="$PROJECT_DIR/euroeval/train_sets/sv"
echo "Checking EuroEval training data..."
if [ -d "$EUROEVAL_DIR" ]; then
  echo "Found EuroEval dir: $EUROEVAL_DIR"
  ls -la "$EUROEVAL_DIR"/*.json 2>/dev/null | wc -l | xargs -I{} echo "  {} JSON files found"
else
  echo "WARNING: EuroEval training data not found at $EUROEVAL_DIR"
fi

# Monolingual data (optional, used only for pretraining loss anti-forgetting)
echo "Checking monolingual data (optional, for pretraining loss)..."
[ -f "$DATA_DIR/swedish_monolingual.txt" ] && echo "Found swedish_monolingual.txt" || echo "NOTE: swedish_monolingual.txt not found (pretraining loss disabled)"

echo ""
echo "GPU Information:"
nvidia-smi || true

# Start GPU monitoring
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Starting GPU power/util logging (10s interval)"
  nvidia-smi dmon -s pucmt -d 10 -o DT -f "${LOGS_DIR}/gpu_dmon_grpo_euroeval_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

echo "=================================================="
echo "Starting FRÓÐI Swedish GRPO EuroEval Training"
echo "=================================================="

cd "$FRODI_PROJECT_DIR"

# Build Python command — uses the EuroEval pipeline entry point
PYTHON_CMD="python run_pipeline_swedish_euro.py --phase grpo --base-model-path $BASE_MODEL_PATH"
if [ -n "$RESUME_CHECKPOINT" ]; then
  PYTHON_CMD="$PYTHON_CMD --resume-from $RESUME_CHECKPOINT"
fi

srun apptainer exec --nv \
  --env HF_TOKEN="$HF_TOKEN" \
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

echo "=================================================="
echo "FRÓÐI Swedish GRPO EuroEval Training Completed"
echo "=================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
  echo "GRPO EuroEval training completed successfully!"
  echo ""
  echo "=================================================="
  echo "SAVED CHECKPOINTS"
  echo "=================================================="
  echo ""
  echo "Persistent checkpoints (every 100 iterations):"
  ls -d outputs/self_play_rl_swedish/checkpoints/iter_* 2>/dev/null || echo "  (none found)"
  echo ""
  echo "Best model (by training reward): outputs/self_play_rl_swedish/best_model/"
  echo "Final model: outputs/self_play_rl_swedish/final_model/"
  echo ""
  echo "=================================================="
  echo "METRICS (for paper plots)"
  echo "=================================================="
  echo ""
  echo "  iteration_metrics.csv      - reward, KL, mastery per 5 iterations"
  echo "  euroeval_task_accuracy.csv  - per-task accuracy, mastery transitions"
  echo "  training_progress.csv       - checkpoint-level summary"
  echo ""
  echo "Location: outputs/self_play_rl_swedish/metrics/"
else
  echo "GRPO EuroEval training failed with exit code: $EXIT_CODE"
  echo "Check error logs: $HOME/lagom/scripts/logs/frodi_grpo_euroeval_${SLURM_JOB_ID}.err"
fi

# Stop GPU monitoring
if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE
