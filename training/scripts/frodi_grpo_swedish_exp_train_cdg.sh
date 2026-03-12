#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
# NOTE: CDG increases training time ~2x due to multi-turn episodes
#SBATCH -J frodi-exp-cdg
#SBATCH -o $HOME/lagom/scripts/logs/frodi_exp_train_cdg_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_exp_train_cdg_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRODI Experiment: EXP-TRAIN-CDG
# Critic-Discernment Game for Reasoning Verification
# ============================================================================
#
# EXPERIMENT DESCRIPTION:
#   Tests the Critic-Discernment Game (CDG) training approach where:
#   1. Prover generates initial answer
#   2. Critic (helpful or misleading) provides feedback
#   3. Prover revises answer based on feedback
#   4. Game-theoretic rewards computed based on correctness transitions
#
# Based on: "Improving Rationality in the Reasoning Process of LMs Through
#           Self-Playing Game"
#
# KEY PARAMETERS:
#   - max_turns = 2 (initial + 1 revision round)
#   - helpful_critic_ratio = 0.5 (50% helpful, 50% misleading)
#   - prover_correct_bonus = 0.3 (bonus for initial correctness)
#   - ReST filtering enabled (keep top 80% of episodes)
#
# EXPECTED BEHAVIOR:
#   - ~2x slower training due to multi-turn episode generation
#   - Improved reasoning robustness
#   - Better error detection and correction
#   - Resistance to misleading prompts
#
# OUTPUT STRUCTURE:
#   $PROJECT_DIR/frodi_data/exp_checkpoints/exp_train_cdg/
#   ├── best_model/               # Best by training reward
#   ├── final_model/              # End of training model
#   ├── current_checkpoint/       # Rolling checkpoint
#   ├── metrics/
#   │   ├── training_progress.csv
#   │   ├── cdg_metrics.jsonl     # CDG-specific metrics
#   │   └── euroeval_*.jsonl
#   └── training_summary.json
#
# COMPARISON WITH BASELINE:
#   Run baseline first (frodi_grpo_swedish.sh), then this experiment.
#   Compare EuroEval scores and training rewards to measure CDG effect.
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
export FRODI_EXPERIMENT="exp_train_cdg"

APPTAINER_ENV="$PROJECT_DIR/env.sif"
FRODI_PROJECT_DIR="$HOME/lagom"
DATA_DIR="$PROJECT_DIR/frodi_data"
LOGS_DIR="${FRODI_PROJECT_DIR}/logs"
OUTPUTS_DIR="${DATA_DIR}/exp_checkpoints/exp_train_cdg"

# Path to base model for GRPO training
BASE_MODEL_PATH="${DATA_DIR}/Qwen/Qwen3-1.7B"

# Optional: Resume from checkpoint
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

mkdir -p "$LOGS_DIR" "$OUTPUTS_DIR" $HOME/lagom/scripts/logs

echo "=================================================="
echo "FRODI Experiment: EXP-TRAIN-CDG"
echo "Critic-Discernment Game for Reasoning Verification"
echo "=================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Container: $APPTAINER_ENV"
echo "Project directory: $FRODI_PROJECT_DIR"
echo "Data directory: $DATA_DIR"
echo "Output directory: $OUTPUTS_DIR"
echo "KD Model: $BASE_MODEL_PATH"
if [ -n "$RESUME_CHECKPOINT" ]; then
  echo "Resume Checkpoint: $RESUME_CHECKPOINT"
fi
echo "=================================================="
echo ""
echo "Experiment Configuration:"
echo "  CDG: ENABLED"
echo "  Max Turns: 2"
echo "  Helpful Critic Ratio: 0.5"
echo "  Prover Correct Bonus: 0.3"
echo "  ReST Filtering: enabled (top 80%)"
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
echo "  Judge Model: Qwen/Qwen3-32B"
echo "  Iterations: 100 (ablation study)"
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

# Check data availability
echo "Checking Swedish data availability..."
[ -f "$DATA_DIR/swedish_monolingual.txt" ] && echo "Found swedish_monolingual.txt" || echo "WARNING: swedish_monolingual.txt not found"
[ -f "$DATA_DIR/seed_tasks.jsonl" ] && echo "Found seed_tasks.jsonl" || echo "WARNING: seed_tasks.jsonl not found"

echo ""
echo "GPU Information:"
nvidia-smi || true

# Start GPU monitoring
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Starting GPU power/util logging (10s interval)"
  nvidia-smi dmon -s pucmt -d 10 -o DT -f "${LOGS_DIR}/gpu_dmon_exp_train_cdg_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

echo "=================================================="
echo "Starting FRODI EXP-TRAIN-CDG Training"
echo "=================================================="

cd "$FRODI_PROJECT_DIR"

# Build Python command with experiment-specific pipeline runner
PYTHON_CMD="python run_pipeline_swedish_exp_train_cdg.py --phase grpo --base-model-path $BASE_MODEL_PATH"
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
  --env FRODI_EXPERIMENT="$FRODI_EXPERIMENT" \
  "$APPTAINER_ENV" \
  $PYTHON_CMD

EXIT_CODE=$?

echo "=================================================="
echo "FRODI EXP-TRAIN-CDG Training Completed"
echo "=================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
  echo "GRPO training with CDG completed successfully!"
  echo ""
  echo "=================================================="
  echo "EXPERIMENT RESULTS"
  echo "=================================================="
  echo ""
  echo "Output directory: $OUTPUTS_DIR"
  echo ""
  echo "Key files to review:"
  echo "  - Training progress: $OUTPUTS_DIR/metrics/training_progress.csv"
  echo "  - CDG metrics: $OUTPUTS_DIR/metrics/cdg_metrics.jsonl"
  echo "  - Training summary: $OUTPUTS_DIR/training_summary.json"
  echo ""
  echo "CDG-specific metrics to analyze:"
  echo "  - wrong_to_right: Episodes where critique improved answer"
  echo "  - right_to_wrong: Episodes where misleading critique fooled model"
  echo "  - avg_episode_quality: Overall episode quality score"
  echo ""
  echo "EuroEval results (when available):"
  echo "  cat $OUTPUTS_DIR/metrics/euroeval_grpo_progress.jsonl"
  echo ""
  echo "To compare with baseline:"
  echo "  python scripts/compare_experiments.py \\"
  echo "    --baseline ${DATA_DIR}/self_play_rl_swedish/metrics \\"
  echo "    --experiment $OUTPUTS_DIR/metrics"
  echo ""
  echo "=================================================="
  echo "SAVED MODELS"
  echo "=================================================="
  echo ""
  echo "Best model (by training reward): $OUTPUTS_DIR/best_model/"
  echo "Final model: $OUTPUTS_DIR/final_model/"
else
  echo "GRPO training with CDG failed with exit code: $EXIT_CODE"
  echo "Check error logs: $HOME/lagom/scripts/logs/frodi_exp_train_cdg_${SLURM_JOB_ID}.err"
fi

# Stop GPU monitoring
if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE
