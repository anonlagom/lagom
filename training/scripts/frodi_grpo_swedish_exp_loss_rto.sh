#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH -J frodi-exp-rto
#SBATCH -o $HOME/lagom/scripts/logs/frodi_exp_loss_rto_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_exp_loss_rto_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRODI Experiment: EXP-LOSS-RTO
# Reinforced Token Optimization - DPO Meets PPO
# ============================================================================
#
# EXPERIMENT DESCRIPTION:
#   Tests token-level reward computation using DPO-derived implicit rewards.
#   Combines the best of DPO (stable, offline) and PPO (flexible, online) by
#   deriving per-token rewards from DPO and using them in PPO-style training.
#
#   Based on: "DPO Meets PPO: Token-level MDP for Language Model Alignment"
#
# KEY PARAMETERS:
#   - beta = 0.1 (DPO-derived reward scale)
#   - gamma = 0.99 (discount factor for GAE)
#   - gae_lambda = 0.95 (GAE bias-variance tradeoff)
#   - clip_range = 0.2 (PPO clipping)
#   - sequence_weight = 0.3 (30% sequence-level, 70% token-level loss)
#
# KEY DIFFERENCES FROM BASELINE:
#   1. Token-level implicit reward: r_t = beta * (log pi_ref - log pi_theta)
#   2. GAE advantages at token level instead of sequence level
#   3. PPO-style clipped surrogate objective
#   4. Hybrid loss combining sequence-level and token-level signals
#
# EXPECTED BEHAVIOR:
#   - Better credit assignment for long sequences
#   - More stable training than pure sequence-level GRPO
#   - PPO clipping prevents destructive updates
#   - Expected gain: +2-4% on EuroEval
#
# OUTPUT STRUCTURE:
#   $PROJECT_DIR/frodi_data/exp_checkpoints/exp_loss_rto/
#   ├── best_model/               # Best by training reward
#   ├── final_model/              # End of training model
#   ├── current_checkpoint/       # Rolling checkpoint
#   ├── metrics/
#   │   ├── training_metrics.csv
#   │   └── euroeval_*.jsonl
#   └── training_summary.json
#
# COMPARISON WITH BASELINE:
#   Run baseline first (frodi_grpo_swedish.sh), then this experiment.
#   Compare EuroEval scores and training rewards to measure RTO effect.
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
export FRODI_EXPERIMENT="exp_loss_rto"

APPTAINER_ENV="$PROJECT_DIR/env.sif"
FRODI_PROJECT_DIR="$HOME/lagom"
DATA_DIR="$PROJECT_DIR/frodi_data"
LOGS_DIR="${FRODI_PROJECT_DIR}/logs"
OUTPUTS_DIR="${DATA_DIR}/exp_checkpoints/exp_loss_rto"

# Path to base model for GRPO training
BASE_MODEL_PATH="${DATA_DIR}/Qwen/Qwen3-1.7B"

# Optional: Resume from checkpoint
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

mkdir -p "$LOGS_DIR" "$OUTPUTS_DIR" $HOME/lagom/scripts/logs

echo "=================================================="
echo "FRODI Experiment: EXP-LOSS-RTO"
echo "Reinforced Token Optimization - DPO Meets PPO"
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
echo "Experiment Configuration (RTO):"
echo "  Token-Level Rewards: ENABLED"
echo "  Beta (reward scale): 0.1"
echo "  Gamma (discount): 0.99"
echo "  GAE Lambda: 0.95"
echo "  PPO Clip Range: 0.2"
echo "  Hybrid Loss: 70% token + 30% sequence"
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
  nvidia-smi dmon -s pucmt -d 10 -o DT -f "${LOGS_DIR}/gpu_dmon_exp_loss_rto_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

echo "=================================================="
echo "Starting FRODI EXP-LOSS-RTO Training"
echo "=================================================="

cd "$FRODI_PROJECT_DIR"

# Build Python command with experiment-specific pipeline runner
PYTHON_CMD="python run_pipeline_swedish_exp_loss_rto.py --phase grpo --base-model-path $BASE_MODEL_PATH"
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
echo "FRODI EXP-LOSS-RTO Training Completed"
echo "=================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
  echo "GRPO training with RTO token-level rewards completed successfully!"
  echo ""
  echo "=================================================="
  echo "EXPERIMENT RESULTS"
  echo "=================================================="
  echo ""
  echo "Output directory: $OUTPUTS_DIR"
  echo ""
  echo "Key files to review:"
  echo "  - Training metrics: $OUTPUTS_DIR/metrics/training_metrics.csv"
  echo "  - Training summary: $OUTPUTS_DIR/training_summary.json"
  echo ""
  echo "Key RTO Metrics to examine:"
  echo "  - PPO clip rate (should be ~10-20%)"
  echo "  - Token reward distribution"
  echo "  - GAE advantage variance"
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
  echo "GRPO training with RTO failed with exit code: $EXIT_CODE"
  echo "Check error logs: $HOME/lagom/scripts/logs/frodi_exp_loss_rto_${SLURM_JOB_ID}.err"
fi

# Stop GPU monitoring
if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE
