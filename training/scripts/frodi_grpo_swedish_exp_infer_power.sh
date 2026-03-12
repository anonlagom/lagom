#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
# NOTE: Power sampling increases inference time ~10x, so we keep 24h limit
# but expect fewer iterations to complete
#SBATCH -J frodi-exp-power
#SBATCH -o $HOME/lagom/scripts/logs/frodi_exp_infer_power_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_exp_infer_power_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRODI Experiment: EXP-INFER-POWER
# Power Sampling Inference-Time Optimization
# ============================================================================
#
# EXPERIMENT DESCRIPTION:
#   Tests inference-time power sampling optimization during GRPO rollouts.
#   Based on: "Power Sampling: Training-Free Language Model Reasoning via
#   Power Distribution" (arXiv:2510.14901v1)
#
# KEY PARAMETERS:
#   - alpha = 4.0 (power exponent)
#   - block_size = 192 (MCMC block size)
#   - n_mcmc = 10 (MCMC iterations per block)
#   - use_annealing = true (gradual alpha increase)
#
# EXPECTED BEHAVIOR:
#   - ~10x slower generation due to MCMC refinement
#   - Improved sample quality and reasoning accuracy
#   - Higher acceptance rates indicate successful refinement
#
# OUTPUT STRUCTURE:
#   $PROJECT_DIR/frodi_data/exp_checkpoints/exp_infer_power/
#   ├── best_model/               # Best by training reward
#   ├── final_model/              # End of training model
#   ├── current_checkpoint/       # Rolling checkpoint
#   ├── metrics/
#   │   ├── training_progress.csv
#   │   ├── power_sampling_metrics.jsonl  # MCMC performance tracking
#   │   └── euroeval_*.jsonl
#   └── training_summary.json
#
# COMPARISON WITH BASELINE:
#   Run baseline first (frodi_grpo_swedish.sh), then this experiment.
#   Compare EuroEval scores and training rewards to measure power sampling effect.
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
export FRODI_EXPERIMENT="exp_infer_power"

APPTAINER_ENV="$PROJECT_DIR/env.sif"
FRODI_PROJECT_DIR="$HOME/lagom"
DATA_DIR="$PROJECT_DIR/frodi_data"
LOGS_DIR="${FRODI_PROJECT_DIR}/logs"
OUTPUTS_DIR="${DATA_DIR}/exp_checkpoints/exp_infer_power"

# Path to base model for GRPO training
BASE_MODEL_PATH="${DATA_DIR}/Qwen/Qwen3-1.7B"

# Optional: Resume from checkpoint
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

mkdir -p "$LOGS_DIR" "$OUTPUTS_DIR" $HOME/lagom/scripts/logs

echo "=================================================="
echo "FRODI Experiment: EXP-INFER-POWER"
echo "Power Sampling Inference-Time Optimization"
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
echo "  Power Sampling: ENABLED"
echo "  Alpha: 4.0"
echo "  Block Size: 192"
echo "  MCMC Iterations: 10"
echo "  Annealing: true"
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
  nvidia-smi dmon -s pucmt -d 10 -o DT -f "${LOGS_DIR}/gpu_dmon_exp_infer_power_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

echo "=================================================="
echo "Starting FRODI EXP-INFER-POWER Training"
echo "=================================================="

cd "$FRODI_PROJECT_DIR"

# Build Python command with experiment-specific pipeline runner
PYTHON_CMD="python run_pipeline_swedish_exp_infer_power.py --phase grpo --base-model-path $BASE_MODEL_PATH"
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
echo "FRODI EXP-INFER-POWER Training Completed"
echo "=================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
  echo "GRPO training with power sampling completed successfully!"
  echo ""
  echo "=================================================="
  echo "EXPERIMENT RESULTS"
  echo "=================================================="
  echo ""
  echo "Output directory: $OUTPUTS_DIR"
  echo ""
  echo "Key files to review:"
  echo "  - Training progress: $OUTPUTS_DIR/metrics/training_progress.csv"
  echo "  - Power sampling metrics: $OUTPUTS_DIR/metrics/power_sampling_metrics.jsonl"
  echo "  - Training summary: $OUTPUTS_DIR/training_summary.json"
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
  echo "GRPO training with power sampling failed with exit code: $EXIT_CODE"
  echo "Check error logs: $HOME/lagom/scripts/logs/frodi_exp_infer_power_${SLURM_JOB_ID}.err"
fi

# Stop GPU monitoring
if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE
