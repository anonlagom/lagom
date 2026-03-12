#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
# NOTE: Adaptive power adds ~15% overhead for difficulty probe and MCMC
#SBATCH -J frodi-exp-adaptive-power
#SBATCH -o $HOME/lagom/scripts/logs/frodi_exp_neurips_adaptive_power_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_exp_neurips_adaptive_power_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRODI Experiment: EXP-NEURIPS-ADAPTIVE-POWER
# Difficulty-Adaptive Power Sampling for Inference-Time Reasoning
# ============================================================================
#
# EXPERIMENT DESCRIPTION:
#   Tests adaptive power sampling where the power exponent α is conditioned
#   on estimated prompt difficulty. Hard problems receive higher α (more
#   exploratory sampling) while easy problems receive lower α (more confident
#   sampling). This eliminates the need for per-task tuning of α.
#
# Based on: "Power Sampling Achieves Super-Human Performance in Reasoning"
#           Shiying He, Zhenfang Chen et al. (MIT-IBM), ICLR 2025
#
# KEY ALGORITHM:
#   1. Difficulty Probe: Lightweight neural network estimates P(success|x)
#      from prompt embedding via: probe(embed) -> sigmoid -> success_prob
#   2. Adaptive α: α(x) = α_max - (α_max - α_min) * P(success|x)
#      - Hard problems (low P(success)): α → α_max (e.g., 6.0)
#      - Easy problems (high P(success)): α → α_min (e.g., 2.0)
#   3. Adaptive MCMC steps: More steps for harder problems
#      - P(success) > 0.7: n_mcmc_min steps
#      - 0.3 < P(success) ≤ 0.7: (n_mcmc_min + n_mcmc_max) / 2 steps
#      - P(success) ≤ 0.3: n_mcmc_max steps
#   4. Power sampling via Metropolis-Hastings:
#      - Proposal: Sample from base model p(x)
#      - Acceptance: min(1, (p_new/p_old)^α)
#
# KEY PARAMETERS:
#   - alpha_min = 2.0 (for easy problems)
#   - alpha_max = 6.0 (for hard problems)
#   - n_mcmc_min = 3 (minimum MCMC steps)
#   - n_mcmc_max = 8 (maximum MCMC steps)
#   - block_size = 32 (tokens per MCMC block)
#   - difficulty_probe: Linear(hidden_size, 256) -> ReLU -> Linear(256, 1) -> Sigmoid
#   - probe_warmup_steps = 100 (steps before using adaptive α)
#
# EXPECTED BEHAVIOR:
#   - ~15% slower training due to difficulty estimation and MCMC
#   - Better performance on hard problems without hurting easy ones
#   - Automatic α tuning eliminates manual hyperparameter search
#   - Improved sample efficiency through targeted exploration
#
# OUTPUT STRUCTURE:
#   $PROJECT_DIR/frodi_data/exp_checkpoints/exp_neurips_adaptive_power/
#   ├── best_model/               # Best by training reward
#   ├── final_model/              # End of training model
#   ├── checkpoint/               # Periodic checkpoint
#   ├── difficulty_probe/         # Trained difficulty probe
#   ├── metrics/
#   │   ├── training_metrics.csv
#   │   ├── adaptive_power_metrics.jsonl  # Adaptive power metrics
#   │   └── pending_eval_checkpoints.jsonl
#   └── training_summary.json
#
# COMPARISON WITH BASELINE:
#   Run baseline first (frodi_grpo_swedish.sh), then this experiment.
#   Compare EuroEval scores and training rewards to measure adaptive power effect.
#   Key metrics to compare:
#   - avg_alpha: Average α used across prompts
#   - alpha_variance: How much α varies (should be high for diverse prompts)
#   - difficulty_probe_accuracy: How well probe predicts actual success
#   - hard_problem_accuracy: Accuracy on estimated-hard problems
#   - easy_problem_accuracy: Accuracy on estimated-easy problems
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
export FRODI_EXPERIMENT="exp_neurips_adaptive_power"

APPTAINER_ENV="$PROJECT_DIR/env.sif"
FRODI_PROJECT_DIR="$HOME/lagom"
DATA_DIR="$PROJECT_DIR/frodi_data"
LOGS_DIR="${FRODI_PROJECT_DIR}/logs"
OUTPUTS_DIR="${DATA_DIR}/exp_checkpoints/exp_neurips_adaptive_power"

# Path to base model for GRPO training
BASE_MODEL_PATH="${DATA_DIR}/Qwen/Qwen3-1.7B"

# Optional: Resume from checkpoint
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

mkdir -p "$LOGS_DIR" "$OUTPUTS_DIR" $HOME/lagom/scripts/logs

echo "=================================================="
echo "FRODI Experiment: EXP-NEURIPS-ADAPTIVE-POWER"
echo "Difficulty-Adaptive Power Sampling"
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
echo "Adaptive Power Configuration:"
echo "  Adaptive Power: ENABLED"
echo "  Alpha Min (easy): 2.0"
echo "  Alpha Max (hard): 6.0"
echo "  MCMC Steps Min: 2"
echo "  MCMC Steps Max: 10"
echo "  Block Size: 192"
echo "  Probe Warmup Steps: 100"
echo "  Probe Hidden Size: 256"
echo "  Probe Learning Rate: 1e-4"
echo "=================================================="
echo ""
echo "GPU Power Optimizations (Berzelius 90W Compliance):"
echo "  Dynamic Batching: ENABLED (group_similar strategy)"
echo "  Masked MCMC: ENABLED (run max iters, mask finished)"
echo "  Power-Safe Warmup: ENABLED (matmul at iter start)"
echo "  Async Metric Logging: ENABLED (non-blocking)"
echo "  Vectorized Difficulty Probing: ENABLED"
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
echo "  Iterations: 300 (fresh run comparison)"
echo "  Batch Size: 8"
echo "  GRPO Group Size: 4"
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
  nvidia-smi dmon -s pucmt -d 10 -o DT -f "${LOGS_DIR}/gpu_dmon_exp_neurips_adaptive_power_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

echo "=================================================="
echo "Starting FRODI EXP-NEURIPS-ADAPTIVE-POWER Training"
echo "=================================================="

cd "$FRODI_PROJECT_DIR"

# Build Python command with experiment-specific pipeline runner
PYTHON_CMD="python run_pipeline_swedish_exp_neurips_adaptive_power.py --phase grpo --base-model-path $BASE_MODEL_PATH"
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
echo "FRODI EXP-NEURIPS-ADAPTIVE-POWER Training Completed"
echo "=================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
  echo "GRPO training with Adaptive Power completed successfully!"
  echo ""
  echo "=================================================="
  echo "EXPERIMENT RESULTS"
  echo "=================================================="
  echo ""
  echo "Output directory: $OUTPUTS_DIR"
  echo ""
  echo "Key files to review:"
  echo "  - Training metrics: $OUTPUTS_DIR/metrics/training_metrics.csv"
  echo "  - Adaptive power metrics: $OUTPUTS_DIR/metrics/adaptive_power_metrics.jsonl"
  echo "  - Training summary: $OUTPUTS_DIR/training_summary.json"
  echo "  - Difficulty probe: $OUTPUTS_DIR/difficulty_probe/"
  echo ""
  echo "Adaptive Power-specific metrics to analyze:"
  echo "  - avg_alpha: Average power exponent used"
  echo "  - alpha_variance: Variance in power exponent (higher = more adaptation)"
  echo "  - avg_difficulty: Average estimated difficulty"
  echo "  - difficulty_probe_accuracy: Probe calibration accuracy"
  echo "  - hard_problem_accuracy: Performance on hard problems"
  echo "  - easy_problem_accuracy: Performance on easy problems"
  echo "  - avg_mcmc_steps: Average MCMC steps used"
  echo ""
  echo "EuroEval results (when available):"
  echo "  cat $OUTPUTS_DIR/metrics/pending_eval_checkpoints.jsonl"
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
  echo "Difficulty probe: $OUTPUTS_DIR/difficulty_probe/"
else
  echo "GRPO training with Adaptive Power failed with exit code: $EXIT_CODE"
  echo "Check error logs: $HOME/lagom/scripts/logs/frodi_exp_neurips_adaptive_power_${SLURM_JOB_ID}.err"
fi

# Stop GPU monitoring
if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE

