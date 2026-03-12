#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
# NOTE: KTAE adds ~10% overhead for chi-squared computation
#SBATCH -J frodi-exp-ktae
#SBATCH -o $HOME/lagom/scripts/logs/frodi_exp_neurips_ktae_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_exp_neurips_ktae_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRODI Experiment: EXP-NEURIPS-KTAE
# Key-Token Advantage Estimation for Token-Level RLHF
# ============================================================================
#
# EXPERIMENT DESCRIPTION:
#   Tests Key-Token Advantage Estimation (KTAE) for fine-grained credit
#   assignment during GRPO training. KTAE uses chi-squared statistical
#   analysis to identify "critical tokens" that correlate with success/failure.
#
# Based on: "Key-Token Advantage Estimation for Token-Level RLHF"
#           Wei Sun, Wen Yang, Pu Jian et al. (CAS), arXiv 2025
#
# KEY ALGORITHM:
#   1. For each token position t across K=4 GRPO samples:
#      - Build 2x2 contingency table: (token_present x outcome_success)
#      - Compute chi-squared: chi2 = (ad-bc)^2 * n / ((a+b)(c+d)(a+c)(b+d))
#   2. Convert to importance weights: w_t = softmax(sqrt(chi2))
#   3. Blend with GRPO advantages: A_KTAE = A_GRPO * ((1-alpha) + alpha * w_t)
#
# KEY PARAMETERS:
#   - ktae_alpha = 0.5 (blend coefficient)
#   - min_samples_for_chi2 = 4 (minimum for valid chi-squared test)
#   - importance_temperature = 1.0 (softmax temperature)
#   - reward_threshold = "median" (binarization method)
#   - token_importance_clip = [0.1, 3.0] (weight bounds)
#
# EXPECTED BEHAVIOR:
#   - ~10% slower training due to chi-squared computation
#   - Reduced reward hacking through fine-grained credit assignment
#   - Better learning signal for long responses
#   - Improved accuracy with same training budget
#
# OUTPUT STRUCTURE:
#   $PROJECT_DIR/frodi_data/exp_checkpoints/exp_neurips_ktae/
#   ├── best_model/               # Best by training reward
#   ├── final_model/              # End of training model
#   ├── checkpoint/               # Periodic checkpoint
#   ├── metrics/
#   │   ├── training_metrics.csv
#   │   ├── ktae_metrics.jsonl    # KTAE-specific metrics
#   │   └── pending_eval_checkpoints.jsonl
#   └── training_summary.json
#
# COMPARISON WITH BASELINE:
#   Run baseline first (frodi_grpo_swedish.sh), then this experiment.
#   Compare EuroEval scores and training rewards to measure KTAE effect.
#   Key metrics to compare:
#   - avg_chi2_statistic: How much token variation correlates with outcome
#   - critical_token_ratio: Fraction of tokens with high importance
#   - importance_entropy: Uniformity of importance weights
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
export FRODI_EXPERIMENT="exp_neurips_ktae"

APPTAINER_ENV="$PROJECT_DIR/env.sif"
FRODI_PROJECT_DIR="$HOME/lagom"
DATA_DIR="$PROJECT_DIR/frodi_data"
LOGS_DIR="${FRODI_PROJECT_DIR}/logs"
OUTPUTS_DIR="${DATA_DIR}/exp_checkpoints/exp_neurips_ktae"

# Path to base model for GRPO training
BASE_MODEL_PATH="${DATA_DIR}/Qwen/Qwen3-1.7B"

# Optional: Resume from checkpoint
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

mkdir -p "$LOGS_DIR" "$OUTPUTS_DIR" $HOME/lagom/scripts/logs

echo "=================================================="
echo "FRODI Experiment: EXP-NEURIPS-KTAE"
echo "Key-Token Advantage Estimation for Token-Level RLHF"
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
echo "KTAE Configuration:"
echo "  KTAE: ENABLED"
echo "  Alpha (blend coefficient): 0.5"
echo "  Min Samples for Chi2: 4"
echo "  Importance Temperature: 1.0"
echo "  Reward Threshold: median"
echo "  Token Importance Clip: [0.1, 3.0]"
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
  nvidia-smi dmon -s pucmt -d 10 -o DT -f "${LOGS_DIR}/gpu_dmon_exp_neurips_ktae_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

echo "=================================================="
echo "Starting FRODI EXP-NEURIPS-KTAE Training"
echo "=================================================="

cd "$FRODI_PROJECT_DIR"

# Build Python command with experiment-specific pipeline runner
PYTHON_CMD="python run_pipeline_swedish_exp_neurips_ktae.py --phase grpo --base-model-path $BASE_MODEL_PATH"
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
echo "FRODI EXP-NEURIPS-KTAE Training Completed"
echo "=================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
  echo "GRPO training with KTAE completed successfully!"
  echo ""
  echo "=================================================="
  echo "EXPERIMENT RESULTS"
  echo "=================================================="
  echo ""
  echo "Output directory: $OUTPUTS_DIR"
  echo ""
  echo "Key files to review:"
  echo "  - Training metrics: $OUTPUTS_DIR/metrics/training_metrics.csv"
  echo "  - KTAE metrics: $OUTPUTS_DIR/metrics/ktae_metrics.jsonl"
  echo "  - Training summary: $OUTPUTS_DIR/training_summary.json"
  echo ""
  echo "KTAE-specific metrics to analyze:"
  echo "  - avg_chi2_statistic: Average chi-squared across token positions"
  echo "  - max_chi2_statistic: Maximum chi-squared (most critical token)"
  echo "  - importance_entropy: Uniformity of importance weights"
  echo "  - critical_token_ratio: Fraction of tokens with high importance"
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
else
  echo "GRPO training with KTAE failed with exit code: $EXIT_CODE"
  echo "Check error logs: $HOME/lagom/scripts/logs/frodi_exp_neurips_ktae_${SLURM_JOB_ID}.err"
fi

# Stop GPU monitoring
if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE
