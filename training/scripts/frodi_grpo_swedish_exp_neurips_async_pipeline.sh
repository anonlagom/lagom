#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH -J frodi-async-pipe
#SBATCH -o $HOME/lagom/scripts/logs/frodi_exp_neurips_async_pipeline_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_exp_neurips_async_pipeline_%j.err
# CRITICAL: Send SIGTERM 90 seconds before job kill for graceful checkpoint save
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRODI Experiment: EXP-NEURIPS-ASYNC-PIPELINE
# Asynchronous Pipelined KTAE Training for Berzelius HPC Compliance
# ============================================================================
#
# PROBLEM ADDRESSED:
#   Previous KTAE job (15060847) was terminated at 75W moving average power,
#   below the 90W threshold. Root cause: sequential execution where GPU idles
#   during CPU-heavy KTAE computation phases.
#
# SOLUTION: ASYNC PIPELINE
#   - Producer thread: Generates rollouts for iteration N+1
#   - Consumer (main): Computes policy gradients for iteration N
#   - Both run concurrently, overlapping GPU idle time
#   - Power padding keeps GPU busy during I/O phases
#
# KEY OPTIMIZATIONS:
#   1. ASYNC ROLLOUT: Background thread generates next batch
#   2. FROZEN REFERENCE: No deepcopy, saves 15-30s and ~3GB VRAM
#   3. POWER PADDING: Background matmul during I/O
#   4. SIGNAL HANDLING: Graceful checkpoint on SIGTERM
#
# EXPECTED BEHAVIOR:
#   - GPU utilization >80% (vs ~50% in sequential mode)
#   - Power draw >100W sustained (vs 75W average in previous job)
#   - Iteration time ~300s (vs ~580s in sequential mode)
#
# OUTPUT STRUCTURE:
#   $PROJECT_DIR/frodi_data/exp_checkpoints/exp_neurips_async_pipeline/
#   ├── best_model/               # Best by training reward
#   ├── final_model/              # End of training model
#   ├── checkpoint/               # Periodic checkpoint
#   ├── rolling_checkpoint/       # Rolling checkpoint (overwritten)
#   ├── emergency_checkpoint/     # SIGTERM checkpoint (if killed)
#   ├── metrics/
#   │   ├── training_metrics.csv
#   │   ├── ktae_metrics.jsonl
#   │   └── pending_eval_checkpoints.jsonl
#   └── training_summary.json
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
export FRODI_EXPERIMENT="exp_neurips_async_pipeline"

APPTAINER_ENV="$PROJECT_DIR/env.sif"
FRODI_PROJECT_DIR="$HOME/lagom"
DATA_DIR="$PROJECT_DIR/frodi_data"
LOGS_DIR="${FRODI_PROJECT_DIR}/logs"
OUTPUTS_DIR="${DATA_DIR}/exp_checkpoints/exp_neurips_async_pipeline"

# Path to base model for GRPO training
BASE_MODEL_PATH="${DATA_DIR}/Qwen/Qwen3-1.7B"

# Optional: Resume from checkpoint
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"

mkdir -p "$LOGS_DIR" "$OUTPUTS_DIR" $HOME/lagom/scripts/logs

echo "==================================================="
echo "FRODI Experiment: EXP-NEURIPS-ASYNC-PIPELINE"
echo "Asynchronous Pipeline for Berzelius HPC Compliance"
echo "==================================================="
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
echo "==================================================="
echo ""
echo "Pipeline Optimizations:"
echo "  Async Rollout Generation: ENABLED"
echo "  Frozen Reference (no deepcopy): ENABLED"
echo "  Power Padding: ENABLED"
echo "  Signal Handling (SIGTERM@90): ENABLED"
echo ""
echo "KTAE Configuration:"
echo "  KTAE: ENABLED"
echo "  Alpha (blend coefficient): 0.5"
echo "  Min Samples for Chi2: 4"
echo "  Zero-sync GPU computation: ENABLED"
echo "==================================================="
echo ""
echo "Training Configuration:"
if [ -n "$RESUME_CHECKPOINT" ]; then
  echo "  Mode: RESUMING from checkpoint"
  echo "  Resume from: $RESUME_CHECKPOINT"
else
  echo "  Mode: Starting fresh"
  echo "  Base Model: $BASE_MODEL_PATH"
fi
echo "  Judge Model: Qwen/Qwen3-32B (on cuda:1)"
echo "  Student Model: cuda:0"
echo "  Iterations: 300"
echo "  Batch Size: 8"
echo "  GRPO Group Size: 4"
echo "  Expected iteration time: ~300s (vs 580s sequential)"
echo "==================================================="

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
  nvidia-smi dmon -s pucmt -d 10 -o DT -f "${LOGS_DIR}/gpu_dmon_exp_neurips_async_pipeline_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

echo "==================================================="
echo "Starting FRODI EXP-NEURIPS-ASYNC-PIPELINE Training"
echo "==================================================="

cd "$FRODI_PROJECT_DIR"

# Build Python command with experiment-specific pipeline runner
PYTHON_CMD="python run_pipeline_swedish_exp_neurips_async_pipeline.py --phase grpo --base-model-path $BASE_MODEL_PATH"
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

echo "==================================================="
echo "FRODI EXP-NEURIPS-ASYNC-PIPELINE Training Completed"
echo "==================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
  echo "GRPO training with async pipeline completed successfully!"
  echo ""
  echo "==================================================="
  echo "EXPERIMENT RESULTS"
  echo "==================================================="
  echo ""
  echo "Output directory: $OUTPUTS_DIR"
  echo ""
  echo "Key files to review:"
  echo "  - Training metrics: $OUTPUTS_DIR/metrics/training_metrics.csv"
  echo "  - KTAE metrics: $OUTPUTS_DIR/metrics/ktae_metrics.jsonl"
  echo "  - Training summary: $OUTPUTS_DIR/training_summary.json"
  echo ""
  echo "Pipeline metrics to analyze:"
  echo "  - rollout_time_s: Time spent generating rollouts"
  echo "  - loss_time_s: Time spent computing gradients"
  echo "  - total_time_s: Should be ~max(rollout, loss), not sum"
  echo ""
  echo "Power metrics (if GPU monitoring ran):"
  echo "  cat ${LOGS_DIR}/gpu_dmon_exp_neurips_async_pipeline_${SLURM_JOB_ID}.csv"
  echo ""
  echo "EuroEval results (when available):"
  echo "  cat $OUTPUTS_DIR/metrics/pending_eval_checkpoints.jsonl"
  echo ""
  echo "==================================================="
  echo "SAVED MODELS"
  echo "==================================================="
  echo ""
  echo "Best model (by training reward): $OUTPUTS_DIR/best_model/"
  echo "Final model: $OUTPUTS_DIR/final_model/"
elif [ $EXIT_CODE -eq 130 ] || [ $EXIT_CODE -eq 137 ] || [ $EXIT_CODE -eq 143 ]; then
  # Exit codes for SIGINT (130), SIGKILL (137), SIGTERM (143)
  echo "Training interrupted by signal"
  echo ""
  echo "==================================================="
  echo "EMERGENCY CHECKPOINT"
  echo "==================================================="
  echo ""
  echo "If SIGTERM was received, check for emergency checkpoint:"
  echo "  ls -la $OUTPUTS_DIR/emergency_checkpoint/"
  echo ""
  echo "To resume from emergency checkpoint:"
  echo "  RESUME_CHECKPOINT=$OUTPUTS_DIR/emergency_checkpoint sbatch scripts/frodi_grpo_swedish_exp_neurips_async_pipeline.sh"
  echo ""
  echo "Or resume from rolling checkpoint:"
  echo "  RESUME_CHECKPOINT=$OUTPUTS_DIR/rolling_checkpoint sbatch scripts/frodi_grpo_swedish_exp_neurips_async_pipeline.sh"
else
  echo "GRPO training with async pipeline failed with exit code: $EXIT_CODE"
  echo "Check error logs: $HOME/lagom/scripts/logs/frodi_exp_neurips_async_pipeline_${SLURM_JOB_ID}.err"
fi

# Stop GPU monitoring
if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE
