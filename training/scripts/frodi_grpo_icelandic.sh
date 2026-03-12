#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
# NOTE: Config is set for 40GB GPUs (batch_size=4). For 80GB GPUs, increase to batch_size=8
#SBATCH -J frodi-grpo-icelandic
#SBATCH -o $HOME/lagom/scripts/logs/frodi_grpo_icelandic_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_grpo_icelandic_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRÓÐI Phase 2: GRPO Self-Play RL for Icelandic
# ============================================================================
# This script runs Phase 2 (GRPO) using:
#   - Student: Qwen/Qwen3-1.7B base model
#   - Judge: Qwen/Qwen3-32B
#   - Container: env.sif (for GRPO training)
#
# PARALLEL EVALUATION DURING TRAINING:
#   - At each eval_interval (default: 100 iterations), an sbatch job is submitted
#   - The evaluation job uses euroeval.sif to run EuroEval Icelandic benchmarks
#   - Evaluation runs IN PARALLEL on separate GPU resources while training continues
#   - Results are written to metrics/euroeval_grpo_progress.jsonl as they complete
#
# This approach solves the container mismatch issue:
#   - GRPO training: env.sif (PyTorch + Transformers)
#   - EuroEval: euroeval.sif (EuroEval dependencies)
#   Both run in parallel on different SLURM jobs!
#
# FEATURES:
#   - Real-time evaluation: See EuroEval scores during training
#   - Storage-efficient: only keeps best_model + final_model (not all checkpoints)
#   - Best model tracked by training reward during training
#   - Training progress tracking via CSV
#
# OUTPUT STRUCTURE:
#   outputs/self_play_rl_icelandic/
#   ├── best_model/               # Best by training reward (updated during training)
#   ├── final_model/              # End of training model
#   ├── current_checkpoint/       # Rolling checkpoint (deleted at end)
#   ├── eval_checkpoints/         # Iteration-specific checkpoints for evaluation
#   │   ├── iter_100/             # Preserved until eval completes (auto-cleaned)
#   │   ├── iter_200/             # ...
#   │   └── ...
#   ├── metrics/
#   │   ├── training_progress.csv           # Loss/reward over iterations
#   │   ├── pending_eval_checkpoints.jsonl  # Queue for EuroEval
#   │   ├── submitted_eval_jobs.jsonl       # Submitted EuroEval job IDs
#   │   ├── euroeval_grpo_progress.jsonl    # EuroEval results (populated as jobs complete)
#   │   └── euroeval_iter_*.jsonl           # Raw EuroEval output per iteration
#   └── training_summary.json     # Training summary
#
# CHECKPOINT LIFECYCLE:
#   1. At iteration 100: Copy current_checkpoint → eval_checkpoints/iter_100
#   2. Submit eval job pointing to eval_checkpoints/iter_100
#   3. Training continues, current_checkpoint gets overwritten at iter 200
#   4. Eval job runs on preserved eval_checkpoints/iter_100 (no race condition!)
#   5. Every 500 iterations: Clean up eval checkpoints for completed evaluations
#   6. Best checkpoint (by EuroEval score) is preserved
#
# MONITORING:
#   - Watch training: tail -f scripts/logs/frodi_grpo_icelandic_*.out
#   - Watch evaluations: tail -f scripts/logs/euroeval_*.out
#   - Check EuroEval progress: cat metrics/euroeval_grpo_progress.jsonl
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

export FRODI_ICELANDIC=1

APPTAINER_ENV="$PROJECT_DIR/env.sif"
FRODI_PROJECT_DIR="$HOME/lagom"
DATA_DIR="$PROJECT_DIR/frodi_data_icelandic"
LOGS_DIR="${FRODI_PROJECT_DIR}/logs"
OUTPUTS_DIR="${FRODI_PROJECT_DIR}/outputs"

# Path to base model for GRPO training
# The GRPO phase will teach the model Icelandic through self-play
BASE_MODEL_PATH="$PROJECT_DIR/frodi_data/Qwen/Qwen3-1.7B"

# Resume from checkpoint - set to latest available checkpoint
# To start fresh, set RESUME_CHECKPOINT="" before sbatch
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-$PROJECT_DIR/frodi_data_icelandic/self_play_rl_icelandic/eval_checkpoints/iter_200}"

mkdir -p "$LOGS_DIR" "$OUTPUTS_DIR" $HOME/lagom/scripts/logs

echo "=================================================="
echo "FRÓÐI Phase 2: Icelandic GRPO Self-Play RL"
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
echo "  Judge Model: Qwen/Qwen3-32B"
echo "=================================================="

# Check checkpoint/model availability
if [ -n "$RESUME_CHECKPOINT" ]; then
  if [ ! -d "$RESUME_CHECKPOINT" ]; then
    echo "ERROR: Resume checkpoint not found at $RESUME_CHECKPOINT"
    exit 1
  fi
  echo "✓ Found resume checkpoint at $RESUME_CHECKPOINT"
else
  if [ ! -d "$BASE_MODEL_PATH" ]; then
    echo "ERROR: Base model not found at $BASE_MODEL_PATH"
    echo "Set BASE_MODEL_PATH to a valid model directory or HuggingFace model ID"
    exit 1
  fi
  echo "✓ Found base model at $BASE_MODEL_PATH"
fi

# Check data availability
echo "Checking Icelandic data availability..."
[ -f "$DATA_DIR/icelandic_monolingual.txt" ] && echo "✓ Found icelandic_monolingual.txt" || echo "WARNING: icelandic_monolingual.txt not found"
[ -f "$DATA_DIR/seed_tasks.jsonl" ] && echo "✓ Found seed_tasks.jsonl" || echo "WARNING: seed_tasks.jsonl not found"

echo ""
echo "GPU Information:"
nvidia-smi || true

# Start GPU monitoring
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Starting GPU power/util logging (10s interval)"
  nvidia-smi dmon -s pucmt -d 10 -o DT -f "${LOGS_DIR}/gpu_dmon_grpo_icelandic_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

echo "=================================================="
echo "Starting FRÓÐI Icelandic GRPO Training"
echo "=================================================="

cd "$FRODI_PROJECT_DIR"

# Build Python command with optional resume argument
PYTHON_CMD="python run_pipeline_icelandic.py --phase grpo --base-model-path $BASE_MODEL_PATH"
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
  --env FRODI_ICELANDIC="$FRODI_ICELANDIC" \
  "$APPTAINER_ENV" \
  $PYTHON_CMD

EXIT_CODE=$?

echo "=================================================="
echo "FRÓÐI Icelandic GRPO Training Completed"
echo "=================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
  echo "✅ GRPO training completed successfully!"
  echo ""
  echo "=================================================="
  echo "EVALUATION STATUS"
  echo "=================================================="
  echo ""
  echo "EuroEval jobs were submitted in parallel during training."
  echo "Check submitted jobs: ${DATA_DIR}/self_play_rl_icelandic/metrics/submitted_eval_jobs.jsonl"
  echo ""
  echo "View EuroEval results as they complete:"
  echo "  cat ${DATA_DIR}/self_play_rl_icelandic/metrics/euroeval_grpo_progress.jsonl"
  echo ""
  echo "Check evaluation job status:"
  echo "  squeue -u \$USER | grep euroeval"
  echo ""
  echo "If any evaluation jobs are still pending/running, wait for completion."
  echo ""
  echo "=================================================="
  echo "SAVED MODELS"
  echo "=================================================="
  echo ""
  echo "Best model (by training reward): ${DATA_DIR}/self_play_rl_icelandic/best_model/"
  echo "Final model: ${DATA_DIR}/self_play_rl_icelandic/final_model/"
  echo ""
  echo "=================================================="
  echo "OPTIONAL: Re-run failed evaluations"
  echo "=================================================="
  echo ""
  echo "If some evaluation jobs failed, you can re-run them:"
  echo "  sbatch scripts/run_grpo_euroeval.sh"
  echo ""
  echo "Generate progress plots:"
  echo "  python /home/YOUR_USERNAME/evaluation/scripts/plot_grpo_progress.py \\"
  echo "    --results-dir ${DATA_DIR}/self_play_rl_icelandic/metrics \\"
  echo "    --output-dir /home/YOUR_USERNAME/evaluation/results/grpo_progress"
else
  echo "❌ GRPO training failed with exit code: $EXIT_CODE"
  echo "Check error logs: $HOME/lagom/scripts/logs/frodi_grpo_icelandic_${SLURM_JOB_ID}.err"
fi

# Stop GPU monitoring
if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE
