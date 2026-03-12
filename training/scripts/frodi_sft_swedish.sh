#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH -J frodi-sft-swedish
#SBATCH -o $HOME/lagom/scripts/logs/frodi_sft_swedish_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/frodi_sft_swedish_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ============================================================================
# FRÓÐI SFT Stage: Knowledge Distillation from CPT Checkpoint
# ============================================================================
# This script runs ONLY the SFT stage using:
#   - Student: CPT checkpoint (already trained on Swedish)
#   - Teacher: Qwen/Qwen3-32B (for soft labels)
#
# ANTI-FORGETTING MEASURES:
#   - Replay buffer (15% pretraining data)
#   - KL regularization to reference model
#   - Lower learning rate (2e-5) with 10% warmup
#   - Diverse task types (QA, MMLU-style, translation, summarization)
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

# Path to CPT checkpoint (already trained)
CPT_MODEL_PATH="${DATA_DIR}/Qwen/Qwen3-1.7B"

mkdir -p "$LOGS_DIR" "$OUTPUTS_DIR" $HOME/lagom/scripts/logs

echo "=================================================="
echo "FRÓÐI SFT Stage: Swedish Knowledge Distillation"
echo "=================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Container: $APPTAINER_ENV"
echo "Project directory: $FRODI_PROJECT_DIR"
echo "Data directory: $DATA_DIR"
echo "HF Cache: $HF_HOME"
echo "=================================================="
echo ""
echo "Training Configuration:"
echo "  Student Model: $CPT_MODEL_PATH (CPT checkpoint)"
echo "  Teacher Model: Qwen/Qwen3-32B (for soft labels)"
echo "  Stage: SFT only (CPT already completed)"
echo ""
echo "Anti-Forgetting Measures (Memory Optimized):"
echo "  - Batch size: 4 (reduced from 8)"
echo "  - Gradient accumulation: 16 (maintains effective batch = 64)"
echo "  - Replay buffer: 10% pretraining data per batch"
echo "  - KL regularization: 0.05 weight (every 4 steps)"
echo "  - Learning rate: 2e-5 with 10% warmup"
echo "  - Diverse tasks: QA, MMLU, translation, summarization"
echo "  - Gradient checkpointing: enabled"
echo "=================================================="

# Check CPT model availability
if [ ! -d "$CPT_MODEL_PATH" ]; then
  echo "ERROR: CPT checkpoint not found at $CPT_MODEL_PATH"
  echo "Please ensure the CPT stage has been completed."
  exit 1
fi
echo "✓ Found CPT checkpoint at $CPT_MODEL_PATH"

# Check data availability
echo "Checking Swedish data availability..."
[ -f "$DATA_DIR/swedish_monolingual.txt" ] && echo "✓ Found swedish_monolingual.txt" || echo "WARNING: swedish_monolingual.txt not found"
[ -f "$DATA_DIR/english_monolingual.txt" ] && echo "✓ Found english_monolingual.txt" || echo "WARNING: english_monolingual.txt not found"
[ -f "$DATA_DIR/seed_tasks.jsonl" ] && echo "✓ Found seed_tasks.jsonl" || echo "WARNING: seed_tasks.jsonl not found"
[ -f "$DATA_DIR/parallel_translation_sv_en.jsonl" ] && echo "✓ Found parallel_translation_sv_en.jsonl" || echo "WARNING: parallel_translation_sv_en.jsonl not found"

echo ""
echo "GPU Information:"
nvidia-smi || true

# Start GPU monitoring
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "Starting GPU power/util logging (10s interval)"
  nvidia-smi dmon -s pucmt -d 10 -o DT -f "${LOGS_DIR}/gpu_dmon_sft_${SLURM_JOB_ID}.csv" >/dev/null 2>&1 &
  GPU_DMON_PID=$!
fi

echo "=================================================="
echo "Starting FRÓÐI Swedish SFT Training"
echo "=================================================="

cd "$FRODI_PROJECT_DIR"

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
  python run_sft_from_cpt.py --cpt-model-path "$CPT_MODEL_PATH"

EXIT_CODE=$?

echo "=================================================="
echo "FRÓÐI Swedish SFT Training Completed"
echo "=================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

if [ $EXIT_CODE -eq 0 ]; then
  echo "✅ SFT training completed successfully!"
  echo "Check outputs in: ${DATA_DIR}/outputs"
  echo "Trained model saved as: frodi-swedish-student-kd-v2"
  echo ""
  echo "Next step: Run Phase 2 (GRPO) with:"
  echo "  sbatch scripts/frodi_grpo_swedish.sh"
else
  echo "❌ SFT training failed with exit code: $EXIT_CODE"
  echo "Check error logs: $HOME/lagom/scripts/logs/frodi_sft_swedish_${SLURM_JOB_ID}.err"
fi

echo "=================================================="
echo "Final Output Structure:"
echo "=================================================="
ls -la "${DATA_DIR}/outputs/" || true

# Stop GPU monitoring
if [ -n "${GPU_DMON_PID:-}" ]; then
  kill "$GPU_DMON_PID" 2>/dev/null || true
fi

exit $EXIT_CODE

