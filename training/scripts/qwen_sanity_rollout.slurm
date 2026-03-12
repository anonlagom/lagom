#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -J qwen-sanity
#SBATCH -o $HOME/lagom/scripts/logs/qwen_sanity_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/qwen_sanity_%j.err

set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$HOME/lagom"
export HF_DATASETS_CACHE="$PROJECT_DIR/.huggingface_cache/datasets"
export HF_HOME="$PROJECT_DIR/.huggingface_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"
export TRANSFORMERS_VERBOSITY="info"
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDNN_V8_API_ENABLED=1

APPTAINER_ENV="$PROJECT_DIR/env.sif"
FRODI_PROJECT_DIR="$HOME/lagom"
LOGS_DIR="${FRODI_PROJECT_DIR}/scripts/logs"

mkdir -p "$LOGS_DIR"

echo "=================================================="
echo "QWEN SANITY JOB"
echo "=================================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Container: $APPTAINER_ENV"
echo "Project directory: $FRODI_PROJECT_DIR"
echo "HF Cache: $HF_HOME"
echo "=================================================="

echo "GPU Information:"
nvidia-smi || true

cd "$FRODI_PROJECT_DIR"

# Run the sanity rollout via Apptainer so env matches training
srun apptainer exec --nv \
  --env HF_TOKEN="$HF_TOKEN" \
  --env HF_HOME="$HF_HOME" \
  --env HF_DATASETS_CACHE="$HF_DATASETS_CACHE" \
  --env PYTORCH_CUDA_ALLOC_CONF="$PYTORCH_CUDA_ALLOC_CONF" \
  --env PYTHONPATH="$PYTHONPATH" \
  --env CUDA_LAUNCH_BLOCKING="$CUDA_LAUNCH_BLOCKING" \
  --env TORCH_CUDNN_V8_API_ENABLED="$TORCH_CUDNN_V8_API_ENABLED" \
  "$APPTAINER_ENV" \
  python scripts/qwen_sanity_rollout.py --model-id "Qwen/Qwen2.5-1.5B-Instruct" --attn-impl "flash_attention_2" --max-new-tokens 128 --temperature 0.7 --top-p 0.9 --eager-fallback

EXIT_CODE=$?

echo "=================================================="
echo "QWEN SANITY JOB COMPLETE"
echo "=================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

exit $EXIT_CODE


