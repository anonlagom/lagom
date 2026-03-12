#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -J euroeval-checkpoint
#SBATCH -o $HOME/lagom/scripts/logs/euroeval_%j.out
#SBATCH -e $HOME/lagom/scripts/logs/euroeval_%j.err

# ============================================================================
# EuroEval Single Checkpoint Evaluation
# ============================================================================
# This script evaluates a single checkpoint during GRPO training.
# It is designed to be submitted as a dependent job from within the training loop.
#
# Usage:
#   sbatch --export=CHECKPOINT_PATH=/path/to/checkpoint,ITERATION=100 run_single_euroeval.sh
#
# Or called programmatically from Python:
#   subprocess.run(['sbatch', '--export=CHECKPOINT_PATH=...,ITERATION=...', 'scripts/run_single_euroeval.sh'])
# ============================================================================

set -euo pipefail

# Validate required environment variables
if [ -z "${CHECKPOINT_PATH:-}" ]; then
    echo "ERROR: CHECKPOINT_PATH environment variable not set"
    exit 1
fi

if [ -z "${ITERATION:-}" ]; then
    echo "WARNING: ITERATION not set, defaulting to 0"
    ITERATION=0
fi

# Configuration
EUROEVAL_CONTAINER="$PROJECT_DIR/euroeval.sif"
EUROEVAL_CACHE="$PROJECT_DIR/euroeval/.euroeval_cache"
RESULTS_DIR="$PROJECT_DIR/frodi_data/self_play_rl_swedish/metrics"
RESULTS_FILE="${RESULTS_DIR}/euroeval_iter_${ITERATION}.jsonl"

# HuggingFace settings
export HF_HOME="$PROJECT_DIR/.huggingface_cache"
export HF_DATASETS_CACHE="$PROJECT_DIR/.huggingface_cache/datasets"

echo "=================================================="
echo "EuroEval Checkpoint Evaluation"
echo "=================================================="
echo "Job ID: ${SLURM_JOB_ID:-local}"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Iteration: $ITERATION"
echo "Results file: $RESULTS_FILE"
echo "Start time: $(date)"
echo "=================================================="

# Check checkpoint exists
if [ ! -d "$CHECKPOINT_PATH" ]; then
    echo "ERROR: Checkpoint directory not found: $CHECKPOINT_PATH"
    exit 1
fi

# Create results directory
mkdir -p "$RESULTS_DIR"

# Run EuroEval
echo "Running EuroEval Swedish validation..."

srun apptainer exec --nv \
    --env HF_HOME="$HF_HOME" \
    --env HF_DATASETS_CACHE="$HF_DATASETS_CACHE" \
    --env HF_TOKEN="${HF_TOKEN:-}" \
    "$EUROEVAL_CONTAINER" \
    python -c "
import json
import sys
from pathlib import Path
from datetime import datetime

try:
    from euroeval import Benchmarker
    
    checkpoint_path = '$CHECKPOINT_PATH'
    iteration = $ITERATION
    results_file = '$RESULTS_FILE'
    cache_dir = '$EUROEVAL_CACHE'
    
    print(f'Evaluating checkpoint: {checkpoint_path}')
    print(f'Iteration: {iteration}')
    
    benchmarker = Benchmarker(
        results_path=results_file,
        cache_dir=cache_dir
    )
    
    # Run Swedish validation benchmark
    results = benchmarker.benchmark(
        model=checkpoint_path,
        language='sv',
        device='cuda',
        evaluate_val_split=True,
        trust_remote_code=True,
        save_results=True,
        verbose=True,
        num_iterations=1,  # Single iteration for speed
        batch_size=16
    )
    
    print('EuroEval completed successfully')
    
    # Parse and summarize results
    swedish_metrics = {
        'swerec': 'test_mcc',
        'scala-sv': 'test_mcc',
        'suc3': 'test_micro_f1_no_misc',
        'scandiqa-sv': 'test_f1',
        'swedn': 'test_bertscore',
        'mmlu-sv': 'test_mcc',
        'hellaswag-sv': 'test_mcc',
    }
    
    scores = {}
    results_path = Path(results_file)
    if results_path.exists():
        with open(results_path, 'r') as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                if 'sv' not in record.get('dataset_languages', []):
                    continue
                dataset = record.get('dataset', '')
                if dataset in swedish_metrics:
                    metric_key = swedish_metrics[dataset]
                    value = record.get('results', {}).get('total', {}).get(metric_key)
                    if value is not None:
                        scores[dataset] = float(value)
    
    if scores:
        import numpy as np
        aggregate = float(np.mean(list(scores.values())))
        
        # Write summary to progress file
        summary_file = Path('$RESULTS_DIR') / 'euroeval_grpo_progress.jsonl'
        summary = {
            'iteration': iteration,
            'timestamp': datetime.now().isoformat(),
            'checkpoint_path': checkpoint_path,
            'aggregate_score': aggregate,
            'scores': scores,
            'num_datasets': len(scores)
        }
        
        with open(summary_file, 'a') as f:
            f.write(json.dumps(summary) + '\\n')
        
        print(f'\\n=== Results Summary ===')
        print(f'Iteration: {iteration}')
        print(f'Aggregate Score: {aggregate:.4f}')
        for dataset, score in scores.items():
            print(f'  {dataset}: {score:.4f}')
        print(f'Results saved to: {summary_file}')
    else:
        print('WARNING: No Swedish benchmark scores found')
        
except Exception as e:
    print(f'ERROR: EuroEval failed: {e}')
    import traceback
    traceback.print_exc()
    sys.exit(1)
"

EXIT_CODE=$?

echo "=================================================="
echo "EuroEval Evaluation Complete"
echo "=================================================="
echo "Exit code: $EXIT_CODE"
echo "End time: $(date)"

exit $EXIT_CODE

