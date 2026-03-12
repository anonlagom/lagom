#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --job-name=eval_adp_pwr
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=8:00:00
#SBATCH --output=$PROJECT_DIR/euroeval/logs/adp_pwr_%j.out
#SBATCH --error=$PROJECT_DIR/euroeval/logs/adp_pwr_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ==================== Configuration ====================
REPO_DIR="/home/YOUR_USERNAME/euroeval-test"
RESULTS_JSON="${REPO_DIR}/results/checkpoint_exp_progress.json"
OUTPUT_PLOTS_DIR="${REPO_DIR}/results/checkpoint_exp_plots"

# Adaptive Power checkpoint directory
ADP_PWR_DIR="$PROJECT_DIR/frodi_data/exp_checkpoints/exp_neurips_adaptive_power"

# EuroEval paths
EUROEVAL_BASE="$PROJECT_DIR/euroeval"
CACHE_DIR="${EUROEVAL_BASE}/.euroeval_cache"
RESULTS_DIR="${EUROEVAL_BASE}/results"
LOGS_DIR="${EUROEVAL_BASE}/logs"
APPTAINER_ENV="$PROJECT_DIR/euroeval.sif"

# ==================== Environment ====================
export HF_HOME="${CACHE_DIR}/model_cache"
export HF_DATASETS_CACHE="${CACHE_DIR}/datasets"
export EUROEVAL_CACHE_DIR="$CACHE_DIR"
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export PYTORCH_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"

mkdir -p "$LOGS_DIR" "$RESULTS_DIR" "$OUTPUT_PLOTS_DIR"

# ==================== Job Info ====================
echo "============================================================"
echo "GRPO + Adaptive Power Evaluation: iter_200, iter_300"
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo ""
echo "NOTE: iter_100 was not saved for this experiment"
echo ""
echo "Checkpoints to evaluate:"
echo "  - iter_200 (best_model): $ADP_PWR_DIR/best_model"
echo "  - iter_300 (final_model): $ADP_PWR_DIR/final_model"
echo "============================================================"

nvidia-smi || true

# ==================== Define Checkpoints ====================
# Format: iteration,checkpoint_path
declare -a CHECKPOINTS=(
    "200,$ADP_PWR_DIR/best_model"
    "300,$ADP_PWR_DIR/final_model"
)

# ==================== Run Evaluations ====================
cd "$RESULTS_DIR"

for item in "${CHECKPOINTS[@]}"; do
    IFS=',' read -r iteration checkpoint_path <<< "$item"
    
    echo ""
    echo "============================================================"
    echo "Evaluating: adp_pwr iteration $iteration"
    echo "Path: $checkpoint_path"
    echo "Time: $(date)"
    echo "============================================================"
    
    if [ ! -d "$checkpoint_path" ]; then
        echo "ERROR: Checkpoint not found: $checkpoint_path"
        continue
    fi
    
    apptainer exec --nv \
        --pwd "$RESULTS_DIR" \
        --env HF_TOKEN="${HF_TOKEN:-}" \
        --env HF_HOME="$HF_HOME" \
        --env HF_DATASETS_CACHE="$HF_DATASETS_CACHE" \
        --env EUROEVAL_CACHE_DIR="$CACHE_DIR" \
        --env HF_HUB_OFFLINE="$HF_HUB_OFFLINE" \
        --env TRANSFORMERS_OFFLINE="$TRANSFORMERS_OFFLINE" \
        --env PYTORCH_ALLOC_CONF="$PYTORCH_ALLOC_CONF" \
        --env SSL_CERT_FILE="" \
        --env REQUESTS_CA_BUNDLE="" \
        --env CURL_CA_BUNDLE="" \
        "$APPTAINER_ENV" \
        euroeval \
            --model "$checkpoint_path" \
            --language sv \
            --cache-dir "$CACHE_DIR" \
            --evaluate-val-split \
            --trust-remote-code \
            --save-results \
            --num-iterations 3 \
            --batch-size 16 \
            --verbose
    
    echo "Evaluation exit code: $?"
done

# ==================== Parse Results and Update JSON ====================
echo ""
echo "============================================================"
echo "Parsing results and updating JSON..."
echo "============================================================"

cd "$REPO_DIR"

python3 << 'PYTHON_SCRIPT'
import json
import os
from datetime import datetime

RESULTS_JSON = '/home/YOUR_USERNAME/euroeval-test/results/checkpoint_exp_progress.json'
EUROEVAL_RESULTS = '$PROJECT_DIR/euroeval/results/euroeval_benchmark_results.jsonl'
ADP_PWR_DIR = "$PROJECT_DIR/frodi_data/exp_checkpoints/exp_neurips_adaptive_power"

# Mapping: iteration -> checkpoint path
CHECKPOINTS = {
    200: f"{ADP_PWR_DIR}/best_model",
    300: f"{ADP_PWR_DIR}/final_model"
}

SWEDISH_DATASETS = {
    "swerec": {"metric": "test_mcc"},
    "scala-sv": {"metric": "test_mcc"},
    "suc3": {"metric": "test_micro_f1_no_misc"},
    "scandiqa-sv": {"metric": "test_f1"},
    "mmlu-sv": {"metric": "test_mcc"},
    "hellaswag-sv": {"metric": "test_mcc"},
}

with open(RESULTS_JSON, 'r') as f:
    progress_data = json.load(f)

if not os.path.exists(EUROEVAL_RESULTS):
    print(f"Warning: EuroEval results file not found: {EUROEVAL_RESULTS}")
else:
    all_results = []
    with open(EUROEVAL_RESULTS, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    all_results.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    
    for iteration, checkpoint_path in CHECKPOINTS.items():
        scores = {}
        
        for record in all_results:
            model_path = record.get("model", "")
            
            # Match on checkpoint path
            if checkpoint_path not in model_path:
                continue
            
            if not record.get("validation_split", False):
                continue
            
            if "sv" not in record.get("dataset_languages", []):
                continue
            
            dataset = record.get("dataset", "")
            if dataset in SWEDISH_DATASETS:
                metric_key = SWEDISH_DATASETS[dataset]["metric"]
                metric_value = record.get("results", {}).get("total", {}).get(metric_key)
                metric_se = record.get("results", {}).get("total", {}).get(f"{metric_key}_se", 0)
                
                if metric_value is not None:
                    scores[dataset] = {
                        "value": metric_value,
                        "se": metric_se,
                        "metric": metric_key
                    }
        
        if scores:
            aggregate = sum(s["value"] for s in scores.values()) / len(scores)
            
            eval_data = {
                "iteration": iteration,
                "checkpoint_path": checkpoint_path,
                "timestamp": datetime.now().isoformat(),
                "status": "completed",
                "scores": scores,
                "aggregate_score": aggregate
            }
            
            progress_data["runs"]["adp_pwr"]["evaluations"][str(iteration)] = eval_data
            print(f"Updated adp_pwr iter_{iteration}: {len(scores)} datasets, aggregate={aggregate:.2f}")
        else:
            print(f"No validation results found for adp_pwr iter_{iteration}")

progress_data["metadata"]["last_updated"] = datetime.now().isoformat()
with open(RESULTS_JSON, 'w') as f:
    json.dump(progress_data, f, indent=2)

print(f"\nSaved results to: {RESULTS_JSON}")
PYTHON_SCRIPT

# ==================== Generate Plots ====================
echo ""
echo "============================================================"
echo "Generating plots..."
echo "============================================================"

apptainer exec "$APPTAINER_ENV" python3 "$REPO_DIR/scripts/plot_checkpoint_progress.py" \
    --input "$RESULTS_JSON" \
    --output-dir "$OUTPUT_PLOTS_DIR"

# ==================== Completion ====================
echo ""
echo "============================================================"
echo "Adaptive Power Evaluation Completed"
echo "============================================================"
echo "End time: $(date)"
echo ""
echo "Results: $RESULTS_JSON"
echo "Plots: $OUTPUT_PLOTS_DIR"
echo ""
echo "✅ Evaluation completed!"
