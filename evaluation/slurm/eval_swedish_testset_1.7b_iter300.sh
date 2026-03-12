#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --job-name=eval_sv_test_iter300
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=$PROJECT_DIR/euroeval/logs/sv_test_1.7b_iter300_%j.out
#SBATCH --error=$PROJECT_DIR/euroeval/logs/sv_test_1.7b_iter300_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ==================== Configuration ====================
REPO_DIR="/home/YOUR_USERNAME/euroeval-test"
RESULTS_JSON="${REPO_DIR}/results/swedish_testset_results.json"

CHECKPOINTS_BASE="$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints"
MODEL_PATH="${CHECKPOINTS_BASE}/iter_300"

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

mkdir -p "$LOGS_DIR" "$RESULTS_DIR"

# ==================== Job Info ====================
echo "============================================================"
echo "Swedish EuroEval TEST SET Evaluation: iter_300 only"
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo "Model: $MODEL_PATH"
echo "============================================================"

nvidia-smi || true

# ==================== Run Evaluation ====================
cd "$RESULTS_DIR"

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
        --model "$MODEL_PATH" \
        --language sv \
        --cache-dir "$CACHE_DIR" \
        --evaluate-test-split \
        --trust-remote-code \
        --save-results \
        --num-iterations 3 \
        --batch-size 16 \
        --verbose

echo "Evaluation exit code: $?"

# ==================== Parse Results and Update JSON ====================
echo ""
echo "Parsing results and updating JSON..."

cd "$REPO_DIR"

python3 << 'PYTHON_SCRIPT'
import json
import os
from datetime import datetime

RESULTS_JSON = '/home/YOUR_USERNAME/euroeval-test/results/swedish_testset_results.json'
EUROEVAL_RESULTS = '$PROJECT_DIR/euroeval/results/euroeval_benchmark_results.jsonl'
MODEL_PATH = '$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints/iter_300'

SWEDISH_DATASETS = {
    "swerec": {"metric": "test_mcc", "display": "SweRec (Sentiment)"},
    "scala-sv": {"metric": "test_mcc", "display": "ScaLA-SV (Linguistic)"},
    "suc3": {"metric": "test_micro_f1_no_misc", "display": "SUC3 (NER)"},
    "scandiqa-sv": {"metric": "test_f1", "display": "ScandiQA-SV (Reading)"},
    "mmlu-sv": {"metric": "test_mcc", "display": "MMLU-SV (Knowledge)"},
    "hellaswag-sv": {"metric": "test_mcc", "display": "HellaSwag-SV (Reasoning)"},
}

with open(RESULTS_JSON, 'r') as f:
    results_data = json.load(f)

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

    scores = {}
    for record in all_results:
        record_model_path = record.get("model", "")
        if MODEL_PATH not in record_model_path:
            continue
        if record.get("validation_split", False):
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
                    "metric": metric_key,
                    "display_name": SWEDISH_DATASETS[dataset]["display"]
                }

    if scores:
        aggregate = sum(s["value"] for s in scores.values()) / len(scores)
        results_data["models"]["grpo_iter_300"] = {
            "name": "GRPO Trained iter_300",
            "description": "GRPO checkpoint at iteration 300",
            "model_path": MODEL_PATH,
            "model_size": "1.7B",
            "color": "#3A86FF",
            "timestamp": datetime.now().isoformat(),
            "status": "completed",
            "split": "test",
            "scores": scores,
            "aggregate_score": aggregate,
            "num_datasets": len(scores)
        }
        print(f"Updated grpo_iter_300: {len(scores)} datasets, aggregate={aggregate:.2f}")
    else:
        print("No test results found for grpo_iter_300")

    results_data["metadata"]["last_updated"] = datetime.now().isoformat()
    with open(RESULTS_JSON, 'w') as f:
        json.dump(results_data, f, indent=2)
    print(f"Saved results to: {RESULTS_JSON}")
PYTHON_SCRIPT

echo ""
echo "============================================================"
echo "iter_300 evaluation completed at $(date)"
echo "============================================================"
