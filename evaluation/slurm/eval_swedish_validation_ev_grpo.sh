#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --job-name=eval_sv_val_ev_grpo
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=$PROJECT_DIR/euroeval/logs/sv_val_ev_grpo_%j.out
#SBATCH --error=$PROJECT_DIR/euroeval/logs/sv_val_ev_grpo_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ==================== Configuration ====================
REPO_DIR="/home/YOUR_USERNAME/euroeval-test"
RESULTS_JSON="${REPO_DIR}/results/swedish_validation_ev_grpo.json"

CHECKPOINTS_BASE="$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints"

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
echo "Swedish EuroEval VALIDATION SET: EV-GRPO 1.7B (iter 100-900)"
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo ""
echo "Checkpoints: iter_100 through iter_900"
echo "Base path: $CHECKPOINTS_BASE"
echo "Results JSON: $RESULTS_JSON"
echo "NOTE: Evaluating on VALIDATION set (no --evaluate-test-split)"
echo "============================================================"

nvidia-smi || true

# ==================== Run Evaluations ====================
cd "$RESULTS_DIR"

ITERATIONS=(100 200 300 400 500 600 700 800 900)

for iter in "${ITERATIONS[@]}"; do
    model_path="${CHECKPOINTS_BASE}/iter_${iter}"

    echo ""
    echo "============================================================"
    echo "Evaluating: EV-GRPO iter_${iter} (validation set)"
    echo "Path: $model_path"
    echo "Time: $(date)"
    echo "============================================================"

    if [ ! -d "$model_path" ]; then
        echo "ERROR: Model not found: $model_path"
        continue
    fi

    # No --evaluate-test-split => runs on validation set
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
            --model "$model_path" \
            --language sv \
            --cache-dir "$CACHE_DIR" \
            --trust-remote-code \
            --save-results \
            --num-iterations 3 \
            --batch-size 16 \
            --verbose

    echo "Evaluation exit code for iter_${iter}: $?"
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

RESULTS_JSON = '/home/YOUR_USERNAME/euroeval-test/results/swedish_validation_ev_grpo.json'
EUROEVAL_RESULTS = '$PROJECT_DIR/euroeval/results/euroeval_benchmark_results.jsonl'
CHECKPOINTS_BASE = '$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints'

ITERATIONS = [100, 200, 300, 400, 500, 600, 700, 800, 900]

ITER_COLORS = {
    100: "#B8D4E3",
    200: "#8FBDD9",
    300: "#3A86FF",
    400: "#2A7ABF",
    500: "#1E6DAD",
    600: "#155E9A",
    700: "#0D4F87",
    800: "#074074",
    900: "#023161",
}

SWEDISH_DATASETS = {
    "swerec":      {"metric": "test_mcc",             "display": "SweRec (Sentiment)"},
    "scala-sv":    {"metric": "test_mcc",             "display": "ScaLA-SV (Linguistic)"},
    "suc3":        {"metric": "test_micro_f1_no_misc", "display": "SUC3 (NER)"},
    "scandiqa-sv": {"metric": "test_f1",              "display": "ScandiQA-SV (Reading)"},
    "mmlu-sv":     {"metric": "test_mcc",             "display": "MMLU-SV (Knowledge)"},
    "hellaswag-sv":{"metric": "test_mcc",             "display": "HellaSwag-SV (Reasoning)"},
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

    for iteration in ITERATIONS:
        model_id = f"ev_grpo_iter_{iteration}"
        model_path = f"{CHECKPOINTS_BASE}/iter_{iteration}"
        scores = {}

        for record in all_results:
            if model_path not in record.get("model", ""):
                continue
            # Validation split records have validation_split == True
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
                        "metric": metric_key,
                        "display_name": SWEDISH_DATASETS[dataset]["display"]
                    }

        if scores:
            aggregate = sum(s["value"] for s in scores.values()) / len(scores)
            results_data["models"][model_id] = {
                "name": f"EV-GRPO iter_{iteration}",
                "description": f"EV-GRPO checkpoint at iteration {iteration}",
                "model_path": model_path,
                "model_size": "1.7B",
                "color": ITER_COLORS[iteration],
                "timestamp": datetime.now().isoformat(),
                "status": "completed",
                "split": "validation",
                "scores": scores,
                "aggregate_score": aggregate,
                "num_datasets": len(scores)
            }
            print(f"Updated {model_id}: {len(scores)} datasets, aggregate={aggregate:.2f}")
        else:
            print(f"No validation results found for {model_id}")

    results_data["metadata"]["last_updated"] = datetime.now().isoformat()
    with open(RESULTS_JSON, 'w') as f:
        json.dump(results_data, f, indent=2)
    print(f"\nSaved results to: {RESULTS_JSON}")
PYTHON_SCRIPT

echo ""
echo "============================================================"
echo "EV-GRPO validation evaluation completed at $(date)"
echo "Results: $RESULTS_JSON"
echo "============================================================"
