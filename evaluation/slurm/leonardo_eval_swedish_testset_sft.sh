#!/bin/bash
#SBATCH --account=YOUR_LEONARDO_ACCOUNT
#SBATCH --job-name=eval_sv_test_sft
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/logs/sv_test_sft_%j.out
#SBATCH --error=/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/logs/sv_test_sft_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail
trap 'echo "Error at line $LINENO at $(date)" >&2' ERR

# ==================== Configuration ====================
REPO_DIR="/leonardo/home/userexternal/YOUR_LEONARDO_USERNAME/euroeval-test"
RESULTS_JSON="${REPO_DIR}/results/leonardo_swedish_testset_results.json"

# Model to evaluate
MODEL_PATH="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroSFT/output/qwen3-1.7b-sft-swedish"

# EuroEval paths (work storage - near the container)
EUROEVAL_BASE="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval"
CACHE_DIR="${EUROEVAL_BASE}/.euroeval_cache"
RESULTS_DIR="${EUROEVAL_BASE}/results"
LOGS_DIR="${EUROEVAL_BASE}/logs"
CONTAINER="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/containers/euroeval.sif"

# ==================== Container detection ====================
if command -v singularity &>/dev/null; then
    CONTAINER_CMD="singularity"
elif command -v apptainer &>/dev/null; then
    CONTAINER_CMD="apptainer"
else
    echo "ERROR: Neither singularity nor apptainer found"
    exit 1
fi
echo "Using container runtime: $CONTAINER_CMD"

# ==================== Environment ====================
# Offline mode — Leonardo compute nodes have no internet.
# Datasets + Hub metadata pre-cached on login node via:
#   bash slurm/leonardo_precache_euroeval_data.sh

export SINGULARITYENV_HF_HOME="${CACHE_DIR}/model_cache"
export SINGULARITYENV_HF_DATASETS_CACHE="$CACHE_DIR"
export SINGULARITYENV_EUROEVAL_CACHE_DIR="$CACHE_DIR"
export SINGULARITYENV_HF_HUB_OFFLINE=1
export SINGULARITYENV_TRANSFORMERS_OFFLINE=1
export SINGULARITYENV_HF_TOKEN="${HF_TOKEN:-}"
export SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"
export SINGULARITYENV_SSL_CERT_FILE=""
export SINGULARITYENV_REQUESTS_CA_BUNDLE=""
export SINGULARITYENV_CURL_CA_BUNDLE=""

mkdir -p "$LOGS_DIR" "$RESULTS_DIR" "$CACHE_DIR"

# ==================== Job Info ====================
echo "============================================================"
echo "Swedish EuroEval TEST SET Evaluation: SFT 1.7B (Leonardo)"
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Container cmd: $CONTAINER_CMD"
echo "Start time: $(date)"
echo ""
echo "Model: $MODEL_PATH"
echo "Container: $CONTAINER"
echo "Cache dir: $CACHE_DIR"
echo ""
echo "NOTE: This evaluates on the TEST SET (not validation)"
echo "NOTE: Compute nodes are offline — datasets must be pre-cached"
echo "============================================================"

nvidia-smi || true

# ==================== Verify Paths ====================
if [ ! -f "$CONTAINER" ]; then
    echo "ERROR: Container not found: $CONTAINER"
    echo "Copy it with: scp euroeval.sif YOUR_HPC_LOGIN_NODE:/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/containers/"
    exit 1
fi

if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: Model not found: $MODEL_PATH"
    exit 1
fi

# ==================== Run Evaluation ====================
cd "$RESULTS_DIR"

echo ""
echo "============================================================"
echo "Evaluating: Qwen3 1.7B SFT Swedish"
echo "Path: $MODEL_PATH"
echo "Time: $(date)"
echo "============================================================"

$CONTAINER_CMD exec --nv \
    --bind "$EUROEVAL_BASE":"$EUROEVAL_BASE" \
    --bind "$MODEL_PATH":"$MODEL_PATH" \
    --bind "$REPO_DIR":"$REPO_DIR" \
    --pwd "$RESULTS_DIR" \
    "$CONTAINER" \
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
echo "============================================================"
echo "Parsing results and updating JSON..."
echo "============================================================"

cd "$REPO_DIR"

python3 << 'PYTHON_SCRIPT'
import json
import os
from datetime import datetime

RESULTS_JSON = '/leonardo/home/userexternal/YOUR_LEONARDO_USERNAME/euroeval-test/results/leonardo_swedish_testset_results.json'
EUROEVAL_RESULTS = '/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/results/euroeval_benchmark_results.jsonl'

MODEL_PATH = '/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroSFT/output/qwen3-1.7b-sft-swedish'

MODEL_CONFIGS = {
    "qwen3_1.7b_sft_swedish": {
        "name": "Qwen3 1.7B SFT Swedish",
        "description": "Qwen3 1.7B fine-tuned with SFT on Swedish data (Leonardo)",
        "path": MODEL_PATH,
        "color": "#3A86FF",
        "model_size": "1.7B"
    }
}

# Swedish datasets and their metrics (TEST SET)
SWEDISH_DATASETS = {
    "swerec": {"metric": "test_mcc", "display": "SweRec (Sentiment)"},
    "scala-sv": {"metric": "test_mcc", "display": "ScaLA-SV (Linguistic)"},
    "suc3": {"metric": "test_micro_f1_no_misc", "display": "SUC3 (NER)"},
    "scandiqa-sv": {"metric": "test_f1", "display": "ScandiQA-SV (Reading)"},
    "mmlu-sv": {"metric": "test_mcc", "display": "MMLU-SV (Knowledge)"},
    "hellaswag-sv": {"metric": "test_mcc", "display": "HellaSwag-SV (Reasoning)"},
}

# Load existing results JSON
if os.path.exists(RESULTS_JSON):
    with open(RESULTS_JSON, 'r') as f:
        results_data = json.load(f)
else:
    results_data = {
        "metadata": {
            "created": datetime.now().isoformat(),
            "experiment_name": "Swedish EuroEval TEST SET Evaluation (Leonardo)",
            "language": "sv",
            "split": "test",
            "hpc": "leonardo",
            "description": "Evaluation of Qwen3 SFT models on Swedish EuroEval TEST set on Leonardo HPC",
            "datasets": list(SWEDISH_DATASETS.keys())
        },
        "models": {}
    }

# Parse euroeval results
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

    for model_id, config in MODEL_CONFIGS.items():
        model_path = config["path"]
        scores = {}

        for record in all_results:
            record_model_path = record.get("model", "")

            if model_path not in record_model_path:
                continue

            # Only TEST set results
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

            results_data["models"][model_id] = {
                "name": config["name"],
                "description": config["description"],
                "model_path": model_path,
                "model_size": config["model_size"],
                "color": config["color"],
                "timestamp": datetime.now().isoformat(),
                "status": "completed",
                "split": "test",
                "scores": scores,
                "aggregate_score": aggregate,
                "num_datasets": len(scores)
            }
            print(f"Updated {model_id}: {len(scores)} datasets, aggregate={aggregate:.2f}")
        else:
            print(f"No test results found for {model_id}")

# Update metadata
results_data["metadata"]["last_updated"] = datetime.now().isoformat()

with open(RESULTS_JSON, 'w') as f:
    json.dump(results_data, f, indent=2)

print(f"\nSaved results to: {RESULTS_JSON}")
PYTHON_SCRIPT

# ==================== Completion ====================
echo ""
echo "============================================================"
echo "Swedish EuroEval TEST SET Evaluation (Leonardo SFT) Completed"
echo "============================================================"
echo "End time: $(date)"
echo ""
echo "Results JSON: $RESULTS_JSON"
echo "EuroEval raw results: $RESULTS_DIR"
echo ""
echo "Done!"
