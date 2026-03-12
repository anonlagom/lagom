#!/bin/bash
#SBATCH --account=YOUR_LEONARDO_ACCOUNT
#SBATCH --job-name=eval_sv_grpo_sp
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/leonardo_scratch/fast/YOUR_LEONARDO_ACCOUNT/smoLLM_project/euroeval/logs/sv_test_grpo_selfplay_%j.out
#SBATCH --error=/leonardo_scratch/fast/YOUR_LEONARDO_ACCOUNT/smoLLM_project/euroeval/logs/sv_test_grpo_selfplay_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail
trap 'echo "Error at line $LINENO at $(date)" >&2' ERR

# ==================== Configuration ====================
REPO_DIR="/leonardo/home/userexternal/YOUR_LEONARDO_USERNAME/euroeval-test"

# All output goes to D21 scratch (E05 has disk quota issues)
D21_BASE="/leonardo_scratch/fast/YOUR_LEONARDO_ACCOUNT/smoLLM_project"
RESULTS_JSON="${D21_BASE}/leonardo_swedish_testset_grpo_selfplay_results.json"

# Models to evaluate (GRPO self-play trained, all on D21 scratch)
MODELS_BASE="${D21_BASE}/models/sv-grpo"
MODELS=(
    "iter_400:${MODELS_BASE}/iter_400"
    "iter_500:${MODELS_BASE}/iter_500"
    "iter_600:${MODELS_BASE}/iter_600"
    "iter_700:${MODELS_BASE}/iter_700"
    "iter_800:${MODELS_BASE}/iter_800"
    "iter_900:${MODELS_BASE}/iter_900"
)

# EuroEval cache (pre-cached datasets/metrics on E05 — read-only)
E05_EUROEVAL="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval"
CACHE_DIR="${E05_EUROEVAL}/.euroeval_cache"

# EuroEval output (results + logs on D21 scratch)
EUROEVAL_OUT="${D21_BASE}/euroeval"
RESULTS_DIR="${EUROEVAL_OUT}/results"
LOGS_DIR="${EUROEVAL_OUT}/logs"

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

mkdir -p "$LOGS_DIR" "$RESULTS_DIR"

# ==================== Job Info ====================
echo "============================================================"
echo "Swedish EuroEval TEST SET: GRPO Self-Play (Leonardo)"
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Container cmd: $CONTAINER_CMD"
echo "Start time: $(date)"
echo ""
echo "Models to evaluate:"
for entry in "${MODELS[@]}"; do
    name="${entry%%:*}"
    path="${entry#*:}"
    echo "  - $name: $path"
done
echo ""
echo "Container: $CONTAINER"
echo "Cache dir (E05, read-only): $CACHE_DIR"
echo "Results dir (D21 scratch): $RESULTS_DIR"
echo "Results JSON: $RESULTS_JSON"
echo ""
echo "NOTE: This evaluates on the TEST SET (not validation)"
echo "NOTE: Compute nodes are offline — datasets must be pre-cached"
echo "============================================================"

nvidia-smi || true

# ==================== Verify Paths ====================
if [ ! -f "$CONTAINER" ]; then
    echo "ERROR: Container not found: $CONTAINER"
    exit 1
fi

for entry in "${MODELS[@]}"; do
    name="${entry%%:*}"
    path="${entry#*:}"
    if [ ! -d "$path" ]; then
        echo "ERROR: Model not found: $name at $path"
        exit 1
    fi
done

# ==================== Run Evaluations ====================
cd "$RESULTS_DIR"

for entry in "${MODELS[@]}"; do
    name="${entry%%:*}"
    model_path="${entry#*:}"

    echo ""
    echo "============================================================"
    echo "Evaluating: GRPO Self-Play $name"
    echo "Path: $model_path"
    echo "Time: $(date)"
    echo "============================================================"

    $CONTAINER_CMD exec --nv \
        --bind "$E05_EUROEVAL":"$E05_EUROEVAL" \
        --bind "$D21_BASE":"$D21_BASE" \
        --bind "$REPO_DIR":"$REPO_DIR" \
        --pwd "$RESULTS_DIR" \
        "$CONTAINER" \
        euroeval \
            --model "$model_path" \
            --language sv \
            --cache-dir "$CACHE_DIR" \
            --evaluate-test-split \
            --trust-remote-code \
            --save-results \
            --num-iterations 3 \
            --batch-size 16 \
            --verbose

    echo "$name evaluation exit code: $?"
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

D21_BASE = '/leonardo_scratch/fast/YOUR_LEONARDO_ACCOUNT/smoLLM_project'
RESULTS_JSON = f'{D21_BASE}/leonardo_swedish_testset_grpo_selfplay_results.json'
EUROEVAL_RESULTS = f'{D21_BASE}/euroeval/results/euroeval_benchmark_results.jsonl'
MODELS_BASE = f'{D21_BASE}/models/sv-grpo'

# Models to add (iter_400 through iter_900)
MODEL_CONFIGS = {
    "grpo_selfplay_iter_400": {
        "name": "GRPO Self-Play iter_400",
        "description": "GRPO self-play trained checkpoint at iteration 400, evaluated on Swedish EuroEval TEST set (Leonardo)",
        "path": f"{MODELS_BASE}/iter_400",
        "color": "#118AB2",
        "model_size": "1.7B"
    },
    "grpo_selfplay_iter_500": {
        "name": "GRPO Self-Play iter_500",
        "description": "GRPO self-play trained checkpoint at iteration 500, evaluated on Swedish EuroEval TEST set (Leonardo)",
        "path": f"{MODELS_BASE}/iter_500",
        "color": "#EF476F",
        "model_size": "1.7B"
    },
    "grpo_selfplay_iter_600": {
        "name": "GRPO Self-Play iter_600",
        "description": "GRPO self-play trained checkpoint at iteration 600, evaluated on Swedish EuroEval TEST set (Leonardo)",
        "path": f"{MODELS_BASE}/iter_600",
        "color": "#FFD166",
        "model_size": "1.7B"
    },
    "grpo_selfplay_iter_700": {
        "name": "GRPO Self-Play iter_700",
        "description": "GRPO self-play trained checkpoint at iteration 700, evaluated on Swedish EuroEval TEST set (Leonardo)",
        "path": f"{MODELS_BASE}/iter_700",
        "color": "#073B4C",
        "model_size": "1.7B"
    },
    "grpo_selfplay_iter_800": {
        "name": "GRPO Self-Play iter_800",
        "description": "GRPO self-play trained checkpoint at iteration 800, evaluated on Swedish EuroEval TEST set (Leonardo)",
        "path": f"{MODELS_BASE}/iter_800",
        "color": "#E63946",
        "model_size": "1.7B"
    },
    "grpo_selfplay_iter_900": {
        "name": "GRPO Self-Play iter_900",
        "description": "GRPO self-play trained checkpoint at iteration 900, evaluated on Swedish EuroEval TEST set (Leonardo)",
        "path": f"{MODELS_BASE}/iter_900",
        "color": "#457B9D",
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

# Load existing results JSON (preserves iter_100, iter_200, iter_300)
if os.path.exists(RESULTS_JSON):
    with open(RESULTS_JSON, 'r') as f:
        results_data = json.load(f)
    print(f"Loaded existing results with {len(results_data.get('models', {}))} model(s)")
else:
    results_data = {
        "metadata": {
            "created": datetime.now().isoformat(),
            "experiment_name": "Swedish EuroEval TEST SET Evaluation - GRPO Self-Play (Leonardo)",
            "language": "sv",
            "split": "test",
            "hpc": "leonardo",
            "description": "Evaluation of GRPO self-play trained checkpoints on Swedish EuroEval TEST set on Leonardo HPC",
            "datasets": list(SWEDISH_DATASETS.keys())
        },
        "models": {}
    }
    print("No existing results file found, creating new one")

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
            print(f"Added {model_id}: {len(scores)} datasets, aggregate={aggregate:.2f}")
        else:
            print(f"No test results found for {model_id}")

# Update metadata
results_data["metadata"]["last_updated"] = datetime.now().isoformat()
results_data["metadata"]["description"] = "Evaluation of GRPO self-play trained checkpoints (iter_100 through iter_900) on Swedish EuroEval TEST set on Leonardo HPC"

with open(RESULTS_JSON, 'w') as f:
    json.dump(results_data, f, indent=2)

print(f"\nSaved results to: {RESULTS_JSON}")
print(f"Total models in file: {len(results_data['models'])}")
PYTHON_SCRIPT

# ==================== Completion ====================
echo ""
echo "============================================================"
echo "Swedish EuroEval TEST SET (GRPO Self-Play) Completed"
echo "============================================================"
echo "End time: $(date)"
echo ""
echo "Results JSON: $RESULTS_JSON"
echo "EuroEval raw results: $RESULTS_DIR"
echo ""
echo "Done!"
