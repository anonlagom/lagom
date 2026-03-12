#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH --job-name=eval_sv_val_sp_ev_grpo
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=$PROJECT_DIR/euroeval/logs/sv_val_sp_ev_grpo_%j.out
#SBATCH --error=$PROJECT_DIR/euroeval/logs/sv_val_sp_ev_grpo_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ==================== Configuration ====================
SP_GRPO_CHECKPOINTS="$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/eval_checkpoints"
EV_GRPO_CHECKPOINTS="$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints"

SP_GRPO_RESULTS_JSON="$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/metrics/VAL_SV_SP_GRPO.json"
EV_GRPO_RESULTS_JSON="$PROJECT_DIR/frodi_data/self_play_rl_swedish/metrics/VAL_SV_EV_GRPO.json"

EUROEVAL_BASE="$PROJECT_DIR/euroeval"
CACHE_DIR="${EUROEVAL_BASE}/.euroeval_cache"
RESULTS_DIR="${EUROEVAL_BASE}/results"
LOGS_DIR="${EUROEVAL_BASE}/logs"
APPTAINER_ENV="$PROJECT_DIR/euroeval.sif"

ITERATIONS=(100 200 300 400 500 600 700 800 900)

# ==================== Environment ====================
export HF_HOME="${CACHE_DIR}/model_cache"
export HF_DATASETS_CACHE="${CACHE_DIR}/datasets"
export EUROEVAL_CACHE_DIR="$CACHE_DIR"
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export PYTORCH_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"

mkdir -p "$LOGS_DIR" "$RESULTS_DIR"
mkdir -p "$(dirname "$SP_GRPO_RESULTS_JSON")"
mkdir -p "$(dirname "$EV_GRPO_RESULTS_JSON")"

# ==================== Job Info ====================
echo "============================================================"
echo "Swedish EuroEval VALIDATION SET: SP-GRPO & EV-GRPO (iter 100-900)"
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "Start time: $(date)"
echo ""
echo "SP-GRPO checkpoints: $SP_GRPO_CHECKPOINTS"
echo "EV-GRPO checkpoints: $EV_GRPO_CHECKPOINTS"
echo "SP-GRPO results:     $SP_GRPO_RESULTS_JSON"
echo "EV-GRPO results:     $EV_GRPO_RESULTS_JSON"
echo "NOTE: Evaluating on VALIDATION set (no --evaluate-test-split)"
echo "============================================================"

nvidia-smi || true

# ==================== Helper: run one evaluation ====================
run_eval() {
    local model_path="$1"
    local label="$2"

    echo ""
    echo "============================================================"
    echo "Evaluating: ${label} (validation set)"
    echo "Path: $model_path"
    echo "Time: $(date)"
    echo "============================================================"

    if [ ! -d "$model_path" ]; then
        echo "WARNING: Model not found, skipping: $model_path"
        return 0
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

    echo "Evaluation exit code for ${label}: $?"
}

# ==================== SP-GRPO Evaluations ====================
cd "$RESULTS_DIR"

echo ""
echo "============================================================"
echo "=== SP-GRPO: Swedish Validation Evaluations ==="
echo "============================================================"

for iter in "${ITERATIONS[@]}"; do
    run_eval "${SP_GRPO_CHECKPOINTS}/iter_${iter}" "SP-GRPO iter_${iter}"
done

# ==================== EV-GRPO Evaluations ====================
echo ""
echo "============================================================"
echo "=== EV-GRPO: Swedish Validation Evaluations ==="
echo "============================================================"

for iter in "${ITERATIONS[@]}"; do
    run_eval "${EV_GRPO_CHECKPOINTS}/iter_${iter}" "EV-GRPO iter_${iter}"
done

# ==================== Parse & Save Results ====================
echo ""
echo "============================================================"
echo "Parsing results and writing JSON files..."
echo "============================================================"

python3 << 'PYTHON_SCRIPT'
import json
import os
from datetime import datetime

EUROEVAL_RESULTS = '$PROJECT_DIR/euroeval/results/euroeval_benchmark_results.jsonl'

SP_GRPO_CHECKPOINTS = '$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/eval_checkpoints'
EV_GRPO_CHECKPOINTS = '$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints'

SP_GRPO_JSON = '$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/metrics/VAL_SV_SP_GRPO.json'
EV_GRPO_JSON = '$PROJECT_DIR/frodi_data/self_play_rl_swedish/metrics/VAL_SV_EV_GRPO.json'

ITERATIONS = [100, 200, 300, 400, 500, 600, 700, 800, 900]

SP_GRPO_COLORS = {
    100: "#D4EAC8",
    200: "#B0D99A",
    300: "#7EC85F",
    400: "#56B033",
    500: "#3E9A20",
    600: "#2D8312",
    700: "#1E6C07",
    800: "#115500",
    900: "#073E00",
}

EV_GRPO_COLORS = {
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
    "swerec":       {"metric": "test_mcc",              "display": "SweRec (Sentiment)"},
    "scala-sv":     {"metric": "test_mcc",              "display": "ScaLA-SV (Linguistic)"},
    "suc3":         {"metric": "test_micro_f1_no_misc", "display": "SUC3 (NER)"},
    "scandiqa-sv":  {"metric": "test_f1",               "display": "ScandiQA-SV (Reading)"},
    "mmlu-sv":      {"metric": "test_mcc",              "display": "MMLU-SV (Knowledge)"},
    "hellaswag-sv": {"metric": "test_mcc",              "display": "HellaSwag-SV (Reasoning)"},
}

def make_empty_store(label):
    return {
        "metadata": {
            "description": f"Swedish EuroEval validation set results for {label}",
            "language": "sv",
            "split": "validation",
            "created": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
        },
        "models": {}
    }

def load_or_create(path, label):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return make_empty_store(label)

def load_euroeval_records(path):
    records = []
    if not os.path.exists(path):
        print(f"WARNING: EuroEval results file not found: {path}")
        return records
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records

def parse_model_scores(all_records, model_path, validation_only=True):
    scores = {}
    for record in all_records:
        if model_path not in record.get("model", ""):
            continue
        if validation_only and not record.get("validation_split", False):
            continue
        if not validation_only and record.get("validation_split", False):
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
    return scores

all_records = load_euroeval_records(EUROEVAL_RESULTS)

# ---------- SP-GRPO ----------
sp_data = load_or_create(SP_GRPO_JSON, "SP-GRPO")

for iteration in ITERATIONS:
    model_id = f"sp_grpo_iter_{iteration}"
    model_path = f"{SP_GRPO_CHECKPOINTS}/iter_{iteration}"
    scores = parse_model_scores(all_records, model_path, validation_only=True)

    if scores:
        aggregate = sum(s["value"] for s in scores.values()) / len(scores)
        sp_data["models"][model_id] = {
            "name": f"SP-GRPO iter_{iteration}",
            "description": f"SP-GRPO checkpoint at iteration {iteration}",
            "model_path": model_path,
            "model_size": "1.7B",
            "color": SP_GRPO_COLORS[iteration],
            "timestamp": datetime.now().isoformat(),
            "status": "completed",
            "split": "validation",
            "scores": scores,
            "aggregate_score": aggregate,
            "num_datasets": len(scores)
        }
        print(f"SP-GRPO iter_{iteration}: {len(scores)} datasets, aggregate={aggregate:.4f}")
    else:
        print(f"SP-GRPO iter_{iteration}: no validation results found")

sp_data["metadata"]["last_updated"] = datetime.now().isoformat()
with open(SP_GRPO_JSON, 'w') as f:
    json.dump(sp_data, f, indent=2)
print(f"\nSaved SP-GRPO results to: {SP_GRPO_JSON}")

# ---------- EV-GRPO ----------
ev_data = load_or_create(EV_GRPO_JSON, "EV-GRPO")

for iteration in ITERATIONS:
    model_id = f"ev_grpo_iter_{iteration}"
    model_path = f"{EV_GRPO_CHECKPOINTS}/iter_{iteration}"
    scores = parse_model_scores(all_records, model_path, validation_only=True)

    if scores:
        aggregate = sum(s["value"] for s in scores.values()) / len(scores)
        ev_data["models"][model_id] = {
            "name": f"EV-GRPO iter_{iteration}",
            "description": f"EV-GRPO checkpoint at iteration {iteration}",
            "model_path": model_path,
            "model_size": "1.7B",
            "color": EV_GRPO_COLORS[iteration],
            "timestamp": datetime.now().isoformat(),
            "status": "completed",
            "split": "validation",
            "scores": scores,
            "aggregate_score": aggregate,
            "num_datasets": len(scores)
        }
        print(f"EV-GRPO iter_{iteration}: {len(scores)} datasets, aggregate={aggregate:.4f}")
    else:
        print(f"EV-GRPO iter_{iteration}: no validation results found")

ev_data["metadata"]["last_updated"] = datetime.now().isoformat()
with open(EV_GRPO_JSON, 'w') as f:
    json.dump(ev_data, f, indent=2)
print(f"\nSaved EV-GRPO results to: {EV_GRPO_JSON}")
PYTHON_SCRIPT

echo ""
echo "============================================================"
echo "All validation evaluations completed at $(date)"
echo "SP-GRPO results: $SP_GRPO_RESULTS_JSON"
echo "EV-GRPO results: $EV_GRPO_RESULTS_JSON"
echo "============================================================"
