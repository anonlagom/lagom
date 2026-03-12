#!/bin/bash
#SBATCH -A Berzelius-2026-50
#SBATCH --job-name=eval_sv_sp_grpo_i400
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=$PROJECT_DIR/euroeval/logs/eval_sv_dpo_sp_grpo_iter400_%j.out
#SBATCH --error=$PROJECT_DIR/euroeval/logs/eval_sv_dpo_sp_grpo_iter400_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ==================== Configuration ====================
# Evaluates ONLY DPO-sp-GRPO iter_400 on the Swedish EuroEval test set.
# Results are isolated to results_dpo_sp_grpo/iter_400/ — nothing in the
# existing iter 100-300 directories (or the shared JSONL) is touched.
#
# Model: retrained from checkpoint-300 starting point
# Path:  /proj/.../dpo_sp_grpo/iteration-400-storage/checkpoints/checkpoint-400

EUROEVAL_BASE="$PROJECT_DIR/euroeval"
CACHE_DIR="${EUROEVAL_BASE}/.euroeval_cache"
LOGS_DIR="${EUROEVAL_BASE}/logs"
APPTAINER_ENV="$PROJECT_DIR/euroeval.sif"

MODEL_PATH="$PROJECT_DIR/frodi_data/dpo_model/dpo_sp_grpo/iteration-400-storage/checkpoints/checkpoint-400"

# All iter_400 outputs go here — completely separate from iter 100-300
ITER400_DIR="$PROJECT_DIR/euroeval/results_dpo_sp_grpo/iter_400"
RESULTS_JSONL="${ITER400_DIR}/euroeval_benchmark_results.jsonl"
SUMMARY_JSON="${ITER400_DIR}/dpo_sp_grpo_iter400_swedish_testset_results.json"

# Temp eval dir: isolated from other iters, no caching possible
TEMP_DIR="$PROJECT_DIR/euroeval/results_dpo_sp_grpo/temp_eval/iter_400"

NUM_ITERATIONS=10

# ==================== Environment ====================
export HF_HOME="${CACHE_DIR}/model_cache"
export HF_DATASETS_CACHE="${CACHE_DIR}/datasets"
export EUROEVAL_CACHE_DIR="$CACHE_DIR"
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export PYTORCH_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"

mkdir -p "$LOGS_DIR" "$ITER400_DIR" "$TEMP_DIR"

# ==================== Job Info ====================
echo "============================================================"
echo "Swedish EuroEval TEST SET — DPO-sp-GRPO iter_400 (10 iterations)"
echo "============================================================"
echo "Job ID:    $SLURM_JOB_ID"
echo "Node:      $SLURMD_NODENAME"
echo "Start:     $(date)"
echo "Iters:     $NUM_ITERATIONS"
echo ""
echo "Model:     $MODEL_PATH"
echo "Temp dir:  $TEMP_DIR"
echo "JSONL out: $RESULTS_JSONL"
echo "JSON out:  $SUMMARY_JSON"
echo ""
echo "NOTE: iter 100-300 results in results_dpo_sp_grpo/ are NOT touched."
echo "============================================================"

nvidia-smi || true

# ==================== Verify Paths ====================
[ -f "$APPTAINER_ENV" ] || { echo "ERROR: Container not found: $APPTAINER_ENV"; exit 1; }
[ -f "${MODEL_PATH}/config.json" ] || { echo "ERROR: Model not found or missing config.json: ${MODEL_PATH}"; exit 1; }
echo "Verified model at: $MODEL_PATH"

# ==================== Run Evaluation ====================
# TEMP_DIR is fresh (no prior JSONL) so EuroEval has nothing to cache-hit against.

echo ""
echo "Starting EuroEval at $(date) ..."

apptainer exec --nv \
    --pwd "$TEMP_DIR" \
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
        --num-iterations "$NUM_ITERATIONS" \
        --batch-size 16 \
        --verbose

EVAL_EXIT=$?
echo "EuroEval exit code: $EVAL_EXIT"

# Copy raw JSONL into the iter_400 results folder
TEMP_JSONL="${TEMP_DIR}/euroeval_benchmark_results.jsonl"
if [ -f "$TEMP_JSONL" ]; then
    cat "$TEMP_JSONL" >> "$RESULTS_JSONL"
    echo "Appended $(wc -l < "$TEMP_JSONL") record(s) -> $RESULTS_JSONL"
else
    echo "ERROR: no JSONL produced in $TEMP_DIR — check EuroEval output above"
    exit 1
fi

# ==================== Parse into Summary JSON ====================
echo ""
echo "Parsing results into summary JSON..."

apptainer exec \
    --env PARSE_MODEL_PATH="$MODEL_PATH" \
    --env PARSE_RESULTS_JSONL="$RESULTS_JSONL" \
    --env PARSE_SUMMARY_JSON="$SUMMARY_JSON" \
    --env PARSE_NUM_ITERATIONS="$NUM_ITERATIONS" \
    "$APPTAINER_ENV" \
    python3 << 'PYTHON_PARSE'

import json, os
from datetime import datetime
from pathlib import Path

MODEL_PATH     = os.environ["PARSE_MODEL_PATH"]
RESULTS_JSONL  = os.environ["PARSE_RESULTS_JSONL"]
SUMMARY_JSON   = os.environ["PARSE_SUMMARY_JSON"]
NUM_ITERATIONS = int(os.environ["PARSE_NUM_ITERATIONS"])

SWEDISH_DATASETS = {
    "swerec":       {"metric": "test_mcc",              "display": "SweRec (Sentiment)"},
    "scala-sv":     {"metric": "test_mcc",              "display": "ScaLA-SV (Linguistic)"},
    "suc3":         {"metric": "test_micro_f1_no_misc", "display": "SUC3 (NER)"},
    "scandiqa-sv":  {"metric": "test_f1",               "display": "ScandiQA-SV (Reading)"},
    "mmlu-sv":      {"metric": "test_mcc",              "display": "MMLU-SV (Knowledge)"},
    "hellaswag-sv": {"metric": "test_mcc",              "display": "HellaSwag-SV (Reasoning)"},
}

with open(RESULTS_JSONL) as f:
    records = [json.loads(l) for l in f if l.strip()]
print(f"Loaded {len(records)} record(s) from {RESULTS_JSONL}")

scores = {}
for dataset, cfg in SWEDISH_DATASETS.items():
    metric_key = cfg["metric"]
    matches = [
        r for r in records
        if MODEL_PATH in r.get("model", "")
        and r.get("dataset") == dataset
        and not r.get("validation_split", False)
    ]
    if not matches:
        print(f"  WARNING: no record for iter_400/{dataset}")
        continue
    rec = matches[-1]
    val = rec.get("results", {}).get("total", {}).get(metric_key)
    se  = rec.get("results", {}).get("total", {}).get(metric_key + "_se", 0)
    if val is not None:
        scores[dataset] = {"value": val, "se": se, "metric": metric_key, "display_name": cfg["display"]}
        print(f"  iter_400/{dataset}: {val:.3f} ± {se:.4f}")

agg = sum(s["value"] for s in scores.values()) / len(scores) if scores else None

output = {
    "metadata": {
        "created": datetime.now().isoformat(),
        "experiment": "DPO-sp-GRPO iter_400",
        "model_path": MODEL_PATH,
        "language": "sv",
        "split": "test",
        "num_iterations": NUM_ITERATIONS,
        "hpc": "berzelius",
        "note": "Retrained from checkpoint-300; original iter_400 was overwritten",
    },
    "models": {
        "iter_400": {
            "model_path": MODEL_PATH,
            "status": "completed",
            "num_iterations": NUM_ITERATIONS,
            "scores": scores,
            "aggregate_score": agg,
            "num_datasets": len(scores),
        }
    },
}

Path(SUMMARY_JSON).parent.mkdir(parents=True, exist_ok=True)
with open(SUMMARY_JSON, "w") as f:
    json.dump(output, f, indent=2)
print(f"\nSummary saved -> {SUMMARY_JSON}")
if agg is not None:
    print(f"iter_400 aggregate: {agg:.3f} ({len(scores)}/6 tasks)")

PYTHON_PARSE

echo "Parse exit code: $?"

# ==================== Completion ====================
echo ""
echo "============================================================"
echo "Done: $(date)"
echo ""
echo "Files written (iter_400 only — nothing else modified):"
echo "  Raw JSONL:    $RESULTS_JSONL"
echo "  Summary JSON: $SUMMARY_JSON"
echo "  Temp dir:     $TEMP_DIR  (safe to delete)"
echo ""
echo "Next step — extract bootstrap JSON:"
echo "  python3 scripts/extract_dpo_sp_grpo_iter400_scores.py"
echo "============================================================"
