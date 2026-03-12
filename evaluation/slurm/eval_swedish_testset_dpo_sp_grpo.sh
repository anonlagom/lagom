#!/bin/bash
#SBATCH -A Berzelius-2026-50
#SBATCH --job-name=eval_sv_dpo_sp_grpo
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=$PROJECT_DIR/euroeval/logs/eval_sv_dpo_sp_grpo_%j.out
#SBATCH --error=$PROJECT_DIR/euroeval/logs/eval_sv_dpo_sp_grpo_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ==================== Configuration ====================
# NOTE on iter_400:
#   The original final_model (iter 400) was overwritten by a re-run on 2026-03-10 07:16.
#   As a result ONLY iter_100, iter_200, iter_300 are evaluated here.
#   If iter_400 is recovered (e.g. from a backup), add it to MODELS and MODEL_ORDER below.
#
# NOTE on iter_100:
#   Two copies of the iter_100 checkpoint exist from the re-run (both created Mar 10 07:11-07:16):
#     - checkpoints/checkpoint-100          (used here — full model at top level)
#     - current_checkpoint_100/final_model  (identical content)

EUROEVAL_BASE="$PROJECT_DIR/euroeval"
CACHE_DIR="${EUROEVAL_BASE}/.euroeval_cache"
RESULTS_DIR="$PROJECT_DIR/euroeval/results_dpo_sp_grpo"
LOGS_DIR="${EUROEVAL_BASE}/logs"
APPTAINER_ENV="$PROJECT_DIR/euroeval.sif"

RESULTS_JSONL="${RESULTS_DIR}/euroeval_benchmark_results.jsonl"
SUMMARY_JSON="${RESULTS_DIR}/dpo_sp_grpo_swedish_testset_results.json"

NUM_ITERATIONS=10

SP_GRPO_BASE="$PROJECT_DIR/frodi_data/dpo_model/dpo_sp_grpo"

declare -A MODELS
MODELS["iter_100"]="${SP_GRPO_BASE}/checkpoints/checkpoint-100"
MODELS["iter_200"]="${SP_GRPO_BASE}/current_checkpoint_200"
MODELS["iter_300"]="${SP_GRPO_BASE}/current_checkpoint_300"
# iter_400 excluded — original final_model (iter 400) was overwritten on 2026-03-10 07:16.
# To add back: MODELS["iter_400"]="<path_to_recovered_iter_400>"

MODEL_ORDER=("iter_100" "iter_200" "iter_300")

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
echo "Swedish EuroEval TEST SET — DPO-sp-GRPO Checkpoints (10 iterations)"
echo "============================================================"
echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURMD_NODENAME"
echo "Start:   $(date)"
echo "Iters:   $NUM_ITERATIONS"
echo ""
echo "Models:"
for name in "${MODEL_ORDER[@]}"; do
    echo "  ${name}: ${MODELS[$name]}"
done
echo ""
echo "NOTE: iter_400 is NOT included — original checkpoint was overwritten."
echo ""
echo "Results JSONL: $RESULTS_JSONL"
echo "Summary JSON:  $SUMMARY_JSON"
echo "============================================================"

nvidia-smi || true

# ==================== Verify Paths ====================
[ -f "$APPTAINER_ENV" ] || { echo "ERROR: Container not found: $APPTAINER_ENV"; exit 1; }

for name in "${MODEL_ORDER[@]}"; do
    model_path="${MODELS[$name]}"
    [ -f "${model_path}/config.json" ] || { echo "ERROR: Model not found or missing config.json: ${model_path}"; exit 1; }
    echo "Verified: ${name} at ${model_path}"
done

# ==================== Run Evaluations ====================
# Each model runs in its own fresh subdirectory so EuroEval cannot use cached
# results from a prior run. Records are appended to the shared RESULTS_JSONL
# after each model completes.

TEMP_BASE="${RESULTS_DIR}/temp_eval"
mkdir -p "$TEMP_BASE"

for name in "${MODEL_ORDER[@]}"; do
    model_path="${MODELS[$name]}"
    temp_dir="${TEMP_BASE}/${name}"
    mkdir -p "$temp_dir"

    echo ""
    echo "============================================================"
    echo "Evaluating: $name"
    echo "Path:     $model_path"
    echo "Temp dir: $temp_dir"
    echo "Time:     $(date)"
    echo "============================================================"

    apptainer exec --nv \
        --pwd "$temp_dir" \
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
            --evaluate-test-split \
            --trust-remote-code \
            --save-results \
            --num-iterations "$NUM_ITERATIONS" \
            --batch-size 16 \
            --verbose

    echo "EuroEval exit code for ${name}: $?"

    temp_jsonl="${temp_dir}/euroeval_benchmark_results.jsonl"
    if [ -f "$temp_jsonl" ]; then
        cat "$temp_jsonl" >> "$RESULTS_JSONL"
        echo "Appended $(wc -l < "$temp_jsonl") record(s) -> $RESULTS_JSONL"
    else
        echo "WARNING: no JSONL found in $temp_dir — check EuroEval output above"
    fi
done

echo ""
echo "All evaluations complete. Parsing results into summary JSON..."

# ==================== Parse Results into Summary JSON ====================
apptainer exec \
    --env PARSE_RESULTS_JSONL="$RESULTS_JSONL" \
    --env PARSE_SUMMARY_JSON="$SUMMARY_JSON" \
    --env PARSE_MODEL_NAMES="iter_100,iter_200,iter_300" \
    --env PARSE_MODEL_PATHS="${MODELS[iter_100]},${MODELS[iter_200]},${MODELS[iter_300]}" \
    --env PARSE_NUM_ITERATIONS="$NUM_ITERATIONS" \
    "$APPTAINER_ENV" \
    python3 << 'PYTHON_PARSE'

import json, os
from datetime import datetime
from pathlib import Path

RESULTS_JSONL  = os.environ["PARSE_RESULTS_JSONL"]
SUMMARY_JSON   = os.environ["PARSE_SUMMARY_JSON"]
MODEL_NAMES    = os.environ["PARSE_MODEL_NAMES"].split(",")
MODEL_PATHS    = dict(zip(MODEL_NAMES, os.environ["PARSE_MODEL_PATHS"].split(",")))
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
    records = [json.loads(line) for line in f if line.strip()]
print(f"Loaded {len(records)} records from {RESULTS_JSONL}")

output = {
    "metadata": {
        "created": datetime.now().isoformat(),
        "experiment_name": "Swedish EuroEval TEST SET — DPO-sp-GRPO Checkpoints",
        "language": "sv",
        "split": "test",
        "num_iterations": NUM_ITERATIONS,
        "hpc": "berzelius",
        "datasets": list(SWEDISH_DATASETS.keys()),
        "note": "iter_400 excluded — original final_model (iter 400) was overwritten by re-run on 2026-03-10",
    },
    "models": {},
}

for model_name in MODEL_NAMES:
    model_path = MODEL_PATHS[model_name]
    scores = {}

    for dataset, cfg in SWEDISH_DATASETS.items():
        metric_key = cfg["metric"]
        matches = [
            r for r in records
            if model_path in r.get("model", "")
            and r.get("dataset") == dataset
            and not r.get("validation_split", False)
        ]
        if not matches:
            print(f"  WARNING: no record for {model_name}/{dataset}")
            continue

        rec = matches[-1]
        val = rec.get("results", {}).get("total", {}).get(metric_key)
        se  = rec.get("results", {}).get("total", {}).get(metric_key + "_se", 0)
        if val is not None:
            scores[dataset] = {
                "value": val,
                "se": se,
                "metric": metric_key,
                "display_name": cfg["display"],
            }

    if scores:
        agg = sum(s["value"] for s in scores.values()) / len(scores)
        output["models"][model_name] = {
            "model_path": model_path,
            "status": "completed",
            "num_iterations": NUM_ITERATIONS,
            "scores": scores,
            "aggregate_score": agg,
            "num_datasets": len(scores),
        }
        print(f"  {model_name}: {len(scores)}/6 datasets, aggregate={agg:.2f}")
    else:
        print(f"  {model_name}: no results found")

Path(SUMMARY_JSON).parent.mkdir(parents=True, exist_ok=True)
with open(SUMMARY_JSON, "w") as f:
    json.dump(output, f, indent=2)
print(f"\nSummary saved -> {SUMMARY_JSON}")

PYTHON_PARSE

echo "Parse exit code: $?"

# ==================== Completion ====================
echo ""
echo "============================================================"
echo "Done: $(date)"
echo ""
echo "Files written:"
echo "  EuroEval JSONL (all raw records):"
echo "    $RESULTS_JSONL"
echo ""
echo "  Summary JSON (aggregate + per-task scores):"
echo "    $SUMMARY_JSON"
echo ""
echo "  Temp eval dirs (can be deleted after bootstrap extraction):"
echo "    $TEMP_BASE/"
echo ""
echo "  Next step — extract bootstrap JSON:"
echo "    python3 scripts/extract_dpo_sp_grpo_scores.py"
echo "============================================================"
