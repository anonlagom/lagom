#!/bin/bash
#SBATCH -A Berzelius-2026-50
#SBATCH --job-name=euroeval_bootstrap
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=$PROJECT_DIR/euroeval/logs/euroeval_bootstrap_%j.out
#SBATCH --error=$PROJECT_DIR/euroeval/logs/euroeval_bootstrap_%j.err
#SBATCH --signal=TERM@90

# =============================================================================
# euroeval_bootstrap_raw_scores.sh
#
# PURPOSE:
#   Run EuroEval correctly (log-prob scoring, no free-text generation) and
#   save per-iteration raw scores for non-parametric bootstrapping.
#
# WHAT THIS DOES:
#   Step 1 — Re-run EuroEval on all 4 models with NUM_ITERATIONS=20.
#             Previous K=3 results are preserved in bootstrap_raw_scores_k3.json.
#             EuroEval overwrites the JSONL entry for each model+dataset on re-run,
#             so the JSONL will contain K=20 results after this job completes.
#
#   Step 2 — Extract raw per-iteration scores for all 4 models from
#             euroeval_benchmark_results.jsonl and write a single
#             bootstrap-ready JSON file (bootstrap_raw_scores_k20.json).
#
# WHERE RESULTS ARE SAVED:
#   EuroEval benchmark results (overwritten per model+dataset by EuroEval):
#     $PROJECT_DIR/euroeval/results/euroeval_benchmark_results.jsonl
#
#   Bootstrap-ready extracted scores (K=20, new file — K=3 file preserved):
#     $PROJECT_DIR/euroeval/results/bootstrap_raw_scores_k20.json
#
# BOOTSTRAP FILE STRUCTURE:
#   {
#     "metadata": { "models": [...], "num_iterations": 20, ... },
#     "models": {
#       "sp-100": {
#         "path": "...",
#         "datasets": {
#           "swerec": {
#             "raw_scores_native": [0.74, 0.73, ...],  # 20 values, native 0-1 MCC
#             "raw_scores_0_100": [74.0, 73.0, ...],   # x100, matches reported totals
#             "metric": "mcc",
#             "total_mean": 72.79,                      # EuroEval reported mean (0-100)
#             "total_se": 2.35                          # EuroEval reported SE (0-100)
#           },
#           ...  (6 datasets)
#         },
#         "aggregate_raw": [...],  # 20 per-iteration means across all 6 tasks (0-100)
#         "aggregate_mean": 71.1   # mean of aggregate_raw
#       },
#       "sp-400": { ... },
#       "ev-100": { ... },
#       "ev-300": { ... }
#     }
#   }
#
# WHY K=20:
#   At K=3, SE estimates have ~50% relative error and CIs are ~2.2x too narrow
#   (t_0.025,2 = 4.30 vs the 1.96 EuroEval uses). At K=20, SE precision is ~16%
#   and the t critical value (2.09) is close enough to 1.96 for reliable CIs.
#   K=20 also gives enough iterations for a proper non-parametric percentile
#   bootstrap on the aggregate score.
# =============================================================================

set -euo pipefail

# ==================== Configuration ====================
NUM_ITERATIONS=20

EUROEVAL_BASE="$PROJECT_DIR/euroeval"
CACHE_DIR="${EUROEVAL_BASE}/.euroeval_cache"
RESULTS_DIR="${EUROEVAL_BASE}/results"
LOGS_DIR="${EUROEVAL_BASE}/logs"
APPTAINER_ENV="$PROJECT_DIR/euroeval.sif"

RESULTS_JSONL="${RESULTS_DIR}/euroeval_benchmark_results.jsonl"
BOOTSTRAP_OUT="${RESULTS_DIR}/bootstrap_raw_scores_k20.json"

# All 4 models are re-evaluated with K=20. EuroEval APPENDS a new record per
# model+dataset to the JSONL on every run — it does not overwrite old entries.
# The extraction step always takes the last matching record for each model+dataset.
declare -A MODELS_TO_EVAL
# sp-100 already has K=20 results in the JSONL — skip it.
MODELS_TO_EVAL["sp-400"]="$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/eval_checkpoints/iter_400"
MODELS_TO_EVAL["ev-100"]="$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints/iter_100"
MODELS_TO_EVAL["ev-300"]="$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints/iter_300"

# All 4 models — used for extraction step regardless of whether they were run here.
declare -A ALL_MODELS
ALL_MODELS["sp-100"]="$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/eval_checkpoints/iter_100"
ALL_MODELS["sp-400"]="$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/eval_checkpoints/iter_400"
ALL_MODELS["ev-100"]="$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints/iter_100"
ALL_MODELS["ev-300"]="$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints/iter_300"

MODEL_ORDER=("sp-100" "sp-400" "ev-100" "ev-300")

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
echo "EuroEval — Per-Iteration Raw Scores for Non-Parametric Bootstrap"
echo "============================================================"
echo "Job ID:     $SLURM_JOB_ID"
echo "Node:       $SLURMD_NODENAME"
echo "Start:      $(date)"
echo "Iterations: $NUM_ITERATIONS"
echo ""
echo "Step 1: EuroEval run (all 4 models, K=20 iterations each):"
for name in "${!MODELS_TO_EVAL[@]}"; do
    echo "  ${name}: ${MODELS_TO_EVAL[$name]}"
done
echo ""
echo "Step 2: Extract raw scores for all models -> $BOOTSTRAP_OUT"
echo "  Models: ${MODEL_ORDER[*]}"
echo ""
echo "EuroEval JSONL (appended by EuroEval): $RESULTS_JSONL"
echo "Bootstrap JSON (written by this script): $BOOTSTRAP_OUT"
echo "============================================================"

nvidia-smi || true

# ==================== Verify ====================
[ -f "$APPTAINER_ENV" ] || { echo "ERROR: Container not found: $APPTAINER_ENV"; exit 1; }

for name in "${!MODELS_TO_EVAL[@]}"; do
    path="${MODELS_TO_EVAL[$name]}"
    [ -f "${path}/config.json" ] || { echo "ERROR: Model not found: $path"; exit 1; }
done

# ==================== Step 1: Run EuroEval ====================
# EuroEval uses log-probability scoring for classification tasks — no text is
# generated. It compares logP of the first token of each candidate label and
# picks the argmax. This is the correct evaluation method for these tasks.
#
# IMPORTANT — EuroEval caching behaviour:
#   EuroEval reads euroeval_benchmark_results.jsonl in its working directory at
#   startup. If it finds an existing record for a model+dataset, it skips that
#   evaluation and returns the cached result, regardless of --num-iterations.
#   To force a fresh K=20 run we therefore run each model in its own empty
#   temp directory. After the run, we append the new record to the main JSONL.

TEMP_BASE="${RESULTS_DIR}/k20_temp"
mkdir -p "$TEMP_BASE"

for name in "${!MODELS_TO_EVAL[@]}"; do
    model_path="${MODELS_TO_EVAL[$name]}"
    temp_dir="${TEMP_BASE}/${name}"
    mkdir -p "$temp_dir"

    echo ""
    echo "============================================================"
    echo "Running EuroEval: $name"
    echo "Path:     $model_path"
    echo "Temp dir: $temp_dir  (empty — forces fresh K=20 run)"
    echo "Time: $(date)"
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

    echo "EuroEval exit code for $name: $?"

    # Append the fresh K=20 records from the temp JSONL into the main JSONL.
    temp_jsonl="${temp_dir}/euroeval_benchmark_results.jsonl"
    if [ -f "$temp_jsonl" ]; then
        cat "$temp_jsonl" >> "$RESULTS_JSONL"
        echo "Appended $(wc -l < "$temp_jsonl") record(s) from $temp_jsonl -> $RESULTS_JSONL"
    else
        echo "WARNING: no JSONL produced in $temp_dir — check EuroEval output above"
    fi
done

echo ""
echo "Step 1 complete. K=20 records appended to: $RESULTS_JSONL"

# ==================== Step 2: Extract Bootstrap-Ready Scores ====================
# Reads the JSONL and pulls out results.raw (per-iteration scores) for all 4
# models. Saves a single JSON with per-model, per-dataset raw score lists.
#
# Metric mapping (raw dict key -> primary metric):
#   swerec, scala-sv, mmlu-sv, hellaswag-sv : "mcc"        (0-1 scale in raw)
#   suc3                                    : "micro_f1_no_misc"  (0-1 scale)
#   scandiqa-sv                             : "f1"          (0-100 % scale already)
#
# All scores are saved in both original scale (raw_scores_native) and 0-100
# scale (raw_scores_0_100) for convenience. scandiqa-sv f1 is already in
# 0-100, so both fields are identical for that task.

echo ""
echo "============================================================"
echo "Extracting per-iteration raw scores for bootstrap..."
echo "============================================================"

export EXTRACT_RESULTS_JSONL="$RESULTS_JSONL"
export EXTRACT_BOOTSTRAP_OUT="$BOOTSTRAP_OUT"
export EXTRACT_MODEL_NAMES="sp-100,sp-400,ev-100,ev-300"
export EXTRACT_MODEL_PATHS="${ALL_MODELS["sp-100"]},${ALL_MODELS["sp-400"]},${ALL_MODELS["ev-100"]},${ALL_MODELS["ev-300"]}"
export EXTRACT_NUM_ITERATIONS="$NUM_ITERATIONS"

apptainer exec \
    --env EXTRACT_RESULTS_JSONL="$EXTRACT_RESULTS_JSONL" \
    --env EXTRACT_BOOTSTRAP_OUT="$EXTRACT_BOOTSTRAP_OUT" \
    --env EXTRACT_MODEL_NAMES="$EXTRACT_MODEL_NAMES" \
    --env EXTRACT_MODEL_PATHS="$EXTRACT_MODEL_PATHS" \
    --env EXTRACT_NUM_ITERATIONS="$EXTRACT_NUM_ITERATIONS" \
    "$APPTAINER_ENV" \
    python3 << 'PYTHON_EXTRACT'

import json, os
from datetime import datetime
from pathlib import Path

RESULTS_JSONL   = os.environ["EXTRACT_RESULTS_JSONL"]
BOOTSTRAP_OUT   = os.environ["EXTRACT_BOOTSTRAP_OUT"]
MODEL_NAMES     = os.environ["EXTRACT_MODEL_NAMES"].split(",")
MODEL_PATHS     = os.environ["EXTRACT_MODEL_PATHS"].split(",")
NUM_ITERATIONS  = int(os.environ["EXTRACT_NUM_ITERATIONS"])

# Map model name -> checkpoint path
MODEL_MAP = dict(zip(MODEL_NAMES, MODEL_PATHS))

# Primary metric key in the raw dict, and whether to scale ×100 to reach 0-100
# scandiqa-sv f1 is already in %, so scale=1.0
DATASET_CONFIG = {
    "swerec":       {"raw_key": "mcc",              "scale": 100.0},
    "scala-sv":     {"raw_key": "mcc",              "scale": 100.0},
    "suc3":         {"raw_key": "micro_f1_no_misc", "scale": 100.0},
    "scandiqa-sv":  {"raw_key": "f1",               "scale": 1.0},
    "mmlu-sv":      {"raw_key": "mcc",              "scale": 100.0},
    "hellaswag-sv": {"raw_key": "mcc",              "scale": 100.0},
}
DATASET_ORDER = ["swerec", "scala-sv", "suc3", "scandiqa-sv", "mmlu-sv", "hellaswag-sv"]

# Load all JSONL records
with open(RESULTS_JSONL) as f:
    records = [json.loads(l) for l in f if l.strip()]
print(f"Loaded {len(records)} records from {RESULTS_JSONL}")

output = {
    "metadata": {
        "created": datetime.now().isoformat(),
        "description": (
            "Per-iteration raw scores from EuroEval for non-parametric bootstrap. "
            "Each 'raw_scores_native' entry is one EuroEval iteration (random subsample "
            "of the test set). 'raw_scores_0_100' are the same values rescaled to 0-100 "
            "to match EuroEval's reported totals. 'aggregate_raw' is the per-iteration "
            "mean across all 6 tasks (0-100 scale), usable for overall comparison bootstrap."
        ),
        "models": MODEL_NAMES,
        "datasets": DATASET_ORDER,
        "num_iterations_target": NUM_ITERATIONS,
        "results_source": RESULTS_JSONL,
    },
    "models": {}
}

for model_name in MODEL_NAMES:
    model_path = MODEL_MAP[model_name]
    output["models"][model_name] = {
        "path": model_path,
        "datasets": {},
        "aggregate_raw": None,
        "aggregate_mean": None,
        "missing_datasets": [],
    }

    per_iter_task_scores = {}  # dataset -> list of scores in 0-100

    for dataset in DATASET_ORDER:
        cfg = DATASET_CONFIG[dataset]
        raw_key = cfg["raw_key"]
        scale   = cfg["scale"]

        # Match record: model path must contain the checkpoint path, test split only.
        # EuroEval APPENDS to the JSONL on every run — it does not overwrite existing
        # entries. Take the LAST match so we always get the most recent run (K=20),
        # not the first (which may be an old K=3 record from a prior run).
        matches = [
            r for r in records
            if model_path in r.get("model", "")
            and r.get("dataset") == dataset
            and not r.get("validation_split", False)
        ]
        rec = matches[-1] if matches else None

        if rec is None:
            print(f"  WARNING: no test record found for {model_name} / {dataset}")
            output["models"][model_name]["missing_datasets"].append(dataset)
            continue

        raw_list = rec["results"]["raw"]
        total    = rec["results"]["total"]

        # Per-iteration primary metric values (native scale)
        raw_native  = [item[raw_key] for item in raw_list]
        # Rescaled to 0-100
        raw_0_100   = [v * scale for v in raw_native]

        # Reported total (already 0-100 in the JSONL)
        total_key   = f"test_{raw_key}"
        total_se_key = f"test_{raw_key}_se"
        total_mean  = total.get(total_key)
        total_se    = total.get(total_se_key)

        output["models"][model_name]["datasets"][dataset] = {
            "metric":           raw_key,
            "scale_factor":     scale,
            "raw_scores_native": raw_native,   # original 0-1 (or 0-100 for scandiqa f1)
            "raw_scores_0_100":  raw_0_100,    # 0-100 scale for all tasks
            "num_iterations":    len(raw_native),
            "total_mean":        total_mean,   # EuroEval reported mean (0-100)
            "total_se":          total_se,     # EuroEval reported SE (0-100)
        }
        per_iter_task_scores[dataset] = raw_0_100

        print(f"  {model_name}/{dataset}: {len(raw_native)} iters, "
              f"mean={total_mean:.2f}, se={total_se:.2f}")

    # Compute per-iteration aggregate across all available tasks
    available = [per_iter_task_scores[d] for d in DATASET_ORDER if d in per_iter_task_scores]
    if available:
        n_iters = min(len(s) for s in available)
        agg_raw = [
            sum(s[i] for s in available) / len(available)
            for i in range(n_iters)
        ]
        output["models"][model_name]["aggregate_raw"]  = agg_raw
        output["models"][model_name]["aggregate_mean"] = sum(agg_raw) / len(agg_raw)
        print(f"  {model_name} aggregate: {output['models'][model_name]['aggregate_mean']:.2f} "
              f"(from {len(agg_raw)} iterations, {len(available)}/6 tasks)")

# Save
Path(BOOTSTRAP_OUT).parent.mkdir(parents=True, exist_ok=True)
with open(BOOTSTRAP_OUT, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nBootstrap-ready scores saved -> {BOOTSTRAP_OUT}")
print("Models summary:")
for name in MODEL_NAMES:
    m = output["models"][name]
    n_ds = len(m["datasets"])
    agg  = m["aggregate_mean"]
    missing = m["missing_datasets"]
    agg_str = f"{agg:.2f}" if agg is not None else "N/A"
    print(f"  {name}: {n_ds}/6 datasets, aggregate={agg_str}"
          + (f", MISSING={missing}" if missing else ""))

PYTHON_EXTRACT

echo "Extraction exit code: $?"

# ==================== Completion ====================
echo ""
echo "============================================================"
echo "Done: $(date)"
echo ""
echo "Files written:"
echo "  EuroEval JSONL (all benchmark records):"
echo "    $RESULTS_JSONL"
echo ""
echo "  Bootstrap-ready per-iteration scores:"
echo "    $BOOTSTRAP_OUT"
echo ""
echo "To run bootstrap comparison between any two models, load"
echo "bootstrap_raw_scores.json and resample from 'aggregate_raw'"
echo "(overall) or from per-task 'raw_scores_0_100' lists."
echo "============================================================"
