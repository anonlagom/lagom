#!/bin/bash
#SBATCH -A Berzelius-2026-50
#SBATCH --job-name=eval_sv_baseline_k20
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=$PROJECT_DIR/euroeval/logs/eval_sv_baseline_k20_%j.out
#SBATCH --error=$PROJECT_DIR/euroeval/logs/eval_sv_baseline_k20_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ==================== Configuration ====================
NUM_ITERATIONS=20

MODEL_NAME="baseline"
MODEL_PATH="$PROJECT_DIR/frodi_data/distillation_swedish/cpt_checkpoint_epoch_1"

EUROEVAL_BASE="$PROJECT_DIR/euroeval"
CACHE_DIR="${EUROEVAL_BASE}/.euroeval_cache"
RESULTS_DIR="${EUROEVAL_BASE}/results_baseline"
LOGS_DIR="${EUROEVAL_BASE}/logs"
APPTAINER_ENV="$PROJECT_DIR/euroeval.sif"

# Temp dir — empty working dir forces EuroEval to skip its results cache
# and run all 6 tasks fresh for K=20 iterations.
TEMP_DIR="${RESULTS_DIR}/k20_temp/${MODEL_NAME}"

# K=20 records for the baseline, saved to its own dedicated results folder.
RESULTS_JSONL="${RESULTS_DIR}/euroeval_benchmark_results.jsonl"

# Extracted bootstrap-ready scores for the baseline.
BOOTSTRAP_OUT="${RESULTS_DIR}/bootstrap_raw_scores_baseline_k20.json"

# ==================== Environment ====================
export HF_HOME="${CACHE_DIR}/model_cache"
export HF_DATASETS_CACHE="${CACHE_DIR}/datasets"
export EUROEVAL_CACHE_DIR="$CACHE_DIR"
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export PYTORCH_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"

mkdir -p "$LOGS_DIR" "$RESULTS_DIR" "$TEMP_DIR"

# ==================== Job Info ====================
echo "============================================================"
echo "Swedish EuroEval TEST SET — Baseline K=20"
echo "============================================================"
echo "Job ID:     $SLURM_JOB_ID"
echo "Node:       $SLURMD_NODENAME"
echo "Start:      $(date)"
echo "Iterations: $NUM_ITERATIONS"
echo ""
echo "Model:      $MODEL_NAME"
echo "Path:       $MODEL_PATH"
echo "Temp dir:   $TEMP_DIR  (empty — bypasses EuroEval results cache)"
echo ""
echo "JSONL:      $RESULTS_JSONL"
echo "Bootstrap:  $BOOTSTRAP_OUT"
echo "============================================================"

nvidia-smi || true

# ==================== Verify Paths ====================
[ -f "$APPTAINER_ENV" ]          || { echo "ERROR: Container not found: $APPTAINER_ENV"; exit 1; }
[ -f "${MODEL_PATH}/config.json" ] || { echo "ERROR: Model not found: $MODEL_PATH"; exit 1; }

# ==================== Step 1: Run EuroEval ====================
echo ""
echo "============================================================"
echo "Running EuroEval: $MODEL_NAME"
echo "Time: $(date)"
echo "============================================================"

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

echo "EuroEval exit code: $?"

temp_jsonl="${TEMP_DIR}/euroeval_benchmark_results.jsonl"
if [ -f "$temp_jsonl" ]; then
    cat "$temp_jsonl" >> "$RESULTS_JSONL"
    echo "Appended $(wc -l < "$temp_jsonl") record(s) -> $RESULTS_JSONL"
else
    echo "ERROR: no JSONL produced in $TEMP_DIR — check EuroEval output above"
    exit 1
fi

echo ""
echo "Step 1 complete."

# ==================== Step 2: Extract Bootstrap-Ready Scores ====================
echo ""
echo "============================================================"
echo "Extracting per-iteration raw scores -> $BOOTSTRAP_OUT"
echo "============================================================"

export EXTRACT_RESULTS_JSONL="$RESULTS_JSONL"
export EXTRACT_BOOTSTRAP_OUT="$BOOTSTRAP_OUT"
export EXTRACT_MODEL_PATH="$MODEL_PATH"

apptainer exec \
    --env EXTRACT_RESULTS_JSONL="$EXTRACT_RESULTS_JSONL" \
    --env EXTRACT_BOOTSTRAP_OUT="$EXTRACT_BOOTSTRAP_OUT" \
    --env EXTRACT_MODEL_PATH="$EXTRACT_MODEL_PATH" \
    "$APPTAINER_ENV" \
    python3 << 'PYTHON_EXTRACT'

import json, os
from datetime import datetime
from pathlib import Path

RESULTS_JSONL  = os.environ["EXTRACT_RESULTS_JSONL"]
BOOTSTRAP_OUT  = os.environ["EXTRACT_BOOTSTRAP_OUT"]
MODEL_PATH     = os.environ["EXTRACT_MODEL_PATH"]

DATASET_CONFIG = {
    "swerec":       {"raw_key": "mcc",              "scale": 100.0},
    "scala-sv":     {"raw_key": "mcc",              "scale": 100.0},
    "suc3":         {"raw_key": "micro_f1_no_misc", "scale": 100.0},
    "scandiqa-sv":  {"raw_key": "f1",               "scale": 1.0},
    "mmlu-sv":      {"raw_key": "mcc",              "scale": 100.0},
    "hellaswag-sv": {"raw_key": "mcc",              "scale": 100.0},
}
DATASET_ORDER = ["swerec", "scala-sv", "suc3", "scandiqa-sv", "mmlu-sv", "hellaswag-sv"]

with open(RESULTS_JSONL) as f:
    records = [json.loads(line) for line in f if line.strip()]
print(f"Loaded {len(records)} records from {RESULTS_JSONL}")

output = {
    "metadata": {
        "created": datetime.now().isoformat(),
        "description": (
            "Per-iteration raw scores for the baseline model (Qwen3-1.7B CPT epoch 1). "
            "K=20 iterations. Use 'aggregate_raw' for non-parametric bootstrap CI."
        ),
        "model_name": "baseline",
        "model_path": MODEL_PATH,
        "datasets": DATASET_ORDER,
        "num_iterations_target": 20,
        "results_source": RESULTS_JSONL,
    },
    "models": {
        "baseline": {
            "path": MODEL_PATH,
            "datasets": {},
            "aggregate_raw": None,
            "aggregate_mean": None,
            "missing_datasets": [],
        }
    },
}

per_iter_task_scores = {}

for dataset in DATASET_ORDER:
    cfg     = DATASET_CONFIG[dataset]
    raw_key = cfg["raw_key"]
    scale   = cfg["scale"]

    # Take the last matching record — EuroEval appends, not overwrites.
    matches = [
        r for r in records
        if MODEL_PATH in r.get("model", "")
        and r.get("dataset") == dataset
        and not r.get("validation_split", False)
    ]

    if not matches:
        print(f"  WARNING: no test record found for baseline / {dataset}")
        output["models"]["baseline"]["missing_datasets"].append(dataset)
        continue

    if len(matches) > 1:
        print(f"  INFO: {len(matches)} records for baseline/{dataset} — using the last (most recent)")

    rec   = matches[-1]
    total = rec["results"]["total"]

    raw_native = [item[raw_key] for item in rec["results"]["raw"]]
    raw_0_100  = [v * scale for v in raw_native]

    total_mean = total.get(f"test_{raw_key}")
    total_se   = total.get(f"test_{raw_key}_se")

    output["models"]["baseline"]["datasets"][dataset] = {
        "metric":            raw_key,
        "scale_factor":      scale,
        "raw_scores_native": raw_native,
        "raw_scores_0_100":  raw_0_100,
        "num_iterations":    len(raw_native),
        "total_mean":        total_mean,
        "total_se":          total_se,
    }
    per_iter_task_scores[dataset] = raw_0_100
    print(f"  baseline/{dataset}: {len(raw_native)} iters, mean={total_mean:.2f}, se={total_se:.2f}")

available = [per_iter_task_scores[d] for d in DATASET_ORDER if d in per_iter_task_scores]
if available:
    n_iters = min(len(s) for s in available)
    agg_raw = [sum(s[i] for s in available) / len(available) for i in range(n_iters)]
    output["models"]["baseline"]["aggregate_raw"]  = agg_raw
    output["models"]["baseline"]["aggregate_mean"] = sum(agg_raw) / len(agg_raw)
    print(f"  baseline aggregate: {output['models']['baseline']['aggregate_mean']:.2f} "
          f"({len(agg_raw)} iterations, {len(available)}/6 tasks)")

Path(BOOTSTRAP_OUT).parent.mkdir(parents=True, exist_ok=True)
with open(BOOTSTRAP_OUT, "w") as f:
    json.dump(output, f, indent=2)
print(f"\nBootstrap-ready scores saved -> {BOOTSTRAP_OUT}")

PYTHON_EXTRACT

echo "Extraction exit code: $?"

# ==================== Completion ====================
echo ""
echo "============================================================"
echo "Done: $(date)"
echo ""
echo "Files written:"
echo "  Shared EuroEval JSONL (K=20 baseline records appended):"
echo "    $RESULTS_JSONL"
echo ""
echo "  Baseline bootstrap-ready scores (K=20):"
echo "    $BOOTSTRAP_OUT"
echo ""
echo "  Temp dir (can be deleted):"
echo "    $TEMP_DIR"
echo "============================================================"
