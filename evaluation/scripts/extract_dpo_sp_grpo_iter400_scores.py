"""
Standalone extraction script for DPO-sp-GRPO iter_400 only.
Reads the iter_400-specific JSONL and writes bootstrap-ready JSON
to the same iter_400 folder.

Does NOT read or modify any iter 100-300 files.

Run on the login node (no container needed):
    python3 scripts/extract_dpo_sp_grpo_iter400_scores.py
"""

import json
from datetime import datetime
from pathlib import Path

# ==================== Configuration ====================
ITER400_DIR   = "$PROJECT_DIR/euroeval/results_dpo_sp_grpo/iter_400"
RESULTS_JSONL = f"{ITER400_DIR}/euroeval_benchmark_results.jsonl"
BOOTSTRAP_OUT = f"{ITER400_DIR}/bootstrap_raw_scores_dpo_sp_grpo_iter400_k10.json"

MODEL_PATH = (
    "$PROJECT_DIR/frodi_data/dpo_model"
    "/dpo_sp_grpo/iteration-400-storage/checkpoints/checkpoint-400"
)

DATASET_CONFIG = {
    "swerec":       {"raw_key": "mcc",              "scale": 100.0, "display": "SweRec (Sentiment)"},
    "scala-sv":     {"raw_key": "mcc",              "scale": 100.0, "display": "ScaLA-SV (Linguistic)"},
    "suc3":         {"raw_key": "micro_f1_no_misc", "scale": 100.0, "display": "SUC3 (NER)"},
    "scandiqa-sv":  {"raw_key": "f1",               "scale": 1.0,   "display": "ScandiQA-SV (Reading)"},
    "mmlu-sv":      {"raw_key": "mcc",              "scale": 100.0, "display": "MMLU-SV (Knowledge)"},
    "hellaswag-sv": {"raw_key": "mcc",              "scale": 100.0, "display": "HellaSwag-SV (Reasoning)"},
}
CORE_DATASETS = ["swerec", "scala-sv", "suc3", "scandiqa-sv", "mmlu-sv", "hellaswag-sv"]

# ==================== Load JSONL ====================
with open(RESULTS_JSONL) as f:
    records = [json.loads(l) for l in f if l.strip()]
print(f"Loaded {len(records)} record(s) from {RESULTS_JSONL}")

# ==================== Extract ====================
per_iter_scores = {}
datasets_out    = {}
missing         = []

for dataset in CORE_DATASETS:
    cfg     = DATASET_CONFIG[dataset]
    raw_key = cfg["raw_key"]
    scale   = cfg["scale"]

    matches = [
        r for r in records
        if MODEL_PATH in r.get("model", "")
        and r.get("dataset") == dataset
        and not r.get("validation_split", False)
    ]

    if not matches:
        print(f"  WARNING: no test record found for iter_400/{dataset}")
        missing.append(dataset)
        continue

    if len(matches) > 1:
        print(f"  INFO: {len(matches)} records for iter_400/{dataset} — using last (most recent)")

    rec   = matches[-1]
    total = rec["results"]["total"]

    raw_native = [item[raw_key] for item in rec["results"]["raw"]]
    raw_0_100  = [v * scale for v in raw_native]

    total_mean = total.get(f"test_{raw_key}")
    total_se   = total.get(f"test_{raw_key}_se")

    datasets_out[dataset] = {
        "metric":            raw_key,
        "scale_factor":      scale,
        "display_name":      cfg["display"],
        "raw_scores_native": raw_native,
        "raw_scores_0_100":  raw_0_100,
        "num_iterations":    len(raw_native),
        "total_mean":        total_mean,
        "total_se":          total_se,
    }
    per_iter_scores[dataset] = raw_0_100
    print(f"  iter_400/{dataset}: {len(raw_native)} iters, mean={total_mean:.3f}, se={total_se:.4f}")

# Aggregate across tasks (per-iteration mean over all 6 datasets)
available = [per_iter_scores[d] for d in CORE_DATASETS if d in per_iter_scores]
if available:
    n_iters  = min(len(s) for s in available)
    agg_raw  = [sum(s[i] for s in available) / len(available) for i in range(n_iters)]
    agg_mean = sum(agg_raw) / len(agg_raw)
    print(f"\n  iter_400 aggregate: {agg_mean:.3f}  ({n_iters} iters, {len(available)}/6 tasks)")
else:
    agg_raw  = None
    agg_mean = None
    print("\n  WARNING: no datasets extracted — aggregate cannot be computed")

# ==================== Build Output ====================
output = {
    "metadata": {
        "created": datetime.now().isoformat(),
        "description": (
            "Per-iteration raw scores for DPO-sp-GRPO iter_400 on the Swedish EuroEval "
            "test set. K=10 iterations. Use 'aggregate_raw' for non-parametric bootstrap CI. "
            "Retrained from checkpoint-300 starting point (original iter_400 was overwritten)."
        ),
        "experiment":           "DPO-sp-GRPO iter_400",
        "model_path":           MODEL_PATH,
        "datasets":             CORE_DATASETS,
        "num_iterations_target": 10,
        "results_source":       RESULTS_JSONL,
        "bootstrap_out":        BOOTSTRAP_OUT,
    },
    "models": {
        "iter_400": {
            "path":             MODEL_PATH,
            "datasets":         datasets_out,
            "aggregate_raw":    agg_raw,
            "aggregate_mean":   agg_mean,
            "missing_datasets": missing,
        }
    },
}

# ==================== Save ====================
Path(BOOTSTRAP_OUT).parent.mkdir(parents=True, exist_ok=True)
with open(BOOTSTRAP_OUT, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nSaved -> {BOOTSTRAP_OUT}")
print("\nOutput files (iter_400 folder only):")
print(f"  JSONL source: {RESULTS_JSONL}")
print(f"  Bootstrap JSON: {BOOTSTRAP_OUT}")
if missing:
    print(f"\nWARNING: missing datasets: {missing}")
