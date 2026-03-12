"""
Standalone extraction script — no dependencies beyond standard library.
Reads euroeval_benchmark_results.jsonl and writes bootstrap_raw_scores_k20.json.

Takes the LAST matching record per model+dataset (EuroEval appends, not overwrites),
so this correctly picks up the K=20 results from the most recent run.

Run directly on the login node — no container, no GPU, no SLURM needed:
    python3 scripts/extract_bootstrap_scores.py
"""

import json
import os
from datetime import datetime
from pathlib import Path

# ==================== Configuration ====================
RESULTS_JSONL  = "$PROJECT_DIR/euroeval/results/euroeval_benchmark_results.jsonl"
BOOTSTRAP_OUT  = "$PROJECT_DIR/euroeval/results/bootstrap_raw_scores_k20.json"

MODEL_NAMES = ["sp-100", "sp-400", "ev-100", "ev-300"]
MODEL_PATHS = {
    "sp-100": "$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/eval_checkpoints/iter_100",
    "sp-400": "$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/eval_checkpoints/iter_400",
    "ev-100": "$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints/iter_100",
    "ev-300": "$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints/iter_300",
}

# Primary metric key in raw dict + scale factor to reach 0-100
DATASET_CONFIG = {
    "swerec":       {"raw_key": "mcc",              "scale": 100.0},
    "scala-sv":     {"raw_key": "mcc",              "scale": 100.0},
    "suc3":         {"raw_key": "micro_f1_no_misc", "scale": 100.0},
    "scandiqa-sv":  {"raw_key": "f1",               "scale": 1.0},
    "mmlu-sv":      {"raw_key": "mcc",              "scale": 100.0},
    "hellaswag-sv": {"raw_key": "mcc",              "scale": 100.0},
}
DATASET_ORDER = ["swerec", "scala-sv", "suc3", "scandiqa-sv", "mmlu-sv", "hellaswag-sv"]

# ==================== Load JSONL ====================
with open(RESULTS_JSONL) as f:
    records = [json.loads(line) for line in f if line.strip()]
print(f"Loaded {len(records)} records from {RESULTS_JSONL}")

# ==================== Extract ====================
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
        "num_iterations_target": 20,
        "results_source": RESULTS_JSONL,
    },
    "models": {},
}

for model_name in MODEL_NAMES:
    model_path = MODEL_PATHS[model_name]
    output["models"][model_name] = {
        "path": model_path,
        "datasets": {},
        "aggregate_raw": None,
        "aggregate_mean": None,
        "missing_datasets": [],
    }

    per_iter_task_scores = {}

    for dataset in DATASET_ORDER:
        cfg     = DATASET_CONFIG[dataset]
        raw_key = cfg["raw_key"]
        scale   = cfg["scale"]

        # Take the LAST matching record — EuroEval appends, so last = most recent run.
        matches = [
            r for r in records
            if model_path in r.get("model", "")
            and r.get("dataset") == dataset
            and not r.get("validation_split", False)
        ]

        if not matches:
            print(f"  WARNING: no test record found for {model_name} / {dataset}")
            output["models"][model_name]["missing_datasets"].append(dataset)
            continue

        rec   = matches[-1]
        n_found = len(matches)
        if n_found > 1:
            print(f"  INFO: {n_found} records found for {model_name}/{dataset} — using the last (most recent)")

        raw_list = rec["results"]["raw"]
        total    = rec["results"]["total"]

        raw_native = [item[raw_key] for item in raw_list]
        raw_0_100  = [v * scale for v in raw_native]

        total_key    = f"test_{raw_key}"
        total_se_key = f"test_{raw_key}_se"
        total_mean   = total.get(total_key)
        total_se     = total.get(total_se_key)

        output["models"][model_name]["datasets"][dataset] = {
            "metric":            raw_key,
            "scale_factor":      scale,
            "raw_scores_native": raw_native,
            "raw_scores_0_100":  raw_0_100,
            "num_iterations":    len(raw_native),
            "total_mean":        total_mean,
            "total_se":          total_se,
        }
        per_iter_task_scores[dataset] = raw_0_100
        print(f"  {model_name}/{dataset}: {len(raw_native)} iters, mean={total_mean:.2f}, se={total_se:.2f}")

    available = [per_iter_task_scores[d] for d in DATASET_ORDER if d in per_iter_task_scores]
    if available:
        n_iters = min(len(s) for s in available)
        agg_raw = [sum(s[i] for s in available) / len(available) for i in range(n_iters)]
        output["models"][model_name]["aggregate_raw"]  = agg_raw
        output["models"][model_name]["aggregate_mean"] = sum(agg_raw) / len(agg_raw)
        print(f"  {model_name} aggregate: {output['models'][model_name]['aggregate_mean']:.2f} "
              f"({len(agg_raw)} iterations, {len(available)}/6 tasks)")

# ==================== Save ====================
Path(BOOTSTRAP_OUT).parent.mkdir(parents=True, exist_ok=True)
with open(BOOTSTRAP_OUT, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nSaved -> {BOOTSTRAP_OUT}")
print("\nSummary:")
for name in MODEL_NAMES:
    m   = output["models"][name]
    agg = m["aggregate_mean"]
    n   = len(m["datasets"])
    missing = m["missing_datasets"]
    print(f"  {name}: {n}/6 datasets, aggregate={agg:.2f}"
          + (f", MISSING={missing}" if missing else ""))
