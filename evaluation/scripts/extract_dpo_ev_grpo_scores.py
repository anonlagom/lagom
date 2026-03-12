"""
Standalone extraction script — no dependencies beyond standard library.
Reads euroeval_benchmark_results.jsonl from results_dpo_ev_grpo and writes
a summary JSON with per-task scores and aggregate for each checkpoint.

Takes the LAST matching record per model+dataset (EuroEval appends, not overwrites).

Run directly on the login node — no container, no GPU, no SLURM needed:
    python3 scripts/extract_dpo_ev_grpo_scores.py
"""

import json
import os
from datetime import datetime
from pathlib import Path

# ==================== Configuration ====================
RESULTS_JSONL = "$PROJECT_DIR/euroeval/results_dpo_ev_grpo/euroeval_benchmark_results.jsonl"
SUMMARY_OUT   = "$PROJECT_DIR/euroeval/results_dpo_ev_grpo/dpo_ev_grpo_swedish_testset_results.json"

CHECKPOINTS_BASE = "$PROJECT_DIR/frodi_data/dpo_model/dpo_ev_grpo/checkpoints"

MODEL_NAMES = ["iter_100", "iter_200", "iter_300", "iter_400"]
MODEL_PATHS = {name: f"{CHECKPOINTS_BASE}/{name}" for name in MODEL_NAMES}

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

DATASET_DISPLAY = {
    "swerec":       "SweRec (Sentiment)",
    "scala-sv":     "ScaLA-SV (Linguistic)",
    "suc3":         "SUC3 (NER)",
    "scandiqa-sv":  "ScandiQA-SV (Reading)",
    "mmlu-sv":      "MMLU-SV (Knowledge)",
    "hellaswag-sv": "HellaSwag-SV (Reasoning)",
}

# ==================== Load JSONL ====================
with open(RESULTS_JSONL) as f:
    records = [json.loads(line) for line in f if line.strip()]
print(f"Loaded {len(records)} records from {RESULTS_JSONL}")

# ==================== Extract ====================
output = {
    "metadata": {
        "created": datetime.now().isoformat(),
        "description": (
            "Per-task scores and aggregate for DPO+ev-GRPO checkpoints on the "
            "Swedish EuroEval test set. 10 iterations per model. "
            "Each dataset entry includes raw per-iteration scores (0-100 scale) "
            "for bootstrap CI analysis."
        ),
        "experiment": "DPO+ev-GRPO checkpoints",
        "checkpoints_base": CHECKPOINTS_BASE,
        "models": MODEL_NAMES,
        "datasets": DATASET_ORDER,
        "num_iterations_target": 10,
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

        if len(matches) > 1:
            print(f"  INFO: {len(matches)} records for {model_name}/{dataset} — using the last (most recent)")

        rec   = matches[-1]
        total = rec["results"]["total"]

        raw_native = [item[raw_key] for item in rec["results"]["raw"]]
        raw_0_100  = [v * scale for v in raw_native]

        total_mean = total.get(f"test_{raw_key}")
        total_se   = total.get(f"test_{raw_key}_se")

        output["models"][model_name]["datasets"][dataset] = {
            "metric":            raw_key,
            "scale_factor":      scale,
            "display_name":      DATASET_DISPLAY[dataset],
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
Path(SUMMARY_OUT).parent.mkdir(parents=True, exist_ok=True)
with open(SUMMARY_OUT, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nSaved -> {SUMMARY_OUT}")
print("\nSummary:")
for name in MODEL_NAMES:
    m   = output["models"][name]
    agg = m["aggregate_mean"]
    n   = len(m["datasets"])
    missing = m["missing_datasets"]
    agg_str = f"{agg:.2f}" if agg is not None else "N/A"
    print(f"  {name}: {n}/6 datasets, aggregate={agg_str}"
          + (f", MISSING={missing}" if missing else ""))
