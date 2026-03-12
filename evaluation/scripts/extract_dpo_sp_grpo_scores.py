"""
Standalone extraction script — no dependencies beyond standard library.
Reads euroeval_benchmark_results.jsonl from results_dpo_sp_grpo and writes
a bootstrap-ready JSON with per-iteration raw scores for each checkpoint.

Run directly on the login node — no container, no GPU, no SLURM needed:
    python3 scripts/extract_dpo_sp_grpo_scores.py

NOTE: iter_400 is NOT included.
      The original final_model (iter 400) was overwritten by a re-run on 2026-03-10 07:16.
      Evidence: metrics/pending_eval_checkpoints.jsonl shows final_model saved as iter 400
      at 2026-03-10T00:06:37, then overwritten with iter 100 at 2026-03-10T07:16:16.
      If iter_400 is recovered from backup, add it to MODEL_NAMES and MODEL_PATHS below.
"""

import json
from datetime import datetime
from pathlib import Path

# ==================== Configuration ====================
RESULTS_JSONL = "$PROJECT_DIR/euroeval/results_dpo_sp_grpo/euroeval_benchmark_results.jsonl"
BOOTSTRAP_OUT = "$PROJECT_DIR/euroeval/results_dpo_sp_grpo/bootstrap_dpo_sp_grpo/bootstrap_raw_scores_dpo_sp_grpo_k10.json"

SP_GRPO_BASE = "$PROJECT_DIR/frodi_data/dpo_model/dpo_sp_grpo"

# iter_100: checkpoints/checkpoint-100  (re-run Mar 10 07:11, confirmed iter 100)
# iter_200: current_checkpoint_200       (original run Mar 9 08:21, confirmed iter 200)
# iter_300: current_checkpoint_300       (original run Mar 9 16:12, confirmed iter 300)
# iter_400: MISSING — final_model was overwritten by re-run
MODEL_NAMES = ["iter_100", "iter_200", "iter_300"]
MODEL_PATHS = {
    "iter_100": f"{SP_GRPO_BASE}/checkpoints/checkpoint-100",
    "iter_200": f"{SP_GRPO_BASE}/current_checkpoint_200",
    "iter_300": f"{SP_GRPO_BASE}/current_checkpoint_300",
}

# Primary metric key + scale to reach 0-100
DATASET_CONFIG = {
    "swerec":       {"raw_key": "mcc",              "scale": 100.0},
    "scala-sv":     {"raw_key": "mcc",              "scale": 100.0},
    "suc3":         {"raw_key": "micro_f1_no_misc", "scale": 100.0},
    "scandiqa-sv":  {"raw_key": "f1",               "scale": 1.0},
    "mmlu-sv":      {"raw_key": "mcc",              "scale": 100.0},
    "hellaswag-sv": {"raw_key": "mcc",              "scale": 100.0},
}
CORE_DATASETS = ["swerec", "scala-sv", "suc3", "scandiqa-sv", "mmlu-sv", "hellaswag-sv"]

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
    records = [json.loads(l) for l in f if l.strip()]
print(f"Loaded {len(records)} records from {RESULTS_JSONL}")

# ==================== Extract ====================
output = {
    "metadata": {
        "created": datetime.now().isoformat(),
        "description": (
            "Per-iteration raw scores for DPO-sp-GRPO checkpoints on the Swedish EuroEval "
            "test set. K=10 iterations per model. Use 'aggregate_raw' for non-parametric "
            "bootstrap CI."
        ),
        "experiment": "DPO-sp-GRPO checkpoints",
        "checkpoints_base": SP_GRPO_BASE,
        "models": MODEL_NAMES,
        "models_missing": ["iter_400"],
        "iter_400_note": (
            "Original final_model (iter 400) was overwritten by a re-run on 2026-03-10 07:16. "
            "pending_eval_checkpoints.jsonl confirms: final_model was iter 400 at 00:06:37, "
            "then overwritten with iter 100 at 07:16:16."
        ),
        "datasets": CORE_DATASETS,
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

    per_iter_scores = {}

    for dataset in CORE_DATASETS:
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
            print(f"  INFO: {len(matches)} records for {model_name}/{dataset} — using last (most recent)")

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
        per_iter_scores[dataset] = raw_0_100
        print(f"  {model_name}/{dataset}: {len(raw_native)} iters, mean={total_mean:.3f}, se={total_se:.4f}")

    available = [per_iter_scores[d] for d in CORE_DATASETS if d in per_iter_scores]
    if available:
        n_iters = min(len(s) for s in available)
        agg_raw = [sum(s[i] for s in available) / len(available) for i in range(n_iters)]
        output["models"][model_name]["aggregate_raw"]  = agg_raw
        output["models"][model_name]["aggregate_mean"] = sum(agg_raw) / len(agg_raw)
        print(f"  => {model_name} aggregate: {output['models'][model_name]['aggregate_mean']:.3f}  "
              f"({len(agg_raw)} iters, {len(available)}/6 tasks)")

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
    agg_str = f"{agg:.3f}" if agg is not None else "N/A"
    print(f"  {name}: {n}/6 datasets, aggregate={agg_str}"
          + (f", MISSING={missing}" if missing else ""))
print(f"  iter_400: SKIPPED (checkpoint overwritten)")
