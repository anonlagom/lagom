#!/bin/bash
# Standalone result parser for SP-GRPO & EV-GRPO validation results.
# Run this directly (no GPU needed): bash slurm/parse_sv_val_results.sh

set -euo pipefail

SP_GRPO_RESULTS_JSON="$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/metrics/VAL_SV_SP_GRPO.json"
EV_GRPO_RESULTS_JSON="$PROJECT_DIR/frodi_data/self_play_rl_swedish/metrics/VAL_SV_EV_GRPO.json"

APPTAINER_ENV="$PROJECT_DIR/euroeval.sif"

echo "Parsing EuroEval validation results for SP-GRPO & EV-GRPO..."
echo "SP-GRPO output: $SP_GRPO_RESULTS_JSON"
echo "EV-GRPO output: $EV_GRPO_RESULTS_JSON"

# Run inside apptainer so we get Python 3.10 (same as evaluation),
# not the host's Python 3.6 which caused the original crash.
apptainer exec \
    --env SSL_CERT_FILE="" \
    --env REQUESTS_CA_BUNDLE="" \
    --env CURL_CA_BUNDLE="" \
    "$APPTAINER_ENV" \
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
    """Load existing JSON, or create a fresh store. Handles empty/corrupt files."""
    if os.path.exists(path):
        try:
            with open(path, 'r') as f:
                content = f.read().strip()
            if content:
                return json.loads(content)
            else:
                print(f"NOTE: {path} was empty — starting fresh.")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"WARNING: Could not parse {path} ({e}) — starting fresh.")
    return make_empty_store(label)

def load_euroeval_records(path):
    records = []
    if not os.path.exists(path):
        print(f"ERROR: EuroEval results file not found: {path}")
        return records
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    print(f"Loaded {len(records)} records from {path}")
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
echo "Done."
echo "SP-GRPO results: $SP_GRPO_RESULTS_JSON"
echo "EV-GRPO results: $EV_GRPO_RESULTS_JSON"
