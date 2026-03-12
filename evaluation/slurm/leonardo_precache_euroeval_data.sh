#!/bin/bash
# Run this on the Leonardo LOGIN NODE before submitting the eval job.
# Login nodes have internet access; compute nodes do not.
#
# Uses euroeval's exact internal code path (load_raw_data) to download
# and cache datasets with the correct token and cache structure.
#
# Usage: bash slurm/leonardo_precache_euroeval_data.sh

set -euo pipefail

CACHE_DIR="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/.euroeval_cache"
CONTAINER="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/containers/euroeval.sif"

export SINGULARITYENV_HF_HOME="${CACHE_DIR}/model_cache"
export SINGULARITYENV_HF_HUB_OFFLINE=0
export SINGULARITYENV_TRANSFORMERS_OFFLINE=0
export SINGULARITYENV_HF_TOKEN="${HF_TOKEN:-}"
export SINGULARITYENV_SSL_CERT_FILE=""
export SINGULARITYENV_REQUESTS_CA_BUNDLE=""
export SINGULARITYENV_CURL_CA_BUNDLE=""

mkdir -p "$CACHE_DIR" "${CACHE_DIR}/model_cache"

if [ ! -f "$CONTAINER" ]; then
    echo "ERROR: Container not found: $CONTAINER"
    exit 1
fi

if command -v singularity &>/dev/null; then
    CONTAINER_CMD="singularity"
elif command -v apptainer &>/dev/null; then
    CONTAINER_CMD="apptainer"
else
    echo "ERROR: Neither singularity nor apptainer found"
    exit 1
fi

echo "============================================================"
echo "Pre-caching EuroEval Swedish datasets (Leonardo login node)"
echo "============================================================"
echo "Container: $CONTAINER"
echo "Cache dir: $CACHE_DIR"
echo "Runtime: $CONTAINER_CMD"
echo ""

$CONTAINER_CMD exec \
    --bind "$CACHE_DIR":"$CACHE_DIR" \
    "$CONTAINER" \
    python3 << 'PYEOF'
import os
import sys

CACHE_DIR = "/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/.euroeval_cache"
os.environ["HF_HOME"] = f"{CACHE_DIR}/model_cache"
os.environ["HF_HUB_OFFLINE"] = "0"

# Step 1: Find out what cache_dir euroeval actually passes to load_dataset
print("=== Step 1: Determine actual cache_dir used by euroeval ===\n")

from euroeval import Benchmarker

benchmarker = Benchmarker(
    language="sv",
    cache_dir=CACHE_DIR,
    evaluate_test_split=True,
)

actual_cache_dir = benchmarker.benchmark_config.cache_dir
print(f"--cache-dir value:           {CACHE_DIR}")
print(f"benchmark_config.cache_dir:  {actual_cache_dir}")
print()

# Step 2: Get Swedish dataset configs with their huggingface_id values
print("=== Step 2: Load Swedish dataset configs ===\n")

from euroeval.dataset_configs import swedish as sv_mod

sv_configs = {}
for name, obj in vars(sv_mod).items():
    if name.endswith("_CONFIG") and hasattr(obj, "huggingface_id"):
        sv_configs[name] = obj
        print(f"  {name}: huggingface_id={obj.huggingface_id}")

print(f"\nFound {len(sv_configs)} Swedish dataset configs\n")

# Step 3: Download each dataset using euroeval's exact load_raw_data function
print("=== Step 3: Downloading datasets via euroeval's load_raw_data ===\n")

from euroeval.data_loading import load_raw_data

success = 0
failed = 0

for name, cfg in sv_configs.items():
    print(f"Downloading {cfg.huggingface_id} (cache_dir={actual_cache_dir})...")
    try:
        dataset = load_raw_data(dataset_config=cfg, cache_dir=actual_cache_dir)
        splits = list(dataset.keys())
        sizes = {s: len(dataset[s]) for s in splits}
        print(f"  OK — splits: {sizes}")
        success += 1
    except Exception as e:
        print(f"  FAILED: {e}")
        failed += 1

print(f"\n=== Results: {success} succeeded, {failed} failed ===")
print(f"Cache stored at: {actual_cache_dir}")

# Step 4: Pre-cache evaluate metrics (needed for offline compute nodes)
print("\n=== Step 4: Pre-caching evaluate metrics ===\n")

import evaluate

# All 7 metrics from euroeval/metrics.py source code
metrics_to_cache = [
    "matthews_correlation",
    "seqeval",
    "f1",
    "accuracy",
    "bertscore",
    "rouge",
    "squad_v2",
]

metrics_ok = 0
for metric_name in metrics_to_cache:
    try:
        m = evaluate.load(metric_name)
        print(f"  {metric_name}: OK")
        metrics_ok += 1
    except Exception as e:
        print(f"  {metric_name}: FAILED ({e})")

print(f"\n=== Metrics: {metrics_ok}/{len(metrics_to_cache)} cached ===")
print(f"Metrics cached in: {os.environ.get('HF_HOME', '~/.cache')}")
PYEOF

echo ""
echo "============================================================"
echo "Pre-caching complete."
echo ""
echo "If all datasets downloaded, submit the eval job:"
echo "  sbatch slurm/leonardo_eval_swedish_testset_sft.sh"
echo "============================================================"
