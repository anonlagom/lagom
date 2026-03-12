#!/bin/bash
#SBATCH -A Berzelius-2026-50
#SBATCH --job-name=pred_sv_bootstrap
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=$PROJECT_DIR/euroeval/logs/pred_sv_bootstrap_%j.out
#SBATCH --error=$PROJECT_DIR/euroeval/logs/pred_sv_bootstrap_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail

# ==================== Configuration ====================
EUROEVAL_BASE="$PROJECT_DIR/euroeval"
CACHE_DIR="${EUROEVAL_BASE}/.euroeval_cache"
PREDICTIONS_BASE="${EUROEVAL_BASE}/predictions"
LOGS_DIR="${EUROEVAL_BASE}/logs"
APPTAINER_ENV="$PROJECT_DIR/euroeval.sif"

# Model names and their checkpoint paths
declare -A MODELS
MODELS["sp-100"]="$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/eval_checkpoints/iter_100"
MODELS["sp-400"]="$PROJECT_DIR/frodi_data/gen_self_play_rl_swedish/eval_checkpoints/iter_400"
MODELS["ev-100"]="$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints/iter_100"
MODELS["ev-300"]="$PROJECT_DIR/frodi_data/self_play_rl_swedish/eval_checkpoints/iter_300"

MODEL_ORDER=("sp-100" "sp-400" "ev-100" "ev-300")

# ==================== Environment ====================
export HF_HOME="${CACHE_DIR}/model_cache"
export HF_DATASETS_CACHE="${CACHE_DIR}/datasets"
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
export PYTORCH_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"

mkdir -p "$LOGS_DIR" "$PREDICTIONS_BASE"
for model_name in "${MODEL_ORDER[@]}"; do
    mkdir -p "${PREDICTIONS_BASE}/${model_name}"
done

# ==================== Job Info ====================
echo "============================================================"
echo "Swedish EuroEval TEST SET: Per-Instance Predictions (Bootstrapping)"
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURMD_NODENAME"
echo "Start:  $(date)"
echo ""
echo "Models:"
for model_name in "${MODEL_ORDER[@]}"; do
    echo "  ${model_name}: ${MODELS[$model_name]}"
done
echo ""
echo "Predictions base: $PREDICTIONS_BASE"
echo "Dataset cache:    $CACHE_DIR"
echo "Container:        $APPTAINER_ENV"
echo "============================================================"

nvidia-smi || true

# ==================== Verify paths ====================
[ -f "$APPTAINER_ENV" ] || { echo "ERROR: Container not found: $APPTAINER_ENV"; exit 1; }

for model_name in "${MODEL_ORDER[@]}"; do
    model_path="${MODELS[$model_name]}"
    [ -f "${model_path}/config.json" ] || { echo "ERROR: Model checkpoint not found: ${model_path}"; exit 1; }
done

# ==================== Per-Instance Prediction Extraction ====================
# Paths are passed via environment variables to avoid heredoc quoting issues.
# The euroeval.sif container provides transformers, datasets, and torch.

for model_name in "${MODEL_ORDER[@]}"; do
    model_path="${MODELS[$model_name]}"
    out_dir="${PREDICTIONS_BASE}/${model_name}"

    echo ""
    echo "============================================================"
    echo "Model:  $model_name"
    echo "Path:   $model_path"
    echo "Output: $out_dir"
    echo "Time:   $(date)"
    echo "============================================================"

    apptainer exec --nv \
        --pwd "$out_dir" \
        --env HF_TOKEN="${HF_TOKEN:-}" \
        --env HF_HOME="$HF_HOME" \
        --env HF_DATASETS_CACHE="$HF_DATASETS_CACHE" \
        --env HF_HUB_OFFLINE="$HF_HUB_OFFLINE" \
        --env TRANSFORMERS_OFFLINE="$TRANSFORMERS_OFFLINE" \
        --env PYTORCH_ALLOC_CONF="$PYTORCH_ALLOC_CONF" \
        --env SSL_CERT_FILE="" \
        --env REQUESTS_CA_BUNDLE="" \
        --env CURL_CA_BUNDLE="" \
        --env PRED_MODEL_PATH="$model_path" \
        --env PRED_OUT_DIR="$out_dir" \
        --env PRED_MODEL_NAME="$model_name" \
        --env PRED_CACHE_DIR="$CACHE_DIR" \
        "$APPTAINER_ENV" \
        python3 << 'PYTHON_SCRIPT'

import json, os, torch
from pathlib import Path
from datetime import datetime
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = os.environ["PRED_MODEL_PATH"]
OUT_DIR    = os.environ["PRED_OUT_DIR"]
MODEL_NAME = os.environ["PRED_MODEL_NAME"]
CACHE_DIR  = os.environ["PRED_CACHE_DIR"]

os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = {
    "swerec":       "EuroEval/swerec-mini",
    "scala-sv":     "EuroEval/scala-sv",
    "suc3":         "EuroEval/suc3-mini",
    "scandiqa-sv":  "EuroEval/scandiqa-sv-mini",
    "mmlu-sv":      "EuroEval/mmlu-sv-mini",
    "hellaswag-sv": "EuroEval/hellaswag-sv-mini",
}

MAX_NEW_TOKENS = 256
BATCH_SIZE = 8

print(f"Model: {MODEL_NAME}")
print(f"Path:  {MODEL_PATH}")
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=False)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    local_files_only=False,
)
model.eval()
print(f"Model on: {next(model.parameters()).device}")

def run_inference(texts):
    inputs = tokenizer(
        texts, return_tensors="pt", padding=True,
        truncation=True, max_length=2048,
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )
    prompt_len = inputs["input_ids"].shape[1]
    return tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)

for name, hf_id in DATASETS.items():
    out_path = Path(OUT_DIR) / f"{name}_predictions.jsonl"
    print(f"\n{'='*60}\nDataset: {name}  ({hf_id})\nOutput:  {out_path}")
    try:
        ds = load_dataset(hf_id, split="test", cache_dir=CACHE_DIR)
    except Exception as e:
        print(f"  ERROR loading {name}: {e}"); continue

    print(f"  {len(ds)} examples")
    records = []
    for i in range(0, len(ds), BATCH_SIZE):
        batch = ds.select(range(i, min(i + BATCH_SIZE, len(ds))))
        if "text" in batch.column_names:
            prompts = list(batch["text"])
        elif "input" in batch.column_names:
            prompts = list(batch["input"])
        else:
            prompts = [
                "\n".join(f"{k}: {batch[k][j]}" for k in batch.column_names)
                for j in range(len(batch[batch.column_names[0]]))
            ]
        try:
            preds = run_inference(prompts)
        except Exception as e:
            print(f"  ERROR at batch {i}: {e}")
            preds = ["ERROR"] * len(prompts)
        for j, (prompt, pred) in enumerate(zip(prompts, preds)):
            row = {k: batch[k][j] for k in batch.column_names}
            records.append({
                "idx": i + j, "dataset": name, "hf_id": hf_id,
                "model": MODEL_NAME, "model_path": MODEL_PATH,
                "prompt": prompt, "prediction": pred,
                "gold": row.get("label", row.get("answer", row.get("target", None))),
                "raw_row": row,
                "timestamp": datetime.now().isoformat(),
            })
        if (i // BATCH_SIZE) % 10 == 0:
            print(f"  {min(i + BATCH_SIZE, len(ds))}/{len(ds)} done...")

    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  Saved {len(records)} predictions -> {out_path}")

manifest = {
    "model_name": MODEL_NAME,
    "model_path": MODEL_PATH,
    "timestamp": datetime.now().isoformat(),
    "files": {n: str(Path(OUT_DIR) / f"{n}_predictions.jsonl") for n in DATASETS},
}
with open(Path(OUT_DIR) / "manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
print(f"\nManifest -> {OUT_DIR}/manifest.json")
print(f"{MODEL_NAME} complete.")
PYTHON_SCRIPT

    echo "Prediction exit code for $model_name: $?"
done

# ==================== Completion ====================
echo ""
echo "============================================================"
echo "All Per-Instance Predictions Complete"
echo "============================================================"
echo "End time: $(date)"
echo ""
echo "Output directories:"
for model_name in "${MODEL_ORDER[@]}"; do
    echo "  ${model_name}: ${PREDICTIONS_BASE}/${model_name}/"
done
echo ""
echo "Each directory contains one .jsonl per dataset (idx, dataset, model,"
echo "model_path, prompt, prediction, gold, raw_row) and a manifest.json."
echo ""
echo "Done!"
