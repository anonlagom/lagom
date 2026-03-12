#!/bin/bash
#SBATCH --account=YOUR_LEONARDO_ACCOUNT
#SBATCH --job-name=pred_sv_sft
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/logs/pred_sv_sft_%j.out
#SBATCH --error=/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/logs/pred_sv_sft_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail
trap 'echo "Error at line $LINENO at $(date)" >&2' ERR

# ===========================================================
# Per-instance prediction extraction for the full SFT model.
# The SFT model is a fully merged checkpoint (no LoRA adapter),
# so no merge step is needed — inference runs directly.
#
# Storage layout:
#   E05 — READ ONLY (SFT model, pip packages, euroeval cache)
#   D21 work — ALL WRITES (predictions, HF cache, logs)
# ===========================================================

# ==================== READ-ONLY source paths (E05) ====================
MODEL_PATH="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroSFT/output/qwen3-1.7b-sft-swedish"
PIP_PACKAGES="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroSFT/pip_packages"
CACHE_DIR="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/.euroeval_cache"

CONTAINER="/leonardo_work/YOUR_LEONARDO_ACCOUNT/containers/smoLLM_fixed.sif"

# ==================== ALL WRITES → D21 work ====================
D21_WORK_OUT="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME"
PREDICTIONS_DIR="${D21_WORK_OUT}/predictions/sft_swedish"
HF_CACHE="${D21_WORK_OUT}/hf_cache"
LOGS_DIR="${D21_WORK_OUT}/euroeval/logs"

# ==================== Container detection ====================
if command -v singularity &>/dev/null; then
    CONTAINER_CMD="singularity"
elif command -v apptainer &>/dev/null; then
    CONTAINER_CMD="apptainer"
else
    echo "ERROR: Neither singularity nor apptainer found"; exit 1
fi
echo "Using container runtime: $CONTAINER_CMD"

# ==================== Create output dirs ====================
mkdir -p "$PREDICTIONS_DIR" "$HF_CACHE" "$LOGS_DIR" "${D21_WORK_OUT}/tmp"

# ==================== Job Info ====================
echo "============================================================"
echo "Swedish EuroEval TEST SET: SFT Per-Instance Predictions"
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURMD_NODENAME"
echo "Start:  $(date)"
echo ""
echo "Model (full SFT, no merge needed): $MODEL_PATH  [E05, read-only]"
echo "Predictions output:                $PREDICTIONS_DIR  [D21 work]"
echo "Dataset cache:                     $CACHE_DIR  [E05, read-only]"
echo "Container:                         $CONTAINER"
echo "============================================================"

nvidia-smi || true

# ==================== Verify paths ====================
[ -f "$CONTAINER" ]              || { echo "ERROR: Container not found: $CONTAINER"; exit 1; }
[ -f "${MODEL_PATH}/config.json" ] || { echo "ERROR: Model not found: $MODEL_PATH"; exit 1; }

# ==================== Per-Instance Prediction Extraction ====================
echo ""
echo "Running per-instance inference on all 6 Swedish test datasets..."

export SINGULARITYENV_PYTHONPATH="${PIP_PACKAGES}"
export SINGULARITYENV_HF_HOME="${HF_CACHE}"
export SINGULARITYENV_HF_DATASETS_CACHE="${CACHE_DIR}"
export SINGULARITYENV_HF_HUB_OFFLINE=1
export SINGULARITYENV_TRANSFORMERS_OFFLINE=1
export SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SINGULARITYENV_TMPDIR="${D21_WORK_OUT}/tmp"

$CONTAINER_CMD exec --nv \
    --bind "${MODEL_PATH}:${MODEL_PATH}:ro" \
    --bind "${PIP_PACKAGES}:${PIP_PACKAGES}:ro" \
    --bind "${CACHE_DIR}:${CACHE_DIR}" \
    --bind "${D21_WORK_OUT}:${D21_WORK_OUT}" \
    --pwd "$PREDICTIONS_DIR" \
    "$CONTAINER" \
    python3 << 'PYTHON_SCRIPT'

import json, os, torch
from pathlib import Path
from datetime import datetime
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroSFT/output/qwen3-1.7b-sft-swedish"
CACHE_DIR  = "/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/.euroeval_cache"
OUT_DIR    = "/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/predictions/sft_swedish"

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

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

print("Loading SFT model (full weights, no adapter)...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    local_files_only=True,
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
    print(f"  Saved {len(records)} predictions → {out_path}")

manifest = {
    "model_path": MODEL_PATH, "model_type": "full SFT (no adapter)",
    "timestamp": datetime.now().isoformat(),
    "files": {n: str(Path(OUT_DIR) / f"{n}_predictions.jsonl") for n in DATASETS},
}
with open(Path(OUT_DIR) / "manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
print(f"\nManifest → {OUT_DIR}/manifest.json")
print("Done.")
PYTHON_SCRIPT

PRED_EXIT=$?
echo "Prediction extraction exit code: $PRED_EXIT"

# ==================== Completion ====================
echo ""
echo "============================================================"
echo "SFT Per-Instance Predictions — Complete"
echo "============================================================"
echo "End time: $(date)"
echo ""
echo "Per-instance preds: $PREDICTIONS_DIR/"
echo "  One .jsonl per dataset: idx, dataset, prompt, prediction, gold, raw_row"
echo ""
echo "Done!"
