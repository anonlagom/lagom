#!/bin/bash
#SBATCH --account=YOUR_LEONARDO_ACCOUNT
#SBATCH --job-name=eval_sv_lora_sft
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=boost_qos_lprod
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/logs/sv_test_lora_sft_%j.out
#SBATCH --error=/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/logs/sv_test_lora_sft_%j.err
#SBATCH --signal=TERM@90

set -euo pipefail
trap 'echo "Error at line $LINENO at $(date)" >&2' ERR

# ===========================================================
# Storage layout:
#   E05 is out of disk quota — READ ONLY (base model, pip packages, euroeval cache)
#   D21 work is out of disk quota — READ ONLY (adapter, containers)
#   D21 scratch has free space — ALL WRITES go here (D21 work)
# ===========================================================

# ==================== READ-ONLY source paths ====================
# E05 — read-only
BASE_MODEL_PATH="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroSFT/models/Qwen3-1.7B"
PIP_PACKAGES="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroSFT/pip_packages"
CACHE_DIR="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/.euroeval_cache"
REPO_DIR="/leonardo/home/userexternal/YOUR_LEONARDO_USERNAME/euroeval-test"

# D21 work — read-only (adapter + containers live here)
ADAPTER_PATH="/leonardo_work/YOUR_LEONARDO_ACCOUNT/containers/euro-sft/output/qwen3-1.7b-lora-sft-swedish"
TRAIN_CONTAINER="/leonardo_work/YOUR_LEONARDO_ACCOUNT/containers/smoLLM_fixed.sif"
EVAL_CONTAINER="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/containers/euroeval.sif"

# ==================== ALL WRITES → D21 work (826G free) ====================
# NOTE: /leonardo_scratch is 100% full (shared 1TB mount across all projects).
#       /leonardo_work/YOUR_LEONARDO_ACCOUNT is also 100% full.
#       /leonardo_work/YOUR_LEONARDO_ACCOUNT has 826G available — all writes go here.
D21_WORK_OUT="/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME"

MERGED_MODEL_PATH="${D21_WORK_OUT}/models/qwen3-1.7b-lora-sft-swedish-merged"
RESULTS_JSON="${D21_WORK_OUT}/leo_swedish_testset_LoRA_SFT_results.json"
PREDICTIONS_DIR="${D21_WORK_OUT}/predictions/lora_sft_swedish"
RESULTS_DIR="${D21_WORK_OUT}/euroeval/results"
LOGS_DIR="${D21_WORK_OUT}/euroeval/logs"
HF_CACHE="${D21_WORK_OUT}/hf_cache"       # HF_HOME for ALL container invocations

# ==================== Container detection ====================
if command -v singularity &>/dev/null; then
    CONTAINER_CMD="singularity"
elif command -v apptainer &>/dev/null; then
    CONTAINER_CMD="apptainer"
else
    echo "ERROR: Neither singularity nor apptainer found"; exit 1
fi
echo "Using container runtime: $CONTAINER_CMD"

# ==================== Create output dirs on D21 work ====================
mkdir -p "$LOGS_DIR" "$RESULTS_DIR" "$PREDICTIONS_DIR" "$HF_CACHE"

# ==================== Job Info ====================
echo "============================================================"
echo "Swedish EuroEval TEST SET: LoRA SFT (Leonardo)"
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURMD_NODENAME"
echo "Start:  $(date)"
echo ""
echo "Adapter:         $ADAPTER_PATH        [read-only, D21 work]"
echo "Base model:      $BASE_MODEL_PATH     [read-only, E05]"
echo "Merged model:    $MERGED_MODEL_PATH   [D21 work — written here]"
echo "Train container: $TRAIN_CONTAINER"
echo "Eval container:  $EVAL_CONTAINER"
echo ""
echo "ALL WRITES → $D21_WORK_OUT  (D21 work, 826G free)"
echo ""
echo "NOTE: Phase 0 merges LoRA — EuroEval needs a full model"
echo "NOTE: Compute nodes offline — datasets must be pre-cached"
echo "============================================================"

nvidia-smi || true

# ==================== Verify source paths ====================
[ -f "$EVAL_CONTAINER"  ] || { echo "ERROR: $EVAL_CONTAINER not found";  exit 1; }
[ -f "$TRAIN_CONTAINER" ] || { echo "ERROR: $TRAIN_CONTAINER not found"; exit 1; }
[ -f "${ADAPTER_PATH}/adapter_config.json" ] || { echo "ERROR: Adapter not found: $ADAPTER_PATH"; exit 1; }
[ -d "$BASE_MODEL_PATH" ] || { echo "ERROR: Base model not found: $BASE_MODEL_PATH"; exit 1; }

# ==================== Phase 0: Merge LoRA into Base Model ====================
# smoLLM_fixed.sif has PEFT installed.
# HF_HOME → D21 work so no writes go to E05 or D21 work.

if [ -f "${MERGED_MODEL_PATH}/config.json" ]; then
    echo ""
    echo "============================================================"
    echo "PHASE 0: Merged model already exists — skipping"
    echo "  $MERGED_MODEL_PATH"
    echo "============================================================"
else
    echo ""
    echo "============================================================"
    echo "PHASE 0: Merging LoRA adapter into base model"
    echo "  Adapter:    $ADAPTER_PATH"
    echo "  Base model: $BASE_MODEL_PATH"
    echo "  Output:     $MERGED_MODEL_PATH  [D21 work]"
    echo "  Time: $(date)"
    echo "============================================================"

    mkdir -p "$MERGED_MODEL_PATH"

    # All env vars for smoLLM_fixed.sif — writes go to D21 work only
    export SINGULARITYENV_PYTHONPATH="${PIP_PACKAGES}"
    export SINGULARITYENV_HF_HOME="${HF_CACHE}"
    export SINGULARITYENV_HF_DATASETS_CACHE="${HF_CACHE}/datasets"
    export SINGULARITYENV_HF_HUB_OFFLINE=1
    export SINGULARITYENV_TRANSFORMERS_OFFLINE=1
    export SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
    export SINGULARITYENV_TMPDIR="${D21_WORK_OUT}/tmp"
    mkdir -p "${D21_WORK_OUT}/tmp"

    $CONTAINER_CMD exec --nv \
        --bind "${BASE_MODEL_PATH}:${BASE_MODEL_PATH}:ro" \
        --bind "${ADAPTER_PATH}:${ADAPTER_PATH}:ro" \
        --bind "${PIP_PACKAGES}:${PIP_PACKAGES}:ro" \
        --bind "${D21_WORK_OUT}:${D21_WORK_OUT}" \
        "$TRAIN_CONTAINER" \
        python3 -c "
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

adapter_path    = '${ADAPTER_PATH}'
base_model_path = '${BASE_MODEL_PATH}'
merged_path     = '${MERGED_MODEL_PATH}'

print(f'Loading base model from: {base_model_path}')
base = AutoModelForCausalLM.from_pretrained(
    base_model_path,
    torch_dtype=torch.bfloat16,
    device_map='auto',
    local_files_only=True,
)

print(f'Loading LoRA adapter from: {adapter_path}')
model = PeftModel.from_pretrained(base, adapter_path, local_files_only=True)

print('Merging adapter weights into base model...')
model = model.merge_and_unload()

print(f'Saving merged model to: {merged_path}')
model.save_pretrained(merged_path)

print('Saving tokenizer...')
tok = AutoTokenizer.from_pretrained(adapter_path, local_files_only=True)
tok.save_pretrained(merged_path)

print('Merge complete.')
"

    MERGE_EXIT=$?
    if [ $MERGE_EXIT -ne 0 ]; then
        echo "ERROR: Merge failed (exit $MERGE_EXIT). Aborting."; exit 1
    fi
    echo "Merge complete: $MERGED_MODEL_PATH"
fi

# ==================== Phase 1: EuroEval Benchmark ====================
echo ""
echo "============================================================"
echo "PHASE 1: EuroEval benchmark on merged model"
echo "  Model: $MERGED_MODEL_PATH  [D21 work]"
echo "  Time:  $(date)"
echo "============================================================"

# Switch to euroeval container env vars
# HF_HOME must point to the pre-cached evaluate metrics (cached during precache step).
# These live in ${CACHE_DIR}/model_cache/modules/evaluate_modules/ on E05 — read-only is fine
# because HF_HUB_OFFLINE=1 means evaluate will only read, never download.
export SINGULARITYENV_HF_HOME="${CACHE_DIR}/model_cache"
export SINGULARITYENV_HF_DATASETS_CACHE="${CACHE_DIR}"
export SINGULARITYENV_EUROEVAL_CACHE_DIR="${CACHE_DIR}"
export SINGULARITYENV_HF_HUB_OFFLINE=1
export SINGULARITYENV_TRANSFORMERS_OFFLINE=1
export SINGULARITYENV_HF_TOKEN="${HF_TOKEN:-}"
export SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,garbage_collection_threshold:0.6"
export SINGULARITYENV_SSL_CERT_FILE=""
export SINGULARITYENV_REQUESTS_CA_BUNDLE=""
export SINGULARITYENV_CURL_CA_BUNDLE=""
unset SINGULARITYENV_PYTHONPATH 2>/dev/null || true
unset SINGULARITYENV_TMPDIR     2>/dev/null || true

cd "$RESULTS_DIR"

$CONTAINER_CMD exec --nv \
    --bind "${CACHE_DIR}:${CACHE_DIR}" \
    --bind "${D21_WORK_OUT}:${D21_WORK_OUT}" \
    --bind "${REPO_DIR}:${REPO_DIR}:ro" \
    --pwd "$RESULTS_DIR" \
    "$EVAL_CONTAINER" \
    euroeval \
        --model "$MERGED_MODEL_PATH" \
        --language sv \
        --cache-dir "$CACHE_DIR" \
        --evaluate-test-split \
        --trust-remote-code \
        --save-results \
        --num-iterations 3 \
        --batch-size 16 \
        --verbose

EVAL_EXIT=$?
echo "EuroEval exit code: $EVAL_EXIT"

# ==================== Phase 1: Result Parsing ====================
# Run inside the eval container (system Python on node is 3.6 — too old).
echo ""
echo "Parsing aggregate results into JSON..."

$CONTAINER_CMD exec \
    --bind "${CACHE_DIR}:${CACHE_DIR}" \
    --bind "${D21_WORK_OUT}:${D21_WORK_OUT}" \
    "$EVAL_CONTAINER" \
    python3 -c "
import json, os
from datetime import datetime

RESULTS_JSON     = '${RESULTS_JSON}'
EUROEVAL_RESULTS = '${RESULTS_DIR}/euroeval_benchmark_results.jsonl'
MODEL_PATH       = '${MERGED_MODEL_PATH}'
ADAPTER_PATH     = '${ADAPTER_PATH}'

SWEDISH_DATASETS = {
    'swerec':       {'metric': 'test_mcc',              'display': 'SweRec (Sentiment)'},
    'scala-sv':     {'metric': 'test_mcc',              'display': 'ScaLA-SV (Linguistic)'},
    'suc3':         {'metric': 'test_micro_f1_no_misc', 'display': 'SUC3 (NER)'},
    'scandiqa-sv':  {'metric': 'test_f1',               'display': 'ScandiQA-SV (Reading)'},
    'mmlu-sv':      {'metric': 'test_mcc',              'display': 'MMLU-SV (Knowledge)'},
    'hellaswag-sv': {'metric': 'test_mcc',              'display': 'HellaSwag-SV (Reasoning)'},
}

# Load or create — guard against empty/corrupt file from a failed prior run
results_data = None
if os.path.exists(RESULTS_JSON) and os.path.getsize(RESULTS_JSON) > 0:
    try:
        with open(RESULTS_JSON) as f:
            results_data = json.load(f)
        print(f'Loaded existing results ({len(results_data.get(\"models\", {}))} models)')
    except json.JSONDecodeError:
        print('Warning: results file corrupt — starting fresh')

if results_data is None:
    results_data = {
        'metadata': {
            'created': datetime.now().isoformat(),
            'experiment_name': 'Swedish EuroEval TEST SET - LoRA SFT (Leonardo)',
            'language': 'sv', 'split': 'test', 'hpc': 'leonardo',
            'description': 'Qwen3-1.7B LoRA SFT on Swedish EuroEval TEST set',
            'datasets': list(SWEDISH_DATASETS.keys()),
        },
        'models': {}
    }

if not os.path.exists(EUROEVAL_RESULTS) or os.path.getsize(EUROEVAL_RESULTS) == 0:
    print(f'Warning: {EUROEVAL_RESULTS} missing or empty — skipping parse')
else:
    rows = []
    with open(EUROEVAL_RESULTS) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    scores = {}
    for rec in rows:
        if MODEL_PATH not in rec.get('model', ''):
            continue
        if rec.get('validation_split', False):
            continue
        if 'sv' not in rec.get('dataset_languages', []):
            continue
        ds = rec.get('dataset', '')
        if ds in SWEDISH_DATASETS:
            mk  = SWEDISH_DATASETS[ds]['metric']
            val = rec.get('results', {}).get('total', {}).get(mk)
            se  = rec.get('results', {}).get('total', {}).get(mk + '_se', 0)
            if val is not None:
                scores[ds] = {'value': val, 'se': se, 'metric': mk,
                              'display_name': SWEDISH_DATASETS[ds]['display']}

    if scores:
        agg = sum(s['value'] for s in scores.values()) / len(scores)
        results_data['models']['qwen3_1.7b_lora_sft_swedish'] = {
            'name': 'Qwen3 1.7B LoRA SFT Swedish',
            'description': 'Qwen3-1.7B LoRA (r=16 alpha=32) SFT on Swedish, merged for eval',
            'model_path': MODEL_PATH, 'adapter_path': ADAPTER_PATH,
            'base_model': '${BASE_MODEL_PATH}',
            'model_size': '1.7B', 'adapter_type': 'LoRA', 'lora_r': 16, 'lora_alpha': 32,
            'color': '#3A86FF',
            'timestamp': datetime.now().isoformat(),
            'status': 'completed', 'split': 'test',
            'scores': scores, 'aggregate_score': agg, 'num_datasets': len(scores),
        }
        print(f'Saved: {len(scores)} datasets, aggregate={agg:.2f}')
    else:
        print('No matching test results found')

results_data['metadata']['last_updated'] = datetime.now().isoformat()
with open(RESULTS_JSON, 'w') as f:
    json.dump(results_data, f, indent=2)
print(f'Results → {RESULTS_JSON}')
"

# ==================== Phase 2: Per-Instance Prediction Extraction ====================
echo ""
echo "============================================================"
echo "PHASE 2: Per-instance prediction extraction"
echo "  Container: smoLLM_fixed.sif (has PEFT/transformers)"
echo "  Output:    $PREDICTIONS_DIR  [D21 work]"
echo "  Time: $(date)"
echo "============================================================"

export SINGULARITYENV_PYTHONPATH="${PIP_PACKAGES}"
export SINGULARITYENV_HF_HOME="${HF_CACHE}"
export SINGULARITYENV_HF_DATASETS_CACHE="${CACHE_DIR}"
export SINGULARITYENV_HF_HUB_OFFLINE=1
export SINGULARITYENV_TRANSFORMERS_OFFLINE=1
export SINGULARITYENV_PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export SINGULARITYENV_TMPDIR="${D21_WORK_OUT}/tmp"

$CONTAINER_CMD exec --nv \
    --bind "${PIP_PACKAGES}:${PIP_PACKAGES}:ro" \
    --bind "${CACHE_DIR}:${CACHE_DIR}" \
    --bind "${D21_WORK_OUT}:${D21_WORK_OUT}" \
    --pwd "$PREDICTIONS_DIR" \
    "$TRAIN_CONTAINER" \
    python3 << 'PYTHON_SCRIPT'

import json, os, torch
from pathlib import Path
from datetime import datetime
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = "/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/models/qwen3-1.7b-lora-sft-swedish-merged"
CACHE_DIR  = "/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/euroeval/.euroeval_cache"
OUT_DIR    = "/leonardo_work/YOUR_LEONARDO_ACCOUNT/YOUR_LEONARDO_USERNAME/predictions/lora_sft_swedish"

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

print("Loading merged model...")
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
    "model_path": MODEL_PATH, "adapter_type": "LoRA (merged)",
    "timestamp": datetime.now().isoformat(),
    "files": {n: str(Path(OUT_DIR) / f"{n}_predictions.jsonl") for n in DATASETS},
}
with open(Path(OUT_DIR) / "manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)
print(f"\nManifest → {OUT_DIR}/manifest.json")
print("Phase 2 complete.")
PYTHON_SCRIPT

PRED_EXIT=$?
echo "Prediction extraction exit code: $PRED_EXIT"

# ==================== Completion ====================
echo ""
echo "============================================================"
echo "LoRA SFT Swedish EuroEval — All Phases Complete"
echo "============================================================"
echo "End time: $(date)"
echo ""
echo "Aggregate results:  $RESULTS_JSON"
echo "Merged model:       $MERGED_MODEL_PATH"
echo "Per-instance preds: $PREDICTIONS_DIR/"
echo "  One .jsonl per dataset: idx, dataset, prompt, prediction, gold, raw_row"
echo ""
echo "Done!"
