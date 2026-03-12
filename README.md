# Lagom — Reproducibility Package

This repository contains the full code for the paper. It covers model training,
baseline fine-tuning, evaluation, and statistical analysis.

## Overview

The paper proposes **FRÓÐI**, a self-play reinforcement learning framework for
training Swedish language models using Group Relative Policy Optimisation (GRPO).
The pipeline proceeds in two steps:

1. **Self-Play GRPO** — starting from the base Qwen3-1.7B model, the student
   generates multiple candidate outputs per task; a large judge model (Qwen3-32B)
   assigns rewards; GRPO updates the student using group-relative advantages.
2. **Evaluation** — all models are evaluated on six Swedish EuroEval benchmarks
   using 20 test iterations; results are compared with non-parametric bootstrap
   confidence intervals.

---

## Repository Structure

```
Lagom/
├── training/       FRÓÐI training framework (GRPO self-play RL)
├── sft-baseline/   SFT / LoRA-SFT / DPO baselines + EuroEval training data
├── evaluation/     EuroEval benchmark evaluation pipeline (HPC)
└── analysis/       Bootstrap CI scripts and raw score data
```

---

## Quick-Start Guide

### 1. Environment

All four sub-directories have their own `requirements.txt`. A single environment
covering the training components can be created with:

```bash
pip install -r training/requirements.txt
```

For evaluation you will need the `euroeval` package separately:

```bash
pip install euroeval
```

### 2. Data

**Training data** (SFT baselines) is included in `sft-baseline/training-data/sv/`
(seven EuroEval Swedish datasets, 7,168 samples total, ~7 MB).

**GRPO training data** (monolingual corpora, parallel data, QA data) must be
downloaded separately — see `training/data/download_swedish_data.py`.

**Bootstrap raw scores** are included in `analysis/data/` and require no download.

### 3. Reproducing the baseline models (SFT / LoRA-SFT / DPO)

```bash
cd sft-baseline/trainingSFT
# Edit setup_leonardo.sh with your HPC credentials, then:
./setup_leonardo.sh            # upload + download model + build container
sbatch run_leonardo.sh         # SFT
sbatch run_leonardo_lora.sh    # LoRA-SFT
sbatch run_leonardo_dpo.sh     # DPO
```

See `sft-baseline/README.md` for full details.

### 4. Reproducing the FRÓÐI models (sp-GRPO / DPO-sp-GRPO / DPO-ev-GRPO)

```bash
cd training
# 1. Edit configs/default_config_swedish.yaml with your data paths
# 2. Edit scripts/frodi_grpo_swedish.sh with your HPC settings and base model path

# GRPO Self-Play RL (starts from Qwen/Qwen3-1.7B base model)
sbatch scripts/frodi_grpo_swedish.sh

# DPO variants
sbatch scripts/frodi_dpo_sp_grpo.sh   # DPO + sp-GRPO
sbatch scripts/frodi_dpo_ev_grpo.sh   # DPO + ev-GRPO
```

See `training/README.md` for full configuration and ablation details.

### 5. Running evaluation

```bash
cd evaluation
# Edit slurm/ scripts with your HPC account and paths
sbatch slurm/eval_swedish_testset_sft.sh       # evaluate SFT baseline
sbatch slurm/eval_swedish_testset_grpo.sh      # evaluate GRPO model
```

Or run the full pipeline:
```bash
./run_full_pipeline.sh
```

See `evaluation/README.md` for full details.

### 6. Reproducing statistical tests (bootstrap analysis)

No HPC required. Run locally:

```bash
pip install numpy matplotlib scipy
cd analysis
python 01_sft_lora_dpo.py      # SFT / LoRA-SFT / DPO comparisons
python 02_baseline.py          # Baseline vs all models
python 03_grpo_checkpoints.py  # GRPO checkpoint comparisons
python 04_dpo_ev_grpo.py       # DPO-ev-GRPO comparisons
python 05_dpo_sp_grpo.py       # DPO-sp-GRPO comparisons
```

Each script reads from `analysis/data/` and writes JSON results + PNG plots.
See `analysis/README.md` for the full list of comparisons.

---

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GRPO training | 2× 40 GB GPU | 2× 80 GB A100 |
| Inference / evaluation | 1× 24 GB GPU | 1× 40 GB GPU |
| Bootstrap analysis | CPU-only | CPU-only |

All training experiments were run on an HPC cluster using SLURM. The SLURM
submission scripts in `training/scripts/` and `evaluation/slurm/` can be
adapted to any SLURM cluster by updating:
- `#SBATCH -A YOUR_SLURM_ACCOUNT`
- `APPTAINER_ENV` path
- `PROJECT_DIR` and `DATA_DIR` paths

---

## Models

All models start from `Qwen/Qwen3-1.7B` as the base model, with `Qwen/Qwen3-32B`
as the judge. Model weights are downloaded automatically from HuggingFace Hub
at runtime. A HuggingFace token (`HF_TOKEN`) is required for gated models.

---

## Evaluation Benchmarks

All models are evaluated on six Swedish EuroEval benchmarks:

| Benchmark | Task type |
|-----------|-----------|
| SweRec | Sentiment classification |
| ScaLA-SV | Linguistic acceptability |
| SUC3 | Named entity recognition |
| ScandiQA-SV | Reading comprehension |
| MMLU-SV | Knowledge / multiple choice |
| HellaSwag-SV | Commonsense reasoning |

Evaluation uses the [`euroeval`](https://github.com/EuroEval/EuroEval) library
with 20 test iterations per model per task. Raw scores are stored in
`evaluation/results/` and in `analysis/data/` for the bootstrap analysis.

---

## Dependencies

| Package | Version |
|---------|---------|
| Python | 3.10+ |
| PyTorch | 2.x |
| Transformers | ≥ 4.46 |
| TRL | ≥ 0.12 (GRPO) |
| PEFT | ≥ 0.9 (LoRA) |
| BitsAndBytes | ≥ 0.41 (4-bit quantisation) |
| EuroEval | latest |
| NumPy / Matplotlib / SciPy | any recent |
