# Training — FRÓÐI Framework

FRÓÐI is a self-play reinforcement learning framework for training high-performance language models. This directory contains the full implementation used in the paper.

## Pipeline Overview

```
GRPO Self-Play RL
  Base model: Qwen/Qwen3-1.7B
  Student generates outputs  →  Judge (Qwen3-32B) scores them
  Group Relative Policy Optimisation (GRPO) with adaptive KL penalty
```

## Directory Structure

```
training/
├── run_pipeline_swedish.py          # Entry point: GRPO self-play pipeline
├── run_pipeline_dpo_ev_grpo.py      # DPO + ev-GRPO variant
├── run_pipeline_dpo_sp_grpo.py      # DPO + sp-GRPO variant
├── run_pipeline_swedish_euro.py     # EuroEval-guided GRPO variant
├── run_pipeline_swedish_exp_*.py    # Experimental ablations
├── src/
│   ├── core/
│   │   ├── frodi_trainer_swedish.py     # Main trainer (~3,000 lines)
│   │   └── task_buffer.py               # Curriculum learning buffer
│   ├── rl_loop/
│   │   └── reward_swedish.py            # Multi-objective reward system
│   ├── data_loader_swedish.py
│   ├── prompts.py                       # Prompt templates and judge rubrics
│   └── utils.py                         # Model loading, quantisation, LoRA
├── configs/
│   ├── default_config_swedish.yaml      # Data paths and language settings
│   ├── model_config_swedish.yaml        # Student + teacher model definitions
│   └── training_config_swedish.yaml     # All hyperparameters
├── scripts/
│   ├── frodi_grpo_swedish.sh            # SLURM: GRPO self-play (main experiment)
│   ├── frodi_sft_swedish.sh             # SLURM: SFT only
│   ├── frodi_lora_sft_swedish.sh        # SLURM: LoRA SFT
│   ├── frodi_dpo_*.sh                   # SLURM: DPO variant jobs
│   └── frodi_grpo_swedish_exp_*.sh      # SLURM: Ablation jobs
├── data/
│   ├── download_swedish_data.py         # Download training corpora
│   ├── euroval_download.py              # Download EuroEval datasets
│   └── seed_tasks.jsonl                 # Seed tasks for curriculum warm-up
├── example_checkpoint_usage.py
└── requirements.txt
```

## Prerequisites

- Python 3.10+, PyTorch 2.x with CUDA 12+
- 2× 40 GB GPU (A100) or better
- SLURM cluster with Apptainer/Singularity for HPC runs
- HuggingFace token (HF_TOKEN) for gated model access

```bash
pip install -r requirements.txt
```

## Configuration

Edit the three YAML files in configs/ before running.

**configs/default_config_swedish.yaml** — set your data paths:
```yaml
base_dir: "/path/to/your/project"
data:
  seed_tasks_path: "/path/to/frodi_data/seed_tasks.jsonl"
  source_corpus:   "/path/to/frodi_data/swedish_monolingual.txt"
  target_corpus:   "/path/to/frodi_data/english_monolingual.txt"
  parallel_data:   "/path/to/frodi_data/parallel_translation_sv_en.jsonl"
  qa_data:         "/path/to/frodi_data/qa_data_swedish.jsonl"
```

**configs/model_config_swedish.yaml** — models (defaults work out of the box):
```yaml
student_model: "Qwen/Qwen3-1.7B"
teacher_model: "Qwen/Qwen3-32B"   # quantised 4-bit at runtime
```

**SLURM scripts** — set cluster-specific variables at the top of each .sh file:
```bash
#SBATCH -A YOUR_SLURM_ACCOUNT
APPTAINER_ENV="/path/to/your/env.sif"
PROJECT_DIR="/path/to/hpc/project/storage"
DATA_DIR="${PROJECT_DIR}/frodi_data"
```

## Running the Pipeline

### HPC (SLURM)
```bash
# GRPO Self-Play RL (starts from Qwen/Qwen3-1.7B base model)
sbatch scripts/frodi_grpo_swedish.sh

# Resume from a saved checkpoint
RESUME_CHECKPOINT="/path/to/eval_checkpoints/iter_300" sbatch scripts/frodi_grpo_swedish.sh
```

### Direct Python
```bash
python run_pipeline_swedish.py                              # Full pipeline
python run_pipeline_swedish.py --phase grpo \
    --base-model-path Qwen/Qwen3-1.7B                      # Explicit base model
```

### Ablation experiments

| Entry point | Variant | SLURM script |
|-------------|---------|-------------|
| run_pipeline_swedish.py | Baseline GRPO (sp-GRPO) | frodi_grpo_swedish.sh |
| run_pipeline_dpo_sp_grpo.py | DPO + sp-GRPO | frodi_dpo_sp_grpo.sh |
| run_pipeline_dpo_ev_grpo.py | DPO + ev-GRPO | frodi_dpo_ev_grpo.sh |
| run_pipeline_swedish_euro.py | EuroEval-guided GRPO | frodi_grpo_swedish_euroeval.sh |
| run_pipeline_swedish_exp_infer_power.py | Power sampling | frodi_grpo_swedish_exp_infer_power.sh |
| run_pipeline_swedish_exp_loss_rto.py | Token-level RTO loss | frodi_grpo_swedish_exp_loss_rto.sh |

## Output Structure

```
outputs/
└── self_play_rl_swedish/
    ├── best_model/               # Best checkpoint by training reward
    ├── final_model/              # Final checkpoint
    ├── eval_checkpoints/         # Per-iteration checkpoints (iter_100, …)
    └── metrics/
        ├── training_progress.csv
        └── euroeval_grpo_progress.jsonl
```

During GRPO training, EuroEval evaluation jobs are submitted automatically every 100 iterations as separate parallel SLURM jobs. See `../evaluation/` for the full evaluation pipeline.

## Key Hyperparameters

| Parameter | Value | Config file |
|-----------|-------|-------------|
| Base model | Qwen/Qwen3-1.7B | model_config_swedish.yaml |
| Judge model | Qwen/Qwen3-32B (4-bit NF4) | model_config_swedish.yaml |
| GRPO group size | 4 | training_config_swedish.yaml |
| GRPO learning rate | 5e-6 | training_config_swedish.yaml |
| KL coefficient (init) | 0.1 | training_config_swedish.yaml |
| Max GRPO iterations | 1 000 | training_config_swedish.yaml |
