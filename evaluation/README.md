# Evaluation — EuroEval Pipeline

This directory contains the HPC evaluation pipeline for assessing all models on the
Swedish EuroEval benchmark suite using the `euroeval` library.

## Directory Structure

```
evaluation/
├── scripts/                        # Python evaluation and extraction scripts
│   ├── extract_bootstrap_scores.py         # Extract raw scores → bootstrap JSON
│   ├── extract_dpo_sp_grpo_scores.py       # Extract DPO-sp-GRPO scores
│   ├── extract_dpo_ev_grpo_scores.py       # Extract DPO-ev-GRPO scores
│   ├── extract_dpo_sp_grpo_iter400_scores.py
│   ├── eval_checkpoint_progress.py         # Track per-checkpoint results
│   ├── plot_checkpoint_progress.py         # Plot learning curves
│   ├── plot_radar_chart.py                 # Radar chart visualisations
│   ├── plot_heatmap.py
│   ├── plot_bar_chart.py
│   └── submit_swedish_models.sh
├── slurm/                          # SLURM submission scripts
│   ├── eval_*.sh                   # Per-model evaluation jobs (Berzelius cluster)
│   ├── leonardo_*.sh               # Per-model evaluation jobs (Leonardo cluster)
│   ├── predictions_*.sh            # Prediction generation jobs
│   └── download_euroeval_train_sets.sh
├── configs/
│   └── qwen_1.5b_config.yaml       # Model and training configuration
├── utils/
│   ├── data_utils.py
│   └── paths.py
├── results/                        # Saved evaluation results (JSON)
│   ├── checkpoint_progress.json
│   ├── swedish_testset_results.json
│   ├── swedish_validation_ev_grpo.json
│   └── ...
├── setup_environment.sh            # Set up Python environment
└── run_full_pipeline.sh            # End-to-end evaluation pipeline
```

## Prerequisites

- Access to an HPC cluster with SLURM
- Python 3.9+ with `euroeval` installed:
  ```bash
  pip install euroeval
  ```
- A HuggingFace token for downloading models

## Setup

```bash
./setup_environment.sh
```

This creates a virtual environment and installs dependencies.

## Running Evaluation

### Full pipeline
```bash
./run_full_pipeline.sh
```

### Individual model evaluation
Edit the relevant SLURM script in `slurm/` to point to your model checkpoint, then:
```bash
sbatch slurm/eval_swedish_testset_sft.sh
sbatch slurm/eval_swedish_testset_lora_sft.sh
sbatch slurm/eval_swedish_testset_dpo.sh
sbatch slurm/eval_swedish_testset_grpo_selfplay.sh
```

### Cluster configuration
Each SLURM script has a header block to set:
```bash
#SBATCH -A YOUR_SLURM_ACCOUNT
MODEL_PATH="/path/to/your/model/checkpoint"
OUTPUT_DIR="/path/to/save/results"
```

## Extracting Bootstrap Scores

After evaluation, extract raw per-iteration scores for the bootstrap analysis:
```bash
python scripts/extract_bootstrap_scores.py \
    --results-dir results/ \
    --output-dir ../analysis/data/
```

This produces JSON files consumed by the `../analysis/` scripts.

## Results

Pre-computed results are in `results/`. Each JSON file contains per-task
scores across all EuroEval test iterations for one or more models.

Plots can be regenerated:
```bash
python scripts/plot_checkpoint_progress.py
python scripts/plot_radar_chart.py
```
