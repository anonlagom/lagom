# SFT Baseline

This directory contains the SFT (Supervised Fine-Tuning) baseline used in the paper.
It includes:
- Seven EuroEval training datasets for Swedish (7,168 samples total)
- Training scripts for SFT, LoRA-SFT, and DPO baselines
- Setup and submission scripts for the Leonardo HPC cluster

## Directory Structure

```
sft-baseline/
├── training-data/
│   └── sv/                         # Swedish EuroEval training datasets
│       ├── swedn_train.json         # News summarisation (1,024 samples)
│       ├── mmlu-sv_train.json       # Knowledge / MMLU (1,024 samples)
│       ├── scala-sv_train.json      # Linguistic acceptability (1,024 samples)
│       ├── scandiqa-sv_train.json   # Reading comprehension (1,024 samples)
│       ├── hellaswag-sv_train.json  # Commonsense reasoning (1,024 samples)
│       ├── swerec_train.json        # Sentiment classification (1,024 samples)
│       └── suc3_train.json          # Named entity recognition (1,024 samples)
└── trainingSFT/
    ├── code/
    │   ├── train_sft.py             # SFT training script
    │   ├── train_lora_sft.py        # LoRA-SFT training script
    │   ├── train_dpo.py             # DPO training script
    │   ├── data_loader.py           # Data loading utilities
    │   ├── generate_dpo_rejected.py # Generate rejected samples for DPO
    │   ├── build_rule_based_dpo.py  # Rule-based DPO data construction
    │   ├── config.yaml              # SFT hyperparameters
    │   ├── config_lora.yaml         # LoRA hyperparameters
    │   └── config_dpo.yaml          # DPO hyperparameters
    ├── documents/
    │   └── SFT-overview.md          # Data format and training notes
    ├── setup_leonardo.sh            # Upload + setup on Leonardo HPC
    ├── run_leonardo.sh              # SLURM submission: SFT
    ├── run_leonardo_lora.sh         # SLURM submission: LoRA-SFT
    ├── run_leonardo_dpo.sh          # SLURM submission: DPO
    ├── run_leonardo_generate_dpo.sh # SLURM submission: DPO data generation
    └── requirements.txt
```

## Data Format

Each JSON file follows the EuroEval instruction format:
```json
{
  "text": "<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n",
  "label": "expected_answer"
}
```

Tasks covered: sentiment (SweRec), linguistic acceptability (ScaLA-SV), named entity recognition (SUC3), reading comprehension (ScandiQA-SV), knowledge (MMLU-SV), commonsense reasoning (HellaSwag-SV), and news summarisation (Swedn).

## Running SFT Training

### Leonardo HPC (SLURM)

1. Configure `setup_leonardo.sh`: set `LEONARDO_USER` and storage paths for your account.
2. Upload code and data:
   ```bash
   ./trainingSFT/setup_leonardo.sh upload
   ```
3. Download base model on the login node (has internet access):
   ```bash
   ./trainingSFT/setup_leonardo.sh model
   ```
4. Submit the SFT job:
   ```bash
   ssh YOUR_HPC_LOGIN_NODE 'cd euroSFT && sbatch trainingSFT/run_leonardo.sh'
   ```

### Direct Python
```bash
cd trainingSFT/
pip install -r requirements.txt
python code/train_sft.py              # Full SFT
python code/train_lora_sft.py         # LoRA-SFT
```

## Models

Base model: `Qwen/Qwen3-1.7B`
All three baselines (SFT, LoRA-SFT, DPO) start from this base model and are evaluated
on the EuroEval Swedish benchmark (see ../evaluation/).
