#!/bin/bash
# Quick-reference helper for deploying to Leonardo HPC
#
# Full workflow:
#   1. ./setup_leonardo.sh          # upload code+data, download model, build container
#   2. ssh YOUR_LEONARDO_USERNAME@YOUR_HPC_LOGIN_NODE
#   3. cd /leonardo/home/userexternal/YOUR_LEONARDO_USERNAME/euroSFT
#   4. sbatch run_leonardo.sh       # submit SLURM job
#   5. squeue -u YOUR_LEONARDO_USERNAME           # check job status
#   6. tail -f sft-swedish_<JOBID>.out  # monitor training

set -euo pipefail

echo "=== SFT Swedish Pipeline ==="
echo ""
echo "Step 1: Setup Leonardo (from local machine)"
echo "  ./setup_leonardo.sh"
echo ""
echo "Step 2: Submit job (on Leonardo)"
echo "  ssh YOUR_LEONARDO_USERNAME@YOUR_HPC_LOGIN_NODE"
echo "  cd /leonardo/home/userexternal/YOUR_LEONARDO_USERNAME/euroSFT"
echo "  sbatch run_leonardo.sh"
echo ""
echo "Step 3: Monitor"
echo "  squeue -u YOUR_LEONARDO_USERNAME"
echo "  tail -f sft-swedish_<JOBID>.out"
