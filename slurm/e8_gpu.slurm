#!/usr/bin/env bash
#SBATCH --job-name=radar-e8-gpu
#SBATCH --partition=short-gpu
#SBATCH --gpus-per-node=nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-radar-e8-%j.out
# Forward passes of the trusted base on benign text, then matrix products with the adapter tensors. No network.
set -- extract
source "$SLURM_SUBMIT_DIR/slurm/e8_job.sh"
