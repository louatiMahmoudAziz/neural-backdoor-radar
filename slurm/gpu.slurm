#!/usr/bin/env bash
#SBATCH --job-name=radar-gpu
#SBATCH --partition=short-gpu
#SBATCH --gpus-per-node=nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-radar-gpu-%j.out
# Everything is staged beforehand. Inference never touches the network.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$SLURM_SUBMIT_DIR/slurm/job.sh"
