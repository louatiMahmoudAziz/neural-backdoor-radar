#!/usr/bin/env bash
#SBATCH --job-name=radar-e8-cpu
#SBATCH --partition=short-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-radar-e8-%j.out
# prepare: every check, F again, probes. evaluate: tables, figures, summary. No network.
source "$SLURM_SUBMIT_DIR/slurm/e8_job.sh"
