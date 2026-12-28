#!/usr/bin/env bash
#SBATCH --job-name=radar-e7b
#SBATCH --partition=short-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=slurm-radar-e7b-%j.out
# E7b on saved features and saved diagnostics. No network, GPU or base model.
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch}" "${SLURMD_NODENAME:?Compute node required}"
: "${RADAR_RUN:?Source cluster.env first}" "${RADAR_VENV:?Source cluster.env first}" "${RADAR_DIAG:?Use slurm/submit_e7b.sh}" "${RADAR_E7B:?Use slurm/submit_e7b.sh}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$SLURM_JOB_ID"
"$RADAR_VENV/bin/python" -u -m radar.e7b run --pilot "$RADAR_RUN" --ripples "$RADAR_RUN-ripples" --diagnostics "$RADAR_DIAG" --out "$RADAR_E7B"
