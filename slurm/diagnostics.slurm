#!/usr/bin/env bash
#SBATCH --job-name=radar-diag
#SBATCH --partition=short-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-radar-diag-%j.out
# E4 to E7 on saved features. No network, GPU or base model.
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch}" "${SLURMD_NODENAME:?Compute node required}"
: "${RADAR_RUN:?Source cluster.env first}" "${RADAR_VENV:?Source cluster.env first}" "${RADAR_DIAG:?Use slurm/submit_diagnostics.sh}"
cd "$SLURM_SUBMIT_DIR"
# The matrices are tiny, so each process uses one thread. Only the E7 permutations use all CPUs, and results do not depend on how many.
export PYTHONUTF8=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$SLURM_JOB_ID"
"$RADAR_VENV/bin/python" -u -m radar.diagnostics run --pilot "$RADAR_RUN" --ripples "$RADAR_RUN-ripples" --out "$RADAR_DIAG"
