# Sourced by e8_cpu.slurm and e8_gpu.slurm. Runs one E8 stage.
set -euo pipefail
export E8_JOB_START="$(date +%s)"
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch}" "${SLURMD_NODENAME:?Compute node required}"
: "${RADAR_RUN:?Source cluster.env first}" "${RADAR_VENV:?}" "${RADAR_BASE:?}" "${RADAR_DIAG:?Use slurm/submit_e8.sh}" "${RADAR_E7B:?Use slurm/submit_e8.sh}" "${RADAR_E8:?Use slurm/submit_e8.sh}"
cd "$SLURM_SUBMIT_DIR"
export PYTHONUTF8=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$SLURM_JOB_ID"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$RADAR_VENV/bin/python" -u -m radar.e8 "$1" --pilot "$RADAR_RUN" --ripples "$RADAR_RUN-ripples" --diagnostics "$RADAR_DIAG" --e7b "$RADAR_E7B" --base "$RADAR_BASE" --out "$RADAR_E8"
