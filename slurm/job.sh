# Sourced by cpu.slurm and gpu.slurm. Runs one or more stages separated by "--".
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Submit with sbatch}" "${SLURMD_NODENAME:?Compute node required}"
cd "$SLURM_SUBMIT_DIR"
[[ -f radar/__main__.py ]] || { echo "Submit from the checkout root" >&2; exit 2; }
: "${RADAR_RUN:?Source cluster.env first}" "${RADAR_VENV:?Source cluster.env first}"
export PYTHONUTF8=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
stage=()
run_stage() {
    [[ ${#stage[@]} -eq 0 ]] && return
    echo "== $(date -Is) ${stage[*]}"
    "$RADAR_VENV/bin/python" -u -m radar "${stage[@]}" --run "$RADAR_RUN"
    stage=()
}
for word in "$@"; do
    if [[ "$word" == "--" ]]; then run_stage; else stage+=("$word"); fi
done
run_stage
