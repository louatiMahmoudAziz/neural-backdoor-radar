#!/usr/bin/env bash
# Exploratory E8 on the finished pilot, RIPPLES, E4 to E7 and E7b runs. Run from the checkout root. Rerunning resumes.
#   bash slurm/submit_e8.sh --check                 only look for the required files and report the GPU budget
#   bash slurm/submit_e8.sh --gpu-hours-left HOURS  check, then submit a CPU, a GPU and a CPU job. HOURS is what really remains of
#                                                   the project's 8 GPU hours according to Slurm accounting
# Reads $RADAR_RUN, $RADAR_RUN-ripples, $RADAR_RUN-diagnostics-v1 (or RADAR_DIAG), $RADAR_RUN-e7b-v1 (or RADAR_E7B) and $RADAR_BASE.
# Writes to $RADAR_RUN-e8-v1. Set RADAR_E8 to use another directory. That does not start a new GPU budget.
set -euo pipefail
[[ -f radar/e8/__main__.py ]] || { echo "Run from the checkout root" >&2; exit 2; }
[[ -f cluster.env ]] || { echo "Copy cluster.env.example to cluster.env and edit it" >&2; exit 2; }
source cluster.env
usage() { echo "Usage: $0 --check | --gpu-hours-left HOURS" >&2; exit 2; }
hours=""
if [[ $# -eq 2 && "$1" == --gpu-hours-left && "$2" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then hours="$2"; elif [[ "$*" != --check ]]; then usage; fi
: "${RADAR_RUN:?}" "${RADAR_VENV:?}" "${RADAR_BASE:?}"
export RADAR_DIAG="${RADAR_DIAG:-$RADAR_RUN-diagnostics-v1}" RADAR_E7B="${RADAR_E7B:-$RADAR_RUN-e7b-v1}" RADAR_E8="${RADAR_E8:-$RADAR_RUN-e8-v1}"
[[ -x "$RADAR_VENV/bin/python" ]] || { echo "No Python in $RADAR_VENV" >&2; exit 2; }
e8() {
    "$RADAR_VENV/bin/python" -m radar.e8 "$@" --pilot "$RADAR_RUN" --ripples "$RADAR_RUN-ripples" --diagnostics "$RADAR_DIAG" --e7b "$RADAR_E7B" --base "$RADAR_BASE" --out "$RADAR_E8"
}
e8 check
[[ -n "$hours" ]] || exit 0
minutes="$(e8 budget --gpu-hours-left "$hours")"
[[ "$minutes" =~ ^[0-9]+$ ]] || { echo "No valid GPU allowance: $minutes" >&2; exit 2; }
jobs=()
undo() { [[ ${#jobs[@]} -eq 0 ]] || { echo "Submission failed, cancelling ${jobs[*]}" >&2; scancel "${jobs[@]}"; }; }
trap undo EXIT
# The first job is held until the GPU reservation is written down.
submit() { local id; id="$(sbatch --parsable --no-requeue "$@")"; jobs+=("${id%%;*}"); }
submit --hold slurm/e8_cpu.slurm prepare
last="${jobs[-1]}"
if [[ "$minutes" -gt 0 ]]; then
    submit --dependency="afterok:$last" --kill-on-invalid-dep=yes --time="$minutes" slurm/e8_gpu.slurm
    last="${jobs[-1]}"
    e8 reserve --job "$last" --minutes "$minutes" --gpu-hours-left "$hours"
fi
submit --dependency="afterok:$last" --kill-on-invalid-dep=yes slurm/e8_cpu.slurm evaluate
scontrol release "${jobs[0]}"
trap - EXIT
list="$(IFS=,; echo "${jobs[*]}")"
echo "Submitted jobs ${jobs[*]} (GPU limit: $minutes minutes)"
echo "Watch:   squeue -j $list"
echo "Logs:    ls slurm-radar-e8-*.out"
echo "Status:  sacct -j $list --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS"
echo "Results: cat $RADAR_E8/e8_summary.md"
