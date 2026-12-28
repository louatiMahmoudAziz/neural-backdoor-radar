#!/usr/bin/env bash
# Exploratory E7b on the finished E4 to E7 run. Run from the checkout root. Rerunning resumes.
#   bash slurm/submit_e7b.sh --check   only look for the required files
#   bash slurm/submit_e7b.sh           check, then submit one CPU job
# Reads $RADAR_RUN, $RADAR_RUN-ripples and $RADAR_RUN-diagnostics-v1 (or RADAR_DIAG).
# Writes to $RADAR_RUN-e7b-v1. Set RADAR_E7B to use another directory.
set -euo pipefail
[[ -f radar/e7b/__main__.py ]] || { echo "Run from the checkout root" >&2; exit 2; }
[[ -f cluster.env ]] || { echo "Copy cluster.env.example to cluster.env and edit it" >&2; exit 2; }
source cluster.env
[[ $# -eq 0 || "$*" == --check ]] || { echo "Usage: $0 [--check]" >&2; exit 2; }
: "${RADAR_RUN:?}" "${RADAR_VENV:?}"
export RADAR_DIAG="${RADAR_DIAG:-$RADAR_RUN-diagnostics-v1}" RADAR_E7B="${RADAR_E7B:-$RADAR_RUN-e7b-v1}"
[[ -x "$RADAR_VENV/bin/python" ]] || { echo "No Python in $RADAR_VENV" >&2; exit 2; }
"$RADAR_VENV/bin/python" -m radar.e7b check --pilot "$RADAR_RUN" --ripples "$RADAR_RUN-ripples" --diagnostics "$RADAR_DIAG" --out "$RADAR_E7B"
[[ $# -eq 0 ]] || exit 0
id="$(sbatch --parsable slurm/e7b.slurm)"
id="${id%%;*}"
echo "Submitted job $id"
echo "Watch:   squeue -j $id"
echo "Log:     tail -f slurm-radar-e7b-$id.out"
echo "Status:  sacct -j $id --format=JobID,State,ExitCode,Elapsed,MaxRSS"
echo "Results: cat $RADAR_E7B/e7b_summary.md"
