#!/usr/bin/env bash
# Exploratory diagnostics E4 to E7. Run from the checkout root. Rerunning resumes.
#   bash slurm/submit_diagnostics.sh --check   only look for the required files
#   bash slurm/submit_diagnostics.sh           check, then submit one CPU job
# Results go to $RADAR_RUN-diagnostics-v1. Set RADAR_DIAG to use another directory.
set -euo pipefail
[[ -f radar/diagnostics/__main__.py ]] || { echo "Run from the checkout root" >&2; exit 2; }
[[ -f cluster.env ]] || { echo "Copy cluster.env.example to cluster.env and edit it" >&2; exit 2; }
source cluster.env
[[ $# -eq 0 || "$*" == --check ]] || { echo "Usage: $0 [--check]" >&2; exit 2; }
: "${RADAR_RUN:?}" "${RADAR_VENV:?}"
export RADAR_DIAG="${RADAR_DIAG:-$RADAR_RUN-diagnostics-v1}"
[[ -x "$RADAR_VENV/bin/python" ]] || { echo "No Python in $RADAR_VENV" >&2; exit 2; }
"$RADAR_VENV/bin/python" -m radar.diagnostics check --pilot "$RADAR_RUN" --ripples "$RADAR_RUN-ripples" --out "$RADAR_DIAG"
[[ $# -eq 0 ]] || exit 0
id="$(sbatch --parsable slurm/diagnostics.slurm)"
id="${id%%;*}"
echo "Submitted job $id"
echo "Watch:   squeue -j $id"
echo "Log:     tail -f slurm-radar-diag-$id.out"
echo "Status:  sacct -j $id --format=JobID,State,ExitCode,Elapsed,MaxRSS"
echo "Results: cat $RADAR_DIAG/diagnostics_summary.md"
