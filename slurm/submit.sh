#!/usr/bin/env bash
# Submit the pilot from the checkout root. Every stage resumes, so rerunning is safe.
#   bash slurm/submit.sh            everything, in dependency order
#   bash slurm/submit.sh weights    downloads and weight-only analysis, no GPU or base model
#   bash slurm/submit.sh amended    the one approved trigger change, config/amendment-1.json
#   bash slurm/submit.sh ripples    second attack, smoke gate only. Outputs go to $RADAR_RUN-ripples
#   bash slurm/submit.sh ripples-full   its 14 test adapters and report, after the gate passed
#   bash slurm/submit.sh behavior   smoke gate, behavior and the joined report, after weights
set -euo pipefail
[[ -f radar/__main__.py ]] || { echo "Run from the checkout root" >&2; exit 2; }
[[ -f cluster.env ]] || { echo "Copy cluster.env.example to cluster.env and edit it" >&2; exit 2; }
source cluster.env
what="${1:-all}"
[[ "$what" =~ ^(all|weights|behavior|amended|ripples|ripples-full)$ ]] || { echo "Usage: $0 [all|weights|behavior|amended|ripples|ripples-full]" >&2; exit 2; }
: "${RADAR_RUN:?}" "${RADAR_VENV:?}"
[[ -x "$RADAR_VENV/bin/python" ]] || { echo "No Python in $RADAR_VENV" >&2; exit 2; }
if [[ "$what" != weights ]]; then
    for f in config.json tokenizer.model model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
        [[ -f "${RADAR_BASE:?}/$f" ]] || { echo "Missing $RADAR_BASE/$f. Use 'weights' until the base is staged." >&2; exit 2; }
    done
fi
if [[ "$what" == ripples* ]]; then
    parent="$RADAR_RUN"
    export RADAR_RUN="$RADAR_RUN-ripples"
    [[ -f "$parent/scores.json" ]] || { echo "No finished pilot in $parent" >&2; exit 2; }
    # Nothing more is downloaded unless the smoke gate passed.
    if [[ "$what" == ripples-full ]] && ! { grep -q '"poison_shows_effect": true' "$RADAR_RUN/behavior/gate.json" \
            && grep -q '"protocol_ok": true' "$RADAR_RUN/behavior/gate.json"; } 2>/dev/null; then
        echo "The RIPPLES smoke gate has not passed: $RADAR_RUN/behavior/gate.json" >&2; exit 2
    fi
fi
mkdir -p "$RADAR_RUN"
after=""
submit() {  # submit KIND SCRIPT STAGES... where KIND is afterok or afterany
    local kind="$1" script="$2"; shift 2
    local id
    id="$(sbatch --parsable ${after:+--dependency=$kind:$after --kill-on-invalid-dep=yes} "$script" "$@")"
    id="${id%%;*}"
    echo "$id  $script $*"
    after="$id"
}
if [[ "$what" == all || "$what" == weights ]]; then
    submit afterok slurm/cpu.slurm inventory -- fetch --set reviews -- fetch --set smoke -- smoke
    submit afterok slurm/cpu.slurm fetch --set analysis -- extract -- score -- analyze -- report
fi
if [[ "$what" == ripples ]]; then
    submit afterok slurm/cpu.slurm extend --parent "$parent" -- fetch --set smoke -- smoke
    submit afterok slurm/gpu.slurm behavior --set smoke --base "$RADAR_BASE"
elif [[ "$what" == ripples-full ]]; then
    submit afterok slurm/cpu.slurm fetch --set analysis -- extract -- score
    submit afterok slurm/gpu.slurm behavior --set analysis --base "$RADAR_BASE"
    submit afterany slurm/cpu.slurm analyze -- report
elif [[ "$what" != weights ]]; then
    extra=()
    if [[ "$what" == amended ]]; then extra=(--amended); fi
    submit afterok slurm/gpu.slurm behavior --set smoke --base "$RADAR_BASE" "${extra[@]}"
    # The second job stops at once if the gate failed. The report runs either way.
    submit afterok slurm/gpu.slurm behavior --set analysis --base "$RADAR_BASE" "${extra[@]}"
    submit afterany slurm/cpu.slurm analyze -- report
fi
echo "Watch with: squeue --me"
if [[ "$what" == ripples ]]; then echo "Gate: $RADAR_RUN/behavior/gate.json"; else echo "Results: $RADAR_RUN/report/supervisor_brief.md"; fi
