"""python -m radar.e7b {check,run} --pilot DIR --ripples DIR --diagnostics DIR --out DIR

Stages: integrity audit, reproduce, variants, cutoffs, summary. A finished stage is skipped on a rerun if its files are unchanged."""
import argparse, os, sys, time
from pathlib import Path
from ..common import ROOT, digest, environment, file_sha256, freeze, read_json, stage, write_json, write_text
from ..diagnostics import __main__ as v1_cli, data
from ..diagnostics.evaluate import undefined_to_none
from . import source

STAGES = ("reproduce", "variants", "cutoffs")


def check(pilot, ripples, diag, out):
    """Input availability only. Safe on a login node."""
    problems = v1_cli.check(pilot, ripples, out) + source.missing(diag)
    if out == diag or diag in out.parents or out in diag.parents:
        problems.append(f"the output directory must be outside the diagnostics run: {out}")
    return problems


def _audit(pilot, ripples, diag, own, hashes):
    """v1 first, because its config tells how to load the original runs. Returns data, audit, config, manifest and results."""
    audit = data.Audit()
    found = source.verify(diag, own, hashes, audit)
    if found is None:
        return None, audit, None, None, None
    m, v1 = found
    d, original = data.load(pilot, ripples, m["config"])
    audit.checks = original.checks + audit.checks
    return d, audit, m["config"], m, v1


def run(pilot, ripples, diag, out, config):
    from . import cutoffs, reproduce, summary, variants
    from ..diagnostics.evaluate import Evaluator
    started, own, roots = time.time(), read_json(config), (pilot, ripples, diag)
    before = {str(r): data.snapshot(r) for r in roots}
    hashes = data.input_hashes(pilot, ripples)
    v1_files = {f: file_sha256(diag / f) for f in source.NEEDED}
    code = source.code_hashes(v1_cli.CODE + ("radar/e7b/*.py",))
    out.mkdir(parents=True, exist_ok=True)
    try:
        freeze(out / "run_key.json", {"config": own, "inputs": digest(hashes), "diagnostics": digest(v1_files), "code": digest(code)})
    except SystemExit:
        raise SystemExit(f"{out} holds results from another configuration, input or code version. Nothing was overwritten. Set RADAR_E7B to a new directory.")
    with stage(out, "audit"):
        d, audit, cfg, m, v1 = _audit(pilot, ripples, diag, own, hashes)
        write_json(out / "integrity_audit.json", {"passed": not audit.failed, "failed": audit.failed, "differs_but_not_required": audit.notes, "checks": audit.checks,
                   "diagnostics_environment": m and m["environment"], "exclusions": "InsertSent is not used. Smoke adapters are not loaded."})
        if audit.failed:
            raise SystemExit("The integrity audit failed, so no experiment ran:\n  " + "\n  ".join(audit.failed))
    print(f"audit: {sum(c['required'] for c in audit.checks)} required checks passed", flush=True)
    work = {"reproduce": lambda: reproduce.run(d, Evaluator(d, cfg), cfg, v1, diag, own, out), "variants": lambda: variants.run(d, cfg, v1, own, out),
            "cutoffs": lambda: cutoffs.run(d, cfg, own, out)}
    results = {n: v1_cli.run_stage(out, n, work[n]) for n in STAGES}
    last = {"e7b_summary.md", "e7b_summary.json", "run_manifest.json"}
    files = sorted({p.name for p in out.iterdir() if p.is_file() and not p.name.startswith(".")} | last)
    write_text(out / "e7b_summary.md", summary.markdown(own, audit, *results.values(), files))
    write_json(out / "e7b_summary.json", undefined_to_none({"status": own["status"], "audit_passed": True} | results))
    changed = [r for r, s in before.items() if data.snapshot(Path(r)) != s]
    write_json(out / "run_manifest.json", {"config": own, "diagnostics_config": cfg, "environment": environment(), "inputs": hashes, "diagnostics": str(diag), "diagnostics_files": v1_files,
               "pilot": str(pilot), "ripples": str(ripples), "code": code, "earlier_runs_unchanged": not changed, "wall_seconds": round(time.time() - started, 1),
               "status": {n: read_json(out / "status" / f"{n}.json")[-1]["status"] for n in ("audit",) + STAGES},
               "outputs": {f: file_sha256(out / f) for f in files if f != "run_manifest.json"}})
    if changed:
        raise SystemExit(f"An earlier run directory changed while E7b ran: {changed}")
    print(summary.console(audit, *results.values()))
    print(f"\nThe earlier runs are unchanged. Summary: {out / 'e7b_summary.md'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("check", "run"))
    for name in ("--pilot", "--ripples", "--diagnostics", "--out"):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "config" / "e7b-v1.json")
    a = p.parse_args()
    paths = [x.resolve() for x in (a.pilot, a.ripples, a.diagnostics, a.out)]
    problems = check(*paths)
    if problems:
        print("\n".join(problems[:20]) + (f"\n... and {len(problems) - 20} more" if len(problems) > 20 else ""), file=sys.stderr)
        raise SystemExit("Preflight failed")
    print("Preflight passed: every input is present")
    if a.command == "run":
        os.umask(0o077)
        run(*paths, a.config)


if __name__ == "__main__":
    main()
