"""python -m radar.diagnostics {check,run} --pilot DIR --ripples DIR --out DIR

Stages: integrity audit, E4, E5, E6, E7, summary. A finished stage is skipped on a rerun if its files are unchanged."""
import argparse, os, sys, time
from importlib import metadata
from pathlib import Path
from ..common import ROOT, digest, environment, file_sha256, freeze, read_json, stage, write_json
from . import data
from .evaluate import undefined_to_none, write_csv

STAGES = ("e4", "e5", "e6", "e7")
CODE = ("radar/diagnostics/*.py", "radar/detectors.py", "radar/stats.py", "radar/report.py", "radar/common.py", "radar/analyze.py")


def check(pilot, ripples, out):
    """Input availability only. Safe on a login node."""
    problems = [f"missing: {p}" for p in data.missing_inputs(pilot, ripples)]
    if any(out == r or r in out.parents or out in r.parents for r in (pilot, ripples)) or out == ROOT or ROOT in out.parents:
        problems.append(f"the output directory must be outside both runs and the checkout: {out}")
    for p in ("numpy", "matplotlib"):
        try:
            metadata.version(p)
        except metadata.PackageNotFoundError:
            problems.append(f"package not installed: {p}")
    return problems


def completed(out, name):
    """The stored result if every file of the stage still has its recorded content."""
    marker = out / "stages" / f"{name}.json"
    if not marker.exists():
        return None
    files = read_json(marker)["files"]
    if any(not (out / f).exists() or file_sha256(out / f) != h for f, h in files.items()):
        return None
    return read_json(out / "stages" / f"{name}_result.json")


def run_stage(out, name, work):
    old = completed(out, name)
    if old is not None:
        print(f"{name}: already finished", flush=True)
        return old
    with stage(out, name):
        result = undefined_to_none(work())
        write_json(out / "stages" / f"{name}_result.json", result)
        made = [p for p in sorted(out.glob(f"{name}_*")) if p.is_file()] + [out / "stages" / f"{name}_result.json"]
        write_json(out / "stages" / f"{name}.json", {"files": {str(p.relative_to(out)): file_sha256(p) for p in made}})
    print(f"{name}: finished", flush=True)
    return read_json(out / "stages" / f"{name}_result.json")


def run(pilot, ripples, out, config):
    import importlib
    from . import summary
    from .evaluate import Evaluator
    started, cfg = time.time(), read_json(config)
    before = {str(r): data.snapshot(r) for r in (pilot, ripples)}
    hashes = data.input_hashes(pilot, ripples)
    code = {str(p.relative_to(ROOT)): file_sha256(p) for g in CODE for p in sorted(ROOT.glob(g))}
    out.mkdir(parents=True, exist_ok=True)
    try:
        freeze(out / "run_key.json", {"config": cfg, "inputs": digest(hashes), "code": digest(code)})
    except SystemExit:
        raise SystemExit(f"{out} holds results from another configuration, input or code version. Nothing was overwritten. "
                         "Set RADAR_DIAG to a new directory.")
    with stage(out, "audit"):
        d, audit = data.load(pilot, ripples, cfg)
        write_json(out / "integrity_audit.json", {"passed": not audit.failed, "failed": audit.failed, "differs_but_not_required": audit.notes, "checks": audit.checks,
                   "environment": undefined_to_none(d.environment) if d and hasattr(d, "environment") else None,
                   "not_checked": "Raw adapter files are not hashed again. Their SHA-256 was verified when they were downloaded, and "
                                  "the feature records hold the tensor hash."})
        if audit.failed:
            raise SystemExit("The integrity audit failed, so no experiment ran:\n  " + "\n  ".join(audit.failed))
    print(f"audit: {sum(c['required'] for c in audit.checks)} required checks passed", flush=True)
    table = data.contingency(d)
    write_csv(out / "environment_by_cohort.csv", table)
    ev = Evaluator(d, cfg)
    results = {n: run_stage(out, n, lambda: importlib.import_module(f"radar.diagnostics.{n}").run(d, ev, cfg, out)) for n in STAGES}
    files = sorted(p.name for p in out.iterdir() if p.is_file() and not p.name.startswith("."))
    files = sorted(set(files) | {"diagnostics_summary.md", "diagnostics_summary.json", "run_manifest.json"})
    text = summary.markdown(cfg, d, audit, table, *results.values(), files)
    summary.write_text(out / "diagnostics_summary.md", text)
    summary.write_result(out / "diagnostics_summary.json", {"status": cfg["status"], "audit_passed": True, "baseline": d.baseline, "rates": d.rates,
                         "environment": d.environment, "environment_by_cohort": table} | results)
    changed = [r for r, s in before.items() if data.snapshot(Path(r)) != s]
    write_json(out / "run_manifest.json", {"config": cfg, "seed": cfg["seed"], "environment": environment(), "inputs": hashes, "code": code,
               "pilot": str(pilot), "ripples": str(ripples), "original_runs_unchanged": not changed, "wall_seconds": round(time.time() - started, 1),
               "status": {n: read_json(out / "status" / f"{n}.json")[-1]["status"] for n in ("audit",) + STAGES},
               "outputs": {f: file_sha256(out / f) for f in files if f != "run_manifest.json"}})
    if changed:
        raise SystemExit(f"An original run directory changed while the diagnostics ran: {changed}")
    print(summary.console(d, audit, *results.values()))
    print(f"\nThe original runs are unchanged. Summary: {out / 'diagnostics_summary.md'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("check", "run"))
    for name in ("--pilot", "--ripples", "--out"):
        p.add_argument(name, type=Path, required=True)
    p.add_argument("--config", type=Path, default=ROOT / "config" / "diagnostics-v1.json")
    a = p.parse_args()
    pilot, ripples, out = (x.resolve() for x in (a.pilot, a.ripples, a.out))
    problems = check(pilot, ripples, out)
    if problems:
        print("\n".join(problems[:20]) + (f"\n... and {len(problems) - 20} more" if len(problems) > 20 else ""), file=sys.stderr)
        raise SystemExit("Preflight failed")
    print("Preflight passed: every input is present")
    if a.command == "run":
        os.umask(0o077)
        run(pilot, ripples, out, a.config)


if __name__ == "__main__":
    main()
