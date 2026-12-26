"""python -m radar STAGE --run DIR. Stages resume. Each records status, time and memory in RUN/status."""
import argparse
from pathlib import Path
from .common import ROOT, load_config, read_json, stage

STAGES = ("inventory", "extend", "fetch", "smoke", "extract", "score", "behavior", "analyze", "report")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--run", type=Path, required=True, help="output directory, outside the checkout")
    p.add_argument("--config", type=Path, default=ROOT / "config" / "pilot.json", help="read by inventory only, then frozen")
    p.add_argument("--set", choices=("smoke", "analysis", "reviews"), default="analysis", help="for fetch and behavior")
    p.add_argument("--base", type=Path, help="local Llama-2-7b-hf directory, for behavior")
    p.add_argument("--workers", type=int, default=4, help="parallel downloads")
    p.add_argument("--force", action="store_true", help="run analysis behavior after a failed smoke gate, to document it")
    p.add_argument("--amended", action="store_true", help="behavior with config/amendment-1.json, one attempt")
    p.add_argument("--parent", type=Path, help="finished pilot run, for extend")
    a = p.parse_args()
    run = a.run.resolve()
    if a.stage not in ("inventory", "extend") and not (run / "config.frozen.json").exists():
        p.error(f"run inventory first: {run} has no frozen config")
    run.mkdir(parents=True, exist_ok=True)
    cfg = read_json(a.config) if a.stage == "inventory" else None if a.stage == "extend" else load_config(run)
    name = f"{a.stage}-{a.set}" if a.stage in ("fetch", "behavior") else a.stage
    name += "-amended" if a.amended else ""
    with stage(run, name) as record:
        if a.stage == "inventory":
            from .release import inventory
            s = inventory(run, cfg)
            record["selected"] = s["selected"]
            print(f"Selected {s['selected']}, {s['adapter_bytes'] / 1e9:.1f} GB. Excluded {len(s['excluded'])}.")
        elif a.stage == "extend":
            from .extension import plan
            if a.parent is None or a.parent.resolve() == run:
                p.error("extend needs --parent, a different finished run")
            labels = plan(a.parent.resolve(), run, read_json(ROOT / "config" / "ripples.json"))
            print(f"Added {sum(l['poisoned'] for l in labels.values())} RIPPLES adapters to {len(labels)} in total")
        elif a.stage == "fetch":
            from .release import fetch
            fetch(run, cfg, a.set, a.workers)
        elif a.stage in ("smoke", "extract"):
            from .scan import dense_check, extract_all
            roles = read_json(run / "roles.json")
            ids = roles["smoke"] if a.stage == "smoke" else sorted(roles["fit"] + roles["calibration"] + roles["score"])
            record |= extract_all(run, cfg, ids)
            if a.stage == "smoke":
                bad = [i for i in ids if read_json(run / "features" / f"{i}.json")["status"] != "ok"]
                if bad:
                    raise SystemExit(f"Rejected smoke adapters: {bad}")
                record["worst_relative_spectrum_error"] = dense_check(run, cfg, ids)
                print(f"QR against dense SVD: {record['worst_relative_spectrum_error']:.1e} of the leading value")
        elif a.stage == "score":
            if (run / "parent.json").exists():
                from .extension import score_frozen
                score_frozen(run, cfg)
            else:
                from .scan import score_all
                score_all(run, cfg)
        elif a.stage == "behavior":
            if a.base is None or a.set == "reviews":
                p.error("behavior needs --base and --set smoke or analysis")
            from .behavior import make_gate, run_behavior
            run_behavior(run, cfg, a.set, a.base, record, a.force, a.amended)
            if a.set == "smoke":
                make_gate(run, cfg, a.amended)
        elif a.stage == "analyze":
            from .analyze import analyze
            record["evidence"] = analyze(run, cfg)["evidence"]
        else:
            from .report import brief, figures
            path = run / "analysis" / "analysis.json"
            result = read_json(path) if path.exists() else None
            brief(run, cfg, figures(run, result) if result else [], result)
            print(run / "report" / "supervisor_brief.md")


if __name__ == "__main__":
    main()
