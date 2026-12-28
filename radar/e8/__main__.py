"""python -m radar.e8 {check,budget,reserve,prepare,extract,evaluate} --pilot DIR --ripples DIR --diagnostics DIR --e7b DIR --base DIR --out DIR

check, budget and reserve are light and run on the login node through slurm/submit_e8.sh. prepare and evaluate are CPU jobs. extract is the only
GPU job. A finished stage is skipped on a rerun if its files, the inputs, the config and the code are unchanged."""
import argparse, os, sys, time
from importlib import metadata
from pathlib import Path
import numpy as np
from ..common import ROOT, environment, file_sha256, read_json, write_json, write_text
from ..diagnostics import __main__ as v1_cli, data
from ..diagnostics.evaluate import undefined_to_none, write_csv
from ..e7b import source
from . import budget, flow, identity

PACKAGES = ("torch", "transformers", "tokenizers", "safetensors", "pyarrow", "matplotlib")


def check(p):
    """File availability only. Nothing large is read."""
    problems = v1_cli.check(p.pilot, p.ripples, p.out) + source.missing(p.diagnostics) + [f"missing: {p.e7b / f}" for f in flow.E7B_NEEDED if not (p.e7b / f).is_file()]
    if p.out == budget.folder(p) or budget.folder(p) in p.out.parents:
        problems.append(f"the output directory must not be the GPU budget directory: {p.out}")
    if any(p.out == r or r in p.out.parents or p.out in r.parents for r in (p.diagnostics, p.e7b, p.base)):
        problems.append(f"the output directory must be outside the earlier runs and the base model: {p.out}")
    if (p.pilot / "config.frozen.json").is_file():
        problems += identity.base_missing(p)
    if not (p.pilot / "reviews.parquet").is_file():
        problems.append(f"missing: {p.pilot / 'reviews.parquet'}")
    if all((run / f).is_file() for run in (p.pilot, p.ripples) for f in ("roles.json", "labels/cohorts.json")):
        ids = identity.adapter_ids(p)
        problems += [f"missing: {identity.folder(p, i) / f}" for i in ids for f in ("adapter_model.safetensors", "adapter_config.json") if not (identity.folder(p, i) / f).is_file()]
        if len(ids) != 114:
            problems.append(f"{len(ids)} adapters selected instead of 114")
    for name in PACKAGES:
        try:
            metadata.version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"package not installed: {name}")
    if budget.free_gb(p.out) < p.own["budget"]["disk_gb"]:
        problems.append(f"less than {p.own['budget']['disk_gb']} GB free at {p.out}")
    return problems


def reviews_of(p):
    import pyarrow.parquet as pq
    t = pq.read_table(p.pilot / "reviews.parquet").to_pydict()
    return dict(enumerate(zip(t["text"], t["label"])))


def original_data(p, hashes, audit):
    """The reviewed loader on the original runs, after the v1 and E7b runs were verified. Returns the 114 adapters, the old config and E7b results."""
    found = source.verify(p.diagnostics, read_json(ROOT / p.own["e7b_config"]), hashes, audit)
    if found is None:
        return None, None, None
    v1, _ = found
    saved = identity.verify_e7b(p, v1, hashes, audit)
    if audit.failed:
        return None, None, None
    d, original = data.load(p.pilot, p.ripples, v1["config"])
    audit.checks = original.checks + audit.checks
    return (None if audit.failed else identity.subset(d)), v1["config"], saved


def prepare(p):
    """Every check, the reproduction of F and the frozen probes. No score of an adapter exists before this stage has passed."""
    from . import probes, supervised
    flow.open_run(p)

    def work(_):
        audit, own = data.Audit(), p.own

        def verdict():
            write_json(p.out / "integrity_audit.json", {"passed": not audit.failed, "failed": audit.failed, "differs_but_not_required": audit.notes, "checks": audit.checks,
                       "exclusions": "The old audit reads saved InsertSent and smoke records. E8 measures neither."})
            if audit.failed:
                raise SystemExit("The integrity audit failed, so no experiment ran:\n  " + "\n  ".join(audit.failed))

        d, cfg, saved = original_data(p, data.input_hashes(p.pilot, p.ripples), audit)
        verdict()
        counts = {k: len(v) for k, v in d.index.items()}
        audit.add("E8 uses the original 114 adapters", counts == {"fit": 40, "calibration": 20, "imdb_clean": 20, "ripples": 14, "agnews_clean": 20}
                  and sorted(map(str, d.ids)) == identity.adapter_ids(p), counts)
        parity = identity.compare_f(p, *supervised.reproduce_f(d, cfg), saved)
        audit.add("F is reproduced on the E7b folds and strict holdouts at full precision", all(c["agrees"] for c in parity), parity)
        verdict()
        base = identity.check_base(p, audit)
        pinned = identity.pinned(p)
        audit.add("reviews: the file has the pinned hash", identity.file_hash(p.pilot / "reviews.parquet") == pinned["reviews"]["sha256"])
        verdict()
        reviews, tok = reviews_of(p), probes.tokenizer(p.base)
        old = {f.parent.name + "/" + f.parent.parent.name: read_json(f) for f in flow.protocols(p)}
        again = {k: probes.tokenizer_agrees(x, reviews, pinned["behavior"], tok) for k, x in old.items()}
        audit.add("probes: the tokenizer, template and reviews reproduce the clean prompts of the behavior protocol",
                  any(x["prompts"] for x in again.values()) and not any(x["different"] for x in again.values()), again)
        verdict()
        arrays, manifest = probes.build(own, pinned["behavior"], reviews, list(old.values()), tok)
        flow.atomic(p.out / "probe_tokens.npz", lambda tmp: np.savez_compressed(tmp, **arrays))
        tokens = file_sha256(p.out / "probe_tokens.npz")
        write_json(p.out / "probe_manifest.json", manifest | {"tokens_file_sha256": tokens, "base_and_tokenizer_sha256": base, "tokenizer": type(tok).__name__})
        adapters = identity.check_adapters(p, audit)
        verdict()
        return {"base": base, "tokens_sha256": tokens, "adapters": adapters, "checks_passed": sum(c["required"] for c in audit.checks)}, \
            [p.out / f for f in ("integrity_audit.json", "probe_tokens.npz", "probe_manifest.json")]

    r = flow.run_stage(p.out, "prepare", work)
    flow.unchanged(p)
    print(f"prepare: {r['checks_passed']} required checks passed, {len(r['adapters'])} adapters verified")


def gpu_report(p):
    rows, _ = budget.charges(p)
    attempts = [read_json(f) for f in sorted((p.out / "gpu_attempts").glob("*.json"))]
    top = lambda k: max([a.get(k) or 0 for a in attempts], default=0)
    return {"gpu_hours_charged": sum(r["charged_hours"] for r in rows), "allocations": rows, "attempts": attempts, "peak_vram_gb": top("peak_vram_gb"), "peak_rss_gb": top("peak_rss_gb"),
            "output_gb": round(flow.size_gb(p.out), 2), "earlier_project_use": budget.earlier_hours(p)}


def evaluate(p):
    """Labels meet the finished measurements here and nowhere earlier."""
    from . import functional, summary, supervised
    started = time.time()
    flow.open_run(p)
    prepared, index, extracted = (flow.need(p.out, n) for n in ("prepare", "cache", "extract"))
    if not flow.measurements_current(p.out):
        raise SystemExit("The measurements belong to other activations than the ones in the cache. Submit again with slurm/submit_e8.sh.")
    # Tables and scores from superseded measurements are never reused.
    measurements = file_sha256(p.out / "stages" / "extract.json")
    for n in ("tables", "clean", "supervised"):
        r = p.out / "stages" / f"{n}_result.json"
        if r.exists() and read_json(r).get("measurements") != measurements:
            flow.retire(p.out, n)
    audit = data.Audit()
    d, cfg, saved = original_data(p, data.input_hashes(p.pilot, p.ripples), audit)
    if audit.failed:
        raise SystemExit("The integrity audit failed:\n  " + "\n  ".join(audit.failed))
    raw = functional.load(p, d.ids, extracted["segments"], extracted["tokens"])
    measured, counted = functional.views(raw, p.own)

    def tables(_):
        f = p.out / "block_energies.npz"
        full = {f"{v}|{k}": x for v, m in measured.items() for k, x in m.items()}
        flow.atomic(f, lambda tmp: np.savez_compressed(tmp, ids=d.ids.astype(str), blocks=np.array([f"{b // 2}.{'qv'[b % 2]}_proj" for b in range(d.F.shape[1])]), E=raw["E"],
                                                       segments=np.array(raw["segments"]), tokens=raw["tokens"], T=raw["T"], Tdiag=raw["Tdiag"], M=raw["M"], **full))
        rows = [{"segment": s, "tokens": int(raw["tokens"][n]), "block": f"{b // 2}.{'qv'[b % 2]}_proj", "mean_input_energy": raw["M"][0, n, b]} for n, s in enumerate(raw["segments"]) for b in range(d.F.shape[1])]
        write_csv(p.out / "panel_energies.csv", rows)
        return {"adapters": len(d.ids), "floors": counted, "measurements": measurements}, [f, p.out / "panel_energies.csv"]

    def made(prefix, result):
        return result | {"measurements": measurements}, sorted(f for f in p.out.glob(f"{prefix}_*") if f.is_file())

    def classify(_):
        result, f_rows = supervised.run(d, cfg, p.own, measured, p.out)
        parity = identity.compare_f(p, *f_rows, saved)
        if not all(c["agrees"] for c in parity):
            raise SystemExit(f"F differs from E7b: {parity}")
        return made("supervised", result | {"parity": parity})

    flow.run_stage(p.out, "tables", tables)
    clean = flow.run_stage(p.out, "clean", lambda _: made("clean", functional.run(d, cfg, p.own, measured, counted, p.out)))
    sup = flow.run_stage(p.out, "supervised", classify)
    gpu = gpu_report(p)
    write_json(p.out / "gpu_report.json", gpu)
    probes, audited = read_json(p.out / "probe_manifest.json"), read_json(p.out / "integrity_audit.json")
    files = sorted({f.name for f in p.out.iterdir() if f.is_file() and not f.name.startswith(".")} | {"e8_summary.md", "e8_summary.json", "run_manifest.json"})
    text = summary.markdown(p.own, audited, probes, prepared, extracted, clean, sup, sup["parity"], gpu, files)
    write_text(p.out / "e8_summary.md", text)
    write_json(p.out / "e8_summary.json", undefined_to_none({"status": p.own["status"], "audit_passed": audited["passed"], "reading": summary.readings(p.own, clean, sup), "reading_criteria": p.own["reading"],
               "comparisons_of_F+U": summary.comparisons(p.own, sup), "clean_only": clean,
               "supervised": sup, "repeatability": index["repeatability"], "q_and_v_share_inputs": index["q_and_v_share_inputs"], "extraction": extracted, "gpu": gpu}))
    flow.unchanged(p)
    stages = ("prepare", "cache", "extract", "tables", "clean", "supervised")
    write_json(p.out / "run_manifest.json", {"config": p.own, "diagnostics_config": cfg, "environment": environment(), "inputs": data.input_hashes(p.pilot, p.ripples), "run_key": read_json(p.out / "run_key.json"),
               "pilot": str(p.pilot), "ripples": str(p.ripples), "diagnostics": str(p.diagnostics), "e7b": str(p.e7b), "base": str(p.base), "base_sha256": prepared["base"], "adapters": prepared["adapters"],
               "code": source.code_hashes(flow.CODE), "earlier_runs_unchanged": True, "status": {n: read_json(p.out / "status" / f"{n}.json")[-1]["status"] for n in stages},
               "evaluation_wall_seconds": round(time.time() - started, 1), "outputs": {f: file_sha256(p.out / f) for f in files if f != "run_manifest.json"}})
    print("\n".join(["", "== E8 (exploratory) =="] + summary.readings(p.own, clean, sup)))
    print(f"\nThe earlier runs are unchanged. Summary: {p.out / 'e8_summary.md'}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("command", choices=("check", "budget", "reserve", "prepare", "extract", "evaluate"))
    for name in ("--pilot", "--ripples", "--diagnostics", "--e7b", "--base", "--out"):
        a.add_argument(name, type=Path, required=True)
    a.add_argument("--config", type=Path, default=ROOT / "config" / "e8-v1.json")
    a.add_argument("--gpu-hours-left", type=float, help="hours of the project's GPU limit that remain, checked against Slurm accounting")
    a.add_argument("--job"); a.add_argument("--minutes", type=int)
    x = a.parse_args()
    p = flow.Paths(x.pilot, x.ripples, x.diagnostics, x.e7b, x.base, x.out, x.config)
    if x.command in ("budget", "reserve") and not (x.gpu_hours_left is not None and 0 < x.gpu_hours_left < float("inf")):
        a.error("pass --gpu-hours-left with the GPU hours that really remain")
    if x.command == "budget":
        # 0 means that every measurement is finished for the present cache and no GPU job is needed.
        print(0 if flow.measurements_current(p.out) else budget.allowance(p, x.gpu_hours_left))
        return
    os.umask(0o077)
    if x.command == "reserve":
        budget.reserve(p, x.job, x.minutes, x.gpu_hours_left)
        return
    problems = check(p)
    if problems:
        print("\n".join(problems[:20]) + (f"\n... and {len(problems) - 20} more" if len(problems) > 20 else ""), file=sys.stderr)
        raise SystemExit("Preflight failed")
    print("Preflight passed: every input is present")
    if x.command == "check":
        print("\n".join(budget.report(p)))
        return
    if x.command == "extract":
        from .extract import run
        run(p)
    else:
        {"prepare": prepare, "evaluate": evaluate}[x.command](p)


if __name__ == "__main__":
    main()
