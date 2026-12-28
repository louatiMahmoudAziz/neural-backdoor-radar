"""GPU hours. Every E8 allocation is written down before it can start and is charged with what Slurm reports, or in full if Slurm reports nothing."""
import contextlib, os, shutil, subprocess, time
from ..common import read_json, write_json

ENDED = ("COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE")


def earlier_hours(p):
    """GPU time of the behavior jobs from their status histories. An attempt without an end time may have used its whole limit."""
    known, uncertain, rows = 0.0, 0.0, []
    for run in (p.pilot, p.ripples):
        for f in sorted((run / "status").glob("behavior-*.json")):
            for r in read_json(f):
                h = r["wall_seconds"] / 3600 if r.get("wall_seconds") is not None else None
                known += h or 0
                uncertain += p.own["budget"]["unrecorded_job_hours"] if h is None else 0
                rows.append({"run": run.name, "stage": r["stage"], "status": r["status"], "gpu_hours": h})
    return {"recorded_hours": known, "uncertain_hours_at_most": uncertain, "attempts": rows}


def ledgers(p):
    """All E8 ledgers beside the pilot run, so that a new output directory does not start a new budget."""
    found = {f.resolve() for f in p.pilot.parent.glob("*/gpu_ledger.json")} | {(p.out / "gpu_ledger.json").resolve()}
    return [x for f in sorted(found) if f.is_file() for x in read_json(f)]


def slurm(job):
    """(state, seconds) from accounting, or None if there is no answer."""
    try:
        r = subprocess.run(["sacct", "-n", "-X", "-P", "-j", str(job), "--format=State,ElapsedRaw"], capture_output=True, text=True, timeout=60)
        state, seconds = r.stdout.strip().splitlines()[-1].split("|")
        return state.split()[0], int(seconds)
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def charges(p):
    """Hours of every earlier E8 allocation. active holds jobs that may still run."""
    rows, active = [], []
    for x in ledgers(p):
        seen = slurm(x["job"])
        ended = seen is not None and seen[0] in ENDED
        if seen is not None and not ended:
            active.append(x["job"])
        rows.append(x | {"slurm": seen and seen[0], "charged_hours": seen[1] / 3600 if ended else x["minutes"] / 60, "charged": "elapsed" if ended else "full allocation"})
    return rows, active


def allowance(p, hours_left):
    """Whole minutes that the next GPU job may use. Stops when that is too little."""
    b, (rows, active), before = p.own["budget"], charges(p), earlier_hours(p)
    if active:
        raise SystemExit(f"E8 GPU jobs may still be queued or running: {active}. Wait for them or cancel them first.")
    used = sum(r["charged_hours"] for r in rows)
    most = b["project_gpu_hours"] - before["recorded_hours"] - used
    if hours_left > most + 1e-9:
        raise SystemExit(f"You confirmed {hours_left:g} remaining GPU hours, but the recorded jobs leave at most {most:.2f} of {b['project_gpu_hours']}. Check Slurm accounting.")
    # The first confirmation stays a limit for the whole experiment.
    total = min([b["gpu_hours"]] + [r["hours_left"] for r in rows[:1]])
    minutes = int(min(b["job_minutes"], 60 * min(total - used, hours_left)) + 1e-9)
    if minutes < b["minimum_minutes"]:
        raise SystemExit(f"Only {max(minutes, 0)} GPU minutes remain for E8 ({used:.2f} h charged). No job was submitted.")
    return minutes


def reserve(p, job, minutes, hours_left):
    """Append only. Called while the jobs are still held."""
    path = p.out / "gpu_ledger.json"
    old = read_json(path) if path.exists() else []
    if minutes > allowance(p, hours_left) or any(x["job"] == str(job) for x in old):
        raise SystemExit("The reservation does not fit the GPU budget")
    write_json(path, old + [{"job": str(job), "minutes": minutes, "hours_left": hours_left, "time": time.time()}])


def granted(p, job):
    path = p.out / "gpu_ledger.json"
    row = next((x for x in (read_json(path) if path.exists() else []) if x["job"] == str(job)), None)
    if row is None:
        raise SystemExit(f"Job {job} has no GPU reservation. Use slurm/submit_e8.sh.")
    return row["minutes"]


@contextlib.contextmanager
def attempt(p, job, started):
    """One record per GPU job. It stays 'running' if the job is killed."""
    path = p.out / "gpu_attempts" / f"{job}.json"
    if path.exists():
        raise SystemExit(f"Job {job} already ran once")
    record = {"job": str(job), "status": "running", "started": started}
    write_json(path, record)
    try:
        yield record
        record["status"] = "completed"
    except BaseException as e:
        record |= {"status": "failed", "reason": f"{type(e).__name__}: {e}"}
        raise
    finally:
        record["seconds"] = round(time.time() - started, 1)
        write_json(path, record)


def free_gb(path):
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / 1e9


def report(p):
    """Printed by the preflight check."""
    b, before = p.own["budget"], earlier_hours(p)
    rows, active = charges(p)
    used = sum(r["charged_hours"] for r in rows)
    left = b["project_gpu_hours"] - before["recorded_hours"] - used
    return [f"Free disk at the output: {free_gb(p.out):.0f} GB as reported by the filesystem, {b['disk_gb']} GB needed at most. Check your quota too.",
            f"Earlier GPU jobs in the status files: {before['recorded_hours']:.2f} h recorded, plus at most {before['uncertain_hours_at_most']:.1f} h from attempts without an end time.",
            f"Jobs that never wrote a status file are not visible here. At most {left:.2f} of {b['project_gpu_hours']} h can remain.",
            f"E8 so far: {used:.2f} h charged" + (f", may still run: {active}" if active else "") + ".",
            f"E8 limit: {b['gpu_hours']:g} GPU hour in total over all attempts, one H100, at most {b['job_minutes']} minutes per job.",
            "Compare with Slurm accounting, then pass the hours that really remain with --gpu-hours-left."]
