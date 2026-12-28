"""Paths, the run key and resumable stages with verified output hashes."""
import os, time
from pathlib import Path
from ..common import ROOT, digest, file_sha256, freeze, read_json, stage, write_json
from ..diagnostics import __main__ as v1_cli, data
from ..diagnostics.evaluate import undefined_to_none
from ..e7b import source

CODE = v1_cli.CODE + ("radar/e7b/*.py", "radar/e8/*.py", "radar/features.py")
E7B_STAGES = ("audit", "reproduce", "variants", "cutoffs")
E7B_NEEDED = ("run_manifest.json", "run_key.json", "integrity_audit.json", "e7b_summary.json", "variants_fold_scores.npz", "variants_votes.csv")


class Paths:
    """The four earlier runs, the base model and the only directory that E8 writes to."""
    def __init__(self, pilot, ripples, diagnostics, e7b, base, out, config):
        self.pilot, self.ripples, self.diagnostics, self.e7b, self.base, self.out = (Path(p).resolve() for p in (pilot, ripples, diagnostics, e7b, base, out))
        self.own = read_json(config)

    @property
    def earlier(self):
        return self.pilot, self.ripples, self.diagnostics, self.e7b


def protocols(p):
    """Every frozen behavior protocol. Their reviews are never used as probes."""
    return [f for run in (p.pilot, p.ripples) for f in sorted(run.glob("behavior*/protocol.json"))]


def run_key(p):
    """What a stored result depends on. Large files are pinned by the prepare stage, which this key also covers through its code."""
    named = lambda run, files: {f: file_sha256(run / f) for f in files}
    identity = [f for run in (p.pilot, p.ripples) if (f := run / "base_identity.json").is_file()]
    return {"config": p.own, "inputs": digest(data.input_hashes(p.pilot, p.ripples)), "diagnostics": digest(named(p.diagnostics, source.NEEDED)),
            "e7b": digest(named(p.e7b, E7B_NEEDED)), "code": digest(source.code_hashes(CODE)), "news": file_sha256(ROOT / p.own["probes"]["news"]),
            "protocols": digest([file_sha256(f) for f in protocols(p) + identity])}


def snapshot(p):
    return {str(r): digest(data.snapshot(r)) for r in p.earlier}


def open_run(p):
    """Refuse another configuration, input or code version, and any change of the earlier runs since the first E8 stage."""
    p.out.mkdir(parents=True, exist_ok=True)
    key = run_key(p)
    try:
        freeze(p.out / "run_key.json", key)
    except SystemExit:
        raise SystemExit(f"{p.out} holds results from another configuration, input or code version. Nothing was overwritten. Set RADAR_E8 to a new directory.")
    unchanged(p)
    return digest(key)


def unchanged(p):
    try:
        freeze(p.out / "earlier_runs.json", snapshot(p))
    except SystemExit:
        raise SystemExit("An earlier run directory changed since the first E8 stage. E8 never writes there, so find out what did.")


def completed(out, name):
    return v1_cli.completed(out, name)


def run_stage(out, name, work):
    """work returns the result and the files it made. A finished stage is skipped only if every file still has its hash."""
    old = completed(out, name)
    if old is not None:
        print(f"{name}: already finished", flush=True)
        return old
    with stage(out, name) as record:
        result, files = work(record)
        write_json(out / "stages" / f"{name}_result.json", undefined_to_none(result))
        files = [*files, out / "stages" / f"{name}_result.json"]
        write_json(out / "stages" / f"{name}.json", {"files": {str(f.relative_to(out)): file_sha256(f) for f in files}})
    print(f"{name}: finished", flush=True)
    return read_json(out / "stages" / f"{name}_result.json")


def need(out, name):
    r = completed(out, name)
    if r is None:
        raise SystemExit(f"The stage {name} is not finished. Submit again with slurm/submit_e8.sh." if not (out / "stages" / f"{name}.json").exists() else
                         f"Files of the finished stage {name} changed. Find out why. To run it again, move {out / 'stages' / name}.json away and submit again.")
    return r


def activations(index):
    """The cached activations themselves: the hash of every array, which array each projection uses, and the rows of each panel half."""
    return digest({"arrays": index["sha256"], "layout": index["layout"], "segments": index["segments"]})


def measurements_current(out):
    """Light check without hashing: the finished measurements belong to the activations that the finished cache stage recorded."""
    if not all((out / "stages" / f"{n}{e}.json").exists() for n in ("cache", "extract") for e in ("", "_result")):
        return False
    index, result = (read_json(out / "stages" / f"{n}_result.json") for n in ("cache", "extract"))
    return result.get("activations") == activations(index)


def retire(out, name):
    """A finished stage that no longer fits its input runs again. Its old marker is kept under another name."""
    marker = out / "stages" / f"{name}.json"
    if marker.exists():
        os.replace(marker, out / "stages" / f"{name}.superseded-{time.time_ns()}.json")
        print(f"{name}: its input changed, so it runs again", flush=True)


def atomic(path, write):
    """write(tmp) fills a temporary file of the same type, which then replaces path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{os.getpid()}.{path.name}")
    write(tmp)
    os.replace(tmp, path)


def size_gb(out):
    return sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
