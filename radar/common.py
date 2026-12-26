"""Files, hashes and stage records shared by every stage."""
import contextlib, hashlib, json, os, platform, resource, subprocess, sys, time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_text(path, text):
    """Write atomically, so an interrupted job never leaves a half-written result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path, obj):
    write_text(path, json.dumps(obj, indent=1, sort_keys=True) + "\n")


def freeze(path, obj):
    """Write once. A later run must reproduce the same content or stop."""
    if Path(path).exists():
        if read_json(path) != json.loads(json.dumps(obj)):
            raise SystemExit(f"{path} is frozen and differs from this run. Use a new run directory.")
    else:
        write_json(path, obj)


def load_config(run):
    """The run directory's frozen config is authoritative after inventory."""
    return read_json(Path(run) / "config.frozen.json")


def behavior_dir(run, amended=None):
    """Original outputs stay in behavior. The single approved amendment has its own folder, used once it has a gate."""
    new = Path(run) / "behavior-amendment-1"
    return new if amended or (amended is None and (new / "gate.json").exists()) else Path(run) / "behavior"


def _git(*args):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def environment():
    versions = {}
    for p in ("numpy", "torch", "transformers", "tokenizers", "safetensors", "huggingface_hub", "matplotlib", "pyarrow"):
        with contextlib.suppress(metadata.PackageNotFoundError):
            versions[p] = metadata.version(p)
    dirty = _git("status", "--porcelain")
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions,
            "commit": _git("rev-parse", "HEAD"), "dirty": None if dirty is None else bool(dirty),
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "partition": os.environ.get("SLURM_JOB_PARTITION")}


@contextlib.contextmanager
def stage(run, name):
    """Record status, time and memory for one stage, including failures. Attempts append."""
    path = Path(run) / "status" / f"{name}.json"
    history = read_json(path) if path.exists() else []
    record = {"stage": name, "status": "running", "started": time.time(), "environment": environment()}
    write_json(path, history + [record])
    try:
        yield record
        if record["status"] == "running":
            record["status"] = "completed"
    except BaseException as e:
        record["status"] = "failed"
        record["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        record["wall_seconds"] = round(time.time() - record["started"], 2)
        record["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 3)
        write_json(path, history + [record])
