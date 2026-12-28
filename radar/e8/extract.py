"""The only GPU stage. Base activations first, then every adapter as numbers, in opaque order and without any label."""
import collections, concurrent.futures, os, resource, time
from pathlib import Path
import numpy as np
import torch
from ..common import digest, file_sha256, read_json, write_json
from . import budget, cache, energy
from .flow import activations, atomic, completed, measurements_current, need, open_run, retire, run_stage, size_gb, source

MEASURE_CODE = ("radar/e8/energy.py", "radar/e8/extract.py", "radar/features.py")


def adapter_key(own, index, row):
    """What one measurement depends on, including the content of the cached activations and not only the settings that produced them."""
    return digest({"tensors": row["tensor_sha256"], "config": row["config_sha256"], "cache": index["key"], "activations": activations(index),
                   "code": source.code_hashes(MEASURE_CODE),
                   "check": [own["check_blocks"], own["tolerance"]["factor_check"]]})


def finished(out, i, key):
    r = out / "adapters" / f"{i}.json"
    if not r.exists():
        return False
    r = read_json(r)
    f = out / "adapters" / f"{i}.npz"
    return r["key"] == key and f.exists() and file_sha256(f) == r["npz_sha256"]


def read_adapter(row, m):
    """The tensors that are used are the ones that are hashed."""
    from safetensors.torch import load_file
    from ..features import parse_adapter, tensor_digest
    folder = Path(row["path"])
    if file_sha256(folder / "adapter_config.json") != row["config_sha256"]:
        raise SystemExit(f"{folder} changed after the audit")
    tensors = load_file(folder / "adapter_model.safetensors")
    if tensor_digest(tensors) != row["tensor_sha256"]:
        raise SystemExit(f"{folder} changed after the audit")
    return parse_adapter(read_json(folder / "adapter_config.json"), tensors, m["layers"], m["hidden"], m["rank"])


def measure_all(p, prepared, index, key, record, deadline):
    """Resume-safe, one adapter on the device at a time. Stops with a cost report before the time runs out."""
    own, out, m, b = p.own, p.out, p.own["model"], p.own["budget"]
    start = time.time()
    H, spans = cache.load(p, prepared["base"], prepared["tokens_sha256"])
    memory = {id(x): energy.moments(x, spans) for x in H.values()}
    stats = {k: memory[id(x)] for k, x in H.items()}
    record["cache_load_seconds"] = round(time.time() - start, 2)
    rows = prepared["adapters"]
    todo = [i for i in sorted(rows) if not finished(out, i, adapter_key(own, index, rows[i]))]
    record |= {"adapters_already_done": len(rows) - len(todo), "adapters_done_now": 0,
               "measurements_not_reusable": sum((out / "adapters" / f"{i}.json").exists() for i in todo)}
    if record["measurements_not_reusable"]:
        print(f"{record['measurements_not_reusable']} earlier measurements do not belong to these activations or changed. They are computed again.", flush=True)

    def one(i, blocks):
        t = time.time()
        r = energy.adapter(blocks, H, spans, stats, own["check_blocks"], own["tolerance"]["factor_check"])
        f = out / "adapters" / f"{i}.npz"
        atomic(f, lambda tmp: np.savez_compressed(tmp, **{k: r[k] for k in ("E", "T", "Tdiag", "M")}))
        write_json(out / "adapters" / f"{i}.json", {"adapter": i, "key": adapter_key(own, index, rows[i]), "npz_sha256": file_sha256(f),
                   "factor_check": r["factor_check"], "seconds": round(time.time() - t, 3)})
        record["adapters_done_now"] += 1

    def stop(why):
        raise SystemExit(f"{why} {len(todo) - record['adapters_done_now']} adapters are left. The finished ones are kept, and nothing is evaluated until all are done.")

    if todo:
        t = time.time()
        one(todo[0], read_adapter(rows[todo[0]], m))
        first = time.time() - t
        cost = first * (len(todo) - 1) * b["safety_factor"]
        record |= {"first_adapter_seconds": round(first, 2), "first_adapter_gb": rows[todo[0]]["bytes"] / 1e9, "estimated_remaining_seconds": round(cost, 1),
                   "seconds_until_deadline": round(deadline - time.time(), 1)}
        if len(todo) > 1:
            print(f"one adapter takes {first:.1f}s including disk and hashing, about {cost / 60:.1f} min for the rest", flush=True)
        if time.time() + cost > deadline:
            stop("The run does not fit into the reserved GPU time.")
        waiting, rest, n = collections.deque(), iter(todo[1:]), own["loader_threads"]
        with concurrent.futures.ThreadPoolExecutor(n) as pool:
            try:
                while True:
                    while len(waiting) < n and (i := next(rest, None)) is not None:
                        waiting.append((i, pool.submit(read_adapter, rows[i], m)))
                    if not waiting:
                        break
                    if time.time() + 2 * first > deadline:
                        stop("The reserved GPU time is nearly used.")
                    i, job = waiting.popleft()
                    one(i, job.result())
            finally:
                for _, job in waiting:
                    job.cancel()
    record["measure_seconds"] = round(time.time() - start, 1)
    files = [out / "adapters" / f"{i}.{e}" for i in sorted(rows) for e in ("json", "npz")]
    worst = max(read_json(f)["factor_check"] for f in files[::2])
    return {"adapters": len(rows), "largest_factor_check": worst, "activations": activations(index), "segments": cache.segments(own), "tokens": [index["segments"][s]["tokens"] for s in cache.segments(own)]}, files


def run(p):
    started = float(os.environ.get("E8_JOB_START") or time.time())
    job, m, b = os.environ.get("SLURM_JOB_ID"), p.own["model"], p.own["budget"]
    if completed(p.out, "cache") is not None and completed(p.out, "extract") is not None and measurements_current(p.out):
        print("extract: already finished")
        return
    minutes = budget.granted(p, job)
    key = open_run(p)
    with budget.attempt(p, job, started) as record:
        prepared = need(p.out, "prepare")
        if m["device"] == "cuda" and not torch.cuda.is_available():
            raise SystemExit("No GPU is visible")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        record |= {"minutes": minutes, "gpu": torch.cuda.get_device_name() if m["device"] == "cuda" else "none"}
        try:
            def build(_):
                with np.load(p.out / "probe_tokens.npz") as tokens:
                    return cache.build(p, prepared["base"], dict(tokens), prepared["tokens_sha256"], record)
            index = run_stage(p.out, "cache", build)
            if m["device"] == "cuda":
                torch.cuda.empty_cache()     # the base model is gone before the first adapter is read
                record["vram_gb_after_release"] = round(torch.cuda.memory_allocated() / 1e9, 2)
            if (p.out / "stages" / "extract.json").exists() and not measurements_current(p.out):
                retire(p.out, "extract")     # the cache was built again with other activations
            deadline = started + 60 * minutes - b["stop_margin_seconds"]
            run_stage(p.out, "extract", lambda _: measure_all(p, prepared, index, key, record, deadline))
        finally:
            record |= {"peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2), "output_gb": round(size_gb(p.out), 2),
                       "cpu_seconds": round(time.process_time(), 1),
                       "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if m["device"] == "cuda" and torch.cuda.is_available() else None}
        if record["output_gb"] > b["disk_gb"]:
            raise SystemExit(f"The output uses {record['output_gb']} GB, more than {b['disk_gb']} GB")
