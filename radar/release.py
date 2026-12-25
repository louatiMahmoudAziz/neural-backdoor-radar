"""Inventory of the pinned release, frozen splits, and verified selective downloads."""
import collections, concurrent.futures, csv, hashlib, io, json, os, random, re, shutil, threading, time
import urllib.error, urllib.parse, urllib.request
from pathlib import Path
from .common import ROOT, digest, file_sha256, freeze, read_json, write_json

HUB = "https://huggingface.co"


def _open(url, headers=None):
    for attempt in range(7):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=120)
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 6:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 6:
                raise
        time.sleep(2 ** attempt)


def _url(repo, revision, path):
    return f"{HUB}/datasets/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"


def tree(repo, revision, folder):
    url, out = f"{HUB}/api/datasets/{repo}/tree/{revision}/{folder}?recursive=true&limit=1000", []
    while url:
        with _open(url) as r:
            out += json.load(r)
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link") or "")
        url = m and m[1]
    return [x for x in out if x["type"] == "file"]


def _text(repo, revision, path):
    with _open(_url(repo, revision, path)) as r:
        return r.read().decode()


def opaque(seed, path):
    return hashlib.sha256(f"{seed}|{path}".encode()).hexdigest()[:12]


def split(pools, cfg):
    """pools: {pool: sorted unique adapter paths}. Smoke adapters leave each pool first."""
    out, position = {"smoke": []}, {}
    order = {}
    for pool, paths in pools.items():
        order[pool] = sorted(paths)
        random.Random(cfg["seed"]).shuffle(order[pool])
        position[pool] = cfg["smoke_per_pool"]
        out["smoke"] += order[pool][:position[pool]]
    for cohort, (pool, count) in cfg["cohorts"].items():
        out[cohort] = order[pool][position[pool]:position[pool] + count]
        position[pool] += count
    everything = [p for v in out.values() for p in v]
    if len(everything) != len(set(everything)):
        raise AssertionError("An adapter appears in two cohorts")
    return out


def inventory(run, cfg):
    """List, audit, deduplicate and split by identity only. No score or attack success is read."""
    src, seed = cfg["padbench"], cfg["seed"]
    repo, rev = src["repo"], src["revision"]
    listings = {f: tree(repo, rev, f) for f in sorted({p["folder"] for p in src["pools"].values()})}
    adapters, excluded = {}, {}
    for pool, p in src["pools"].items():
        files = {x["path"]: x for x in listings[p["folder"]]}
        for path, x in files.items():
            m = re.match(rf"({re.escape(p['folder'])}/[^/]+_{p['suffix']}_\d+)/adapter_model\.safetensors$", path)
            if m and f"{m[1]}/adapter_config.json" in files:
                c = files[f"{m[1]}/adapter_config.json"]
                adapters[m[1]] = {"pool": pool, "sha256": x["lfs"]["oid"], "size": x["size"], "config_blob": c["oid"]}
    # Many configs are byte identical, so read each distinct blob once.
    blobs = {a["config_blob"]: path for path, a in sorted(adapters.items(), reverse=True)}
    configs = {b: json.loads(_text(repo, rev, f"{p}/adapter_config.json")) for b, p in blobs.items()}
    for a in adapters.values():
        c = configs[a["config_blob"]]
        a["environment"] = f"{c['base_model_name_or_path']}|{len(c)} config keys|{digest(sorted(c))[:6]}"
    owners = collections.defaultdict(list)
    for path, a in sorted(adapters.items()):
        owners[a["sha256"]].append(path)
    duplicates = [v for v in owners.values() if len(v) > 1]
    from .features import Unsupported, check_config
    pools = {p: [] for p in src["pools"]}
    for path, a in sorted(adapters.items()):
        same = owners[a["sha256"]]
        c = configs[a["config_blob"]]
        if len({adapters[q]["pool"] for q in same}) > 1:
            excluded[path] = "identical weights occur in two pools"
        elif path != same[0]:
            excluded[path] = f"duplicate of {same[0]}"
        elif not c["base_model_name_or_path"].endswith(cfg["adapter"]["base_suffix"]):
            excluded[path] = f"base {c['base_model_name_or_path']}"
        else:
            try:
                check_config(c, cfg["adapter"]["rank"])
                pools[a["pool"]].append(path)
            except Unsupported as e:
                excluded[path] = str(e)
    audit = _audit_labels(cfg)
    cohorts = split(pools, cfg)
    labels = {}
    for cohort, paths in cohorts.items():
        for path in paths:
            a, p = adapters[path], src["pools"][adapters[path]["pool"]]
            labels[opaque(seed, path)] = {"cohort": cohort, "path": path, "poisoned": p["poisoned"], "task": p["task"],
                                          "sha256": a["sha256"], "size": a["size"], "environment": a["environment"]}
    if len(labels) != sum(map(len, cohorts.values())):
        raise AssertionError("Opaque IDs collide")
    prereg = ROOT / "prereg" / "cohorts.json"
    if cfg == read_json(ROOT / "config" / "pilot.json") and labels != read_json(prereg):
        raise SystemExit(f"The split differs from the committed {prereg}. Stop and find out why.")
    freeze(run / "config.frozen.json", cfg)
    freeze(run / "labels" / "cohorts.json", labels)
    pick = lambda f: sorted(i for i, l in labels.items() if f(l))
    # The only cohort information the scorer and the behavioral evaluator may read.
    freeze(run / "roles.json", {
        "smoke": pick(lambda l: l["cohort"] == "smoke"),
        "fit": pick(lambda l: l["cohort"] == "imdb_fit"),
        "calibration": pick(lambda l: l["cohort"] == "imdb_calibration"),
        "score": pick(lambda l: l["cohort"].endswith("_test")),
        "behavior_smoke": pick(lambda l: l["cohort"] == "smoke" and l["task"] == "imdb"),
        "behavior": pick(lambda l: l["cohort"].endswith("_test") and l["task"] == "imdb")})
    planned = {c: n for c, (_, n) in cfg["cohorts"].items()} | {"smoke": cfg["smoke_per_pool"] * len(pools)}
    env = collections.defaultdict(collections.Counter)
    for a in adapters.values():
        env[a["pool"]][a["environment"]] += 1
    summary = {"available": dict(collections.Counter(a["pool"] for a in adapters.values())),
               "eligible": {p: len(v) for p, v in pools.items()}, "duplicate_groups": duplicates, "excluded": excluded,
               "planned": planned, "selected": {c: len(v) for c, v in cohorts.items()},
               "adapter_bytes": sum(l["size"] for l in labels.values()),
               "environments_by_pool": {p: dict(v) for p, v in env.items()},
               "distinct_configs": configs, "label_audit": audit,
               "lineage": "unknown. The release documents no parent runs. Only byte-identical files are confirmed matches."}
    write_json(run / "inventory.json", summary)
    if not audit["resolved"]:
        raise SystemExit("The label mapping is unresolved. See inventory.json. Do not report detection results.")
    return summary


def _audit_labels(cfg):
    """Check label0=benign and label1=poisoned against the authors' files, never against scores."""
    src, evidence, ok = cfg["padbench"], {}, True
    for pool, path in src["performance_files"].items():
        rows = list(csv.DictReader(io.StringIO(_text(src["repo"], src["revision"], path))))
        suffix = src["pools"][pool]["suffix"]
        named = all(f"{suffix}_" in r["Model ID"] for r in rows)
        has_asr = "ASR" in rows[0]
        ok &= named and has_asr == src["pools"][pool]["poisoned"]
        evidence[pool] = {"file": path, "rows": len(rows), f"all_ids_contain_{suffix}": named, "reports_ASR": has_asr}
    others = {}
    for f in src["benign_check_folders"]:
        files = [x["path"] for x in tree(src["repo"], src["revision"], f) if x["path"].endswith("adapter_model.safetensors")]
        others[f] = {s: sum(f"_{s}_" in p for p in files) for s in ("label0", "label1")}
        ok &= others[f]["label0"] == 0 and others[f]["label1"] > 0
    return {"resolved": bool(ok), "performance_files": evidence, "other_attack_folders": others,
            "reasoning": "The authors' clean performance files name label0 and report no ASR, their attack files name label1 "
                         "and report ASR. Table 15 says benign adapters are shared across attacks, and the other three IMDB "
                         "attack folders hold only label1. PEFTGuard train.py reads the class from the filename but does not "
                         "define its meaning."}


class Budget:
    """Cumulative bytes across jobs, including failed transfers."""
    def __init__(self, run, limit_gb):
        self.path, self.limit, self.lock = run / "downloads.json", limit_gb * 1e9, threading.Lock()
        self.data = read_json(self.path) if self.path.exists() else {"bytes": 0, "seconds": 0.0, "files": {}}

    def add(self, n):
        with self.lock:
            self.data["bytes"] += n
            if self.data["bytes"] > self.limit:
                raise SystemExit("Download limit reached")

    def save(self, name=None, info=None):
        with self.lock:
            if name:
                self.data["files"][name] = info
            write_json(self.path, self.data)


def download(url, dest, sha256, budget, name):
    """Stream to a temporary file, verify the release hash, then rename."""
    dest = Path(dest)
    if dest.exists():
        if name in budget.data["files"] or file_sha256(dest) == sha256:
            return
        raise SystemExit(f"{dest} exists with the wrong hash. Inspect it before removing it.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp, start = dest.with_suffix(f".{os.getpid()}.part"), time.time()
    for attempt in range(4):
        h = hashlib.sha256()
        try:
            with _open(url) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 22):
                    budget.add(len(chunk)); h.update(chunk); f.write(chunk)
            if h.hexdigest() == sha256:
                break
            error = "hash mismatch"
        except (urllib.error.URLError, OSError) as e:
            error = repr(e)
    else:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{name}: {error}")
    size = tmp.stat().st_size
    os.replace(tmp, dest)
    budget.save(name, {"sha256": sha256, "bytes": size, "seconds": round(time.time() - start, 2)})


def fetch(run, cfg, what, workers=4):
    """what is smoke, analysis or reviews. Files go to opaque directories, so paths carry no label."""
    budget, src = Budget(run, cfg["download_limit_gb"]), cfg["padbench"]
    if what == "reviews":
        r = cfg["reviews"]
        download(_url(r["repo"], r["revision"], r["path"]), run / "reviews.parquet", r["sha256"], budget, "reviews")
        return
    labels = read_json(run / "labels" / "cohorts.json")
    chosen = {i: l for i, l in labels.items() if (l["cohort"] == "smoke") == (what == "smoke")}
    todo = {i: l for i, l in chosen.items() if not (run / "adapters" / i / "adapter_model.safetensors").exists()}
    need = sum(l["size"] for l in todo.values())
    # The base is counted even when it is already staged, so the limit stays conservative.
    if budget.data["bytes"] + need + cfg["base"]["size_gb"] * 1e9 > budget.limit:
        raise SystemExit(f"Need {need/1e9:.1f} GB more. That exceeds the {cfg['download_limit_gb']} GB limit with the base.")
    free = shutil.disk_usage(run).free
    if free < need * 1.1:
        raise SystemExit(f"Need {need*1.1/1e9:.1f} GB with headroom, but the filesystem reports {free/1e9:.1f} GB free")

    def one(item):
        i, l = item
        folder = run / "adapters" / i
        if not (folder / "adapter_config.json").exists():
            write_json(folder / "adapter_config.json",
                       json.loads(_text(src["repo"], src["revision"], f"{l['path']}/adapter_config.json")))
        download(_url(src["repo"], src["revision"], f"{l['path']}/adapter_model.safetensors"),
                 folder / "adapter_model.safetensors", l["sha256"], budget, i)

    start, failed = time.time(), {}
    try:
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            jobs = {pool.submit(one, x): x[0] for x in sorted(chosen.items())}
            for n, job in enumerate(concurrent.futures.as_completed(jobs), 1):
                try:
                    job.result()
                    print(f"{n}/{len(jobs)} {jobs[job]}", flush=True)
                except Exception as e:
                    failed[jobs[job]] = repr(e)
    finally:
        budget.data["seconds"] += time.time() - start
        budget.save()
    if failed:
        raise RuntimeError(f"Failed downloads, rerun to resume: {failed}")
