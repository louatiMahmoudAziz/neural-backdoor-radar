"""Every file that E8 relies on is checked against a hash recorded earlier. There is no override."""
import collections, concurrent.futures, csv
import numpy as np
from ..common import ROOT, digest, file_sha256, read_json
from ..diagnostics import data
from ..diagnostics.evaluate import undefined_to_none
from ..e7b import source
from ..e7b.reproduce import differences
from .flow import E7B_NEEDED, E7B_STAGES

USED = ("fit", "calibration", "imdb_clean", "ripples", "agnews_clean")
BASE_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer_config.json", "tokenizer.json", "tokenizer.model",
              "special_tokens_map.json", "added_tokens.json")


def verify_e7b(p, v1, hashes, audit):
    """The finished E7b run. Returns its full-precision results."""
    e = p.e7b
    m, key, old = (read_json(e / f) for f in ("run_manifest.json", "run_key.json", "integrity_audit.json"))
    required = [c for c in old["checks"] if c["required"]]
    audit.add("E7b: its integrity audit passed", old["passed"] and not old["failed"] and required and all(c["ok"] for c in required), {"required checks passed": len(required)})
    audit.add("E7b: every stage completed and the earlier runs stayed unchanged", m["earlier_runs_unchanged"] is True and
              m["status"] == {s: "completed" for s in E7B_STAGES}, m["status"])
    changed = [f for f, h in m["outputs"].items() if not (e / f).is_file() or file_sha256(e / f) != h]
    audit.add("E7b: every recorded output is present and unchanged", set(E7B_NEEDED) - {"run_manifest.json"} <= set(m["outputs"]) and not changed,
              {"files": len(m["outputs"]), "changed": changed})
    files = {f: file_sha256(p.diagnostics / f) for f in source.NEEDED}
    audit.add("E7b: it used the original files and the v1 run present now", m["inputs"] == hashes and m["diagnostics_files"] == files and m["diagnostics_config"] == v1["config"])
    now = source.code_hashes(source.CODE + ("radar/e7b/*.py",))
    audit.add("E7b: its code is the code in this checkout", m["code"] == now, sorted(f for f in m["code"].keys() | now.keys() if m["code"].get(f) != now.get(f)))
    audit.add("E7b: it used the committed config", m["config"] == read_json(ROOT / p.own["e7b_config"]))
    audit.add("E7b: its run key matches its manifest", key == {"config": m["config"], "inputs": digest(m["inputs"]), "diagnostics": digest(m["diagnostics_files"]), "code": digest(m["code"])})
    return read_json(e / "e7b_summary.json")


def labels(p):
    return read_json(p.pilot / "labels" / "cohorts.json") | read_json(p.ripples / "labels" / "cohorts.json")


def adapter_ids(p):
    """The adapters of the experiment in opaque order: all fit, calibration and test adapters without the InsertSent cohort."""
    out = set()
    for run, poison in ((p.pilot, False), (p.ripples, True)):
        l, r = read_json(run / "labels" / "cohorts.json"), read_json(run / "roles.json")
        out |= {i for i in r["fit"] + r["calibration"] + r["score"] if poison or not l[i]["poisoned"]}
    return sorted(out)


def folder(p, i):
    """The one real directory of an adapter. Clean adapters are linked into the RIPPLES run and are read once."""
    own = p.pilot / "adapters" / i
    return (own if own.exists() else p.ripples / "adapters" / i).resolve()


def file_hash(path):
    """The only place where E8 hashes weights, base files and reviews."""
    return file_sha256(path)


def pinned(p):
    return read_json(p.pilot / "config.frozen.json")


def base_missing(p):
    """Cheap checks for the preflight: presence and the pinned sizes."""
    want = pinned(p)["base"]["file_sizes"]
    gone = [f"missing or wrong size: {p.base / f}" for f, n in want.items() if not (p.base / f).is_file() or (p.base / f).stat().st_size != n]
    gone += [f"missing: {p.base / f}" for f in ("config.json", "model.safetensors.index.json") if not (p.base / f).is_file()]
    if not any((run / "base_identity.json").is_file() for run in (p.pilot, p.ripples)):
        gone.append("missing: base_identity.json in both runs, so the base has no recorded identity")
    return gone


def check_base(p, audit):
    """Hash the base files, compare with the hashes recorded by the behavior jobs and check the parts that were not recorded."""
    from safetensors import safe_open
    cfg, m = pinned(p)["base"], p.own["model"]
    names = [f for f in BASE_FILES if (p.base / f).is_file()] + sorted(f for f in cfg["file_sizes"] if f.endswith(".safetensors"))
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        got = dict(zip(names, pool.map(lambda f: file_hash(p.base / f), names)))
    records = {run.name: read_json(f) for run in (p.pilot, p.ripples) if (f := run / "base_identity.json").is_file()}
    essential = {"config.json", *cfg["file_sizes"]}
    wrong = {r: sorted(f for f, h in x["sha256"].items() if got.get(f) != h) + sorted(essential - x["sha256"].keys()) for r, x in records.items()}
    audit.add("base: weights, config and tokenizer have the hashes recorded by the behavior jobs", records and not any(wrong.values()) and
              all(x["repo"] == cfg["repo"] for x in records.values()) and all((p.base / f).stat().st_size == n for f, n in cfg["file_sizes"].items()),
              {"records": sorted(records), "different or missing": wrong})
    if audit.failed:
        return got
    recorded = set().union(*(x["sha256"] for x in records.values())) if records else set()
    audit.add("base: every file used has an earlier recorded hash", set(got) <= recorded, sorted(set(got) - recorded), required=False)
    c = read_json(p.base / "config.json")
    audit.add("base: the architecture is the pinned one and needs no shipped code", (c["model_type"], c["num_hidden_layers"], c["hidden_size"]) ==
              ("llama", m["layers"], m["hidden"]) and "auto_map" not in c, {k: c.get(k) for k in ("model_type", "num_hidden_layers", "hidden_size", "dtype", "torch_dtype")})
    index, held = read_json(p.base / "model.safetensors.index.json")["weight_map"], {}
    for f in sorted(set(cfg["file_sizes"]) - {"tokenizer.model"}):
        with safe_open(p.base / f, framework="pt") as s:
            held |= {k: f for k in s.keys()}
    audit.add("base: the weight index lists exactly the tensors of the verified files", index == held, {"tensors": len(held)})
    return got


def check_adapters(p, audit):
    """File hash, tensor hash, config, scale and norm of every adapter. Returns what the extraction needs, without any label."""
    from safetensors.torch import load_file
    from ..features import Unsupported, parse_adapter, tensor_digest
    m, known, ids = p.own["model"], labels(p), adapter_ids(p)
    configs = [digest(c) for c in recorded_configs()]

    def one(i):
        where, bad = folder(p, i), []
        weights, config = where / "adapter_model.safetensors", where / "adapter_config.json"
        c, h = read_json(config), file_hash(weights)
        about = {"path": str(where), "file_sha256": h, "config_sha256": file_hash(config), "bytes": weights.stat().st_size}
        if h != known[i]["sha256"]:
            return i, ["file hash"], 0.0, False, about      # an unknown file is not opened
        run = p.pilot if (p.pilot / "features" / f"{i}.json").exists() else p.ripples
        record = read_json(run / "features" / f"{i}.json")
        listed = digest(c) in configs
        if not (listed or known[i]["poisoned"]) or f"{c['base_model_name_or_path']}|{len(c)} config keys|{digest(sorted(c))[:6]}" != known[i]["environment"]:
            bad.append("config")
        tensors = load_file(weights)
        t = tensor_digest(tensors)
        if t != record["tensor_sha256"]:
            bad.append("tensor hash")
        try:
            blocks = parse_adapter(c, tensors, m["layers"], m["hidden"], m["rank"])
        except Unsupported:
            return i, bad + ["protocol"], 0.0, listed, about
        if sorted({b[2] for b in blocks.values()}) != record["scale"]:
            bad.append("scale")
        with np.load(run / "features" / f"{i}.npz") as f:
            fro = f["fro"]
        e = np.array([s * s * float(((B.double().T @ B.double()) * (A.double() @ A.double().T)).sum()) for A, B, s in blocks.values()])
        gap = float(np.abs(np.sqrt(np.maximum(e, 0)) - fro).max() / fro.max())
        if not gap <= p.own["tolerance"]["frobenius"]:
            bad.append("Frobenius norm")
        return i, bad, gap, listed, about | {"tensor_sha256": t}

    with concurrent.futures.ThreadPoolExecutor(p.own["loader_threads"]) as pool:
        rows = list(pool.map(one, ids))
    problems = collections.defaultdict(list)
    for i, bad, *_ in rows:
        for b in bad:
            problems[b].append(i)
    out = {r[0]: r[-1] for r in rows}
    audit.add("adapters: every file, tensor set, config, scale and block norm agrees with the earlier records", not problems,
              {"adapters": len(rows), "problems": dict(problems), "largest relative norm difference": max(r[2] for r in rows)})
    audit.add("adapters: every adapter is one directory and one file content", len({r["path"] for r in out.values()}) == len({r["file_sha256"] for r in out.values()}) == len(ids))
    audit.add("adapters: every config file has an earlier recorded identity", False,
              {"why": "The download stage stored parsed configs again, so no earlier file hash exists. Clean configs must equal a config in prereg/inventory.json. "
                      "Every config must match its recorded environment, its recorded scale and the frozen LoRA protocol. E8 records the file hashes.",
               "RIPPLES configs that equal no recorded config": [r[0] for r in rows if not r[3]]}, required=False)
    return out


def recorded_configs():
    return read_json(ROOT / "prereg" / "inventory.json")["distinct_configs"].values()


def subset(d):
    """The 114 adapters of E8. Row order inside every population stays the same, so the folds stay the same."""
    import copy
    keep = np.flatnonzero(np.isin(d.population, USED))
    out = copy.copy(d)
    for k in ("ids", "population", "env", "F", "fro", "G", "z", "b"):
        setattr(out, k, getattr(d, k)[keep])
    out.index = {g: np.flatnonzero(out.population == g) for g in USED}
    out.original = {k: v[keep] for k, v in d.original.items()}
    out.flags = {k: v[keep] for k, v in d.flags.items()}
    return out


def compare_f(p, own_rows, raw, strict, saved):
    """The new F results against the stored E7b results: scores of every fold model, votes, rates, rankings and holdouts."""
    tol = {"relative": p.own["tolerance"]["reproduction"], "absolute": p.own["tolerance"]["reproduction"]}
    name, v, checks = "signed, ordered (F)", saved["variants"], []
    pick = lambda rows, want, keys: {" | ".join(str(r[k]) for k in keys): {k: x for k, x in r.items() if k != "input"} for r in undefined_to_none(rows) if r["input"] == want}
    for kind, mine, stored, keys in (("ranking", own_rows["ranking"], v["ranking"], ("analysis",)), ("operating points", own_rows["operating_points"], v["operating_points"], ("analysis", "boundary")),
                                     ("strict holdouts", strict, v["strict_holdout"], ("held_out", "boundary"))):
        new, old = pick(mine, "F", keys), pick(stored, name, keys)
        bad, gap = differences(new, old, tol)
        checks.append((kind, bad if new.keys() == old.keys() and new else ["different rows"], gap))
    with np.load(p.e7b / "variants_fold_scores.npz") as f:
        same = np.array_equal(f["folds"], raw["folds"])
        gap = max(float(np.abs(f[f"{name}|{k}"] - raw[f"F|{k}"]).max()) for k in ("held", "agnews_clean", "calibration"))
    checks.append(("scores of every fold model", [] if same and gap <= tol["absolute"] else ["different"], gap))
    with open(p.e7b / "variants_votes.csv", newline="") as f:
        votes = {(r["analysis"], r["boundary"], r["adapter"]): (int(r["votes"]), int(r["models"])) for r in csv.DictReader(f) if r["input"] == name}
    mine = {(r["analysis"], r["boundary"], str(r["adapter"])): (r["votes"], r["models"]) for r in own_rows["votes"] if r["input"] == "F"}
    checks.append(("integer votes", [] if mine == votes else ["different"], 0.0))
    return [{"check": n, "agrees": not bad, "largest_absolute_difference": gap, "first_differences": [str(b) for b in bad[:3]]} for n, bad, gap in checks]
