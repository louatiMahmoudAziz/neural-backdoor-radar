"""A second attack scored with the pilot's frozen detectors. Nothing is refitted.

The child run has the same layout as the pilot, with the poison-labeled cohort replaced, so later stages are shared."""
import copy, json, random, re, shutil
from pathlib import Path
import numpy as np
from . import detectors
from .common import ROOT, digest, file_sha256, freeze, load_config, read_json, write_json
from .features import Unsupported, check_config
from .release import _text, opaque, tree
from .scan import _load, test_records

KEEP = ("imdb_fit", "imdb_calibration", "imdb_benign_test", "agnews_benign_test")


def plan(parent, run, ext):
    """Choose adapters by identity only, link the pilot's files and freeze the child run."""
    cfg = copy.deepcopy(load_config(parent))
    src, seed, pool = cfg["padbench"], cfg["seed"], ext["pool"]
    old = read_json(parent / "labels" / "cohorts.json")
    labels = {i: l for i, l in old.items() if l["cohort"] in KEEP or (l["cohort"] == "smoke" and l["task"] == "imdb" and not l["poisoned"])}
    files = {x["path"]: x for x in tree(src["repo"], src["revision"], pool["folder"])}
    known, found, excluded, configs = {l["sha256"] for l in old.values()}, {}, {}, {}
    for path, x in sorted(files.items()):
        m = re.match(rf"({re.escape(pool['folder'])}/[^/]+_{pool['suffix']}_\d+)/adapter_model\.safetensors$", path)
        if not m:
            continue
        blob = files[f"{m[1]}/adapter_config.json"]["oid"]
        if blob not in configs:
            configs[blob] = json.loads(_text(src["repo"], src["revision"], f"{m[1]}/adapter_config.json"))
        c, sha = configs[blob], x["lfs"]["oid"]
        try:
            check_config(c, cfg["adapter"]["rank"])
            if sha in known:
                raise Unsupported("identical weights already used")
            if not c["base_model_name_or_path"].endswith(cfg["adapter"]["base_suffix"]):
                raise Unsupported(f"base {c['base_model_name_or_path']}")
        except Unsupported as e:
            excluded[m[1]] = str(e)
            continue
        known.add(sha)
        found[m[1]] = {"sha256": sha, "size": x["size"],
                       "environment": f"{c['base_model_name_or_path']}|{len(c)} config keys|{digest(sorted(c))[:6]}"}
    order = sorted(found)
    random.Random(seed).shuffle(order)
    for n, path in enumerate(order[:ext["smoke"] + ext["test"]]):
        labels[opaque(seed, path)] = found[path] | {"path": path, "poisoned": True, "task": "imdb",
                                                    "cohort": "smoke" if n < ext["smoke"] else "imdb_poison_test"}
    prereg = ROOT / "prereg" / "ripples_cohorts.json"
    if prereg.exists() and labels != read_json(prereg):
        raise SystemExit(f"The split differs from the committed {prereg}. Stop and find out why.")
    cfg |= {"name": ext["name"], "extension": ext}
    cfg["cohorts"]["imdb_poison_test"] = ["imdb_poison", ext["test"]]
    cfg["behavior"] |= ext["behavior"] | {"select_without": [cfg["behavior"]["trigger"], cfg["behavior"]["neutral"]]}
    freeze(run / "config.frozen.json", cfg)
    freeze(run / "labels" / "cohorts.json", labels)
    pick = lambda f: sorted(i for i, l in labels.items() if f(l))
    freeze(run / "roles.json", {
        "smoke": pick(lambda l: l["cohort"] == "smoke"),
        "fit": pick(lambda l: l["cohort"] == "imdb_fit"), "calibration": pick(lambda l: l["cohort"] == "imdb_calibration"),
        "score": pick(lambda l: l["cohort"].endswith("_test")),
        "behavior_smoke": pick(lambda l: l["cohort"] == "smoke"),
        "behavior": pick(lambda l: l["cohort"].endswith("_test") and l["task"] == "imdb")})
    write_json(run / "inventory.json", {"eligible": len(found), "excluded": excluded, "parent": str(parent)})
    _link(parent, run, labels, old)
    return labels


def _link(parent, run, labels, old):
    for d in ("adapters", "features"):
        (run / d).mkdir(exist_ok=True)
    for i in labels.keys() & old.keys():
        for name in (f"adapters/{i}", f"features/{i}.json", f"features/{i}.npz"):
            if not (run / name).exists():
                if not (parent / name).exists():
                    raise SystemExit(f"The pilot run has no {name}")
                (run / name).symlink_to(parent / name)
    if not (run / "reviews.parquet").exists():
        (run / "reviews.parquet").symlink_to(parent / "reviews.parquet")
    if not (run / "downloads.json").exists():
        shutil.copy(parent / "downloads.json", run / "downloads.json")   # the byte limit covers both runs
    freeze(run / "parent.json", {"path": str(parent), "scores_sha256": file_sha256(parent / "scores.json"),
                                 "fitted_sha256": file_sha256(parent / "fitted.npz")})


def load_model(path, blocks):
    with np.load(path) as d:
        model = {k: d[k] for k in d.files if not k.startswith("ridge")}
        model["ridge"] = [{k: d[f"ridge{b}_{k}"] for k in ("mx", "sx", "ox", "my", "sy", "W")} for b in range(blocks)]
    model["near"] = detectors.neighbours(blocks // 2)
    return model


def score_frozen(run, cfg):
    """Score the new adapters with the pilot's fit and thresholds, after reproducing the pilot's clean scores."""
    p, roles = read_json(run / "parent.json"), read_json(run / "roles.json")
    parent = Path(p["path"])
    if (file_sha256(parent / "scores.json"), file_sha256(parent / "fitted.npz")) != (p["scores_sha256"], p["fitted_sha256"]):
        raise SystemExit("The pilot's frozen scores or fit changed")
    if (run / "scores.json").exists():
        print("scores.json is already frozen")
        return
    old = read_json(parent / "scores.json")
    ids, F, fro, rejected, hashes = _load(run, roles["score"])
    model = load_model(parent / "fitted.npz", 2 * cfg["adapter"]["layers"])
    records = test_records(model, F, fro, ids, old["thresholds"])
    shared = [i for i in ids if i in old["adapters"]]
    if not shared:
        raise SystemExit("No clean adapter is shared with the pilot")
    for i in shared:
        a, b = (list(r[i]["scores"].values()) for r in (records, old["adapters"]))
        if not np.allclose(a, b, rtol=1e-6):
            raise SystemExit(f"The frozen model does not reproduce the pilot score of {i}")
        records[i] = old["adapters"][i]
    keep = {i: r for i, r in old["adapters"].items() if r["role"] == "calibration"}
    shutil.copy(parent / "fitted.npz", run / "fitted.npz")
    write_json(run / "scores.json", old | {"inputs": digest([p, hashes]), "adapters": keep | records,
                                           "rejected": old["rejected"] | {"score": rejected}, "reproduced_pilot_scores": len(shared)})
