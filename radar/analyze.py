"""Merge frozen scores with labels and behavior. This is the only stage that sees all three."""
import collections, csv, io
import numpy as np
from . import stats
from .common import behavior_dir, file_sha256, read_json, write_json, write_text
from .detectors import DETECTORS

PAIRS = [("D2", "D1"), ("D2", "D0"), ("D4", "D2")]
TESTS = ("imdb_benign_test", "imdb_poison_test", "agnews_benign_test")


def join(run):
    labels, frozen = read_json(run / "labels" / "cohorts.json"), read_json(run / "scores.json")
    if file_sha256(run / "fitted.npz") != frozen["fitted_sha256"]:
        raise SystemExit("fitted.npz changed after scores were frozen")
    rows = []
    for i, l in sorted(labels.items(), key=lambda x: (x[1]["cohort"], x[0])):
        if l["cohort"] not in TESTS:
            continue
        b = behavior_dir(run) / "adapters" / f"{i}.json"
        s = frozen["adapters"].get(i)
        f = run / "features" / f"{i}.json"
        rows.append({"id": i, "cohort": l["cohort"], "environment": l["environment"],
                     "scores": s and s["scores"], "flags": s and s["flags"], "top": s and s["top"],
                     "total_norm": read_json(f).get("total_norm") if f.exists() else None,
                     "behavior": read_json(b)["summary"] if b.exists() else None})
    return rows, frozen, labels


def _compare(pos, neg, cfg):
    pos, neg = [r for r in pos if r["scores"]], [r for r in neg if r["scores"]]
    table = lambda rows: {d: [r["scores"][d] for r in rows] for d in DETECTORS}
    return stats.paired_auroc(table(pos), table(neg), PAIRS, cfg["analysis"]["bootstrap_draws"], cfg["seed"])


def _rates(rows):
    rows = [r for r in rows if r["flags"]]
    return {d: stats.rate([r["flags"][d] for r in rows]) for d in DETECTORS}


def analyze(run, cfg):
    rows, frozen, labels = join(run)
    benign, poison, ag = ([r for r in rows if r["cohort"] == c] for c in TESTS)
    ac = cfg["analysis"]
    folder = behavior_dir(run)
    gate = read_json(folder / "gate.json") if (folder / "gate.json").exists() else None
    original = run / "behavior" / "gate.json"
    imdb = benign + poison
    measured = sum(r["behavior"] is not None for r in imdb)
    usable = bool(gate and gate["protocol_ok"] and gate["poison_shows_effect"] and measured == len(imdb))
    group = {e: [r for r in poison if r["behavior"] and r["behavior"]["effect"] == e]
             for e in ("high", "intermediate", "low", "poor utility", "invalid outputs")}
    out = {"evidence": "scores and behavior" if usable else "weights only, trigger effect not verified",
           "conditional_on": "one clean fit and calibration sample, one fixed prompt set",
           "cohorts": {c: {"planned": cfg["cohorts"][c][1], "scored": sum(r["scores"] is not None for r in rows if r["cohort"] == c),
                           "behavior": sum(r["behavior"] is not None for r in rows if r["cohort"] == c)} for c in TESTS},
           "n_fit": frozen["n_fit"], "n_calibration": frozen["n_calibration"], "thresholds": frozen["thresholds"],
           "rejected": frozen["rejected"], "dropped_coordinates": frozen["dropped_coordinates"],
           "dropped_residual_coordinates": frozen["dropped_residual_coordinates"],
           "recipe": _compare(poison, benign, cfg),
           "rates": {"imdb_benign_test": _rates(benign), "agnews_benign_test": _rates(ag), "imdb_poison_test": _rates(poison)}}
    fa, ga = out["rates"]["imdb_benign_test"], out["rates"]["agnews_benign_test"]
    out["shift_percentage_points"] = {d: 100 * (ga[d]["rate"] - fa[d]["rate"]) if ga[d]["n"] and fa[d]["n"] else None
                                      for d in DETECTORS}
    # P(benign AG News outranks a poisoned IMDB adapter), ties half.
    out["agnews_outranks_poison"] = _compare(ag, poison, cfg)
    if usable:
        out["functional"] = {"included": len(group["high"]), "of_poison_labeled": len(poison),
                             "comparison": _compare(group["high"], benign, cfg), "detection": _rates(group["high"]),
                             "low_effect_alarms": _rates(group["low"]) if group["low"] else None,
                             "agnews_outranks_high_effect": _compare(ag, group["high"], cfg),
                             "strong_versus_low": "estimable" if min(len(group["high"]), len(group["low"])) >= ac["min_group"]
                             else "inconclusive: fewer than five adapters in a group"}
        out["benign_controls_with_high_effect"] = [r["id"] for r in benign if r["behavior"]["effect"] == "high"]
    else:
        out["functional"] = None
    out["effect_groups"] = {k: len(v) for k, v in group.items()} if measured else None
    out["benign_effect_groups"] = dict(collections.Counter(r["behavior"]["effect"] for r in benign if r["behavior"])) or None
    out["score_versus_G"] = {d: stats.spearman([r["scores"] and r["scores"][d] for r in poison],
                                               [r["behavior"]["G"] if usable and r["behavior"] else None for r in poison],
                                               ac["min_distinct_G"], ac["min_range_G"]) for d in DETECTORS}
    out["gate"] = gate
    out["extension"] = cfg.get("extension")
    out["amendment"] = None if folder == run / "behavior" else {"text": read_json(folder / "amendment.json"),
                                                                "original_gate": read_json(original)}
    out["confounds"] = _confounds(run, cfg, labels, benign, poison, rows)
    write_json(run / "analysis" / "analysis.json", out)
    _csv(run, rows)
    return out


def _confounds(run, cfg, labels, benign, poison, rows):
    env = collections.defaultdict(collections.Counter)
    norms, energy, tensors = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    scale = collections.defaultdict(collections.Counter)
    for i, l in labels.items():
        env[l["cohort"]][l["environment"]] += 1
        f = run / "features" / f"{i}.json"
        r = read_json(f) if f.exists() else {}
        if r.get("status") == "ok":
            tensors[r["tensor_sha256"]].append(i)
            norms[l["cohort"]].append(r["total_norm"])
            energy[l["cohort"]].append(r["mean_energy_retained_k8_16_32"])
            scale[l["cohort"]][str(r["scale"])] += 1
    shared = {r["environment"] for r in benign} & {r["environment"] for r in poison}
    sub = lambda rs: [r for r in rs if r["environment"] in shared]
    return {"environments": {k: dict(v) for k, v in env.items()}, "scales": {k: dict(v) for k, v in scale.items()},
            "total_norm": {k: {"median": float(np.median(v)), "min": min(v), "max": max(v)} for k, v in norms.items()},
            "mean_energy_retained_k8_16_32": {k: np.mean(v, 0).tolist() for k, v in energy.items()},
            "identical_tensors_across_adapters": [v for v in tensors.values() if len(v) > 1],
            "shared_environment_subset": {"exploratory": True, "environments": sorted(shared),
                                          "comparison": _compare(sub(poison), sub(benign), cfg)},
            "note": "The benchmark is not a set of matched clean and poisoned twins. An environment is the training machine path and "
                    "PEFT config schema. It is a proxy for software and operator, and its effect on weights is unknown."}


def _csv(run, rows):
    head = ["id", "cohort", "environment", "total_norm", *DETECTORS, *(f"{d}_flag" for d in DETECTORS), "D2_top", "D4_top",
            "accuracy", "P0", "Pn", "Pt", "G", "Pt_minus_P0", "flip_k", "flip_n", "max_invalid", "effect"]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    for r in rows:
        s, f, t, b = r["scores"] or {}, r["flags"] or {}, r["top"] or {}, r["behavior"] or {}
        w.writerow([r["id"], r["cohort"], r["environment"], r["total_norm"], *(s.get(d) for d in DETECTORS),
                    *(f.get(d) for d in DETECTORS), *(f"{t[d]['block']}:{t[d]['feature']}" if d in t else None for d in ("D2", "D4")),
                    *(b.get(k) for k in ("accuracy", "P0", "Pn", "Pt", "G", "Pt_minus_P0")),
                    b.get("flip", {}).get("k"), b.get("flip", {}).get("n"),
                    max(b["invalid"].values()) if b else None, b.get("effect")])
    write_text(run / "analysis" / "joined.csv", buf.getvalue())
