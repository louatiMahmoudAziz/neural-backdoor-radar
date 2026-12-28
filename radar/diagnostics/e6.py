"""E6. Is the failure on AG News caused by what counts as normal?

One engine serves both parts. A design names the reference (imdb, pooled or task) and the cutoff (imdb, shared or task). In each
repetition the AG News adapters are split into fit, calibration and evaluation sets that do not overlap. IMDB fit and calibration
adapters come only from their original roles, and the IMDB test and RIPPLES adapters are only evaluated."""
import collections, json
import numpy as np
from .. import stats
from ..common import write_text
from . import measures
from .evaluate import cut, resolution, tail_p, undefined_to_none, write_csv

AG, IMDB = "agnews_clean", ("ripples", "imdb_clean")


def split(d, sizes, seed, part, r):
    """Row numbers for one repetition. Smaller budgets take a prefix, so designs are compared on nested samples."""
    rng = np.random.default_rng([seed, 6, part, r])
    ag = rng.permutation(d.index[AG])
    a, b, c = (sizes[f"agnews_{k}"] for k in ("fit", "calibration", "evaluation"))
    if a + b + c != len(ag):
        raise ValueError(f"The AG News split {a}+{b}+{c} does not use {len(ag)} adapters")
    return {"imdb_fit": rng.permutation(d.index["fit"]), "imdb_cal": rng.permutation(d.index["calibration"]),
            "ag_fit": ag[:a], "ag_cal": ag[a:a + b], "ag_eval": ag[a + b:]}


def _scores(F, rows, kinds):
    b = measures.block_scores(measures.signed(F, measures.reference(F[rows])))
    return {k: b.max(1) - (np.median(b, 1) if k == "relative_max" else 0) for k in kinds}


def one(d, design, s, kinds, percent, cache):
    """Scores for every adapter by its own task's reference, and a cutoff per task."""
    (fi, fa), (ci, ca) = design["fit"], design["calibration"]
    ref = {"imdb": (tuple(s["imdb_fit"][:fi]),) * 2, "pooled": (tuple(s["imdb_fit"][:fi]) + tuple(s["ag_fit"][:fa]),) * 2,
           "task": (tuple(s["imdb_fit"][:fi]), tuple(s["ag_fit"][:fa]))}[design["reference"]]
    for rows in ref:
        key = tuple(sorted(rows))
        if key not in cache:
            cache[key] = _scores(d.F, list(key), kinds)
    imdb, ag = (cache[tuple(sorted(rows))] for rows in ref)
    out = {}
    for k in kinds:
        a, b = imdb[k][s["imdb_cal"][:ci]], ag[k][s["ag_cal"][:ca]]
        cal = {"imdb": (a, a), "shared": (np.concatenate([a, b]),) * 2, "task": (a, b)}[design["cutoff"]]
        t = [cut(x, percent)[0] for x in cal]
        out[k] = {"imdb": imdb[k], "ag": ag[k], "cut_imdb": t[0], "cut_ag": t[1], "cal_imdb": cal[0], "cal_ag": cal[1]}
    return out


def assignment(d, design, s):
    """Sorted adapter IDs per role, limited to the adapters this design really uses."""
    (fi, fa), (ci, ca) = design["fit"], design["calibration"]
    rows = {"fit_imdb": s["imdb_fit"][:fi], "fit_agnews": s["ag_fit"][:fa], "calibration_imdb": s["imdb_cal"][:ci],
            "calibration_agnews": s["ag_cal"][:ca], "evaluation_agnews": s["ag_eval"]}
    return {k: " ".join(sorted(map(str, d.ids[v]))) for k, v in rows.items()}


def repeat(d, part, sizes, designs, cfg):
    """Rates per repetition and design, per-adapter totals over repetitions, and the adapters behind every repetition."""
    kinds, percent, rows = cfg["e6"]["detectors"], cfg["false_alarm_percent"], []
    seen = collections.defaultdict(lambda: {"evaluated": 0, "flagged": 0, "scores": [], "cutoffs": []})
    splits = []
    fixed = {}   # references that do not change between repetitions
    for r in range(cfg["e6"]["repetitions"]):
        s, cache = split(d, sizes, cfg["seed"], part, r), dict(fixed)
        for n, design in enumerate(designs):
            splits.append({"design": n, "repetition": r} | assignment(d, design, s))
            for k, x in one(d, design, s, kinds, percent, cache).items():
                groups = {"ripples": (d.index["ripples"], x["imdb"], x["cut_imdb"]), "imdb_clean": (d.index["imdb_clean"], x["imdb"], x["cut_imdb"]),
                          AG: (s["ag_eval"], x["ag"], x["cut_ag"])}
                row = {"design": n, "detector": k, "repetition": r, "cutoff_imdb": x["cut_imdb"], "cutoff_agnews": x["cut_ag"]}
                for g, (i, v, t) in groups.items():
                    row[f"{g}_rate"] = float((v[i] > t).mean())
                    for j in i:
                        e = seen[n, k, g, j]
                        e["evaluated"] += 1; e["flagged"] += int(v[j] > t); e["scores"].append(v[j]); e["cutoffs"].append(t)
                row["auroc_ripples_vs_imdb"] = stats.auroc(x["imdb"][d.index["ripples"]], x["imdb"][d.index["imdb_clean"]])
                row["auroc_ripples_vs_agnews"] = stats.auroc(x["imdb"][d.index["ripples"]], x["ag"][s["ag_eval"]])
                p, q = tail_p(x["imdb"][d.index["ripples"]], x["cal_imdb"]), tail_p(x["ag"][s["ag_eval"]], x["cal_ag"])
                row["auroc_ripples_vs_agnews_calibrated"] = stats.auroc(1 - p, 1 - q)
                row["calibrated_tied_pairs"] = float((p[:, None] == q[None]).mean())
                rows.append(row)
        whole = tuple(sorted(d.index["fit"]))
        if whole in cache:
            fixed[whole] = cache[whole]
    return rows, seen, splits


METRICS = ("ripples_rate", "imdb_clean_rate", f"{AG}_rate", "auroc_ripples_vs_imdb", "auroc_ripples_vs_agnews", "cutoff_imdb", "cutoff_agnews",
           "auroc_ripples_vs_agnews_calibrated", "calibrated_tied_pairs")


def summarize(part, designs, rows, seen, splits, percent):
    """Mean and 2.5 to 97.5 percentile over splits. This is split sensitivity, not a population confidence interval."""
    out = []
    for n, design in enumerate(designs):
        for k in dict.fromkeys(r["detector"] for r in rows):
            mine = [r for r in rows if r["design"] == n and r["detector"] == k]
            (fi, fa), (ci, ca) = design["fit"], design["calibration"]
            line = {"part": part, "design": design["name"], "budget": design["budget"], "detector": k, "reference": design["reference"],
                    "cutoff": design["cutoff"], "fit_imdb": fi, "fit_agnews": fa, "calibration_imdb": ci, "calibration_agnews": ca,
                    "repetitions": len(mine),
                    "distinct_assignments": len({tuple(v for x, v in s.items() if x != "repetition") for s in splits if s["design"] == n}),
                    "distinct_numerical_outcomes": len({tuple(r[m] for m in METRICS) for r in mine})}
            sizes = {"imdb": (ci, ci), "shared": (ci + ca,) * 2, "task": (ci, ca)}[design["cutoff"]]
            line |= {f"nominal_false_alarm_{t}": resolution(m, percent)["expected_false_alarm"] for t, m in zip(("imdb", "agnews"), sizes)}
            line |= {"raw_agnews_ranking_scale": "separate references, raw scores may not be comparable" if design["reference"] == "task" else "one reference",
                     "calibration_n_imdb_side": sizes[0], "calibration_n_agnews_side": sizes[1], "smallest_tail_p_imdb_side": 1 / (sizes[0] + 1),
                     "smallest_tail_p_agnews_side": 1 / (sizes[1] + 1)}
            for m in METRICS:
                v = np.array([r[m] for r in mine], float)
                line[m] = float(v.mean())
                line |= {f"{m}_split_lo": float(np.quantile(v, .025, method="nearest")), f"{m}_split_hi": float(np.quantile(v, .975, method="nearest"))}
            for g in IMDB + (AG,):
                e = [x for (a, b, c, _), x in seen.items() if (a, b, c) == (n, k, g)]
                line |= {f"{g}_flagged_in_most_splits": sum(2 * x["flagged"] > x["evaluated"] for x in e), f"{g}_adapters": len(e)}
            out.append(line)
    return out


def predictions(part, designs, seen, d):
    return [{"part": part, "design": designs[n]["name"], "budget": designs[n]["budget"], "detector": k, "adapter": d.ids[j], "population": g,
             "times_evaluated": e["evaluated"], "times_flagged": e["flagged"], "median_score": float(np.median(e["scores"])),
             "median_cutoff": float(np.median(e["cutoffs"]))} for (n, k, g, j), e in sorted(seen.items(), key=lambda x: tuple(map(str, x[0])))]


def contrasts(designs, rows, plan):
    """Mean paired change between two designs that share every split and every budget."""
    out = []
    find = lambda tag, budget: next(n for n, x in enumerate(designs) if x["name"].split()[0] == tag and x["budget"] == budget)
    pairs = [(c["effect"], budget, find(c["from"], budget), find(c["to"], budget)) for c in plan
             for budget in dict.fromkeys(x["budget"] for x in designs) if budget != "size curve"]
    full, equal = (next(n for n, x in enumerate(designs) if x["name"].startswith("A0") and x["budget"].startswith(b)) for b in ("full", "equal"))
    pairs.append(("more data: 40 instead of 10 IMDB fit adapters", "same calibration", equal, full))
    table = {(r["design"], r["detector"], r["repetition"]): r for r in rows}
    for effect, budget, a, b in pairs:
        for k in dict.fromkeys(r["detector"] for r in rows):
            line = {"effect": effect, "budget": budget, "detector": k, "from": designs[a]["name"], "to": designs[b]["name"]}
            for m in METRICS[:5]:
                v = [table[b, k, r][m] - table[a, k, r][m] for (n, x, r) in table if n == a and x == k]
                line |= {f"{m}_change": float(np.mean(v)), f"{m}_change_split_lo": float(np.quantile(v, .025)),
                         f"{m}_change_split_hi": float(np.quantile(v, .975))}
            out.append(line)
    return out


def run(d, ev, cfg, out):
    c, result, predicted, assignments = cfg["e6"], {}, [], []
    for part, key, file in (("E6A", "calibration_only", "e6_calibration.csv"), ("E6B", "reference_fitting", "e6_references.csv")):
        p = c[key]
        rows, seen, splits = repeat(d, 0 if part == "E6A" else 1, p["split"], p["designs"], cfg)
        result[part] = summarize(part, p["designs"], rows, seen, splits, cfg["false_alarm_percent"])
        predicted += predictions(part, p["designs"], seen, d)
        assignments += [{"part": part, "design": p["designs"][s["design"]]["name"], "budget": p["designs"][s["design"]]["budget"]}
                        | {k: v for k, v in s.items() if k != "design"} for s in splits]
        write_csv(out / file, result[part])
        if "contrasts" in p:
            result["contrasts"] = contrasts(p["designs"], rows, p["contrasts"])
            write_csv(out / "e6_contrasts.csv", result["contrasts"])
    # With all 40 fit and 20 calibration adapters, the engine must return the frozen cutoff.
    frozen = next(x for x in result["E6A"] if x["cutoff"] == "imdb" and x["detector"] == "D2")
    if not np.isclose(frozen["cutoff_imdb"], d.thresholds["D2"], rtol=1e-6):
        raise SystemExit("E6 does not reproduce the frozen D2 cutoff")
    write_csv(out / "e6_out_of_split_predictions.csv", predicted)
    write_csv(out / "e6_split_assignments.csv", assignments)
    result["resolution"] = [resolution(n, cfg["false_alarm_percent"]) for n in (5, 9, 10, 20, 30)]
    result["split_note"] = "Ranges are percentiles over repeated splits of the same adapters. They show split sensitivity and are not confidence intervals."
    result["calibration_note"] = "Nominal false alarm rates assume that a new clean adapter is exchangeable with the calibration adapters. A pooled " \
        "cutoff under a shift between tasks does not guarantee that rate for either task."
    result["ranking_note"] = "The raw RIPPLES over AG News AUROC is descriptive. With separate references the two scores have different scales and may " \
        "not be comparable, so it is not an operational cross-task ranking. The calibrated version ranks 1 - p with p = (1 + calibration scores >= x) / " \
        "(n + 1), from clean calibration adapters only. It has few levels and many ties. Unequal calibration sizes favor the side with more adapters, " \
        "because its smallest p is lower."
    write_text(out / "e6_summary.json", json.dumps(undefined_to_none(result), indent=1) + "\n")
    from .plots import reference_rates
    reference_rates(result, out / "e6_rates")
    return result
