"""Section 1. Run the reviewed E4, E5 and E7 code again and compare with the stored full-precision results."""
import collections, csv
import numpy as np
from ..diagnostics import e7, measures
from ..diagnostics.evaluate import undefined_to_none, write_csv


def adapter_scores(d, cfg, names):
    """The clean-only scores of E4 and E5, one value per adapter."""
    s = measures.structure(d.b, cfg["e5"], np.full(d.b.shape[1], np.inf)) | measures.feature_scores(d.z, d.features)
    return {n: s[n] for n in names}


def differences(new, old, tol, where=""):
    """(path, new, old) for every value that differs, and the largest numeric difference. Only keys of new are compared."""
    if isinstance(new, dict):
        parts = [differences(v, old.get(k, "absent") if isinstance(old, dict) else "absent", tol, f"{where}/{k}") for k, v in new.items()]
    elif isinstance(new, list):
        if not isinstance(old, list) or len(old) != len(new):
            return [(where, "length", "length")], 0.0
        parts = [differences(a, b, tol, f"{where}/{n}") for n, (a, b) in enumerate(zip(new, old))]
    else:
        number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
        if number(new) and number(old):
            gap = abs(new - old)
            return ([] if gap <= tol["absolute"] + tol["relative"] * abs(old) else [(where, new, old)]), gap
        return ([] if new == old and type(new) is type(old) else [(where, new, old)]), 0.0
    return [x for p in parts for x in p[0]], max((p[1] for p in parts), default=0.0)


def accumulated(count, models):
    """The share the v1 code gets for AG News: 1 / models added count times in floating point."""
    total = 0.0
    for _ in range(count):
        total += 1 / models
    return total


def votes(stored):
    """Integer votes behind every stored v1 share, for all six v1 classifiers."""
    rows = []
    for r in stored:
        n, share = int(r["times_held_out"]), float(r["share_called_backdoor"])
        c = round(share * n)
        original = accumulated(c, n) > .5 if r["population"] == e7.AG else c / n > .5
        rows.append({"representation": r["representation"], "adapter": r["adapter"], "population": r["population"], "environment": r["environment"],
                     "votes": c, "models": n, "integer": abs(share * n - c) < 1e-5, "strict_majority": 2 * c > n, "exact_tie": 2 * c == n,
                     "counted_as_majority_by_v1": original, "v1_differs_from_exact_count": original != (2 * c > n)})
    return rows


def run(d, ev, cfg, v1, diag, own, out):
    """v1 is diagnostics_summary.json. Any difference beyond the tolerance stops E7b."""
    names, tol, checks = list(own["baseline"].values()), own["tolerance"], []
    X = {k: v for k, v in e7.representations(d, cfg).items() if k in names}

    def check(name, new, old):
        new = undefined_to_none(new)
        bad, gap = differences(new, old, tol)
        checks.append({"check": name, "rows": len(new), "largest_absolute_difference": gap, "agrees": not bad, "first_differences": "; ".join(map(str, bad[:3]))})

    rows, predicted = e7.primary(d, X, cfg)
    pick = lambda old, *keys: {tuple(r.get(k) for k in keys): r for r in old}
    old = pick(v1["e7"]["supervised"], "representation", "alpha")
    check("E7, E and F, all penalties", rows, [old.get((r["representation"], r["alpha"])) for r in rows])
    old = pick(v1["e7"]["environment_control"], "analysis", "held_out", "representation")
    control = e7.environment_control(d, X, cfg) + [r for r in e7.environment_holdouts(d, cfg)[0] if r.get("representation") in names]
    check("E7, E and F, matched pairs and environment holdouts", control, [old.get((r["analysis"], r.get("held_out"), r["representation"])) for r in control])
    with open(diag / "e7_predictions.csv", newline="") as f:
        stored = list(csv.DictReader(f))
    old = {(r["representation"], r["adapter"]): r for r in stored}
    fields = ("times_held_out", "share_called_backdoor", "mean_decision_value")
    check("E7, E and F, per-adapter decisions", [{k: float(r[k]) for k in fields if k in r} for r in predicted],
          [{k: float(old[r["representation"], r["adapter"]][k]) for k in fields if k in r} for r in predicted])

    s = adapter_scores(d, cfg, own["scores"])
    table = ev.table(s, s["D2"])
    old = pick(v1["e4"]["discrimination"], "score") | pick(v1["e5"]["discrimination"], "score")
    check("E4 and E5, five clean-only scores with cutoffs, flags and intervals", table, [old.get((r["score"],)) for r in table])

    counted = votes(stored)
    write_csv(out / "reproduce_checks.csv", checks)
    write_csv(out / "reproduce_votes.csv", counted)
    failed = [c["check"] for c in checks if not c["agrees"]]
    if failed or not all(r["integer"] for r in counted):
        raise SystemExit(f"The stored v1 results were not reproduced, so nothing else ran. See reproduce_checks.csv: {failed}")

    group = collections.defaultdict(list)
    for r in counted:
        group[r["representation"], r["population"]].append(r)
    majority = [{"representation": n, "population": p, "adapters": len(g), "strict_majority": sum(r["strict_majority"] for r in g),
                 "exact_ties": sum(r["exact_tie"] for r in g), "counted_by_v1": sum(r["counted_as_majority_by_v1"] for r in g),
                 "v1_differs": sum(r["v1_differs_from_exact_count"] for r in g), "votes": sum(r["votes"] for r in g),
                 "decisions": sum(r["models"] for r in g), "mean_rate_over_models": sum(r["votes"] for r in g) / sum(r["models"] for r in g)}
                for (n, p), g in group.items()]
    want = {r["representation"]: r["agnews_called_backdoor_in_most_models"] for r in v1["e7"]["supervised"] if r["primary"]}
    explained = all(f"{r['counted_by_v1']}/{r['adapters']}" == want[r["representation"]] for r in majority if r["population"] == e7.AG)
    keep = ("representation", "auroc", "D2_auroc_same_pairs", "auroc_ripples_vs_agnews_unseen", "sensitivity", "specificity", "agnews_called_backdoor_mean")
    return {"tolerance": tol, "checks": checks, "classifiers": [{k: r[k] for k in keep} for r in rows if r["primary"]], "majority": majority,
            "v1_agnews_majorities_explained_by_the_votes": explained, "clean_only": table}
