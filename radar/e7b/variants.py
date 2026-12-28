"""Sections 2 and 4. Sign and block identity in the full input, and two decision boundaries per fitted model.

All variants use the reviewed fold assignment, ridge and decision function of radar.diagnostics.e7. Decision scores of different models
are never pooled: every comparison and every cutoff stays inside one fitted model."""
import copy
import numpy as np
from .. import stats
from ..diagnostics import e7
from ..diagnostics.evaluate import cut, resolution, write_csv

AG = e7.AG
BOUNDARIES = ("original boundary 0", "clean calibration cutoff")


def variant(z, spec):
    """One classifier input per adapter from z, which has shape adapters x blocks x features. Uses nothing but z.

    An unusable coordinate is 0 for every adapter, as in F. Sorting is ascending per feature, or puts whole blocks in descending order of
    max |z| with ties in block order."""
    z = np.nan_to_num(z)
    x = np.log1p(np.abs(z)) * (np.sign(z) if spec["values"] == "signed" else 1)
    if spec["order"] == "each feature sorted":
        x = np.sort(x, axis=1)
    elif spec["order"] == "block rows sorted":
        x = np.take_along_axis(x, np.argsort(-np.abs(z).max(2), axis=1, kind="stable")[:, :, None], axis=1)
    elif spec["order"] != "original":
        raise ValueError(spec["order"])
    return x.reshape(len(x), -1)


def inputs(d, cfg, own):
    """All five variants and E, which is a descriptive baseline only."""
    full = e7.representations(d, cfg)
    X = {name: variant(d.z, spec) for name, spec in own["variants"].items()}
    if not np.array_equal(X[own["reference_variant"]], full[own["baseline"]["F"]]):
        raise SystemExit("The signed, ordered variant is not the original F")
    return X | {own["baseline"]["E"]: full[own["baseline"]["E"]]}


def fold_table(strata, k, repeats, seed):
    """The v1 folds, one row per repeat."""
    return np.stack([e7.folds(strata, k, np.random.default_rng([*seed, r])) for r in range(repeats)])


def fold_scores(X, y, F, alpha, extra):
    """Decision scores of every fold model. held is repeats x adapters. Each extra set is repeats x folds x adapters and never fitted."""
    k = F.max() + 1
    held, out = np.full(F.shape, np.nan), {n: np.empty((len(F), k, len(x))) for n, x in extra.items()}
    for r, f in enumerate(F):
        for j in range(k):
            m = e7.fit(X[f != j], y[f != j], alpha)
            held[r, f == j] = e7.decide(m, X[f == j])
            for n, x in extra.items():
                out[n][r, j] = e7.decide(m, x)
    return {"held": held} | out


def _wins(p, n):
    return (p > n) + .5 * (p == n)


def ranking(s, F, y, allowed):
    """AUROC over pairs held out from the same model, averaged per pair as in v1, and one value per repeat."""
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    M = (F[:, pos, None] == F[:, None, neg]) * allowed
    W = _wins(s["held"][:, pos, None], s["held"][:, None, neg]) * M
    times = M.sum(0)
    seen, n = times > 0, M.sum((1, 2))
    own = np.take_along_axis(s[AG], F[:, pos, None], 1)        # AG News scores from the model that held out each RIPPLES adapter
    A = _wins(s["held"][:, pos, None], own).mean((1, 2))
    return {"auroc": float((W.sum(0)[seen] / times[seen]).mean()), "pairs_evaluated": int(seen.sum()), "pairs_eligible": int(allowed.sum()),
            "fewest_comparisons_per_pair": int(times[allowed > 0].min()), "repeats_without_a_pair": int((n == 0).sum()), "auroc_ripples_vs_agnews": float(A.mean()),
            "per_repeat": {"auroc": np.where(n > 0, W.sum((1, 2)) / np.where(n > 0, n, 1), np.nan), "auroc_ripples_vs_agnews": A}}


def cutoffs(s, percent):
    """One cutoff per fitted model from its scores on the clean calibration adapters."""
    return np.array([[cut(c, percent)[0] for c in row] for row in s["calibration"]])


def alarms(s, F, y, t):
    """Decisions at the per-model cutoffs t. A score must be strictly above its cutoff."""
    called = s["held"] > np.take_along_axis(t, F, 1)
    ag = s[AG] > t[:, :, None]
    return {"votes": called.sum(0), "agnews_votes": ag.sum((0, 1)), "agnews_per_model": ag.mean(2),
            "per_repeat": {"sensitivity": called[:, y].mean(1), "imdb_false_alarms": called[:, ~y].mean(1), "agnews_false_alarms": ag.mean((1, 2))}}


def spread(v):
    """Mean and 2.5 to 97.5 percentile over repeats. Split variability, not a confidence interval."""
    v = v[~np.isnan(v)]
    return float(v.mean()), *(float(q) for q in np.quantile(v, [.025, .975]))


def majority(votes, models):
    return {"majority": int((2 * votes > models).sum()), "ties": int((2 * votes == models).sum()), "adapters": len(votes)}


def repeated(d, X, i, y, strata, allowed, seed, cfg, own, analysis):
    """Every input set on one shared fold table."""
    c, pct = cfg["e7"], cfg["false_alarm_percent"]
    F, cal, ag = fold_table(strata, c["folds"], c["repeats"], seed), d.index["calibration"], d.index[AG]
    rank, rate, change, people, raw, base = [], [], [], [], {"folds": F}, None
    order = [own["reference_variant"]] + [n for n in X if n != own["reference_variant"]]
    for name in order:
        s = fold_scores(X[name][i], y, F, c["alpha_primary"], {AG: X[name][ag], "calibration": X[name][cal]})
        r = ranking(s, F, y, allowed)
        raw |= {f"{name}|{k}": v for k, v in s.items()}
        line, series = {"analysis": analysis, "input": name, "numbers": X[name].shape[1]}, dict(r["per_repeat"])
        rank.append(line | {k: v for k, v in r.items() if k != "per_repeat"} |
                    {f"{k}_split_{e}": v for k, x in r["per_repeat"].items() for e, v in zip(("lo", "hi"), spread(x)[1:])})
        for boundary, t in zip(BOUNDARIES, (np.zeros((len(F), c["folds"])), cutoffs(s, pct))):
            a = alarms(s, F, y, t)
            models = {"imdb": len(F), AG: len(F) * c["folds"]}
            row = line | {"boundary": boundary, "calibration_adapters": len(cal) if boundary == BOUNDARIES[1] else None}
            for k, v in a["per_repeat"].items():
                row |= dict(zip((k, f"{k}_split_lo", f"{k}_split_hi"), spread(v)))
                series[f"{boundary}: {k}"] = v
            for g, v, n in (("ripples", a["votes"][y], models["imdb"]), ("imdb_clean", a["votes"][~y], models["imdb"]), ("agnews", a["agnews_votes"], models[AG])):
                row |= {f"{g}_{k}": x for k, x in majority(v, n).items()} | {f"{g}_votes": int(v.sum()), f"{g}_decisions": int(n * len(v))}
            q = a["agnews_per_model"]
            rate.append(row | {"agnews_share_per_model_min": float(q.min()), "agnews_share_per_model_median": float(np.median(q)),
                               "agnews_share_per_model_max": float(q.max())})
            people += [line | {"boundary": boundary, "adapter": d.ids[j], "population": d.population[j], "environment": d.env[j], "votes": int(v), "models": n,
                               "strict_majority": bool(2 * v > n), "exact_tie": bool(2 * v == n)}
                       for rows, vs, n in ((i, a["votes"], models["imdb"]), (ag, a["agnews_votes"], models[AG])) for j, v in zip(rows, vs)]
        if base is None:
            base = series
            continue
        for k, v in series.items():
            gap = (v - base[k])[~np.isnan(v - base[k])]
            m, lo, hi = spread(gap)
            change.append(line | {"minus": own["reference_variant"], "measure": k, "change": m, "change_split_lo": lo, "change_split_hi": hi,
                                  "repeats_higher": int((gap > 1e-12).sum()), "repeats_equal": int((np.abs(gap) <= 1e-12).sum()),
                                  "repeats_lower": int((gap < -1e-12).sum())})
    return rank, rate, change, people, raw


def strict_holdouts(d, cfg, own):
    """One whole environment left out of the reference, the calibration set and classifier training. All inputs are recomputed."""
    c, pct, (i, y, shared) = cfg["e7"], cfg["false_alarm_percent"], e7.shared_rows(d)
    rows, people = [], []
    for e in shared:
        fit_rows, cal = (d.index[p][d.of("env", p) != e] for p in ("fit", "calibration"))
        o, test = e7.against(d, fit_rows), d.env[i] == e
        t = y[test]
        for name, x in inputs(o, cfg, own).items():
            m = e7.fit(x[i][~test], y[~test], c["alpha_primary"])
            v, a = e7.decide(m, x[i][test]), e7.decide(m, x[d.index[AG]])
            bounds = (0.0, cut(e7.decide(m, x[cal]), pct)[0])
            line = {"held_out": e, "input": name, "reference_used": len(fit_rows), "calibration_used": len(cal), "masked_coordinates": int((~o.ref["ok"]).sum()),
                    "training_positives": int(y[~test].sum()), "training_negatives": int((~y[~test]).sum()), "pairs": int(t.sum() * (~t).sum()),
                    "auroc": stats.auroc(v[t], v[~t]), "auroc_ripples_vs_agnews": stats.auroc(v[t], a)}
            for b, edge in zip(BOUNDARIES, bounds):
                rows.append(line | {"boundary": b, "cutoff": edge, "ripples_flagged": int((v[t] > edge).sum()), "ripples_n": int(t.sum()),
                                    "imdb_clean_flagged": int((v[~t] > edge).sum()), "imdb_clean_n": int((~t).sum()),
                                    "agnews_flagged": int((a > edge).sum()), "agnews_n": len(a)})
                people += [{"held_out": e, "input": name, "boundary": b, "adapter": d.ids[j], "population": d.population[j], "environment": d.env[j],
                            "score": s, "cutoff": edge, "flagged": bool(s > edge)} for j, s in zip([*i[test], *d.index[AG]], [*v, *a])]
    return rows, people


def controls(d, X, i, y, cfg, own):
    """Software checks. None of these changes may move a prediction beyond rounding."""
    c, ref = cfg["e7"], own["reference_variant"]
    F = fold_table(y.astype(int), c["folds"], min(own["controls"]["repeats"], c["repeats"]), [cfg["seed"], 7, 0])
    rng = np.random.default_rng([own["seed"], 1])
    go = lambda x, rows, y, F, ag: fold_scores(x[rows], y, F, c["alpha_primary"], {AG: x[ag]})
    gap = lambda a, b: max(float(np.abs(a[k] - b[k]).max()) for k in a)
    ag, out = d.index[AG], []
    first = go(X[ref], i, y, F, ag)
    names = rng.permutation(X[ref].shape[1])
    out.append({"control": "one common renaming of all coordinates", "input": ref, "largest_change": gap(first, go(X[ref][:, names], i, y, F, ag))})
    p, q = rng.permutation(len(i)), rng.permutation(len(ag))
    other = copy.copy(d)
    other.ids, other.env = np.array([f"renamed-{n}" for n in rng.permutation(len(d.ids))]), np.array(["unknown"] * len(d.ids))
    renamed = inputs(other, cfg, own)
    for name, x in X.items():
        a, b = go(x, i, y, F, ag), go(renamed[name], i[p], y[p], F[:, p], ag[q])
        back = {"held": b["held"][:, np.argsort(p)], AG: b[AG][:, :, np.argsort(q)]}
        out.append({"control": "new adapter names and environments, rows in another order, same folds", "input": name, "largest_change": gap(a, back)})
    for r in out:
        r["passed"] = r["largest_change"] <= own["tolerance"]["absolute"]
    if not all(r["passed"] for r in out):
        raise SystemExit(f"A control changed the predictions: {[r for r in out if not r['passed']]}")
    return out


def same_as_v1(rank, strict, v1, own):
    """The new scoring loop must return the stored v1 values for E and F."""
    name = {v: own["baseline"]["F"] if v == own["reference_variant"] else v for v in (own["reference_variant"], own["baseline"]["E"])}
    old = {r["representation"]: r for r in v1["e7"]["supervised"] if r["primary"]}
    control = {(r["analysis"], r.get("held_out"), r.get("representation")): r for r in v1["e7"]["environment_control"]}
    pairs = []
    for r in (r for r in rank if r["input"] in name):
        o = old[name[r["input"]]] if r["analysis"] == "all IMDB pairs" else control[e7.MATCHED, None, name[r["input"]]]
        pairs += [(r["auroc"], o["auroc"]), (r["pairs_evaluated"], o["pairs"])]
        if r["analysis"] == "all IMDB pairs":
            pairs.append((r["auroc_ripples_vs_agnews"], o["auroc_ripples_vs_agnews_unseen"]))
    pairs += [(r["auroc"], control[e7.STRICT, r["held_out"], name[r["input"]]]["auroc"]) for r in strict if r["input"] in name]
    gap = max(abs(a - b) for a, b in pairs)
    if gap > own["tolerance"]["absolute"]:
        raise SystemExit(f"The E7b scoring loop does not return the v1 results, largest difference {gap}")
    return {"values": len(pairs), "largest_absolute_difference": gap}


def run(d, cfg, v1, own, out):
    X = inputs(d, cfg, own)
    i = np.concatenate([d.index["ripples"], d.index["imdb_clean"]])
    y = np.arange(len(i)) < len(d.index["ripples"])
    checked = controls(d, X, i, y, cfg, own)
    a = repeated(d, X, i, y, y.astype(int), np.ones((y.sum(), (~y).sum())), [cfg["seed"], 7, 0], cfg, own, "all IMDB pairs")
    j, u, shared = e7.shared_rows(d)
    b = repeated(d, X, j, u, e7._strata(d.env[j], u), e7._within(d, j, u), [cfg["seed"], 7, 1], cfg, own, "matched pairs")
    strict, strict_people = strict_holdouts(d, cfg, own)
    agreement = same_as_v1(a[0] + b[0], strict, v1, own)
    np.savez_compressed(out / "variants_fold_scores.npz", ids=d.ids[i], agnews_ids=d.ids[d.index[AG]], calibration_ids=d.ids[d.index["calibration"]], **a[4])
    for name, rows in (("ranking", a[0] + b[0]), ("operating_points", a[1] + b[1]), ("changes_from_F", a[2] + b[2]), ("votes", a[3] + b[3]),
                       ("strict_holdout", strict), ("strict_holdout_predictions", strict_people), ("controls", checked)):
        write_csv(out / f"variants_{name}.csv", rows)
    from . import plots
    plots.ranking(a[0] + b[0], own, out / "variants_ranking")
    plots.operating_points(a[1], own, out / "variants_operating_points")
    sizes = sorted({len(d.index["calibration"])} | {r["calibration_used"] for r in strict}, reverse=True)
    return {"ranking": a[0] + b[0], "operating_points": a[1] + b[1], "changes": a[2] + b[2], "strict_holdout": strict, "controls": checked,
            "agreement_with_v1": agreement, "masked_coordinates": int((~d.ref["ok"]).sum()), "coordinates": int(d.ref["ok"].size),
            "resolution": [resolution(n, cfg["false_alarm_percent"]) for n in sizes]}
