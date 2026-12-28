"""E8D. Does functional information add to F for the reviewed ridge classifier? Folds, penalty, cutoffs and votes come from radar.e7b.variants."""
import numpy as np
from .. import stats
from ..diagnostics import e7
from ..diagnostics.evaluate import cut, resolution, write_csv
from ..e7b import variants as V
from .functional import deviations

NAMES = ("F", "U", "Udiag", "F+U", "F+Udiag", "F+norm")
REFERENCE = {"reference_variant": "F"}
CONTRASTS = (("F+U", "F+norm"), ("F+U", "F+Udiag"), ("F+Udiag", "F+norm"), ("U", "Udiag"))
squeeze = lambda x: np.sign(x) * np.log1p(np.abs(x))


def original_f(d, cfg):
    return e7.representations(d, cfg)["F full signed 64x4"]


def inputs(d, cfg, measured, rows):
    """The six inputs, with every deviation taken from the given clean rows. d must already use the same rows as reference.

    One mask serves U, Udiag and the norm copy: a block is 0 for every adapter if any of the three is unusable in the reference."""
    parts = {"U": measured["log R"], "Udiag": measured["log Rdiag"], "norm": d.F[:, :, 0]}
    z = {k: deviations(x, rows) for k, x in parts.items()}
    ok = np.logical_and.reduce([o for _, o in z.values()])
    if any(np.isnan(v[:, ok]).any() for v, _ in z.values()):
        raise SystemExit("An adapter has an undefined functional measurement in a usable block. It is not replaced by a number, so no classifier runs.")
    x = {k: squeeze(np.where(ok, v, 0.0)) for k, (v, _) in z.items()}
    F = original_f(d, cfg)
    join = lambda k: np.concatenate([F, x[k]], 1)
    return {"F": F, "U": x["U"], "Udiag": x["Udiag"], "F+U": join("U"), "F+Udiag": join("Udiag"), "F+norm": join("norm")}, int((~ok).sum())


def main_rows(d):
    i = np.concatenate([d.index["ripples"], d.index["imdb_clean"]])
    y = np.arange(len(i)) < len(d.index["ripples"])
    return i, y


def per_repeat(raw, name, y, allowed, percent):
    """Every measure once per repeat, for paired differences on the same folds."""
    F, s = raw["folds"], {k: raw[f"{name}|{k}"] for k in ("held", V.AG, "calibration")}
    out = dict(V.ranking(s, F, y, allowed)["per_repeat"])
    for boundary, t in zip(V.BOUNDARIES, (np.zeros(s["calibration"].shape[:2]), V.cutoffs(s, percent))):
        out |= {f"{boundary}: {k}": v for k, v in V.alarms(s, F, y, t)["per_repeat"].items()}
    return out


def contrasts(raw, y, allowed, percent, panel, analysis):
    seen, rows = {n: per_repeat(raw, n, y, allowed, percent) for pair in CONTRASTS for n in pair}, []
    for a, b in CONTRASTS:
        for k in seen[a]:
            gap = seen[a][k] - seen[b][k]
            gap = gap[~np.isnan(gap)]
            m, lo, hi = V.spread(gap)
            rows.append({"panel": panel, "analysis": analysis, "input": a, "minus": b, "measure": k, "change": m, "change_split_lo": lo, "change_split_hi": hi,
                         "repeats_higher": int((gap > 1e-12).sum()), "repeats_equal": int((np.abs(gap) <= 1e-12).sum()), "repeats_lower": int((gap < -1e-12).sum())})
    return rows


def analyses(d, X, cfg):
    """All IMDB pairs and matched pairs, on the folds of E7 and E7b. Returns rows by kind and the raw scores of each analysis."""
    (i, y), (j, u, _) = main_rows(d), e7.shared_rows(d)
    jobs = {"all IMDB pairs": (i, y, y.astype(int), np.ones((y.sum(), (~y).sum())), [cfg["seed"], 7, 0]),
            "matched pairs": (j, u, e7._strata(d.env[j], u), e7._within(d, j, u), [cfg["seed"], 7, 1])}
    rows, raw = {k: [] for k in ("ranking", "operating_points", "changes", "votes")}, {}
    for name, (r, t, strata, allowed, seed) in jobs.items():
        *parts, scores = V.repeated(d, X, r, t, strata, allowed, seed, cfg, REFERENCE, name)
        for k, v in zip(rows, parts):
            rows[k] += v
        raw[name] = (scores, t, allowed, r)
    return rows, raw


def strict_holdouts(d, cfg, measured):
    """One environment left out of the clean reference, the calibration set and the training set. Every deviation is computed again."""
    c, (i, y, shared) = cfg["e7"], e7.shared_rows(d)
    rows, people = [], []
    for e in shared:
        fit_rows, cal = (d.index[g][d.of("env", g) != e] for g in ("fit", "calibration"))
        o, test = e7.against(d, fit_rows), d.env[i] == e
        t = y[test]
        X, masked = inputs(o, cfg, measured, fit_rows)
        for name, x in X.items():
            m = e7.fit(x[i][~test], y[~test], c["alpha_primary"])
            v, a = e7.decide(m, x[i][test]), e7.decide(m, x[d.index[V.AG]])
            line = {"held_out": e, "input": name, "reference_used": len(fit_rows), "calibration_used": len(cal), "masked_coordinates": int((~o.ref["ok"]).sum()),
                    "training_positives": int(y[~test].sum()), "training_negatives": int((~y[~test]).sum()), "pairs": int(t.sum() * (~t).sum()),
                    "auroc": stats.auroc(v[t], v[~t]), "auroc_ripples_vs_agnews": stats.auroc(v[t], a)}
            if name != "F":
                line["masked_added_blocks"] = masked
            for b, edge in zip(V.BOUNDARIES, (0.0, cut(e7.decide(m, x[cal]), cfg["false_alarm_percent"])[0])):
                rows.append(line | {"boundary": b, "cutoff": edge, "ripples_flagged": int((v[t] > edge).sum()), "ripples_n": int(t.sum()),
                                    "imdb_clean_flagged": int((v[~t] > edge).sum()), "imdb_clean_n": int((~t).sum()), "agnews_flagged": int((a > edge).sum()), "agnews_n": len(a)})
                people += [{"held_out": e, "input": name, "boundary": b, "adapter": d.ids[k], "population": d.population[k], "environment": d.env[k], "score": s, "cutoff": edge,
                            "flagged": bool(s > edge)} for k, s in zip([*i[test], *d.index[V.AG]], [*v, *a])]
    return rows, people


def reproduce_f(d, cfg):
    """F alone, for the comparison with the stored E7b results before anything new is interpreted."""
    nothing = {"log R": d.F[:, :, 0], "log Rdiag": d.F[:, :, 0]}      # placeholders, only the F rows are used
    rows, raw = analyses(d, {"F": original_f(d, cfg)}, cfg)
    return rows, raw["all IMDB pairs"][0], [r for r in strict_holdouts(d, cfg, nothing)[0] if r["input"] == "F"]


def run(d, cfg, own, measured, out):
    pct, all_rows, saved = cfg["false_alarm_percent"], {k: [] for k in ("ranking", "operating_points", "changes", "votes", "contrasts", "strict_holdout", "strict_predictions")}, {}
    masked, f_rows = {}, None
    for panel in own["probes"]["panels"]:
        X, masked[panel] = inputs(d, cfg, measured[panel], d.index["fit"])
        rows, raw = analyses(d, X, cfg)
        strict, people = strict_holdouts(d, cfg, measured[panel])
        if panel == own["probes"]["primary"]:
            f_rows = rows, raw["all IMDB pairs"][0], [r for r in strict if r["input"] == "F"]
        for k, v in {**rows, "strict_holdout": strict, "strict_predictions": people}.items():
            all_rows[k] += [{"panel": panel} | r for r in v]
        for name, (s, y, allowed, r) in raw.items():
            all_rows["contrasts"] += contrasts(s, y, allowed, pct, panel, name)
            tag = f"{panel}|{name}"
            saved |= {f"{tag}|ids": d.ids[r].astype(str)} | {f"{tag}|{k}": v for k, v in s.items()}
            saved |= {f"{tag}|{n}|cutoff": V.cutoffs({"calibration": s[f"{n}|calibration"]}, pct) for n in NAMES}
    np.savez_compressed(out / "supervised_fold_scores.npz", agnews_ids=d.ids[d.index[V.AG]].astype(str), calibration_ids=d.ids[d.index["calibration"]].astype(str), **saved)
    for k, v in all_rows.items():
        write_csv(out / f"supervised_{k}.csv", v)
    from . import plots
    plots.ranking(all_rows["ranking"], own, out / "supervised_ranking_plot")
    plots.operating_points(all_rows["operating_points"], own, out / "supervised_operating_points_plot")
    sizes = sorted({len(d.index["calibration"])} | {r["calibration_used"] for r in all_rows["strict_holdout"]}, reverse=True)
    return {k: all_rows[k] for k in ("ranking", "operating_points", "changes", "contrasts", "strict_holdout")} | \
        {"masked_added_blocks": masked, "resolution": [resolution(n, pct) for n in sizes]}, f_rows
