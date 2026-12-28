"""E7. Do the saved features hold information that clean-only scoring does not use? A diagnostic, not a proposed detector.

Classes are verified RIPPLES and clean IMDB test adapters. AG News is never used for fitting. The classifier is ridge regression on
labels +1 and -1 with equal class weight, standardized inside each training fold, with fixed penalties. Its inputs are deviations
from the original clean fit set and nothing else. Only the end-to-end environment holdout refits that reference.

AUROC only compares a positive and a negative adapter held out from the same fitted model. Decision values of different fold models
are never pooled. W and M accumulate, per pair, the wins and the number of such comparisons."""
import copy, multiprocessing, os
import numpy as np
from .. import stats
from . import measures
from .evaluate import _ci, _draw_means, counts, counts_within, cut, pair_mean, wins, write_csv

AG = "agnews_clean"
MATCHED = "same-environment pairs, cross-validated"
FIXED = "Classifier-only environment holdout with fixed reference"
STRICT = "End-to-end environment holdout"


def representations(d, cfg):
    """Fixed groups of inputs. Heavy tails are compressed with log(1 + x), keeping signs."""
    squeeze = lambda x: np.sign(x) * np.log1p(np.abs(x))
    z = np.nan_to_num(d.z)      # an unusable coordinate carries no information for any adapter
    b, near = d.b, d.b.reshape(len(d.b), -1, 2)
    s = measures.structure(b, cfg["e5"], np.full(b.shape[1], np.inf))
    strongest = np.take_along_axis(z, np.abs(z).argmax(1)[:, None], 1)[:, 0]
    parts = {"global": .5 * np.log((d.fro ** 2).sum(1))[:, None],
             "feature_max": squeeze(np.abs(z).max(1)),
             "signed": np.concatenate([squeeze(z.mean(1)), squeeze(strongest)], 1),
             "structure": np.stack([squeeze(s["median"]), squeeze(s["relative_max"]), s["top8_share"], s["gini"],
                                    (b > 3).mean(1), squeeze((near[:, :, 0] - near[:, :, 1]).mean(1))], 1),
             "full": squeeze(z).reshape(len(z), -1)}
    X = {name: np.concatenate([parts[p] for p in use], 1) for name, use in cfg["e7"]["representations"].items()}
    if not all(np.isfinite(x).all() for x in X.values()):
        raise SystemExit("A classifier input is undefined for some adapter")
    return X


def fit(X, y, alpha):
    """Weighted ridge in its dual form, exact for any number of inputs. Uses the training rows only."""
    mean, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z, t = (X - mean) / sd, np.where(y, 1.0, -1.0)
    w = np.where(y, .5 / y.sum(), .5 / (~y).sum())
    centre = w @ Z                       # the weighted label mean is zero
    r = np.sqrt(w * len(y))[:, None]
    A = r * (Z - centre)
    beta = A.T @ np.linalg.solve(A @ A.T + alpha * np.eye(len(y)), r[:, 0] * t)
    return {"mean": mean, "sd": sd, "beta": beta, "bias": -centre @ beta}


def decide(m, X):
    return (X - m["mean"]) / m["sd"] @ m["beta"] + m["bias"]


def folds(strata, k, rng):
    """Shuffled folds that spread each stratum evenly. Every adapter is its own group: the audit excludes copies."""
    out, start = np.empty(len(strata), int), 0
    for s in sorted(set(strata)):
        rows = rng.permutation(np.flatnonzero(strata == s))
        out[rows] = (np.arange(len(rows)) + start) % k
        start += len(rows)
    return rng.permutation(k)[out]


def cross_validate(X, y, strata, alpha, k, repeats, seed, pairs=None, extra=None):
    """Repeated stratified cross-validation. pairs masks the comparisons that count. extra is scored but never fitted."""
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    allowed = np.ones((len(pos), len(neg))) if pairs is None else pairs
    out = {"W": np.zeros_like(allowed, float), "M": np.zeros_like(allowed, float), "auroc": [], "called": np.zeros((repeats, len(y))),
           "value": np.zeros(len(y))}
    if extra is not None:
        out |= {"extra_W": np.zeros((len(pos), len(extra))), "extra_called": np.zeros(len(extra))}
    for r in range(repeats):
        f, W, M = folds(strata, k, np.random.default_rng([*seed, r])), np.zeros_like(allowed, float), np.zeros_like(allowed, float)
        for j in range(k):
            test = f == j
            m = fit(X[~test], y[~test], alpha)
            v = np.full(len(y), np.nan)
            v[test] = decide(m, X[test])
            w, ok = wins(v[pos], v[neg])
            W += w * allowed; M += ok * allowed
            out["called"][r, test] = v[test] > 0
            out["value"][test] += v[test] / repeats
            if extra is not None:
                e = decide(m, extra)
                out["extra_W"] += wins(v[pos], e)[0]
                out["extra_called"] += (e > 0) / (k * repeats)
        out["W"] += W; out["M"] += M
        out["auroc"].append(pair_mean(W / np.where(M, M, 1), M))
        out.setdefault("masks", []).append(M)
    out["W"] = np.where(out["M"] > 0, out["W"] / np.where(out["M"] > 0, out["M"], 1), 0)     # mean win per pair
    if extra is not None:
        out["extra_W"] /= repeats
    return out


def _line(o, y, P, N, W0, flag0):
    """AUROC over adapter pairs, threshold rates, and D2 on the same pairs."""
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    M = (o["M"] > 0).astype(float)
    a, b = pair_mean(o["W"], M), pair_mean(W0, M)
    called = o["called"].mean(0)
    sens, spec = o["called"][:, pos].mean(1), 1 - o["called"][:, neg].mean(1)
    same = [pair_mean(W0, m) for m in o["masks"]]
    diff = [x - z for x, z in zip(o["auroc"], same) if x is not None]
    split = [x for x in o["auroc"] if x is not None]
    q = lambda v: [float(t) for t in np.quantile(v, [.025, .975])]
    s0, c0 = stats.rate(flag0[pos].tolist()), stats.rate((~flag0[neg]).tolist())
    ci, dci = _ci(_draw_means(o["W"], M, P, N)), _ci(_draw_means(o["W"], M, P, N) - _draw_means(W0, M, P, N))
    line = {"positives": len(pos), "negatives": len(neg), "pairs": int(M.sum()), "auroc": a, "auroc_adapter_lo": ci[0], "auroc_adapter_hi": ci[1],
            "auroc_split_lo": q(split)[0], "auroc_split_hi": q(split)[1], "D2_auroc_same_pairs": b, "auroc_minus_D2": a - b,
            "minus_D2_adapter_lo": dci[0], "minus_D2_adapter_hi": dci[1], "minus_D2_split_lo": q(diff)[0], "minus_D2_split_hi": q(diff)[1],
            "sensitivity": float(sens.mean()), "specificity": float(spec.mean()), "balanced_accuracy": float((sens + spec).mean() / 2),
            "balanced_accuracy_split_lo": q((sens + spec) / 2)[0], "balanced_accuracy_split_hi": q((sens + spec) / 2)[1]}
    for name, r in (("positives_called_in_most_splits", stats.rate((called[pos] > .5).tolist())),
                    ("negatives_cleared_in_most_splits", stats.rate((called[neg] < .5).tolist())),
                    ("D2_sensitivity", s0), ("D2_specificity", c0)):
        line |= {name: f"{r['k']}/{r['n']}", f"{name}_lo": r["ci95"][0], f"{name}_hi": r["ci95"][1]}
    return line | {"D2_balanced_accuracy": (s0["rate"] + c0["rate"]) / 2}


def primary(d, X, cfg):
    """Verified RIPPLES against clean IMDB, with AG News as an unseen benign stress test."""
    c, i = cfg["e7"], np.concatenate([d.index["ripples"], d.index["imdb_clean"]])
    y, d2 = np.arange(len(i)) < len(d.index["ripples"]), d.b.max(1)
    P, N = counts(y.sum(), (~y).sum(), cfg["bootstrap"]["draws"], cfg["bootstrap"]["seed"])
    W0, flag = wins(d2[i][y], d2[i][~y])[0], d2 > d.thresholds["D2"]
    ag_wins = pair_mean(*wins(d2[i][y], d2[d.index[AG]]))
    rows, predicted = [], []
    for name, x in X.items():
        for alpha in [c["alpha_primary"], *c["alpha_sensitivity"]]:
            o = cross_validate(x[i], y, y.astype(int), alpha, c["folds"], c["repeats"], [cfg["seed"], 7, 0], extra=x[d.index[AG]])
            ag = stats.rate((o["extra_called"] > .5).tolist())
            rows.append({"representation": name, "inputs": x.shape[1], "alpha": alpha, "primary": alpha == c["alpha_primary"]}
                        | _line(o, y, P, N, W0, flag[i])
                        | {"agnews_called_backdoor_mean": float(o["extra_called"].mean()), "agnews_called_backdoor_in_most_models": f"{ag['k']}/{ag['n']}",
                           "agnews_lo": ag["ci95"][0], "agnews_hi": ag["ci95"][1],
                           "auroc_ripples_vs_agnews_unseen": float(o["extra_W"].mean()), "D2_auroc_ripples_vs_agnews": ag_wins,
                           "D2_flags_agnews": f"{int(flag[d.index[AG]].sum())}/{len(d.index[AG])}"})
            if alpha == c["alpha_primary"]:
                predicted += [{"representation": name, "alpha": alpha, "adapter": d.ids[j], "population": d.population[j], "environment": d.env[j],
                               "times_held_out": c["repeats"], "share_called_backdoor": o["called"][:, n].mean(), "mean_decision_value": o["value"][n]}
                              for n, j in enumerate(i)]
                predicted += [{"representation": name, "alpha": alpha, "adapter": d.ids[j], "population": AG, "environment": d.env[j],
                               "times_held_out": c["repeats"] * c["folds"], "share_called_backdoor": o["extra_called"][n]}
                              for n, j in enumerate(d.index[AG])]
    return rows, predicted


def shared_rows(d):
    """Adapters from environments that hold both classes."""
    p, n = d.index["ripples"], d.index["imdb_clean"]
    shared = sorted(set(d.env[p]) & set(d.env[n]))
    i = np.array([j for j in np.concatenate([p, n]) if d.env[j] in shared], dtype=int)
    return i, d.population[i] == "ripples", shared


def _within(d, i, y):
    return (d.env[i][y][:, None] == d.env[i][~y][None]).astype(float)


def _strata(env, y):
    return np.array([f"{e}|{int(k)}" for e, k in zip(env, y)])


def environment_control(d, X, cfg):
    """Matched pairs: only comparisons inside one environment count."""
    c, (i, y, shared) = cfg["e7"], shared_rows(d)
    d2, env, rows = d.b.max(1)[i], d.env[i], []
    if not shared:
        return rows
    W0, flag = wins(d2[y], d2[~y])[0], d2 > d.thresholds["D2"]
    P, N = counts_within(env[y], env[~y], cfg["bootstrap"]["draws"], cfg["bootstrap"]["seed"])
    for name, x in X.items():
        o = cross_validate(x[i], y, _strata(env, y), c["alpha_primary"], c["folds"], c["repeats"], [cfg["seed"], 7, 1], pairs=_within(d, i, y))
        rows.append({"analysis": MATCHED, "representation": name, "inputs": x.shape[1], "status": "ok"}
                    | _line(o, y, P, N, W0, flag))
    return rows


def against(d, rows):
    """The same adapters, measured against a reference fitted on the given rows only."""
    out = copy.copy(d)
    out.ref = measures.reference(d.F[rows])
    out.z = measures.signed(d.F, out.ref)
    out.b = measures.block_scores(out.z)
    return out


def holdout(d, e, cfg, strict):
    """Train without environment e and evaluate on it. Returns one row per input set and one per held-out adapter.

    strict also removes e from the clean reference and from the calibration set, so nothing measured on e shapes any input or cutoff.
    Otherwise the frozen reference and cutoff are used, and only the classifier is blind to e."""
    c, (i, y, _) = cfg["e7"], shared_rows(d)
    test, name = d.env[i] == e, STRICT if strict else FIXED
    fit_rows, cal_rows = (r[d.env[r] != e] if strict else r for r in (d.index["fit"], d.index["calibration"]))
    size = {"positives": int((d.of("env", "ripples") == e).sum()), "negatives": int((d.of("env", "imdb_clean") == e).sum()),
            "reference_original": len(d.index["fit"]), "reference_used": len(fit_rows),
            "reference_from_held_out_environment": int((d.env[fit_rows] == e).sum()),
            "calibration_original": len(d.index["calibration"]), "calibration_used": len(cal_rows),
            "calibration_from_held_out_environment": int((d.env[cal_rows] == e).sum())}
    line, train = {"analysis": name, "held_out": e} | size, y[~test]
    why = "only one class occurs there" if not (size["positives"] and size["negatives"]) else \
        "too few training adapters of one class" if min(train.sum(), (~train).sum()) < 2 else \
        "too few clean reference adapters remain" if len(fit_rows) < 2 else None
    if why:
        return [line | {"status": f"not evaluable: {why}"}], []
    o = against(d, fit_rows) if strict else d
    d2, t, rows, predicted = o.b.max(1), y[test], [], []
    cutoff = cut(d2[cal_rows], cfg["false_alarm_percent"])[0]
    held = d2[i][test]
    s0, c0 = stats.rate((held[t] > cutoff).tolist()), stats.rate((held[~t] <= cutoff).tolist())
    for r, x in representations(o, cfg).items():
        v = decide(fit(x[i][~test], train, c["alpha_primary"]), x[i][test])
        sens, spec, a, b = stats.rate((v[t] > 0).tolist()), stats.rate((v[~t] <= 0).tolist()), stats.auroc(v[t], v[~t]), stats.auroc(held[t], held[~t])
        rows.append(line | {"representation": r, "inputs": x.shape[1], "status": "ok", "training_positives": int(train.sum()),
                            "training_negatives": int((~train).sum()), "pairs": int(t.sum() * (~t).sum()), "auroc": a, "D2_auroc_same_pairs": b,
                            "auroc_minus_D2": a - b, "sensitivity": sens["rate"], "specificity": spec["rate"],
                            "balanced_accuracy": (sens["rate"] + spec["rate"]) / 2, "D2_cutoff": cutoff,
                            "D2_sensitivity": f"{s0['k']}/{s0['n']}", "D2_specificity": f"{c0['k']}/{c0['n']}"})
        predicted += [{"analysis": name, "held_out": e, "representation": r, "adapter": d.ids[j], "population": d.population[j],
                       "decision_value": v[n], "called_backdoor": bool(v[n] > 0), "D2": held[n], "D2_cutoff": cutoff}
                      for n, j in enumerate(i[test])]
    return rows, predicted


def environment_holdouts(d, cfg):
    """Both holdout analyses for every environment that occurs in either class."""
    rows, predicted = [], []
    for strict in (False, True):
        for e in sorted(set(d.of("env", "imdb_clean")) | set(d.of("env", "ripples"))):
            a, b = holdout(d, e, cfg, strict)
            rows += a; predicted += b
    return rows, predicted


def permute_within(y, env, rng):
    """Shuffle labels inside each environment, so class counts per environment stay as observed."""
    out = y.copy()
    for e in sorted(set(env)):
        rows = np.flatnonzero(env == e)
        out[rows] = y[rng.permutation(rows)]
    return out


def _cpus():
    """CPUs granted to this job. The result does not depend on it."""
    seen = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1
    return max(1, min(seen, int(os.environ.get("SLURM_CPUS_PER_TASK") or seen), 8))


_work = None   # set just before the workers are forked


def _call(t):
    return _work(t)


def _spread(work, n):
    """[work(0), ..., work(n - 1)], on several CPUs where forking is available."""
    global _work
    if _cpus() == 1 or "fork" not in multiprocessing.get_all_start_methods():
        return [work(t) for t in range(n)]
    _work = work
    try:
        with multiprocessing.get_context("fork").Pool(_cpus()) as pool:
            return pool.map(_call, range(n), chunksize=4)
    finally:
        _work = None


def permutation(d, X, cfg, control):
    """Upper-tail test of the matched-pair AUROC. Labels are exchanged inside environments only.

    One fixed function of the labels, with the same fold seeds as environment_control, gives the observed and every null value. With
    equal repeats the observed value is therefore the descriptive matched-pair AUROC itself."""
    c, (i, y, shared) = cfg["e7"], shared_rows(d)
    if not shared:
        return {"status": "not evaluable: no environment holds both classes"}
    env, d2 = d.env[i], d.b.max(1)[i]

    def statistic(y):
        pairs, out = (env[y][:, None] == env[~y][None]).astype(float), {}
        for name, x in X.items():
            o = cross_validate(x[i], y, _strata(env, y), c["alpha_primary"], c["folds"], c["permutation_repeats"], [cfg["seed"], 7, 1], pairs=pairs)
            M = (o["M"] > 0).astype(float)
            out[name] = (pair_mean(o["W"], M), int(M.sum()))
        return out | {"D2, not trained": (pair_mean(wins(d2[y], d2[~y])[0], pairs), int(pairs.sum()))}

    seen = statistic(y)
    null = _spread(lambda t: statistic(permute_within(y, env, np.random.default_rng([cfg["seed"], 7, 3, t]))), c["permutations"])
    trained, eps = list(X), 1e-12
    best = [max(n[k][0] for k in trained) for n in null]
    tail = lambda values, v: (1 + sum(x >= v - eps for x in values)) / (1 + len(values))
    described = {r["representation"]: r for r in control if r["analysis"] == MATCHED}
    results = {}
    for k in seen:
        v, r = [n[k][0] for n in null], described.get(k)
        results[k] = {"descriptive_auroc": r["auroc"] if r else None, "descriptive_repeats": c["repeats"] if r else None,
                      "descriptive_pairs_evaluated": r["pairs"] if r else None,
                      "observed": seen[k][0], "observed_repeats": c["permutation_repeats"] if r else None, "observed_pairs_evaluated": seen[k][1],
                      "null_mean": float(np.mean(v)), "null_95th_percentile": float(np.quantile(v, .95)),
                      "null_pairs_evaluated_min": min(n[k][1] for n in null), "p": tail(v, seen[k][0]),
                      "p_adjusted_over_representations": tail(best, seen[k][0]) if k in trained else None}
    return {"status": "ok", "permutations": len(null), "repeats_per_permutation": c["permutation_repeats"], "adapters": len(i),
            "eligible_matched_pairs": int(_within(d, i, y).sum()), "smallest_possible_p": 1 / (1 + len(null)),
            "statistic": "Cross-validated AUROC over matched pairs, which are RIPPLES and clean IMDB adapters from one environment. The same "
                         "function with the same fold seeds is applied to the observed and to every permuted labeling.",
            "null": "Labels are exchangeable inside each environment. Class counts per environment are kept.",
            "alternative": "Upper tail only: AUROC higher than under exchangeable labels. A low AUROC is not tested.",
            "scope": "The p-values belong to 'observed' only, not to the all-environment classifier result in e7_supervised.csv.",
            "adjustment": "Maximum over the trained representations within each permutation.", "results": results}


def run(d, ev, cfg, out):
    import json
    from ..common import write_text
    from .evaluate import undefined_to_none
    from .plots import supervised
    X = representations(d, cfg)
    rows, predicted = primary(d, X, cfg)
    control = environment_control(d, X, cfg)
    perm = permutation(d, X, cfg, control)
    held, held_predictions = environment_holdouts(d, cfg)
    control += held
    write_csv(out / "e7_environment_holdout_predictions.csv", held_predictions)
    write_csv(out / "e7_supervised.csv", rows)
    write_csv(out / "e7_predictions.csv", predicted)
    write_csv(out / "e7_environment_control.csv", control)
    write_text(out / "e7_permutation.json", json.dumps(undefined_to_none(perm), indent=1) + "\n")
    supervised(rows, control, perm, out / "e7_supervised")
    return {"supervised": rows, "environment_control": control, "permutation": perm}
