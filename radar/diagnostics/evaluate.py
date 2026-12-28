"""Comparisons of adapter-level scores. The adapter is always the sampling unit.

An AUROC is a weighted mean of wins over positive-negative pairs. The same code therefore covers all pairs, pairs from one
environment and pairs averaged over cross-validation splits."""
import csv, io
import numpy as np
from .. import stats
from ..common import write_text
from ..detectors import threshold

COMPARISONS = {"A": ("ripples", "imdb_clean"), "B": ("agnews_clean", "imdb_clean"), "C": ("ripples", "agnews_clean"),
               "D": ("insertsent", "imdb_clean")}
SAME_ENV = {"A_env": ("ripples", "imdb_clean"), "D_env": ("insertsent", "imdb_clean"),
            "S_env": ("agnews_clean", "insertsent")}   # the only task change inside one setup, but InsertSent is unverified
RATED = ("ripples", "insertsent", "imdb_clean", "agnews_clean")


def wins(pos, neg):
    """1, 0.5 or 0 per pair, and a mask of pairs where both scores are defined."""
    p, n = np.asarray(pos, float)[:, None], np.asarray(neg, float)[None]
    ok = ~(np.isnan(p) | np.isnan(n))
    return np.where(ok, (p > n) + .5 * (p == n), 0.0), ok.astype(float)


def counts(n_pos, n_neg, draws, seed):
    """How often each adapter is drawn. The generator is called in the order used by stats.paired_auroc."""
    rng, P, N = np.random.default_rng(seed), np.zeros((draws, n_pos)), np.zeros((draws, n_neg))
    for t in range(draws):
        P[t] = np.bincount(rng.integers(n_pos, size=n_pos), minlength=n_pos)
        N[t] = np.bincount(rng.integers(n_neg, size=n_neg), minlength=n_neg)
    return P, N


def counts_within(env_pos, env_neg, draws, seed):
    """Resample positives and negatives separately inside each environment, so every stratum keeps its size."""
    rng = np.random.default_rng(seed)
    out = []
    for env in (np.asarray(env_pos), np.asarray(env_neg)):
        C = np.zeros((draws, len(env)))
        for e in sorted(set(env)):
            rows = np.flatnonzero(env == e)
            for t in range(draws):
                C[t, rows] = np.bincount(rng.integers(len(rows), size=len(rows)), minlength=len(rows))
        out.append(C)
    return out


def pair_mean(W, M):
    return float((W * M).sum() / M.sum()) if M.sum() else None


def _draw_means(W, M, P, N):
    num, den = ((P @ (W * M)) * N).sum(1), ((P @ M) * N).sum(1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def _ci(v):
    v = v[~np.isnan(v)]
    return [float(q) for q in np.quantile(v, [.025, .975])] if len(v) else None


def compare(W, M, P, N, W0=None, M0=None):
    """Value, 95% interval and paired difference from a baseline on the pairs where both are defined."""
    out = {"value": pair_mean(W, M), "ci95": _ci(_draw_means(W, M, P, N)), "pairs": int((M > 0).sum())}
    if W0 is not None and out["value"] is not None:
        both = M * (M0 > 0)
        a, b = pair_mean(W, both), pair_mean(W0, both)
        if a is not None:
            out["difference"] = a - b
            out["difference_ci95"] = _ci(_draw_means(W, both, P, N) - _draw_means(W0, both, P, N))
    return out


def cut(calibration, percent):
    """The pilot's order statistic on the defined calibration scores. It is infinite when too few are defined."""
    c = np.asarray(calibration, float)
    c = c[~np.isnan(c)]
    return threshold(c, percent), len(c)


def tail_p(x, calibration):
    """Clean tail probability (1 + number of calibration scores >= x) / (n + 1). Never below 1 / (n + 1)."""
    c = np.asarray(calibration, float)
    return (1 + (c[None] >= np.asarray(x, float)[:, None]).sum(1)) / (len(c) + 1)


def resolution(n, percent):
    """Rank used, and the chance that one further clean score exceeds it. Holds only if that score is exchangeable with the others."""
    rank = -(-(n + 1) * (100 - percent) // 100)
    return {"n": n, "rank": rank if rank <= n else None, "expected_false_alarm": (n + 1 - rank) / (n + 1) if rank <= n else 0.0}


def flags(x, t):
    x = np.asarray(x, float)
    good = ~np.isnan(x)
    return stats.rate((x[good] > t).tolist()) | {"undefined": int((~good).sum())}


class Evaluator:
    """Shares the bootstrap draws between scores, so all differences are paired."""
    def __init__(self, data, cfg):
        self.d, self.cfg = data, cfg
        b, n = cfg["bootstrap"], {k: len(v) for k, v in data.index.items()}
        self.draws = {c: counts(n[p], n[q], b["draws"], b["seed"]) for c, (p, q) in COMPARISONS.items()}
        for c, (p, q) in SAME_ENV.items():
            self.draws[c] = counts_within(data.of("env", p), data.of("env", q), b["draws"], b["seed"])

    def pairs(self, c, x):
        p, q = (COMPARISONS | SAME_ENV)[c]
        W, M = wins(x[self.d.index[p]], x[self.d.index[q]])
        if c in SAME_ENV:
            M = M * (self.d.of("env", p)[:, None] == self.d.of("env", q)[None])
        return W, M

    def table(self, scores, baseline, uncalibrated=()):
        """One flat row per score. scores maps a name to one value per adapter of the data set."""
        base, rows = {c: self.pairs(c, baseline) for c in self.draws}, []
        for name, x in scores.items():
            row = {"score": name}
            for c in self.draws:
                r = compare(*self.pairs(c, x), *self.draws[c], *base[c])
                lo = lambda k: (r.get(k) or [None, None])
                row |= {f"{c}_auroc": r["value"], f"{c}_lo": lo("ci95")[0], f"{c}_hi": lo("ci95")[1], f"{c}_pairs": r["pairs"],
                        f"{c}_minus_D2": r.get("difference"), f"{c}_minus_D2_lo": lo("difference_ci95")[0],
                        f"{c}_minus_D2_hi": lo("difference_ci95")[1]}
            if name not in uncalibrated:
                t, n = cut(x[self.d.index["calibration"]], self.cfg["false_alarm_percent"])
                row |= {"cutoff": t, "calibration_defined": n}
                for g in RATED:
                    r = flags(x[self.d.index[g]], t)
                    lo, hi = r["ci95"] or (None, None)
                    row |= {f"{g}_k": r["k"], f"{g}_n": r["n"], f"{g}_undefined": r["undefined"], f"{g}_rate": r["rate"],
                            f"{g}_lo": lo, f"{g}_hi": hi}
            rows.append(row)
        return rows


def write_csv(path, rows):
    """Columns in first-seen order. None and NaN become empty cells."""
    head = list(dict.fromkeys(k for r in rows for k in r))
    clean = lambda v: "" if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)) else \
        f"{v:.10g}" if isinstance(v, (float, np.floating)) else v
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(head)
    w.writerows([[clean(r.get(k)) for k in head] for r in rows])
    write_text(path, buf.getvalue())


def undefined_to_none(x):
    """NaN is not JSON. Infinity is kept as text, because an infinite cutoff is meaningful."""
    if isinstance(x, dict):
        return {str(k): undefined_to_none(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [undefined_to_none(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None if np.isnan(x) else ("inf" if x > 0 else "-inf")
    return x
