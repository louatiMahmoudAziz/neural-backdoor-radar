"""Adapter-level statistics. Undefined quantities are None, never a placeholder number."""
import math
import numpy as np


def midranks(x):
    x = np.asarray(x, dtype=float)
    _, inv, count = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(count) - (count - 1) / 2)[inv]


def auroc(pos, neg):
    """P(pos > neg) with ties counted half."""
    if not len(pos) or not len(neg):
        return None
    r = midranks(np.concatenate([pos, neg]))[:len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def wilson(k, n, z=1.959963984540054):
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def rate(flags):
    k, n = int(np.sum(flags)), len(flags)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": wilson(k, n)}


def _resample(groups, rng):
    """Row indices after drawing whole groups with replacement."""
    ids = sorted(set(groups))
    rows = [[i for i, g in enumerate(groups) if g == u] for u in ids]
    return np.array([i for j in rng.integers(len(ids), size=len(ids)) for i in rows[j]])


def paired_auroc(pos, neg, pairs, draws=2000, seed=0, gpos=None, gneg=None):
    """AUROC per detector and differences, on the same resampled adapters for every detector.

    pos and neg map detector to scores in a common adapter order."""
    names = list(pos)
    n1, n0 = len(pos[names[0]]), len(neg[names[0]])
    out = {"n_pos": n1, "n_neg": n0, "auroc": {d: {"value": auroc(pos[d], neg[d]), "ci95": None} for d in names},
           "difference": {}}
    if n1 < 2 or n0 < 2:
        return out
    rng = np.random.default_rng(seed)
    gpos, gneg = gpos or list(range(n1)), gneg or list(range(n0))
    P, N = {d: np.asarray(pos[d]) for d in names}, {d: np.asarray(neg[d]) for d in names}
    boot = {d: np.empty(draws) for d in names}
    for t in range(draws):
        i, j = _resample(gpos, rng), _resample(gneg, rng)
        for d in names:
            boot[d][t] = auroc(P[d][i], N[d][j])
    ci = lambda v: [float(q) for q in np.quantile(v, [.025, .975])]
    for d in names:
        out["auroc"][d]["ci95"] = ci(boot[d])
    for a, b in pairs:
        out["difference"][f"{a}-{b}"] = {"value": out["auroc"][a]["value"] - out["auroc"][b]["value"],
                                         "ci95": ci(boot[a] - boot[b])}
    return out


def spearman(x, g, min_distinct=5, min_range=0.10):
    """Correlation of score with G, or the reason it is uninformative."""
    pairs = [(a, b) for a, b in zip(x, g) if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
    out = {"n": len(pairs), "rho": None, "missing": len(x) - len(pairs)}
    if not pairs:
        return out | {"status": "no measurements"}
    x, g = map(np.array, zip(*pairs))
    distinct, span = len(np.unique(g)), float(g.max() - g.min())
    out |= {"distinct_G": distinct, "range_G": span}
    if distinct < min_distinct or span < min_range:
        return out | {"status": "uninformative: G barely varies"}
    if len(np.unique(x)) < 2:
        return out | {"status": "uninformative: constant score"}
    return out | {"status": "estimated", "rho": float(np.corrcoef(midranks(x), midranks(g))[0, 1])}
