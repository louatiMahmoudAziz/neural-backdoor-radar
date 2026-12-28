"""Per-adapter measurements from the four saved features. NumPy only, no labels, no thresholds.

z has shape adapters x blocks x features. Blocks run q, v within each layer. High always means more abnormal, unless a name
says signed. An undefined value is NaN and stays NaN."""
import numpy as np
from ..detectors import _center

AGGREGATES = ("max_abs", "mean_abs", "max_positive", "max_negative", "mean_signed")


def reference(F):
    """Mean, sample SD and usable mask per block and feature, by the pilot's rule."""
    mean, sd, ok = _center(F)
    if not ok.any(1).all():
        raise ValueError("A block has no feature that varies across the reference adapters")
    return {"mean": mean, "sd": sd, "ok": ok}


def signed(F, ref):
    """Signed standardized deviations. Coordinates outside the usable mask are NaN."""
    return np.where(ref["ok"], (F - ref["mean"]) / ref["sd"], np.nan)


def _reduce(f, x, axis):
    """nan-aware reduction that returns NaN, without a warning, where nothing is defined."""
    none = np.isnan(x).all(axis)
    fill = {np.max: -np.inf, np.min: np.inf}.get(f)
    if fill is None:
        n = (~np.isnan(x)).sum(axis)
        return np.where(none, np.nan, np.nansum(x, axis) / np.where(n, n, 1))
    return np.where(none, np.nan, f(np.where(np.isnan(x), fill, x), axis))


def block_scores(z):
    """b = max over features of |z|, the original block score."""
    return _reduce(np.max, np.abs(z), 2)


def feature_scores(z, names):
    """Five aggregates over blocks for every single feature."""
    out = {}
    for k, name in enumerate(names):
        x = z[:, :, k]
        out |= {f"{name}:max_abs": _reduce(np.max, np.abs(x), 1), f"{name}:mean_abs": _reduce(np.mean, np.abs(x), 1),
                f"{name}:max_positive": _reduce(np.max, x, 1), f"{name}:max_negative": _reduce(np.max, -x, 1),
                f"{name}:mean_signed": _reduce(np.mean, x, 1)}
    return out


def ablations(z, names):
    """D2 with one feature left out."""
    return {f"D2 without {n}": _reduce(np.max, block_scores(np.delete(z, k, 2)), 1) for k, n in enumerate(names)}


def _ratio(a, b, tol):
    """a / b, NaN where b is zero within the tolerance."""
    good = np.abs(b) > tol
    return np.where(good, a / np.where(good, b, 1), np.nan)


def concentration(x, tol=1e-12, prefix=""):
    """How unevenly a nonnegative total is spread over blocks. All are NaN when the total is zero. High means concentrated.

    gini = sum (2i - n - 1) x_(i) / (n sum x), from 0 for equal blocks to 1 - 1/n for a single block.
    entropy_deficit = 1 - H / log n with H the entropy of the shares, from 0 to 1.
    hhi = sum of squared shares, from 1/n to 1."""
    n, total = x.shape[1], x.sum(1)
    p = _ratio(x, total[:, None], tol)
    s = np.sort(p, 1)
    h = -np.where(np.isnan(p), np.nan, p * np.log(np.where(p > 0, p, 1))).sum(1)
    return {prefix + "top1_share": s[:, -1], prefix + "top8_share": s[:, -8:].sum(1),
            prefix + "gini": (s * (2 * np.arange(1, n + 1) - n - 1)).sum(1) / n,
            prefix + "entropy_deficit": 1 - h / np.log(n), prefix + "hhi": (p ** 2).sum(1)}


def structure(b, cfg, block_cut):
    """Scalars describing how block scores are distributed inside one adapter. SD is the population SD over blocks."""
    tol = cfg["zero_tolerance"]
    top, med, mean = b.max(1), np.median(b, 1), b.mean(1)
    mad = np.median(np.abs(b - med[:, None]), 1)
    q1, q3 = np.quantile(b, [.25, .75], axis=1)
    excess = np.maximum(b - cfg["excess_baseline"], 0)
    out = {"D2": top, "relative_max": top - med, "max_minus_mean": top - mean, "max_over_median": _ratio(top, med, tol),
           "robust_max": _ratio(top - med, 1.4826 * mad, tol), "mean": mean, "median": med, "sd": b.std(1), "mad": mad, "iqr": q3 - q1}
    out |= concentration(b, tol)
    out |= {f"blocks_above_{t:g}": (b > t).sum(1).astype(float) for t in cfg["z_levels"]}
    out["blocks_above_clean_cut"] = (b > block_cut).sum(1).astype(float)
    out["excess_total"] = excess.sum(1)
    return out | concentration(excess, tol, "excess_")


def leave_one_out_blocks(F):
    """Block scores of each reference adapter against the other reference adapters, so none is scored by its own fit."""
    keep = ~np.eye(len(F), dtype=bool)
    return np.concatenate([block_scores(signed(F[i:i + 1], reference(F[k]))) for i, k in enumerate(keep)])


def extremes(z):
    """The coordinate behind D2: block index, feature index and sign. Ties go to the first coordinate, as in the pilot."""
    a = np.where(np.isnan(z), -np.inf, np.abs(z)).reshape(len(z), -1)
    block, feature = np.unravel_index(a.argmax(1), z.shape[1:])
    return block, feature, np.sign(z[np.arange(len(z)), block, feature]).astype(int)
