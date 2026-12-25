"""D0 to D4. All parameters come from clean fit adapters. High always means unusual."""
import numpy as np

SD_FLOOR = 1e-8
DETECTORS = ("D0", "D1", "D2", "D3", "D4")


def _center(X):
    """Mean, sample SD and usable mask over adapters. Unusable coordinates get SD 1 and are masked."""
    mean, sd = X.mean(0), X.std(0, ddof=1)
    ok = np.isfinite(sd) & (sd >= SD_FLOOR)
    return mean, np.where(ok, sd, 1.0), ok


def neighbours(n_layers, n_proj=2):
    """Same projection in adjacent layers, then the other projection in the same layer. Never the target."""
    out = []
    for l in range(n_layers):
        for p in range(n_proj):
            out.append([m * n_proj + p for m in (l - 1, l + 1) if 0 <= m < n_layers]
                       + [l * n_proj + q for q in range(n_proj) if q != p])
    return out


def _ridge_fit(X, Y, alpha):
    mx, sx, ox = _center(X)
    my, sy, oy = _center(Y)
    Z, T = (X - mx) / sx * ox, (Y - my) / sy * oy
    W = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ T)
    return {"mx": mx, "sx": sx, "ox": ox, "my": my, "sy": sy, "W": W}


def _ridge_predict(m, X):
    # T is centered, so the intercept in original units is my. A constant target predicts its mean.
    return ((X - m["mx"]) / m["sx"] * m["ox"]) @ m["W"] * m["sy"] + m["my"]


def folds(groups, k, seed):
    """Assign whole groups to k folds after a seeded shuffle, always filling the smallest fold."""
    ids = sorted(set(groups))
    if len(ids) < k:
        raise ValueError(f"{len(ids)} groups cannot fill {k} folds")
    size = {g: list(groups).count(g) for g in ids}
    load, where = [0] * k, {}
    for i in np.random.default_rng(seed).permutation(len(ids)):
        f = int(np.argmin(load))
        where[ids[i]] = f
        load[f] += size[ids[i]]
    return np.array([where[g] for g in groups])


def _context(F, idx):
    return F[:, idx].reshape(len(F), -1)


def fit(F, fro, groups=None, alpha=10.0, k=5, seed=0):
    """F is adapters x blocks x features, fro is adapters x blocks. Clean fit adapters only."""
    n, blocks, _ = F.shape
    mean, sd, ok = _center(F)
    if not ok.any():
        raise ValueError("No feature varies across the fit adapters")
    if not ok.any(1).all():
        raise ValueError(f"Blocks without a usable feature: {np.flatnonzero(~ok.any(1)).tolist()}")
    total = np.log(np.maximum(np.sqrt((fro ** 2).sum(1)), 1e-12))
    m0, s0, ok0 = _center(total[:, None])
    if not ok0[0]:
        raise ValueError("The total norm does not vary across the fit adapters")
    fold = folds(groups if groups is not None else list(range(n)), k, seed)
    near, ridge, res = neighbours(blocks // 2), [], np.zeros_like(F)
    for b in range(blocks):
        X, Y = _context(F, near[b]), F[:, b]
        for f in range(k):
            train = fold != f
            res[~train, b] = Y[~train] - _ridge_predict(_ridge_fit(X[train], Y[train], alpha), X[~train])
        ridge.append(_ridge_fit(X, Y, alpha))
    rmean, rsd, rok = _center(res)
    return {"mean": mean, "sd": sd, "ok": ok, "m0": m0[0], "s0": s0[0], "near": near, "ridge": ridge,
            "rmean": rmean, "rsd": rsd, "rok": rok & ok, "fold": fold,
            "dropped": int((~ok).sum()), "dropped_residual": int((~(rok & ok)).sum())}


def score(model, F, fro):
    """Return {detector: scores} and, for D2 and D4, the top block and feature index per adapter."""
    z = np.where(model["ok"], np.abs((F - model["mean"]) / model["sd"]), -np.inf)
    b = z.max(2)
    total = np.log(np.maximum(np.sqrt((fro ** 2).sum(1)), 1e-12))
    pred = np.stack([_ridge_predict(model["ridge"][i], _context(F, model["near"][i])) for i in range(F.shape[1])], 1)
    r = np.where(model["rok"], np.abs((F - pred - model["rmean"]) / model["rsd"]), -np.inf)
    rb = r.max(2)
    if not np.isfinite(rb).all():
        raise ValueError("A block has no usable conditional residual")
    scores = {"D0": np.abs((total - model["m0"]) / model["s0"]), "D1": b.mean(1), "D2": b.max(1),
              "D3": np.sort(b, 1)[:, -8:].mean(1), "D4": rb.max(1)}
    top = {name: [tuple(int(v) for v in np.unravel_index(a.argmax(), a.shape)) for a in arr]
           for name, arr in (("D2", z), ("D4", r))}
    return scores, top, b


def threshold(calibration, percent=10):
    """The ceil((n+1)(1-a))-th smallest clean score, or +inf when that rank exceeds n. Flag strictly above."""
    c = np.sort(np.asarray(calibration, dtype=float))
    rank = -(-(len(c) + 1) * (100 - percent) // 100)
    return float(c[rank - 1]) if rank <= len(c) else float("inf")
