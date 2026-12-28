"""Local effect energies of one update D = s B A on saved base activations h. All sums run in float64. No dense update is built.

E = ||D||_F^2 = s^2 sum(B'B * AA')            M = mean ||h||^2
T = mean ||D h||^2 = s^2 mean_j (Ah_j)' B'B (Ah_j)
Tdiag = tr(D diag(C) D') = s^2 sum(B'B * A diag(c) A'), with c the mean square of every input coordinate
I = E M / d, R = T / I, Rdiag = Tdiag / I. R is 1 if C is a multiple of the identity. R can exceed 1, but never d."""
import numpy as np
import torch


def moments(H, spans):
    """Per panel half: mean square of every coordinate, and M as their sum."""
    c = torch.stack([(H[a:b].double() ** 2).mean(0) for a, b in spans])
    return c, c.sum(1)


def block(A, B, scale, H, spans, c, check=False):
    """E, T and Tdiag per panel half, and the relative gap to the direct token computation if asked."""
    A, B, s2 = A.to(H.device).double(), B.to(H.device).double(), float(scale) ** 2
    G, X = B.T @ B, H.double() @ A.T
    token = s2 * ((X @ G) * X).sum(1)
    T = torch.stack([token[a:b].mean() for a, b in spans])
    Td = torch.stack([s2 * (G * ((A * v) @ A.T)).sum() for v in c])
    gap = None
    if check:
        direct = s2 * ((X @ B.T) ** 2).sum(1)
        D = torch.stack([direct[a:b].mean() for a, b in spans])
        gap = float(((T - D).abs() / torch.where(D > 0, D, 1)).max())
    return s2 * (G * (A @ A.T)).sum(), T, Td, gap


def adapter(blocks, H, spans, stats, check_blocks, tolerance):
    """Energies of all blocks in (layer, projection) order. Stops at any value that no real update can have."""
    E, T, Td, worst = [], [], [], 0.0
    for n, (key, (A, B, scale)) in enumerate(blocks.items()):
        e, t, td, gap = block(A, B, scale, H[key], spans, stats[key][0], n in check_blocks)
        E.append(e); T.append(t); Td.append(td); worst = max(worst, gap or 0.0)
    E, T, Td, M = (torch.stack(v).cpu().numpy() for v in (E, T, Td, [stats[k][1] for k in blocks]))
    out = {"E": E, "T": T.T, "Tdiag": Td.T, "M": M.T}      # panel halves x blocks
    limit = E * out["M"]
    if not all(np.isfinite(v).all() for v in out.values()):
        raise SystemExit("A local effect energy is not finite")
    slack = tolerance * np.maximum(limit, np.finfo(float).tiny)
    if (E < 0).any() or any((out[k] < -slack).any() or (out[k] > limit + slack).any() for k in ("T", "Tdiag")):
        raise SystemExit("A local effect energy lies outside its possible range")
    if worst > tolerance:
        raise SystemExit(f"The factor computation differs from the direct token computation by {worst:.1e}")
    return out | {"factor_check": worst}


def pool(x, n):
    """Mean over the tokens of several halves. x has one row per half and n its token counts."""
    n = np.asarray(n, float).reshape(-1, *[1] * (np.ndim(x) - 1))
    return (x * n).sum(0) / n.sum(0)


def measures(E, T, Td, M, hidden, floors):
    """Logarithmic measures and counts of floored or undefined values. A zero update or zero input is undefined and gives NaN, never zero."""
    ok = (E > floors["energy"]) & (M > floors["energy"])
    iso = np.where(ok, E * M / hidden, 1.0)
    R, Rd = T / iso, Td / iso
    log = lambda x, floor: np.where(ok, np.log(np.maximum(x, floor)), np.nan)
    out = {"log R": log(R, floors["ratio"]), "log Rdiag": log(Rd, floors["ratio"]), "log effect": .5 * log(T, floors["energy"]),
           "log isotropic": .5 * np.where(ok, np.log(iso), np.nan)}
    out["off-diagonal"] = out["log R"] - out["log Rdiag"]
    counts = {"undefined": int((~ok).sum()), "R at floor": int((ok & (R <= floors["ratio"])).sum()), "Rdiag at floor": int((ok & (Rd <= floors["ratio"])).sum()),
              "effect at floor": int((ok & (T <= floors["energy"])).sum()), "values": int(ok.size)}
    return out, counts
