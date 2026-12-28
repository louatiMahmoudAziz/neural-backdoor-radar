"""E8A to E8C. Clean-only scores from local effects, their controls, and how much they depend on the probes.

Every coordinate is standardized on the 40 clean fit adapters. High always means unusual. No sign is chosen from results."""
import numpy as np
from .. import stats
from ..detectors import _center
from ..diagnostics.evaluate import COMPARISONS, SAME_ENV, compare, counts, counts_within, cut, flags, wins, write_csv
from . import energy

SHOWN = {"A": COMPARISONS["A"], "A_env": SAME_ENV["A_env"], "C": COMPARISONS["C"], "B": COMPARISONS["B"]}
RATED = ("ripples", "imdb_clean", "agnews_clean")
PRIMARY = ("log R", "log Rdiag", "log effect", "log isotropic")
AGGREGATES = {"max |z|": lambda z: np.abs(z).max(1), "max positive z": lambda z: z.max(1), "max negative z": lambda z: (-z).max(1), "mean signed z": lambda z: z.mean(1)}
VIEWS = ("P", "Q", "R", "P0", "P1")      # full panels and the two halves of P


def load(p, ids, segments, tokens):
    """Energies of the given adapters in their order: adapters x halves x blocks."""
    from ..common import file_sha256, read_json
    parts = {k: [] for k in ("E", "T", "Tdiag", "M")}
    for i in ids:
        f = p.out / "adapters" / f"{i}.npz"
        if file_sha256(f) != read_json(f.with_suffix(".json"))["npz_sha256"]:
            raise SystemExit(f"{f} changed after the extraction")
        with np.load(f) as d:
            for k in parts:
                parts[k].append(d[k])
    raw = {k: np.stack(v) for k, v in parts.items()}
    if (raw["M"] != raw["M"][:1]).any():
        raise SystemExit("Adapters were measured on different activations")
    return raw | {"segments": list(segments), "tokens": np.array(tokens)}


def views(raw, own):
    """All measures for the full panels and for each half. Halves are pooled as energies with token counts, never as logarithms."""
    out, counted = {}, {}
    for v in [f"{q}" for q in own["probes"]["panels"]] + [f"{q}{h}" for q in own["probes"]["panels"] for h in (0, 1)]:
        rows = [n for n, s in enumerate(raw["segments"]) if s == v or s[:-1] == v]
        n = raw["tokens"][rows]
        T, Td, M = (energy.pool(np.moveaxis(raw[k][:, rows], 1, 0), n) for k in ("T", "Tdiag", "M"))
        out[v], counted[v] = energy.measures(raw["E"], T, Td, M, own["model"]["hidden"], own["floors"])
        out[v] |= {"T": T, "Tdiag": Td, "M": M, "I": raw["E"] * M / own["model"]["hidden"], "U": np.where(raw["E"] > 0, T / np.where(raw["E"] > 0, raw["E"], 1), np.nan)}
    return out, counted


def deviations(x, rows):
    """Signed z against the given clean rows, and the usable blocks. A block that is undefined or constant there is masked for everyone."""
    mean, sd, ok = _center(x[rows])
    return np.where(ok, (x - np.where(ok, mean, 0)) / sd, np.nan), ok


def scalar(z, ok, how):
    """One number per adapter over the usable blocks. An undefined measurement in a usable block makes the adapter undefined."""
    return AGGREGATES[how](z[:, ok]) if ok.any() else np.full(len(z), np.nan)


class Comparison:
    """The bootstrap of the original analysis: same seed, same order of draws, adapters as units, all scores on the same draws."""
    def __init__(self, d, cfg):
        self.d, self.cfg, b, n = d, cfg, cfg["bootstrap"], {k: len(v) for k, v in d.index.items()}
        self.draws = {c: counts_within(d.of("env", p), d.of("env", q), b["draws"], b["seed"]) if c in SAME_ENV else counts(n[p], n[q], b["draws"], b["seed"])
                      for c, (p, q) in SHOWN.items()}

    def pairs(self, c, x):
        p, q = SHOWN[c]
        W, M = wins(x[self.d.index[p]], x[self.d.index[q]])
        return W, M * (self.d.of("env", p)[:, None] == self.d.of("env", q)[None]) if c in SAME_ENV else M

    def difference(self, x, y):
        """AUROC of x minus AUROC of y on the same pairs and draws."""
        out = {}
        for c in SHOWN:
            r = compare(*self.pairs(c, x), *self.draws[c], *self.pairs(c, y))
            lo, hi = r.get("difference_ci95") or (None, None)
            out |= {c: r.get("difference"), f"{c}_lo": lo, f"{c}_hi": hi}
        return out

    def row(self, x):
        out = {}
        for c in SHOWN:
            r = compare(*self.pairs(c, x), *self.draws[c])
            lo, hi = r["ci95"] or (None, None)
            out |= {f"{c}_auroc": r["value"], f"{c}_lo": lo, f"{c}_hi": hi, f"{c}_pairs": r["pairs"]}
        t, n = cut(x[self.d.index["calibration"]], self.cfg["false_alarm_percent"])
        out |= {"cutoff": t, "calibration_defined": n}
        for g in RATED:
            r = flags(x[self.d.index[g]], t)
            lo, hi = r["ci95"] or (None, None)
            out |= {f"{g}_flagged": r["k"], f"{g}_n": r["n"], f"{g}_undefined": r["undefined"], f"{g}_lo": lo, f"{g}_hi": hi}
        return out


def correlation(a, b, ranks=False):
    """Pearson, or Spearman with ranks. None if a side does not vary or fewer than three values exist."""
    good = ~(np.isnan(a) | np.isnan(b))
    a, b = a[good], b[good]
    if ranks and len(a):
        a, b = stats.midranks(a), stats.midranks(b)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else None


def summary_of(v):
    v = [x for x in v if x is not None]
    return {"median": float(np.median(v)), "min": min(v), "max": max(v), "n": len(v)} if v else {"median": None, "min": None, "max": None, "n": 0}


def isotropic_is_norm(d, seen, usable, own):
    """0.5 log I differs from the original log norm by a constant per block, so both must give the same z on every usable block without a floor."""
    old, ok = deviations(d.F[:, :, 0], d.index["fit"])
    worst = 0.0
    for v in VIEWS:
        z, good = seen[v, "log isotropic"], usable[v, "log isotropic"]
        if (good != ok).any():
            raise SystemExit("The isotropic control and the original log norm mask different blocks")
        worst = max(worst, float(np.nanmax(np.abs(z - old))) if ok.any() else 0.0)
    if worst > own["tolerance"]["log_norm_z"]:
        raise SystemExit(f"The isotropic control does not reproduce the original log norm, largest z difference {worst:.1e}")
    return {"largest_z_difference": worst, "blocks": int(ok.sum())}


def stability(d, seen, usable, scores):
    """P halves and the other panels: agreement of adapters for a fixed score, of adapters within a block, and of blocks within an adapter."""
    rows = []
    for a, b in (("P0", "P1"), ("P", "Q"), ("P", "R")):
        for f in PRIMARY[:3]:
            x, y, ok = seen[a, f], seen[b, f], usable[a, f] & usable[b, f]
            s, t = scores[f"{a} | {f} | max |z|"], scores[f"{b} | {f} | max |z|"]
            over = {g: (s[i] > cut(s[d.index["calibration"]], d.percent)[0], t[i] > cut(t[d.index["calibration"]], d.percent)[0]) for g, i in d.index.items() if g in RATED}
            block = summary_of([correlation(x[:, k], y[:, k]) for k in np.flatnonzero(ok)])
            row = {"first": a, "second": b, "measure": f, "score_spearman_all": correlation(s, t, True)}
            row |= {f"score_spearman_{g}": correlation(s[i], t[i], True) for g, i in d.index.items() if g in RATED}
            row |= {f"across_adapters_per_block_{k}": v for k, v in block.items()}
            row |= {f"profile_within_adapter_median_{g}": summary_of([correlation(x[j, ok], y[j, ok]) for j in i])["median"] for g, i in d.index.items() if g in RATED}
            row |= {f"{g}_flags_agree": f"{int((u == w).sum())}/{len(u)}" for g, (u, w) in over.items()}
            rows.append(row)
    return rows


def spectral_relation(d, seen, usable):
    """Correlation of the functional z with every original spectral z, per block inside one cohort, summarized over blocks."""
    rows = []
    for f in PRIMARY[:3]:
        for g in ("fit", *RATED):
            i = d.index[g]
            for k, name in enumerate(d.features):
                ok = usable["P", f] & d.ref["ok"][:, k]
                rows.append({"measure": f, "population": g, "adapters": len(i), "spectral_feature": name}
                            | summary_of([correlation(seen["P", f][i, b], d.z[i, b, k]) for b in np.flatnonzero(ok)]))
    return rows


def run(d, cfg, own, measured, counted, out):
    d.percent = cfg["false_alarm_percent"]
    seen, usable = {}, {}
    for v in VIEWS:
        for f in PRIMARY:
            seen[v, f], usable[v, f] = deviations(measured[v][f], d.index["fit"])
    same = isotropic_is_norm(d, seen, usable, own)
    old, ok = deviations(d.F[:, :, 0], d.index["fit"])
    scores = {"D2 (original)": d.b.max(1)} | {f"original log norm | {a}": scalar(old, ok, a) for a in AGGREGATES}
    scores |= {f"{v} | {f} | {a}": scalar(seen[v, f], usable[v, f], a) for v in VIEWS for f in PRIMARY for a in AGGREGATES}
    c = Comparison(d, cfg)
    table = [{"score": n, "view": n.split(" | ")[0], "primary": n.endswith("| max |z|") or n.startswith("D2")} | c.row(x) for n, x in scores.items()]
    name = lambda v, f: f"{v} | {f} | max |z|"
    contrasts = [{"score": name(v, a), "minus": b if b in scores else name(v, b)} | c.difference(scores[name(v, a)], scores[b if b in scores else name(v, b)])
                 for v in VIEWS for a, b in (("log effect", "log isotropic"), ("log R", "log Rdiag"), ("log R", "original log norm | max |z|"), ("log R", "D2 (original)"))]
    single = [{"adapter": d.ids[j], "population": d.population[j], "environment": d.env[j]} | {n: x[j] for n, x in scores.items()} for j in range(len(d.ids))]
    at = {r["score"]: r["cutoff"] for r in table}
    steady, relation = stability(d, seen, usable, scores), spectral_relation(d, seen, usable)
    label = lambda b: f"{b // 2}.{'qv'[b % 2]}_proj"
    profile = [{"measure": f, "block": label(b), "usable": bool(usable["P", f][b])} | {f"{g}_{q}": float(fn(seen["P", f][d.index[g], b])) if usable["P", f][b] else None
               for g in RATED for q, fn in (("median_z", np.median), ("lower_quartile", lambda x: np.quantile(x, .25)), ("upper_quartile", lambda x: np.quantile(x, .75)))}
               for f in PRIMARY[:3] for b in range(d.F.shape[1])]
    offdiagonal = [{"view": v, "population": g} | {k: float(q) for k, q in zip(("lower_quartile", "median", "upper_quartile"), np.nanquantile(measured[v]["off-diagonal"][i], [.25, .5, .75]))}
                   | {f"median {m}": float(np.nanmedian(measured[v][m][i])) for m in ("U",)} | {f"median {n}": float(np.exp(np.nanmedian(measured[v][m][i]))) for n, m in (("R", "log R"), ("Rdiag", "log Rdiag"))}
                   for v in ("P", "Q", "R") for g, i in d.index.items()]
    write_csv(out / "clean_scores.csv", table); write_csv(out / "clean_contrasts.csv", contrasts); write_csv(out / "clean_individual_scores.csv", single)
    write_csv(out / "clean_stability.csv", steady); write_csv(out / "clean_spectral_relation.csv", relation); write_csv(out / "clean_block_profiles.csv", profile)
    write_csv(out / "clean_utilization.csv", offdiagonal)
    from . import plots
    plots.score_dots(d, {f: scores[name("P", f)] for f in PRIMARY}, {f: at[name("P", f)] for f in PRIMARY}, out / "clean_score_dots")
    plots.agreement(d, scores, at, name, out / "clean_probe_agreement")
    plots.profiles(profile, out / "clean_block_profiles_plot")
    masks = {f"{v} | {f}": int((~usable[v, f]).sum()) for v in VIEWS for f in PRIMARY}
    return {"table": table, "contrasts": contrasts, "stability": steady, "spectral_relation": relation, "utilization": offdiagonal, "isotropic_equals_norm": same,
            "masked_blocks": masks, "floors": counted}
