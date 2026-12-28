"""E5. Does the shape of abnormality inside an adapter say more than its largest value?"""
import collections
import numpy as np
from . import measures
from .e4 import GROUPS
from .evaluate import cut, write_csv


def clean_block_cuts(d, percent):
    """One cutoff per block from the 40 fit adapters, each scored against the other 39.

    Calibration and test adapters are not used, so counts above these cutoffs can be calibrated like any other score."""
    loo = measures.leave_one_out_blocks(d.of("F", "fit"))
    return np.array([cut(loo[:, k], percent)[0] for k in range(loo.shape[1])])


def locations(d, groups):
    """Position of the largest deviation and the spread of block scores over layers and projections."""
    block, feature, sign = measures.extremes(d.z)
    b = d.b.reshape(len(d.b), d.layers, 2)
    name = lambda l: next(g for g, (lo, hi) in groups.items() if lo <= l <= hi)
    rows = []
    for n, i in enumerate(d.ids):
        layer, proj = divmod(int(block[n]), 2)
        q, v = b[n, :, 0], b[n, :, 1]
        rows.append({"adapter": i, "population": d.population[n], "environment": d.env[n], "layer": layer, "projection": "qv"[proj],
                     "layer_group": name(layer), "feature": d.features[feature[n]], "sign": int(sign[n]), "D2": d.b[n].max()}
                    | {f"mean_{g}": b[n, lo:hi + 1].mean() for g, (lo, hi) in groups.items()}
                    | {"mean_q": q.mean(), "mean_v": v.mean(), "q_minus_v": (q - v).mean(), "q_v_imbalance": np.abs(q - v).mean(),
                       "adjacent_layer_change_q": np.abs(np.diff(q)).mean(), "adjacent_layer_change_v": np.abs(np.diff(v)).mean()})
    return rows


def location_summary(rows, d, groups):
    out = {}
    for g in GROUPS:
        r = [x for x in rows if x["population"] == g]
        out[g] = {"adapters": len(r), "layer_group": {k: sum(x["layer_group"] == k for x in r) for k in groups},
                  "projection": {k: sum(x["projection"] == k for x in r) for k in "qv"},
                  "most_common_blocks": collections.Counter(f"{x['layer']}.{x['projection']}" for x in r).most_common(3)}
    out["share_of_layers"] = {k: (hi - lo + 1) / d.layers for k, (lo, hi) in groups.items()}
    return out


def signed_profiles(d):
    """Median and quartiles over adapters of the signed deviation, per block and feature."""
    rows = []
    for g in GROUPS:
        z = d.of("z", g)
        q = np.quantile(z, [.25, .5, .75], axis=0)
        for k in range(z.shape[1]):
            for f, name in enumerate(d.features):
                rows.append({"population": g, "adapters": len(z), "layer": k // 2, "projection": "qv"[k % 2], "feature": name,
                             "median_z": q[1, k, f], "q25_z": q[0, k, f], "q75_z": q[2, k, f],
                             "share_of_adapters_above_mean": float((z[:, k, f] > 0).mean())})
    return rows


def layer_profiles(d):
    rows = []
    for g in GROUPS:
        q = np.quantile(d.of("b", g), [.25, .5, .75], axis=0)
        rows += [{"population": g, "adapters": len(d.index[g]), "layer": k // 2, "projection": "qv"[k % 2],
                  "median_b": q[1, k], "q25_b": q[0, k], "q75_b": q[2, k]} for k in range(q.shape[1])]
    return rows


def run(d, ev, cfg, out):
    c = cfg["e5"]
    s = measures.structure(d.b, c, clean_block_cuts(d, cfg["false_alarm_percent"]))
    signs = {}
    for k, name in enumerate(d.features):
        hi, lo = np.nanmax(d.z[:, :, k], 1), -np.nanmin(d.z[:, :, k], 1)
        signs |= {f"{name}_highest_z": hi, f"{name}_lowest_z": -lo}
    table = ev.table(s, s["D2"])
    for r in table:
        r["role"] = {"D2": "original baseline", c["primary_candidate"]: "primary candidate"}.get(r["score"], "exploratory")
    profile = [{"adapter": i, "population": d.population[n], "environment": d.env[n]} | {k: v[n] for k, v in (s | signs).items()}
               | {f"fraction_above_{t:g}": s[f"blocks_above_{t:g}"][n] / d.b.shape[1] for t in c["z_levels"]} for n, i in enumerate(d.ids)]
    where, signed, layers = locations(d, c["layer_groups"]), signed_profiles(d), layer_profiles(d)
    for name, rows in (("adapter_profiles", profile), ("discrimination", table), ("locations", where), ("signed_profiles", signed),
                       ("layer_profiles", layers)):
        write_csv(out / f"e5_{name}.csv", rows)
    from . import plots
    plots.block_heatmaps(d, out / "e5_block_heatmaps")
    plots.layer_profiles(d, c["layer_groups"], out / "e5_layer_profiles")
    plots.relative_scatter(d, s, out / "e5_relative_versus_D2")
    plots.concentration(d, s, out / "e5_concentration")
    med = lambda k, g: float(np.nanmedian(s[k][d.index[g]])) if not np.isnan(s[k][d.index[g]]).all() else None
    return {"discrimination": table, "locations": location_summary(where, d, c["layer_groups"]),
            "medians": {k: {g: med(k, g) for g in GROUPS} for k in s},
            "within": {g: {k: float(np.median([x[k] for x in where if x["population"] == g]))
                           for k in ("q_minus_v", "q_v_imbalance", "adjacent_layer_change_q", "adjacent_layer_change_v")} for g in GROUPS}}
