"""E4. Which single feature separates verified backdoors, and which only follows a benign distribution change?"""
import itertools
import numpy as np
from .. import stats
from . import measures
from .evaluate import write_csv

GROUPS = ("fit", "calibration", "imdb_clean", "ripples", "insertsent", "agnews_clean")


def _spearman(x, y):
    x, y = stats.midranks(x), stats.midranks(y)
    return float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) and np.ptp(y) else np.nan


def correlations(d):
    """Spearman over adapters, inside one population. Blocks are never pooled as if they were adapters."""
    rows, top = [], measures.feature_scores(d.z, d.features)
    for g in GROUPS:
        z = d.of("z", g)
        for (i, a), (j, b) in itertools.combinations(enumerate(d.features), 2):
            r = np.array([_spearman(z[:, k, i], z[:, k, j]) for k in range(z.shape[1])
                          if not np.isnan(z[:, k, [i, j]]).any()])
            r = r[~np.isnan(r)]
            q = np.quantile(r, [.25, .5, .75]) if len(r) else [np.nan] * 3
            rows.append({"population": g, "adapters": len(z), "feature_1": a, "feature_2": b,
                         "signed_z_median_over_blocks": q[1], "signed_z_q25": q[0], "signed_z_q75": q[2], "blocks": len(r),
                         "max_abs_over_adapters": _spearman(top[f"{a}:max_abs"][d.index[g]], top[f"{b}:max_abs"][d.index[g]])})
    return rows


def dominant(d):
    """How often each feature, and each sign of it, produces D2."""
    rows, (_, feature, sign) = [], measures.extremes(d.z)
    a = np.where(np.isnan(d.z), -np.inf, np.abs(d.z)).argmax(2)
    for g in GROUPS:
        i = d.index[g]
        for k, name in enumerate(d.features):
            hit = feature[i] == k
            rows.append({"population": g, "feature": name, "adapters": len(i), "produces_D2": int(hit.sum()),
                         "above_clean_mean": int((hit & (sign[i] > 0)).sum()), "below_clean_mean": int((hit & (sign[i] < 0)).sum()),
                         "mean_share_of_blocks_dominated": float((a[i] == k).mean())})
    return rows


def run(d, ev, cfg, out):
    scores = {"D2": d.b.max(1)} | measures.feature_scores(d.z, d.features)
    descriptive = [f"{f}:mean_signed" for f in d.features]
    main = ev.table(scores, scores["D2"], descriptive)
    ablated = ev.table({"D2": scores["D2"]} | measures.ablations(d.z, d.features), scores["D2"])
    corr, dom = correlations(d), dominant(d)
    write_csv(out / "e4_feature_discrimination.csv", main)
    write_csv(out / "e4_feature_ablation.csv", ablated)
    write_csv(out / "e4_feature_correlations.csv", corr)
    write_csv(out / "e4_dominant_features.csv", dom)
    from .plots import auroc_heatmap
    auroc_heatmap(main + ablated[1:], out / "e4_feature_heatmap", "E4: AUROC of every single-feature score")
    return {"discrimination": main, "ablation": ablated, "correlations": corr, "dominant": dom}
