"""Section 3. Why do scores that rank well raise few alarms? The scores, the frozen cutoffs, and how the cutoff depends on the clean split.

The clean reference stays the original 40 fit adapters. RIPPLES and AG News adapters are only ever evaluated."""
import collections
import numpy as np
from .. import stats
from ..diagnostics.evaluate import cut, wins, write_csv
from .reproduce import adapter_scores

SHOWN = ("calibration", "imdb_clean", "ripples", "agnews_clean")


def holders(x, rows, t):
    """Rows whose score equals the cutoff. More than one only if scores tie."""
    return [int(j) for j in rows if x[j] == t]


def against(pos, neg):
    W, _ = wins(pos, neg)
    return {"auroc": float(W.mean()), "wins": int((W == 1).sum()), "losses": int((W == 0).sum()), "ties": int((W == .5).sum())}


def frozen(d, scores, percent):
    """The original calibration and everything around its cutoff."""
    rows, top = [], []
    cal, name = d.index["calibration"], lambda j: {"adapter": str(d.ids[j]), "environment": str(d.env[j])}
    for s, x in scores.items():
        t, n = cut(x[cal], percent)
        order = sorted(cal, key=lambda j: (-x[j], d.ids[j]))
        row = {"score": s, "cutoff": t, "calibration_n": n, "cutoff_adapters": " ".join(str(d.ids[j]) for j in holders(x, cal, t))}
        for g in SHOWN:
            v = x[d.index[g]]
            row |= {f"{g}_min": float(v.min()), f"{g}_median": float(np.median(v)), f"{g}_max": float(v.max()), f"{g}_flagged": int((v > t).sum()), f"{g}_n": len(v)}
        for tag, g in (("test", "imdb_clean"), ("calibration", "calibration")):
            row |= {f"versus_clean_{tag}_{k}": v for k, v in against(x[d.index["ripples"]], x[d.index[g]]).items()}
        rows.append(row)
        top += [{"score": s, "rank_from_top": k + 1, "value": float(x[j]), "is_cutoff": bool(x[j] == t)} | name(j) for k, j in enumerate(order[:3])]
    return rows, top


def partitions(pool, size, splits, seed):
    """Deterministic random halves of the pooled clean adapters. Returns (calibration rows, held-out rows) per split."""
    out = []
    for r in range(splits):
        p = np.random.default_rng([seed, 2, r]).permutation(pool)
        out.append((np.sort(p[:size]), np.sort(p[size:])))
    return out


def rotation(d, scores, percent, own):
    """Exchange the roles of the calibration and clean test adapters. The rule and the rank stay as they are."""
    c, pool = own["rotation"], np.concatenate([d.index["calibration"], d.index["imdb_clean"]])
    parts = partitions(pool, c["calibration"], c["splits"], own["seed"])
    envs, rows, used = sorted(set(d.env[pool])), [], []
    tested, alerts, sets = collections.Counter(), collections.Counter(), collections.Counter()
    for r, (cal, test) in enumerate(parts):
        used.append({"split": r, "calibration": " ".join(map(str, d.ids[cal])), "evaluation": " ".join(map(str, d.ids[test])),
                     "original_calibration_adapters_in_calibration": int(np.isin(cal, d.index["calibration"]).sum())}
                    | {f"calibration_from {e}": int((d.env[cal] == e).sum()) for e in envs})
        for s, x in scores.items():
            t = cut(x[cal], percent)[0]
            row = {"split": r, "score": s, "cutoff": t, "cutoff_adapters": " ".join(str(d.ids[j]) for j in holders(x, cal, t))}
            for j in holders(x, cal, t):
                sets[s, j] += 1
            for g, i in (("ripples", d.index["ripples"]), ("held_out_clean", test), ("agnews_clean", d.index["agnews_clean"])):
                hit = x[i] > t
                row |= {f"{g}_flagged": int(hit.sum()), f"{g}_n": len(i)}
                for j, h in zip(i, hit):
                    tested[s, j] += 1; alerts[s, j] += int(h)
            rows.append(row)
    people = [{"score": s, "adapter": d.ids[j], "population": d.population[j], "environment": d.env[j], "value": x[j], "times_evaluated": tested[s, j],
               "times_flagged": alerts[s, j], "alert_frequency": alerts[s, j] / tested[s, j] if tested[s, j] else None,
               "times_in_calibration": c["splits"] - tested[s, j] if j in pool else None, "times_it_set_the_cutoff": sets[s, j] if j in pool else None}
              for s, x in scores.items() for j in [*pool, *d.index["ripples"], *d.index["agnews_clean"]]]
    return rows, used, people


def summarize(rows, first, people):
    """Distribution over splits, next to the frozen result. Percentiles describe split sensitivity only."""
    out = []
    for f in first:
        mine, line = [r for r in rows if r["score"] == f["score"]], {"score": f["score"], "splits": 0, "frozen_cutoff": f["cutoff"]}
        line["splits"] = len(mine)
        v = np.array([r["cutoff"] for r in mine])
        line |= {"cutoff_min": v.min(), "cutoff_p2.5": np.quantile(v, .025), "cutoff_median": np.median(v), "cutoff_p97.5": np.quantile(v, .975), "cutoff_max": v.max(),
                 "splits_with_cutoff_below_frozen": int((v < f["cutoff"]).sum()), "splits_with_cutoff_equal_frozen": int((v == f["cutoff"]).sum())}
        for g, was in (("ripples", "ripples"), ("held_out_clean", "imdb_clean"), ("agnews_clean", "agnews_clean")):
            k, n = np.array([r[f"{g}_flagged"] for r in mine]), mine[0][f"{g}_n"]
            line |= {f"{g}_n": n, f"{g}_frozen": f[f"{was}_flagged"], f"{g}_mean": k.mean(), f"{g}_p2.5": np.quantile(k, .025), f"{g}_median": np.median(k),
                     f"{g}_p97.5": np.quantile(k, .975), f"{g}_min": int(k.min()), f"{g}_max": int(k.max())}
        often = sorted((p for p in people if p["score"] == f["score"] and p["times_it_set_the_cutoff"]), key=lambda p: (-p["times_it_set_the_cutoff"], p["adapter"]))
        line["most_frequent_cutoff_adapters"] = [{k: p[k] for k in ("adapter", "population", "environment", "times_it_set_the_cutoff")} for p in often[:3]]
        out.append(line)
    return out


def run(d, cfg, own, out):
    pct = cfg["false_alarm_percent"]
    scores = adapter_scores(d, cfg, own["scores"])
    first, top = frozen(d, scores, pct)
    rows, used, people = rotation(d, scores, pct, own)
    summary = summarize(rows, first, people)
    at = {f["score"]: f["cutoff"] for f in first}
    single = [{"adapter": d.ids[j], "population": g, "environment": d.env[j]} | {s: x[j] for s, x in scores.items()} |
              {f"{s} flagged": bool(x[j] > at[s]) for s, x in scores.items()} for g in SHOWN for j in d.index[g]]
    setter = collections.defaultdict(list)
    for f in first:
        for i in f["cutoff_adapters"].split():
            setter[i].append(f["score"])
    where = dict(zip(map(str, d.ids), map(str, d.env)))
    who = [{"adapter": i, "environment": where[i], "sets_the_frozen_cutoff_of": s} for i, s in setter.items()]
    composition = {k: dict(sorted(collections.Counter(u[k] for u in used).items())) for k in used[0] if k.startswith(("calibration_from", "original_"))}
    for name, r in (("individual_scores", single), ("frozen", first), ("top_calibration", top), ("rotation_splits", used), ("rotation_results", rows),
                    ("rotation_adapters", people), ("rotation_summary", [{k: v for k, v in r.items() if not isinstance(v, list)} for r in summary])):
        write_csv(out / f"cutoffs_{name}.csv", r)
    from . import plots
    plots.score_dots(d, scores, at, out / "cutoffs_scores")
    plots.rotation(rows, summary, out / "cutoffs_rotation")
    return {"frozen": first, "top_calibration": top, "cutoff_setters": who, "rotation": summary, "split_composition": composition}
