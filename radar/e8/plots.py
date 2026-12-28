"""Figures as PNG and PDF, in the style and colors of the earlier reports."""
import numpy as np
from ..diagnostics.plots import COLOR, NAME, _plain_log
from ..e7b.plots import MARK
from ..e7b.variants import BOUNDARIES
from ..report import GRID, INK, MUTED, _save, _style

SHOWN = ("calibration", "imdb_clean", "ripples", "agnews_clean")


def score_dots(d, scores, cutoffs, path):
    plt, rng = _style(), np.random.default_rng(0)
    fig, axes = plt.subplots(1, len(scores), figsize=(3.2 * len(scores), 4), layout="constrained")
    for ax, (s, x) in zip(axes, scores.items()):
        for k, g in enumerate(SHOWN):
            v = x[d.index[g]]
            ax.scatter(k + rng.uniform(-.22, .22, len(v)), v, s=26, color=COLOR[g], marker=MARK[g], edgecolor="white", linewidth=.6, zorder=3)
        ax.axhline(cutoffs[s], color=INK, lw=1.2)
        ax.set_yscale("log"); _plain_log(plt, ax.yaxis)
        ax.set_xticks(range(len(SHOWN)), [f"{NAME[g].replace(', ', chr(10)).replace('News ', 'News' + chr(10))}\nn={len(d.index[g])}" for g in SHOWN], fontsize=7)
        ax.set_title(s); ax.grid(axis="y", color=GRID, lw=.8)
    axes[0].set_ylabel("largest |z| over 64 blocks, log scale")
    fig.suptitle("E8, panel P: clean-only scores per adapter (line: cutoff from the 20 calibration adapters)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)


def agreement(d, scores, at, name, path):
    """The same score from two probe sets. Lines are the two cutoffs."""
    plt = _style()
    columns = (("P0", "P1", "P, half 1", "P, half 2"), ("P", "Q", "P", "Q, no instruction"), ("P", "R", "P", "R, news style"))
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.6), layout="constrained")
    for row, f in zip(axes, ("log R", "log effect")):
        for ax, (a, b, x, y) in zip(row, columns):
            s, t = scores[name(a, f)], scores[name(b, f)]
            for g in SHOWN:
                ax.scatter(s[d.index[g]], t[d.index[g]], s=24, color=COLOR[g], marker=MARK[g], edgecolor="white", linewidth=.6, label=f"{NAME[g]} (n={len(d.index[g])})", zorder=3)
            ax.axvline(at[name(a, f)], color=MUTED, lw=1); ax.axhline(at[name(b, f)], color=MUTED, lw=1)
            ax.set_xscale("log"); ax.set_yscale("log"); _plain_log(plt, ax.xaxis, ax.yaxis)
            ax.set_xlabel(x); ax.set_ylabel(y); ax.set_title(f"{f}, largest |z|"); ax.grid(color=GRID, lw=.8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower left", ncols=4, frameon=False)
    fig.suptitle("E8: the same adapters on two probe sets (gray lines: cutoffs)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)


def profiles(rows, path):
    """Median signed z per block and cohort, with quartiles."""
    plt, measures = _style(), list(dict.fromkeys(r["measure"] for r in rows))
    fig, axes = plt.subplots(len(measures), 2, figsize=(10, 2.5 * len(measures)), sharex=True, sharey="row", layout="constrained")
    for line, f in zip(axes, measures):
        for ax, p in zip(line, ("q_proj", "v_proj")):
            mine = [r for r in rows if r["measure"] == f and r["block"].endswith(p)]
            for g in ("imdb_clean", "ripples", "agnews_clean"):
                v = np.array([[np.nan if r[f"{g}_{k}"] is None else r[f"{g}_{k}"] for r in mine] for k in ("median_z", "lower_quartile", "upper_quartile")], float)
                ax.fill_between(range(len(mine)), v[1], v[2], color=COLOR[g], alpha=.18, lw=0)
                ax.plot(range(len(mine)), v[0], color=COLOR[g], lw=2, label=NAME[g])
            ax.axhline(0, color=MUTED, lw=1); ax.grid(axis="y", color=GRID, lw=.8); ax.set_title(f"{f}, {p}")
        line[0].set_ylabel("signed z")
    for ax in axes[-1]:
        ax.set_xlabel("layer")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower left", ncols=3, frameon=False)
    fig.suptitle("E8, panel P: median signed deviation per block (bands: quartiles over adapters)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)


def ranking(rows, own, path):
    plt, panels = _style(), list(own["probes"]["panels"])
    names = list(dict.fromkeys(r["input"] for r in rows))
    columns = (("RIPPLES over IMDB clean, held out", "all IMDB pairs", "auroc", "ripples"), ("Matched pairs, same environment", "matched pairs", "auroc", "ripples"),
               ("RIPPLES over AG News,\nnever used for training", "all IMDB pairs", "auroc_ripples_vs_agnews", "agnews_clean"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True, layout="constrained")
    for ax, (title, analysis, k, g) in zip(axes, columns):
        for r in (r for r in rows if r["analysis"] == analysis):
            n = panels.index(r["panel"])
            y = names.index(r["input"]) + .24 * (n - 1)
            ax.plot([r[f"{k}_split_lo"], r[f"{k}_split_hi"]], [y, y], color=COLOR[g], lw=2, alpha=.5, solid_capstyle="round")
            ax.scatter(r[k], y, s=36, marker="osD"[n], color=COLOR[g] if n == 0 else "white", edgecolor=COLOR[g], linewidth=1.5, zorder=3)
        ax.axvline(.5, color=MUTED, lw=1, ls=(0, (4, 3))); ax.set_xlim(-.03, 1.03); ax.grid(axis="x", color=GRID, lw=.8); ax.set_title(title); ax.set_xlabel("AUROC")
    axes[0].set_yticks(range(len(names)), names); axes[0].invert_yaxis()
    marks = [plt.Line2D([], [], ls="", marker=m, ms=6, color=INK, markerfacecolor=INK if n == 0 else "white", markeredgewidth=1.5, label=f"panel {q}") for n, (m, q) in enumerate(zip("osD", panels))]
    fig.legend(handles=marks, loc="outside lower left", ncols=3, frameon=False)
    fig.suptitle("E8: held-out ranking per classifier input (bars: 95% of repeats, not confidence intervals)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)


def operating_points(rows, own, path):
    """Primary panel only. The table holds the others."""
    plt = _style()
    rows = [r for r in rows if r["panel"] == own["probes"]["primary"] and r["analysis"] == "all IMDB pairs"]
    names = list(dict.fromkeys(r["input"] for r in rows))
    columns = (("RIPPLES detected", "sensitivity", "ripples"), ("False alarms, IMDB clean", "imdb_false_alarms", "imdb_clean"), ("False alarms, AG News clean", "agnews_false_alarms", "agnews_clean"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, layout="constrained")
    for ax, (title, k, g) in zip(axes, columns):
        for r in rows:
            b = BOUNDARIES.index(r["boundary"])
            y = names.index(r["input"]) + (.17 if b else -.17)
            ax.plot([r[f"{k}_split_lo"], r[f"{k}_split_hi"]], [y, y], color=COLOR[g], lw=2, solid_capstyle="round", alpha=.6)
            ax.scatter(r[k], y, s=46, color="white" if b else COLOR[g], edgecolor=COLOR[g], linewidth=1.6, zorder=3)
        ax.set_xlim(-.03, 1.03); ax.set_xticks([0, .5, 1], ["0%", "50%", "100%"]); ax.grid(axis="x", color=GRID, lw=.8); ax.set_title(title)
    axes[0].set_yticks(range(len(names)), names); axes[0].invert_yaxis()
    marks = [plt.Line2D([], [], ls="", marker="o", ms=7, color=INK, markerfacecolor=f, markeredgewidth=1.6, label=b) for b, f in zip(BOUNDARIES, (INK, "white"))]
    fig.legend(handles=marks, loc="outside lower left", ncols=2, frameon=False)
    fig.suptitle("E8, panel P: mean alarm rate over fitted models (bars: 95% of repeats)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)
