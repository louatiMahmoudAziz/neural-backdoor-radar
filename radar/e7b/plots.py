"""Figures as PNG and PDF, in the style and colors of the earlier diagnostics."""
import numpy as np
from ..diagnostics.plots import COLOR, NAME, _plain_log
from ..report import GRID, INK, MUTED, _save, _style
from .cutoffs import SHOWN
from .variants import BOUNDARIES

MARK = {"calibration": "P", "imdb_clean": "o", "ripples": "D", "agnews_clean": "s"}


def ranking(rows, own, path):
    """Held-out AUROC per input set. Bars show split variability."""
    plt = _style()
    names = [*own["variants"], own["baseline"]["E"]]
    panels = (("RIPPLES over IMDB clean, held out", "all IMDB pairs", "auroc", "ripples"), ("Matched pairs, same environment", "matched pairs", "auroc", "ripples"),
              ("RIPPLES over AG News,\nnever used for training", "all IMDB pairs", "auroc_ripples_vs_agnews", "agnews_clean"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True, layout="constrained")
    for ax, (title, analysis, k, g) in zip(axes, panels):
        for r in rows:
            if r["analysis"] == analysis:
                y = names.index(r["input"])
                ax.plot([r[f"{k}_split_lo"], r[f"{k}_split_hi"]], [y, y], color=COLOR[g], lw=2, solid_capstyle="round")
                ax.scatter(r[k], y, s=48, color=COLOR[g], edgecolor="white", zorder=3)
        ax.axvline(.5, color=MUTED, lw=1, ls=(0, (4, 3))); ax.set_xlim(-.03, 1.03); ax.grid(axis="x", color=GRID, lw=.8); ax.set_title(title); ax.set_xlabel("AUROC")
    axes[0].set_yticks(range(len(names)), names); axes[0].invert_yaxis()
    fig.suptitle("E7b: held-out ranking per classifier input (bars: 95% of repeats, not confidence intervals)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)


def operating_points(rows, own, path):
    plt = _style()
    names = [*own["variants"], own["baseline"]["E"]]
    panels = (("RIPPLES detected", "sensitivity", "ripples"), ("False alarms, IMDB clean", "imdb_false_alarms", "imdb_clean"), ("False alarms, AG News clean", "agnews_false_alarms", "agnews_clean"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, layout="constrained")
    for ax, (title, k, g) in zip(axes, panels):
        for r in rows:
            b = BOUNDARIES.index(r["boundary"])
            y = names.index(r["input"]) + (.17 if b else -.17)
            ax.plot([r[f"{k}_split_lo"], r[f"{k}_split_hi"]], [y, y], color=COLOR[g], lw=2, solid_capstyle="round", alpha=.6)
            ax.scatter(r[k], y, s=46, color="white" if b else COLOR[g], edgecolor=COLOR[g], linewidth=1.6, zorder=3)
        ax.set_xlim(-.03, 1.03); ax.set_xticks([0, .5, 1], ["0%", "50%", "100%"]); ax.grid(axis="x", color=GRID, lw=.8); ax.set_title(title)
    axes[0].set_yticks(range(len(names)), names); axes[0].invert_yaxis()
    marks = [plt.Line2D([], [], ls="", marker="o", ms=7, color=INK, markerfacecolor=f, markeredgewidth=1.6, label=b) for b, f in zip(BOUNDARIES, (INK, "white"))]
    fig.legend(handles=marks, loc="outside lower left", ncols=2, frameon=False)
    fig.suptitle("E7b: mean alarm rate over fitted models (bars: 95% of repeats)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)


def score_dots(d, scores, cutoffs, path):
    """Every adapter as one dot, with the frozen cutoff."""
    plt, rng = _style(), np.random.default_rng(0)
    fig, axes = plt.subplots(1, len(scores), figsize=(3.1 * len(scores), 4), layout="constrained")
    for ax, (s, x) in zip(axes, scores.items()):
        for k, g in enumerate(SHOWN):
            v = x[d.index[g]]
            ax.scatter(k + rng.uniform(-.22, .22, len(v)), v, s=26, color=COLOR[g], marker=MARK[g], edgecolor="white", linewidth=.6, zorder=3)
        ax.axhline(cutoffs[s], color=INK, lw=1.2)
        if min(x[d.index[g]].min() for g in SHOWN) > 0:
            ax.set_yscale("log"); _plain_log(plt, ax.yaxis)
        ax.set_xticks(range(len(SHOWN)), [f"{NAME[g].replace(', ', chr(10)).replace(' clean', chr(10) + 'clean', 1) if g == 'agnews_clean' else NAME[g].replace(', ', chr(10))}\nn={len(d.index[g])}" for g in SHOWN], fontsize=7)
        ax.set_title(s); ax.grid(axis="y", color=GRID, lw=.8)
    fig.suptitle("E7b: clean-only scores per adapter (line: frozen cutoff from the 20 calibration adapters)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)


def rotation(rows, summary, path):
    plt = _style()
    panels = (("ripples", "RIPPLES flagged"), ("held_out_clean", "held-out clean IMDB flagged"), ("agnews_clean", "AG News flagged"))
    color = {"ripples": COLOR["ripples"], "held_out_clean": COLOR["imdb_clean"], "agnews_clean": COLOR["agnews_clean"]}
    fig, axes = plt.subplots(4, len(summary), figsize=(3 * len(summary), 8), layout="constrained", squeeze=False)
    for c, s in enumerate(summary):
        mine = [r for r in rows if r["score"] == s["score"]]
        ax = axes[0, c]
        ax.hist([r["cutoff"] for r in mine], bins=20, color=COLOR["calibration"]); ax.axvline(s["frozen_cutoff"], color=INK, lw=1.5)
        ax.set_title(s["score"]); ax.set_xlabel("cutoff")
        for ax, (g, label) in zip(axes[1:, c], panels):
            n = s[f"{g}_n"]
            ax.bar(range(n + 1), np.bincount([r[f"{g}_flagged"] for r in mine], minlength=n + 1), color=color[g], width=.8)
            ax.axvline(s[f"{g}_frozen"], color=INK, lw=1.5); ax.set_xlim(-.7, n + .7); ax.set_xlabel(f"{label}, of {n}")
    for ax in axes[:, 0]:
        ax.set_ylabel("splits")
    fig.suptitle(f"E7b: {summary[0]['splits']} random clean calibration sets (black line: frozen original result)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)
