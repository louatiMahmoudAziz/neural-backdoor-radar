"""Figures as PNG and PDF. Colors follow the population and stay the same in every figure."""
import numpy as np
from ..report import GRID, INK, MUTED, _save, _style

NAME = {"fit": "IMDB clean, fit", "calibration": "IMDB clean, calibration", "imdb_clean": "IMDB clean, test", "ripples": "RIPPLES, verified",
        "insertsent": "InsertSent, unverified", "agnews_clean": "AG News clean"}
COLOR = {"fit": "#c4c4c4", "calibration": "#8a8a8a", "imdb_clean": "#257de0", "ripples": "#f47230", "insertsent": "#8f5bd6", "agnews_clean": "#00916e"}
MARK = {"imdb_clean": "o", "ripples": "D", "insertsent": "^", "agnews_clean": "s"}
SHOWN = ("imdb_clean", "ripples", "insertsent", "agnews_clean")
COLUMNS = {"A": "RIPPLES over\nIMDB clean", "A_env": "RIPPLES over\nIMDB clean,\nsame setup", "B": "AG News over\nIMDB clean",
           "C": "RIPPLES over\nAG News", "D": "InsertSent over\nIMDB clean\n(unverified)",
           "S_env": "AG News over\nInsertSent,\nsame setup"}


def _plain_log(plt, *axes):
    """Ticks at 1, 2, 5 times powers of ten, written as ordinary numbers."""
    from matplotlib.ticker import LogLocator
    for axis in axes:
        axis.set_major_locator(LogLocator(subs=(1, 2, 5))); axis.set_minor_locator(plt.NullLocator())
        axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))


def _count(d, g):
    return f"{NAME[g]} (n={len(d.index[g])})"


def auroc_heatmap(rows, path, title):
    """Fixed 0 to 1 scale. White is 0.5."""
    from matplotlib.colors import LinearSegmentedColormap
    plt = _style()
    cmap = LinearSegmentedColormap.from_list("half", ["#1f5fae", "#f7f7f7", "#c2501a"])
    v = np.array([[np.nan if r[f"{c}_auroc"] is None else r[f"{c}_auroc"] for c in COLUMNS] for r in rows])
    fig, ax = plt.subplots(figsize=(8.4, .28 * len(rows) + 1.8), layout="constrained")
    im = ax.imshow(v, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for (y, x), a in np.ndenumerate(v):
        ax.text(x, y, "n/a" if np.isnan(a) else f"{a:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(a - .5) > .25 else INK)
    ax.set_xticks(range(len(COLUMNS)), COLUMNS.values(), fontsize=8); ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [r["score"] for r in rows], fontsize=8)
    bar = fig.colorbar(im, ax=ax, ticks=[0, .25, .5, .75, 1], shrink=.7)
    bar.ax.set_yticklabels(["0", "0.25", "0.5 no separation", "0.75", "1"], fontsize=8)
    ax.set_title(title + "\nOrientation is fixed: below 0.5 means the first group scores lower", fontsize=9)
    _save(fig, path); plt.close(fig)


def block_heatmaps(d, path):
    """Block scores per adapter with one logarithmic color scale for all populations."""
    from matplotlib.colors import LogNorm
    plt = _style()
    groups, top = ("calibration",) + SHOWN, max(2.0, float(d.b.max()))
    fig, axes = plt.subplots(len(groups), 2, figsize=(9, 9), layout="constrained", sharex=True,
                             height_ratios=[len(d.index[g]) for g in groups])
    for row, g in zip(axes, groups):
        i = d.index[g][np.argsort(-d.b[d.index[g]].max(1), kind="stable")]
        for p, ax in enumerate(row):
            im = ax.imshow(np.maximum(d.b[i][:, p::2], .1), aspect="auto", cmap="Blues", norm=LogNorm(.3, top), interpolation="nearest")
            ax.set_yticks([]); ax.set_title(f"{_count(d, g)}, {'qv'[p]}_proj", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("layer")
    bar = fig.colorbar(im, ax=axes, label="block score (largest |z| of four features), log scale", shrink=.6)
    _plain_log(plt, bar.ax.yaxis)
    fig.suptitle("E5: block scores, one row per adapter, sorted by D2", x=.01, ha="left")
    _save(fig, path); plt.close(fig)


def layer_profiles(d, groups, path):
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for p, ax in enumerate(axes):
        for g in ("calibration",) + SHOWN:
            q = np.quantile(d.of("b", g)[:, p::2], [.25, .5, .75], axis=0)
            ax.fill_between(range(d.layers), q[0], q[2], color=COLOR[g], alpha=.15, lw=0)
            ax.plot(q[1], color=COLOR[g], lw=2, label=_count(d, g))
        for lo, _ in sorted(groups.values())[1:]:
            ax.axvline(lo - .5, color=GRID, lw=1)
        ax.set_yscale("log"); _plain_log(plt, ax.yaxis); ax.set_xlabel("layer"); ax.set_title(f"{'qv'[p]}_proj"); ax.grid(axis="y", color=GRID, lw=.8)
    axes[0].set_ylabel("block score, median and quartiles")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.suptitle("E5: abnormality by layer (vertical lines: early, middle and late layers)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)


def relative_scatter(d, s, path):
    plt = _style()
    fig, ax = plt.subplots(figsize=(6, 4.6), layout="constrained")
    for g in SHOWN:
        i = d.index[g]
        ax.scatter(s["D2"][i], s["relative_max"][i], s=42, color=COLOR[g], marker=MARK[g], edgecolor="white", linewidth=.8, label=_count(d, g))
    ax.set_xscale("log"); ax.set_yscale("log"); _plain_log(plt, ax.xaxis, ax.yaxis); ax.grid(color=GRID, lw=.8); ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("D2: largest block score"); ax.set_ylabel("largest minus median block score")
    ax.set_title("E5: does subtracting the typical block help?")
    _save(fig, path); plt.close(fig)


def concentration(d, s, path):
    plt = _style()
    show = {"top1_share": "largest block's share", "top8_share": "top 8 blocks' share", "gini": "Gini coefficient",
            "excess_top8_share": "top 8 share of excess above 2", "blocks_above_3": "blocks with score above 3"}
    fig, axes = plt.subplots(1, len(show), figsize=(3 * len(show), 3.8), layout="constrained")
    rng = np.random.default_rng(0)
    for ax, (k, title) in zip(axes, show.items()):
        for x, g in enumerate(SHOWN):
            v = s[k][d.index[g]]
            v = v[~np.isnan(v)]
            ax.scatter(x + rng.uniform(-.2, .2, len(v)), v, s=28, color=COLOR[g], marker=MARK[g], edgecolor="white", linewidth=.7)
            if len(v):
                ax.plot([x - .3, x + .3], [np.median(v)] * 2, color=INK, lw=1.5)
        ax.set_xticks(range(len(SHOWN)), [f"{NAME[g].split(',')[0]}\nn={(~np.isnan(s[k][d.index[g]])).sum()}" for g in SHOWN], fontsize=7)
        ax.set_title(title, fontsize=9); ax.grid(axis="y", color=GRID, lw=.8)
    fig.suptitle("E5: concentration of abnormality inside each adapter (line: median)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)


def reference_rates(result, path):
    plt = _style()
    rows = [r | {"part": p} for p in ("E6A", "E6B") for r in result[p] if r["detector"] == "D2"]
    panels = {"ripples_rate": ("RIPPLES detected", "ripples"), "imdb_clean_rate": ("False alarms, IMDB clean", "imdb_clean"),
              "agnews_clean_rate": ("False alarms, AG News, held out (E6A 10, E6B 5 per split)", "agnews_clean")}
    fig, axes = plt.subplots(1, 3, figsize=(13, .32 * len(rows) + 1.4), sharey=True, layout="constrained")
    for ax, (k, (title, g)) in zip(axes, panels.items()):
        for y, r in enumerate(rows):
            ax.plot([r[f"{k}_split_lo"], r[f"{k}_split_hi"]], [y, y], color=COLOR[g], lw=2, solid_capstyle="round")
            ax.scatter(r[k], y, s=42, color=COLOR[g], edgecolor="white", zorder=3)
        ax.set_xlim(-.03, 1.03); ax.set_xticks([0, .5, 1], ["0%", "50%", "100%"]); ax.set_title(title if g == "agnews_clean" else f"{title} (n={rows[0][f'{g}_adapters']})")
        ax.grid(axis="x", color=GRID, lw=.8)
    axes[0].set_yticks(range(len(rows)), [f"{r['part']} {r['design']} | fit {r['fit_imdb']}+{r['fit_agnews']}, "
                                          f"cal {r['calibration_imdb']}+{r['calibration_agnews']}" for r in rows], fontsize=7)
    axes[0].invert_yaxis()
    fig.suptitle("E6: D2 under different definitions of normal (sizes are IMDB+AG News; bars: 95% of splits, not confidence intervals)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)


def supervised(rows, control, perm, path):
    plt = _style()
    main = [r for r in rows if r["primary"]]
    same = {r["representation"]: r for r in control if r["analysis"].startswith("same")}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True, layout="constrained")
    for y, r in enumerate(main):
        for ax, x in ((axes[0], r), (axes[1], same.get(r["representation"]))):
            if x is None:
                continue
            ax.plot([x["auroc_adapter_lo"], x["auroc_adapter_hi"]], [y, y], color=COLOR["ripples"], lw=2, solid_capstyle="round")
            ax.scatter(x["auroc"], y, s=48, color=COLOR["ripples"], edgecolor="white", zorder=3, label="classifier" if not y else None)
            ax.scatter(x["D2_auroc_same_pairs"], y, s=60, color=INK, marker="|", zorder=4, label="D2, same pairs" if not y else None)
        axes[2].scatter(r["auroc_ripples_vs_agnews_unseen"], y, s=48, color=COLOR["agnews_clean"], edgecolor="white", zorder=3)
    for ax, t in zip(axes, (f"RIPPLES over IMDB clean\n{main[0]['positives']} and {main[0]['negatives']} adapters", "same training setup only",
                            "RIPPLES over AG News,\nnever used for training")):
        ax.axvline(.5, color=MUTED, lw=1, ls=(0, (4, 3))); ax.set_xlim(-.03, 1.03); ax.set_title(t, fontsize=9); ax.grid(axis="x", color=GRID, lw=.8)
        ax.set_xlabel("AUROC, held out")
    axes[0].set_yticks(range(len(main)), [f"{r['representation']} ({r['inputs']})" for r in main]); axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower left", ncols=2, frameon=False, fontsize=8)
    fig.suptitle("E7: supervised diagnostic (bars: 95% adapter bootstrap; well below 0.5 is not a reversed signal)", x=.01, ha="left")
    _save(fig, path); plt.close(fig)
