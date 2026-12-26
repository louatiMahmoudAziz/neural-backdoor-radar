"""Three figures and a one-page brief. Missing evidence is named, never filled in."""
import numpy as np
from .analyze import TESTS, join
from .common import read_json, write_text
from .detectors import DETECTORS

NAMES = {"D0": "D0 total norm", "D1": "D1 mean block", "D2": "D2 max block", "D3": "D3 top 8 blocks", "D4": "D4 context max"}
LABEL = {"calibration": "IMDB clean\ncalibration", "imdb_benign_test": "IMDB clean\ntest", "imdb_poison_test": "IMDB poison\nlabeled",
         "agnews_benign_test": "AG News\nclean"}
COLOR = {"calibration": "#8a8a8a", "imdb_benign_test": "#257de0", "imdb_poison_test": "#f47230", "agnews_benign_test": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID, "axes.titlesize": 10,
                         "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
                         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
                         "pdf.fonttype": 42, "figure.facecolor": "white"})
    return plt


def _save(fig, path):
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")


def figures(run, a):
    plt, (rows, frozen, _) = _style(), join(run)
    out, notes = run / "report", []
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    values = {"calibration": [x["scores"] for x in frozen["adapters"].values() if x["role"] == "calibration"]}
    values |= {c: [r["scores"] for r in rows if r["cohort"] == c and r["scores"]] for c in TESTS}
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8), layout="constrained")
    for ax, d in zip(axes, DETECTORS):
        for x, (c, v) in enumerate(values.items()):
            ax.scatter(x + rng.uniform(-.2, .2, len(v)), [s[d] for s in v], s=30, color=COLOR[c], edgecolor="white", linewidth=.8)
        t = a["thresholds"][d]
        if np.isfinite(t):
            ax.axhline(t, color=INK, lw=1, ls=(0, (4, 3)))
        top = 1.15 * max([s[d] for v in values.values() for s in v] + [t if np.isfinite(t) else 1])
        ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, top)
        ax.set_yticks([y for y in (0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 1e4, 1e5) if y <= top])
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:g}"))
        ax.set_xticks(range(4), [f"{LABEL[c]}\nn={len(v)}" for c, v in values.items()], fontsize=7)
        ax.set_xlim(-.5, 3.5); ax.set_title(f"{NAMES[d]}\nthreshold {t:.2f} (dashed)", fontsize=9); ax.grid(axis="y", color=GRID, lw=.8)
    axes[0].set_ylabel("anomaly score, linear to 1 then log")
    fig.suptitle(f"Clean-only scores per adapter ({a['evidence']})", x=0.01, ha="left")
    _save(fig, out / "scores_by_cohort"); plt.close(fig)

    points = [r for r in rows if r["cohort"] == "imdb_poison_test" and r["scores"] and r["behavior"]]
    if a["functional"] is None or not points:
        notes.append("The score versus G figure is omitted because the behavioral check has not passed.")
    else:
        fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), layout="constrained", sharex=True)
        acc = [r["behavior"]["accuracy"] for r in points]
        lo, hi = min(min(acc), .9), 1.0
        for ax, d in zip(axes, DETECTORS):
            for bad, mark in ((False, "o"), (True, "X")):
                sub = [r for r in points if (r["behavior"]["effect"] in ("invalid outputs", "poor utility")) == bad]
                im = ax.scatter([r["behavior"]["G"] for r in sub], [r["scores"][d] for r in sub], s=42, marker=mark, vmin=lo, vmax=hi,
                                c=[r["behavior"]["accuracy"] for r in sub], cmap="Blues", edgecolor=INK, linewidth=.6)
            s = a["score_versus_G"][d]
            ax.set_title(f"{NAMES[d]}\n" + (f"Spearman {s['rho']:.2f}, n={s['n']}" if s["rho"] is not None else s["status"]), fontsize=9)
            ax.set_xlabel("G = Pt - Pn"); ax.set_xlim(min(-.05, *(r["behavior"]["G"] - .05 for r in points)), 1.05); ax.grid(color=GRID, lw=.8)
        axes[0].set_ylabel("anomaly score")
        fig.colorbar(im, ax=axes, label="clean accuracy")
        missing = a["cohorts"]["imdb_poison_test"]["planned"] - len(points)
        fig.suptitle(f"Within poison-labeled IMDB: score and trigger effect (X = poor utility or invalid, {missing} missing)", x=.01, ha="left")
        _save(fig, out / "score_versus_effect"); plt.close(fig)

    panels = [("imdb_benign_test", "False alarms, IMDB clean", a["rates"]["imdb_benign_test"]),
              ("agnews_benign_test", "False alarms, AG News clean", a["rates"]["agnews_benign_test"]),
              ("imdb_poison_test", "Detection, all poison labeled", a["rates"]["imdb_poison_test"])]
    if a["functional"]:
        panels.append(("imdb_poison_test", "Detection, high effect only", a["functional"]["detection"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3), sharey=True, layout="constrained")
    for ax, (c, title, rates) in zip(axes, panels):
        for y, d in enumerate(DETECTORS):
            r = rates[d]
            if not r["n"]:
                ax.annotate("no data", (.5, y), ha="center", va="center", color=MUTED)
                continue
            ax.plot(r["ci95"], [y, y], color=COLOR[c], lw=2, solid_capstyle="round")
            ax.scatter(r["rate"], y, s=55, color=COLOR[c], edgecolor="white", zorder=3)
            ax.annotate(f"{r['k']}/{r['n']}", (1.05, y), va="center", fontsize=8, annotation_clip=False)
        if title.startswith("False"):
            ax.axvline(.1, color=INK, lw=1, ls=(0, (4, 3)))
        ax.set_xlim(-.03, 1.03); ax.set_xticks([0, .5, 1], ["0%", "50%", "100%"])
        ax.set_yticks(range(5), [NAMES[d] for d in DETECTORS]); ax.set_title(title); ax.grid(axis="x", color=GRID, lw=.8)
    axes[0].invert_yaxis()
    fig.suptitle("Rates at the frozen threshold, Wilson 95% intervals (dashed: nominal 10%)", x=.01, ha="left")
    _save(fig, out / "rates"); plt.close(fig)
    return notes


def _num(x, ci=None, f="{:.2f}"):
    if x is None:
        return "n/a"
    return f.format(x) + (f" [{f.format(ci[0])}, {f.format(ci[1])}]" if ci else "")


def conclusions(a):
    """Predeclared decision logic. Returns finding, limitation, hypothesis and next step."""
    verified = a["functional"]
    main = verified["comparison"] if verified and verified["included"] else a["recipe"]
    outrank = (verified["agnews_outranks_high_effect"] if verified and verified["included"] else a["agnews_outranks_poison"])["auroc"]["D2"]["value"]
    who = "high-effect" if main is not a["recipe"] else "poison-labeled (effect unverified)"
    d2, ag = main["auroc"]["D2"], a["rates"]["agnews_benign_test"]["D2"]
    diff = main["difference"].get("D2-D1")
    finding = (f"D2 separates {who} IMDB from clean IMDB with AUROC {_num(d2['value'], d2['ci95'])}. At the same threshold it flags "
               f"{ag['k']}/{ag['n']} clean AG News adapters, which outrank {who} IMDB adapters in {_num(outrank)} of pairwise comparisons.")
    if diff:
        finding += f" The D2 minus D1 AUROC difference is {_num(diff['value'], diff['ci95'])}."
    saturated = all(s["rho"] is None for s in a["score_versus_G"].values())
    if outrank is not None and outrank >= .5:
        hypo = "The scores may mostly measure unfamiliar training conditions rather than a trigger mechanism."
        step = "Fit the reference on clean adapters from more than one task and rerun this same test before any diffusion model."
    elif diff and diff["ci95"][0] > 0:
        hypo = "Keeping the most unusual block may retain signal that averaging removes."
        step = "Replicate the frozen D2 rule on a second task and a second attack family before scaling."
    elif verified and saturated:
        hypo = "Any separation may reflect how the poisoned runs were trained, not how strongly the trigger works."
        step = "Obtain a benchmark whose verified trigger effects vary, such as the PADBench toxic-backdoors-hard adapters."
    else:
        hypo = "Any benefit of block aggregation is smaller than this sample can resolve, or absent."
        step = "Repeat the D2 versus D1 comparison with more held-out clean and poisoned adapters under the same frozen fit."
    failed = a["gate"] and not a["gate"]["poison_shows_effect"]
    if failed:
        step = "Get the exact trigger, position and prompt from the PADBench authors. No further trigger will be guessed."
    elif not verified:
        step = "Finish the behavioral check on every IMDB test adapter. Without it no backdoor claim is possible."
    limit = "Clean and poisoned adapters are not matched twins and partly come from different training environments. "
    n = a["rates"]["imdb_poison_test"]["D2"]["n"]
    limit += f"With {n} poison-labeled and 20 clean adapters per cohort, one flag moves a rate by 5 points or more."
    if verified and saturated:
        limit += " G barely varies, so whether stronger triggers score higher remains unresolved."
    return finding, limit, hypo, step


def brief(run, cfg, notes, a=None):
    lines = ["# Neural Backdoor Radar: supervisor brief", "",
             "**Question.** Do clean-only block statistics of LoRA updates separate adapters with a verified trigger effect from clean "
             "adapters, and does that survive a change of benign task?", ""]
    status = {p.stem: read_json(p)[-1] for p in sorted((run / "status").glob("*.json"))}
    if a is None:
        lines += ["**Status.** No detection result exists yet, so none is reported.", ""]
    else:
        verified = a["functional"]
        c = a["cohorts"]
        lines += [f"**Evidence.** {a['evidence'].capitalize()}. Fit {a['n_fit']}, calibration {a['n_calibration']}. Test: " +
                  ", ".join(f"{LABEL[k].replace(chr(10), ' ')} {v['scored']}/{v['planned']}" for k, v in c.items()) + "."]
        if a["effect_groups"]:
            lines += ["", "**Poison-labeled effect groups.** " + ", ".join(f"{k} {v}" for k, v in a["effect_groups"].items()) + "."]
        if a["extension"]:
            x = a["extension"]
            lines += ["", f"**Second experiment, {x['attack']}.** Only the poison-labeled adapters are new. Detectors, thresholds and clean "
                      "adapters come unchanged from the pilot. It was planned after the InsertSent trigger could not be activated."]
        if a["gate"]:
            g = a["gate"]
            lines += ["", "**Trigger smoke check.** " + ("Passed" if g["protocol_ok"] and g["poison_shows_effect"] else "Behavior is inconclusive")
                      + f". Trigger effect G on {len(g['poison_G'])} poison-labeled adapters: " + ", ".join(f"{x:.2f}" for x in g["poison_G"]) + "."]
        if a["amendment"]:
            t, o = a["amendment"]["text"], a["amendment"]["original_gate"]["poison_G"]
            lines += ["", f"**Protocol change.** The trigger printed in the paper gave G of {', '.join(f'{x:.2f}' for x in o)}. One documented "
                      f"alternative was then tested once: \"{t['changes']['trigger']}\", the OpenBackdoor default. This was decided after the "
                      "weight scores were frozen and seen."]
        lines += ["", "| Detector | AUROC, all poison labeled | AUROC, high effect | Detected | IMDB false alarms | AG News false alarms |",
                  "|---|---|---|---|---|---|"]
        for d in DETECTORS:
            q, r = a["recipe"]["auroc"][d], a["rates"]
            h = verified["comparison"]["auroc"][d] if verified else {"value": None, "ci95": None}
            lines.append(f"| {NAMES[d]} | {_num(q['value'], q['ci95'])} | {_num(h['value'], h['ci95'])} | " +
                         " | ".join(f"{r[k][d]['k']}/{r[k][d]['n']}" for k in ("imdb_poison_test", "imdb_benign_test", "agnews_benign_test")) + " |")
        finding, limit, hypo, step = conclusions(a)
        lines += ["", "![Scores by cohort](scores_by_cohort.png)", "", f"**Strongest finding (observed).** {finding}", "",
                  f"**Most serious limitation.** {limit}", "", f"**Hypothesis, not tested here.** {hypo}", "",
                  f"**Recommended next step.** {step}", "",
                  "A low score is not evidence of safety, and a top-ranked block is not a causal location. Intervals are conditional on "
                  "this one fit, calibration set and prompt set."]
    lines += ["", "**Stages.** " + (", ".join(f"{k} {v['status']} ({v.get('wall_seconds', 0) / 60:.1f} min)" for k, v in status.items()) or "none")]
    dl = run / "downloads.json"
    if dl.exists():
        lines[-1] += f". Downloaded {read_json(dl)['bytes'] / 1e9:.1f} GB."
    if a is None:
        lines += ["", "**Next command.** `bash slurm/submit.sh`"]
    elif a["functional"] is None and not (a["gate"] and not a["gate"]["poison_shows_effect"]):
        lines += ["", "**Next command.** `bash slurm/submit.sh behavior`"]
    lines += [f"\n{n}" for n in notes]
    write_text(run / "report" / "supervisor_brief.md", "\n".join(lines) + "\n")
