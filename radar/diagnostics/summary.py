"""diagnostics_summary.md and .json, and a short console summary. It reports numbers and limits, and draws no conclusions."""
import json
from ..common import write_text
from .evaluate import undefined_to_none

NAMES = {"D0": "D0 total norm", "D1": "D1 mean block", "D2": "D2 max block", "D3": "D3 top 8 blocks", "D4": "D4 context max"}
SHORT = {"log_norm": "magnitude", "top_energy": "leading energy", "entropy": "entropy", "tail16": "residual energy"}


def _f(x, lo=None, hi=None):
    if x is None:
        return "n/a"
    return f"{x:.2f}" + (f" [{lo:.2f}, {hi:.2f}]" if lo is not None else "")


def _auc(r, c, ci=True):
    return _f(r[f"{c}_auroc"], *((r[f"{c}_lo"], r[f"{c}_hi"]) if ci else ()))


def _kn(r, g):
    return f"{r[f'{g}_k']}/{r[f'{g}_n']}" + (f" ({r[f'{g}_undefined']} undefined)" if r[f"{g}_undefined"] else "") if f"{g}_k" in r else "not calibrated"


def _table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows] + [""]


def _scores(rows, extra=False):
    head = ["Score", "A: RIPPLES over IMDB", "A, same setup", "B: AG News over IMDB", "C: RIPPLES over AG News", "D: InsertSent over IMDB", "S: AG News over InsertSent, same setup",
            "A minus D2", "RIPPLES flagged", "IMDB false alarms", "AG News false alarms"]
    return _table(head, [[r["score"], _auc(r, "A"), _auc(r, "A_env", False), _auc(r, "B", False), _auc(r, "C", False), _auc(r, "D", False), _auc(r, "S_env", False),
                          _f(r["A_minus_D2"], r["A_minus_D2_lo"], r["A_minus_D2_hi"]), _kn(r, "ripples"), _kn(r, "imdb_clean"), _kn(r, "agnews_clean")]
                         for r in rows])


def markdown(cfg, d, audit, table, e4, e5, e6, e7, files):
    n = {k: len(v) for k, v in d.index.items()}
    L = ["# Diagnostics E4 to E7", "", cfg["status"], "",
         f"Adapters: {n['fit']} clean fit, {n['calibration']} clean calibration. Test: {n['ripples']} verified RIPPLES, {n['imdb_clean']} clean IMDB, "
         f"{n['agnews_clean']} clean AG News, {n['insertsent']} InsertSent (poison-labeled, not verified, always separate).", "",
         "AUROC \"X over Y\" is the chance that X scores higher than Y. Orientation is never flipped. Brackets are 95% adapter bootstrap intervals, "
         "conditional on the frozen fit and calibration.", "",
         "## 1. Integrity and reproduction", "", f"{sum(c['ok'] for c in audit.checks)} of {len(audit.checks)} checks passed. Details are in `integrity_audit.json`.", ""]
    env = d.environment
    s2 = d.original["D2"]
    L += [f"- Lowest AG News D2 is {s2[d.index['agnews_clean']].min():.2f}. Highest RIPPLES D2 is {s2[d.index['ripples']].max():.2f}.",
          f"- Pairs from one recorded environment: {env['sizes']['pairs']} ({env['sizes']['ripples']} RIPPLES, {env['sizes']['imdb_clean']} clean IMDB).", "",
          "## 2. Original baseline, recomputed", ""]
    a = d.baseline["ripples"]["auroc"]
    L += _table(["Detector", "RIPPLES over IMDB", "Same environment pairs", "All pairs in the shared environments", "InsertSent over IMDB", "RIPPLES", "IMDB false alarms", "AG News false alarms"],
                [[NAMES[x], _f(a[x]["value"], *a[x]["ci95"]), _f(env["same environment pairs only"][x]), _f(env["all pairs inside the shared environments"][x]),
                  _f(d.baseline["insertsent"]["auroc"][x]["value"]), *(f"{d.rates[g][x]['k']}/{d.rates[g][x]['n']}" for g in ("ripples", "imdb_clean", "agnews_clean"))] for x in NAMES])
    L += ["## 3. E4: single features", "", "Features: " + ", ".join(f"`{k}` = {v}" for k, v in SHORT.items()) + ". `max_negative` is max(-z). `mean_signed` is descriptive.", ""]
    L += _scores(e4["discrimination"]) + ["D2 with one feature left out:", ""] + _scores(e4["ablation"])
    dom = {(r["population"], r["feature"]): r for r in e4["dominant"]}
    L += ["Feature that produces D2 (above / below the clean mean):", ""]
    pops = ("calibration", "imdb_clean", "ripples", "insertsent", "agnews_clean")
    L += _table(["Population", *(SHORT.get(f, f) for f in d.features)],
                [[g] + [f"{dom[g, f]['above_clean_mean']} / {dom[g, f]['below_clean_mean']}" for f in d.features] for g in pops])
    L += ["## 4. E5: structure of abnormality", "",
          f"Primary candidate: `relative_max` = max(b) - median(b). Excess measures use block score above {cfg['e5']['excess_baseline']:g}. They are undefined without any excess.", ""]
    L += _scores(e5["discrimination"])
    L += ["Medians per population:", ""]
    keys = ["D2", "median", "relative_max", "top8_share", "gini", "blocks_above_3", "blocks_above_clean_cut"]
    L += _table(["Population", *keys], [[g] + [_f(e5["medians"][k][g]) for k in keys] for g in pops])
    loc, order = e5["locations"], sorted(cfg["e5"]["layer_groups"], key=cfg["e5"]["layer_groups"].get)
    share = {k: loc["share_of_layers"][k] for k in order}
    L += ["Where the largest block score lies (statistical position, not a causal location). By layer count alone the shares would be " +
          ", ".join(f"{k} {v:.0%}" for k, v in share.items()) + ".", ""]
    L += _table(["Population", *share, "q", "v", "most common blocks"],
                [[g, *(loc[g]["layer_group"][k] for k in order), *(loc[g]["projection"][k] for k in "qv"), ", ".join(f"{b} ({c})" for b, c in loc[g]["most_common_blocks"])] for g in pops])
    L += ["## 5. E6: definition of normal", "", e6["split_note"], "",
          "Expected false alarms on one further exchangeable clean adapter: " +
          ", ".join(f"n={r['n']}: {r['expected_false_alarm']:.1%}" + ("" if r["rank"] else " (infinite cutoff)") for r in e6["resolution"]) + ".", ""]
    rng = lambda r, k: f"{r[k]:.2f} [{r[f'{k}_split_lo']:.2f}, {r[f'{k}_split_hi']:.2f}]"
    for part, title in (("E6A", "E6A, original reference, only the cutoff changes"), ("E6B", "E6B, the reference changes too")):
        L += [f"**{title}** (mean over splits and split range)", ""]
        L += _table(["Design", "Score", "Fit IMDB+AG", "Calibration IMDB+AG", "RIPPLES detected", "IMDB false alarms", "AG News false alarms", "RIPPLES over IMDB", "RIPPLES over AG News"],
                    [[f"{r['design']} ({r['budget'].split(',')[0]})", r["detector"], f"{r['fit_imdb']}+{r['fit_agnews']}", f"{r['calibration_imdb']}+{r['calibration_agnews']}",
                      rng(r, "ripples_rate"), rng(r, "imdb_clean_rate"), rng(r, "agnews_clean_rate"), _f(r["auroc_ripples_vs_imdb"]), _f(r["auroc_ripples_vs_agnews"])] for r in e6[part]])
    L += ["**Change in rate or AUROC between designs, D2** (means over the same splits)", ""]
    sg = lambda x: f"{x:+.2f}"
    L += _table(["Change", "Budget", "RIPPLES detected", "IMDB false alarms", "AG News false alarms", "RIPPLES over IMDB"],
                [[r["effect"], r["budget"].split(",")[0], *(sg(r[f"{k}_change"]) for k in ("ripples_rate", "imdb_clean_rate", "agnews_clean_rate", "auroc_ripples_vs_imdb"))]
                 for r in e6["contrasts"] if r["detector"] == "D2"])
    L += ["## 6. E7: supervised diagnostic", "", f"Ridge classifier, {cfg['e7']['folds']}-fold, {cfg['e7']['repeats']} repeats, fixed penalty {cfg['e7']['alpha_primary']}. "
          "AG News is never used for fitting. The adapter interval ignores refitting on new samples.", "",
          "A held-out AUROC well below 0.5 is not a reversed signal. It can happen when the groups barely differ, because holding out adapters shifts "
          "the training means the other way. Use the permutation p below to judge whether there is signal.", ""]
    main = [r for r in e7["supervised"] if r["primary"]]
    L += _table(["Inputs", "Number", "AUROC held out", "Minus D2", "Sensitivity", "Specificity", "RIPPLES over unseen AG News", "AG News called backdoor"],
                [[r["representation"], r["inputs"], _f(r["auroc"], r["auroc_adapter_lo"], r["auroc_adapter_hi"]), _f(r["auroc_minus_D2"], r["minus_D2_adapter_lo"], r["minus_D2_adapter_hi"]),
                  _f(r["sensitivity"]), _f(r["specificity"]), _f(r["auroc_ripples_vs_agnews_unseen"]), r["agnews_called_backdoor_in_most_models"]] for r in main])
    L += [f"D2 on the same adapters: AUROC {_f(main[0]['D2_auroc_same_pairs'])}, sensitivity {main[0]['D2_sensitivity']}, specificity {main[0]['D2_specificity']}, "
          f"RIPPLES over AG News {_f(main[0]['D2_auroc_ripples_vs_agnews'])}.", ""]
    perm, held = e7["permutation"].get("results", {}), [r for r in e7["environment_control"] if r["analysis"].startswith("held")]
    same = [r for r in e7["environment_control"] if r["analysis"].startswith("same")]
    out_env = [r for r in held if r["status"] == "ok"]
    envs = list(dict.fromkeys(r["held_out"] for r in out_env))
    if same:
        L += ["Control for the training environment. The last columns hold out one whole environment:", ""]
        by = {(r["representation"], r["held_out"]): r for r in out_env}
        L += _table(["Inputs", "Same-environment AUROC", "D2, same pairs", "Permutation mean", "Permutation p", "p, adjusted over inputs", *(f"held out `{e.split('/model')[0]}` ({by[same[0]['representation'], e]['positives']} vs {by[same[0]['representation'], e]['negatives']})" for e in envs)],
                    [[r["representation"], _f(r["auroc"], r["auroc_adapter_lo"], r["auroc_adapter_hi"]), _f(r["D2_auroc_same_pairs"]), _f(perm[r["representation"]]["null_mean"]), f"{perm[r['representation']]['p']:.3f}",
                      f"{perm[r['representation']]['p_adjusted_over_representations']:.3f}", *(_f(by[r["representation"], e]["auroc"]) for e in envs)] for r in same])
    for r in held:
        if r["status"] != "ok":
            L.append(f"- `{r['held_out']}`: {r['status']} ({r['positives']} RIPPLES, {r['negatives']} clean IMDB).")
    L += ["", "## 7. Environment confounds", ""]
    L += _table(list(table[0]), [list(r.values()) for r in table])
    where, twin = env["AG News environments shared with"], env["task change inside one setup"]
    L += ["AG News environments that also occur in: " + ", ".join(f"{k} {len(v)}" for k, v in where.items()) + ". Where that is 0, task and "
          "training setup change together and cannot be told apart.", "",
          f"The only task comparison inside one setup uses {twin['InsertSent']} InsertSent (IMDB) and {twin['AG News']} AG News adapters ({twin['pairs']} pairs). "
          "It was added while writing this code. InsertSent is poison-labeled and unverified, so it is not a clean control.", ""]
    L += _table(["Detector", "AG News over InsertSent, same environment", "InsertSent from AG News environments flagged"],
                [[NAMES[x], _f(twin["AUROC, AG News over InsertSent, same environment"][x]),
                  "{k}/{n}".format(**twin["InsertSent from AG News environments flagged"][x])] for x in NAMES])
    L += ["## 8. Limitations", ""]
    tested = len(e4["discrimination"]) + len(e4["ablation"]) + len(e5["discrimination"]) - 2
    L += [f"- Exploratory and post hoc. {tested} scores, {len(e6['E6A']) + len(e6['E6B'])} E6 lines and {len(e7['supervised'])} classifiers were examined without correction, except the permutation p over inputs.",
          "- One base model, one poisoned task and one verified attack. Every test adapter had been scored before these analyses were designed.",
          "- There are no verified malicious AG News adapters, so E6 shows false alarms there and nothing about detection on that task.",
          "- E6 reuses 20 AG News adapters. With 5 of them as a reference, standard deviations are very noisy.",
          "- E7 separates the observed groups. It does not show that the features encode backdoor function, and poisoned adapters may differ from clean ones in training.",
          "- An environment is a path and config schema, a proxy for machine and software. Matching on it does not make adapters twins.",
          "- A high block score is not a causal location, and a low score is not evidence of safety.", "", "## 9. Files", ""]
    return "\n".join(L + [f"- `{f}`" for f in files]) + "\n"


def console(d, audit, e4, e5, e6, e7):
    find = lambda rows, name: next(r for r in rows if r["score"] == name)
    line = lambda r: f"  {r['score']:<26} RIPPLES>IMDB {_f(r['A_auroc'])}  AG>IMDB {_f(r['B_auroc'])}  RIPPLES>AG {_f(r['C_auroc'])}  flagged {_kn(r, 'ripples')}, AG {_kn(r, 'agnews_clean')}"
    out = ["", "== Diagnostics summary (exploratory) ==", f"Audit: {sum(c['ok'] for c in audit.checks)}/{len(audit.checks)} checks passed", "E4, largest |z| of one feature"]
    out += [line(find(e4["discrimination"], n)) for n in ("D2", *(f"{f}:max_abs" for f in d.features))]
    out += ["E5"] + [line(find(e5["discrimination"], n)) for n in ("relative_max", "top8_share", "gini")]
    out += ["E6, D2 (mean over splits): RIPPLES detected / IMDB false alarms / AG News false alarms"]
    out += [f"  {r['design']:<36} fit {r['fit_imdb']}+{r['fit_agnews']:<3} {r['ripples_rate']:.2f} / {r['imdb_clean_rate']:.2f} / {r['agnews_clean_rate']:.2f}" for r in e6["E6B"] if r["detector"] == "D2"]
    out += ["E7, held-out AUROC, and against AG News that was never trained on"]
    out += [f"  {r['representation']:<30} {_f(r['auroc'])}  (D2 {_f(r['D2_auroc_same_pairs'])})  RIPPLES>AG {_f(r['auroc_ripples_vs_agnews_unseen'])}" for r in e7["supervised"] if r["primary"]]
    if not d.environment["AG News environments shared with"]["clean IMDB"]:
        out.append("WARNING: AG News shares no training environment with clean IMDB or RIPPLES. See section 7 before blaming the task.")
    undefined = [r["score"] for r in e5["discrimination"] if any(r.get(f"{g}_undefined") for g in ("ripples", "imdb_clean", "agnews_clean"))]
    if undefined:
        out.append(f"WARNING: undefined for some adapters and evaluated on the rest: {', '.join(undefined)}")
    return "\n".join(out)


def write_result(path, obj):
    write_text(path, json.dumps(undefined_to_none(obj), indent=1) + "\n")
