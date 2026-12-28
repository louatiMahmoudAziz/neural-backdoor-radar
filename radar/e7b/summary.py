"""e7b_summary.md and the console text. Numbers and limits only. The text states no finding."""
from ..diagnostics.summary import _f, _table
from .variants import BOUNDARIES

POP = {"ripples": "RIPPLES", "imdb_clean": "IMDB clean", "agnews_clean": "AG News clean"}


def _short(env):
    return f"`{env.split('/model')[0]} {env.split('/')[-1].split('|')[1].split()[0]} keys`" if "|" in env else f"`{env}`"


def _r(r, k):
    return _f(r[k], r[f"{k}_split_lo"], r[f"{k}_split_hi"])


def markdown(own, audit, rep, var, cut, files):
    req = [c for c in audit.checks if c["required"]]
    L = ["# E7b: sign, block identity and cutoffs", "", own["status"], "",
         f"{sum(c['ok'] for c in req)} of {len(req)} required integrity checks passed. InsertSent is excluded. Brackets are 2.5 to 97.5 percentiles over repeated splits "
         "of the same adapters, not confidence intervals. No significance is claimed.", "",
         "## 1. Reproduction of v1", "", f"Tolerance {rep['tolerance']['absolute']:g} absolute and relative.", ""]
    L += _table(["Check", "Rows", "Largest difference", "Agrees"], [[c["check"], c["rows"], f"{c['largest_absolute_difference']:.1e}", c["agrees"]] for c in rep["checks"]])
    L += _table(["v1 classifier", "AUROC held out", "RIPPLES over AG News", "Sensitivity", "Specificity", "Mean AG News false alarms"],
                [[r["representation"], f"{r['auroc']:.6f}", f"{r['auroc_ripples_vs_agnews_unseen']:.6f}", _f(r["sensitivity"]), _f(r["specificity"]), _f(r["agnews_called_backdoor_mean"])] for r in rep["classifiers"]])
    L += ["The mean rate counts all decisions. The majority counts adapters flagged by more than half of their models, from integer votes.", ""]
    L += _table(["v1 classifier", "Population", "Mean rate over models", "Strict majority", "Exact ties", "Majority as v1 counted it"],
                [[r["representation"], POP[r["population"]], f"{r['votes']}/{r['decisions']} = {r['mean_rate_over_models']:.4f}", f"{r['strict_majority']}/{r['adapters']}", r["exact_ties"], f"{r['counted_by_v1']}/{r['adapters']}"]
                 for r in rep["majority"] if r["representation"] in own["baseline"].values()])
    odd = [f"{r['representation']}, {POP[r['population']]}: {r['v1_differs']}" for r in rep["majority"] if r["v1_differs"]]
    L += ["Adapters that v1 counted wrongly because summed shares passed 0.5 at an exact tie (all six classifiers): " + ("; ".join(odd) if odd else "none") + ".", ""]

    L += ["## 2. Sign and block identity", "", f"All variants use the same 256 numbers per adapter except E, the same ridge and the same folds. {var['masked_coordinates']} of {var['coordinates']} coordinates "
          "are masked and set to 0. Sorting each feature removes the exact block and the link between features. It is not a pure test of position. Sorting whole blocks keeps the four features of a block together.", ""]
    rank = {(r["analysis"], r["input"]): r for r in var["ranking"]}
    strict = {(r["held_out"], r["input"]): r for r in var["strict_holdout"]}
    envs, names = list(dict.fromkeys(r["held_out"] for r in var["strict_holdout"])), [*own["variants"], own["baseline"]["E"]]
    at = lambda e: next(r for r in var["strict_holdout"] if r["held_out"] == e)
    L += _table(["Input", "RIPPLES over IMDB", "Matched pairs", *(f"Strict holdout {_short(e)} ({at(e)['ripples_n']} vs {at(e)['imdb_clean_n']})" for e in envs), "RIPPLES over AG News"],
                [[n, _r(rank["all IMDB pairs", n], "auroc"), _r(rank["matched pairs", n], "auroc"), *(_f(strict[e, n]["auroc"]) for e in envs), _r(rank["all IMDB pairs", n], "auroc_ripples_vs_agnews")] for n in names])
    a, b = (rank[k, own["reference_variant"]] for k in ("all IMDB pairs", "matched pairs"))
    L += [f"Pairs evaluated: {a['pairs_evaluated']}/{a['pairs_eligible']} and {b['pairs_evaluated']}/{b['pairs_eligible']} matched. Fewest comparisons of one pair: {a['fewest_comparisons_per_pair']} and {b['fewest_comparisons_per_pair']}.", "",
          "Change from F on identical folds (mean, split range, repeats higher / equal / lower):", ""]
    ch = {(r["analysis"], r["input"], r["measure"]): r for r in var["changes"]}
    cell = lambda r: f"{r['change']:+.3f} [{r['change_split_lo']:+.3f}, {r['change_split_hi']:+.3f}] ({r['repeats_higher']}/{r['repeats_equal']}/{r['repeats_lower']})"
    L += _table(["Input minus F", "RIPPLES over IMDB", "Matched pairs", "RIPPLES over AG News"],
                [[n, cell(ch["all IMDB pairs", n, "auroc"]), cell(ch["matched pairs", n, "auroc"]), cell(ch["all IMDB pairs", n, "auroc_ripples_vs_agnews"])] for n in names if n != own["reference_variant"]])
    worst = max(r["largest_change"] for r in var["controls"])
    L += [f"Controls passed: renaming coordinates, adapters and environments or reordering rows moves no decision score by more than {worst:.1e}.", ""]

    L += ["## 3. Ranking and cutoffs of clean-only scores", ""]
    cells = lambda r, g: f"{r[f'{g}_min']:.2f} / {r[f'{g}_median']:.2f} / {r[f'{g}_max']:.2f}"
    top = lambda s: ", ".join(f"{t['value']:.3f}{'*' if t['is_cutoff'] else ''}" for t in cut["top_calibration"] if t["score"] == s)
    L += _table(["Score", "Top 3 calibration (* cutoff)", "Clean test min / median / max", "RIPPLES min / median / max", "RIPPLES", "IMDB clean", "AG News"],
                [[r["score"], top(r["score"]), cells(r, "imdb_clean"), cells(r, "ripples"), *(f"{r[f'{g}_flagged']}/{r[f'{g}_n']}" for g in POP)] for r in cut["frozen"]])
    vs = lambda r, t: f"{r[f'versus_clean_{t}_auroc']:.6f} ({r[f'versus_clean_{t}_wins']}/{r[f'versus_clean_{t}_losses']}/{r[f'versus_clean_{t}_ties']})"
    L += _table(["Score", "AUROC, RIPPLES over clean test (wins/losses/ties)", "AUROC, RIPPLES over calibration (wins/losses/ties)"], [[r["score"], vs(r, "test"), vs(r, "calibration")] for r in cut["frozen"]])
    L += ["Calibration adapters that set the frozen cutoffs: " + "; ".join(f"`{w['adapter']}` {_short(w['environment'])}: {', '.join(w['sets_the_frozen_cutoff_of'])}" for w in cut["cutoff_setters"]) + ".", "",
          f"Role rotation: {cut['rotation'][0]['splits']} random 20/20 splits of the 40 calibration and clean test adapters, fixed reference. This is a sensitivity check. No split is selected and the frozen result stays.", ""]
    span = lambda r, g: f"{r[f'{g}_frozen']} | {r[f'{g}_mean']:.1f} [{r[f'{g}_p2.5']:.0f}, {r[f'{g}_p97.5']:.0f}] of {r[f'{g}_n']}".replace("|", "→")
    L += _table(["Score", "Cutoff: frozen", "median [range over splits]", "Splits below frozen cutoff", "RIPPLES flagged: frozen → mean", "Held-out clean: frozen → mean", "AG News: frozen → mean"],
                [[r["score"], f"{r['frozen_cutoff']:.3f}", f"{r['cutoff_median']:.3f} [{r['cutoff_p2.5']:.3f}, {r['cutoff_p97.5']:.3f}]", f"{r['splits_with_cutoff_below_frozen']}/{r['splits']}",
                  *(span(r, g) for g in ("ripples", "held_out_clean", "agnews_clean"))] for r in cut["rotation"]])

    L += ["## 4. Two operating points per fitted model", "", "The calibration cutoff applies the pilot's 10% rule to the scores of each fitted model on the clean calibration adapters, which train no classifier. "
          + "Rank used: " + ", ".join(f"{r['rank']} of {r['n']}" for r in var["resolution"]) + ". The rule does not make realized false alarm rates equal.", ""]
    ops = [r for r in var["operating_points"] if r["analysis"] == "all IMDB pairs"]
    for boundary in BOUNDARIES:
        L += [f"**{boundary[0].upper() + boundary[1:]}** (mean over models; adapters with a strict majority)", ""]
        maj = lambda r, g: f"{r[f'{g}_majority']}/{r[f'{g}_adapters']}" + (f", {r[f'{g}_ties']} tied" if r[f"{g}_ties"] else "")
        L += _table(["Input", "Sensitivity", "IMDB false alarms", "AG News false alarms", "RIPPLES", "IMDB clean", "AG News"],
                    [[r["input"], _r(r, "sensitivity"), _r(r, "imdb_false_alarms"), _r(r, "agnews_false_alarms"), *(maj(r, g) for g in ("ripples", "imdb_clean", "agnews"))]
                     for n in names for r in ops if r["boundary"] == boundary and r["input"] == n])
    L += ["Strict environment holdout, one model each (RIPPLES, IMDB clean, AG News flagged):", ""]
    n3 = lambda r: ", ".join(f"{r[f'{g}_flagged']}/{r[f'{g}_n']}" for g in ("ripples", "imdb_clean", "agnews"))
    by = {(r["held_out"], r["input"], r["boundary"]): r for r in var["strict_holdout"]}
    L += _table(["Input", *(f"{_short(e)}, {t}" for e in envs for t in ("boundary 0", "calibrated"))], [[n, *(n3(by[e, n, x]) for e in envs for x in BOUNDARIES)] for n in names])
    L += ["## 5. Limits", "", "- Same adapters as before, one attack, one base model, one poisoned task. Repeats reuse the same adapters.",
          "- AG News has no verified backdoor, so it shows false alarms and ranking against clean adapters only. Its task and training environment change together.",
          "- Variants differ in more than one property. A gap between two of them does not localize a backdoor or show a mechanism.",
          f"- The strict holdouts evaluate only {' and '.join(str(at(e)['ripples_n'] + at(e)['imdb_clean_n']) for e in envs)} IMDB adapters.", "- A low score is not evidence of safety.", "",
          "Files: " + ", ".join(f"`{f}`" for f in files) + "."]
    return "\n".join(L) + "\n"


def console(audit, rep, var, cut):
    req = [c for c in audit.checks if c["required"]]
    out = ["", "== E7b (exploratory) ==", f"Audit: {sum(c['ok'] for c in req)}/{len(req)} required checks passed. v1 reproduced: {all(c['agrees'] for c in rep['checks'])}",
           "Input: AUROC over IMDB / matched / over AG News"]
    m = {r["input"]: r for r in var["ranking"] if r["analysis"] == "matched pairs"}
    out += [f"  {r['input']:<34} {r['auroc']:.3f} / {m[r['input']]['auroc']:.3f} / {r['auroc_ripples_vs_agnews']:.3f}" for r in var["ranking"] if r["analysis"] == "all IMDB pairs"]
    out += ["Boundary: sensitivity / IMDB false alarms / AG News false alarms"]
    out += [f"  {r['input']:<34} {r['boundary']:<25} {r['sensitivity']:.2f} / {r['imdb_false_alarms']:.2f} / {r['agnews_false_alarms']:.2f}" for r in var["operating_points"] if r["analysis"] == "all IMDB pairs"]
    out += ["Clean-only score: frozen RIPPLES flagged, mean over rotated splits"]
    return "\n".join(out + [f"  {r['score']:<34} {r['ripples_frozen']}/{r['ripples_n']}, {r['ripples_mean']:.1f}" for r in cut["rotation"]])
