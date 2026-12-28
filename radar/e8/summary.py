"""e8_summary.md. Numbers, and statements that follow from rules fixed in the config before the run."""
from ..diagnostics.summary import _f, _table
from ..e7b.summary import _r, _short
from ..e7b.variants import BOUNDARIES
from .functional import PRIMARY
from .supervised import NAMES

ALL, MATCHED = "all IMDB pairs", "matched pairs"


def readings(own, clean, sup):
    """Fixed wording for the possible outcomes. Limits come from the config, not from the data."""
    q, out = own["reading"], []
    first = own["probes"]["primary"]
    table = {r["score"]: r for r in clean["table"]}
    score = lambda f, v=first: table[f"{v} | {f} | max |z|"]
    diff = {(r["score"], r["minus"]): r for r in clean["contrasts"]}
    name = lambda f: f"{first} | {f} | max |z|"

    def gap(a, b):
        r = diff[name(a), b if "|" in b or b.startswith("D2") else name(b)]
        return r["A"], r["A_lo"], r["A_hi"]

    text = lambda g: f"{g[0]:+.2f} [{g[1]:+.2f}, {g[2]:+.2f}]"
    g = gap("log effect", "log isotropic")
    out.append(f"**Raw effect against its norm control.** AUROC difference {text(g)}. " + (
        "The raw local effect ranks RIPPLES above clean IMDB better than the isotropic control." if g[1] > 0 else
        "The raw local effect ranks worse than the isotropic control." if g[2] < 0 else
        "The interval includes 0, so this score has not shown directional information beyond the norm."))
    g = gap("log R", "log Rdiag")
    out.append(f"**Full against diagonal activations, clean-only.** AUROC difference {text(g)}. " + (
        "The interval excludes 0." if g[1] > 0 or g[2] < 0 else "The interval includes 0. Any signal in log R may come from the scale of single input coordinates."))

    ops = {(r["panel"], r["input"], r["boundary"]): r for r in sup["operating_points"] if r["analysis"] == ALL}
    rank = {(r["panel"], r["analysis"], r["input"]): r for r in sup["ranking"]}
    good = {"auroc": 1, "auroc_ripples_vs_agnews": 1}
    for b in BOUNDARIES:
        good |= {f"{b}: sensitivity": 1, f"{b}: imdb_false_alarms": -1, f"{b}: agnews_false_alarms": -1}
    con = {(r["panel"], r["analysis"], r["input"], r["minus"], r["measure"]): r["change"] for r in sup["contrasts"]}
    verdicts = {}
    for panel in own["probes"]["panels"]:
        better = worse = 0
        for k, sign in good.items():
            v = [sign * con[panel, ALL, "F+U", other, k] for other in ("F+norm", "F+Udiag")]
            better += min(v) > q["margin"]; worse += min(v) < -q["margin"]
        verdicts[panel] = (better, worse)
    listed = ", ".join(f"{p}: {b} better, {w} worse" for p, (b, w) in verdicts.items())
    steady = all(b > 0 and w == 0 for b, w in verdicts.values())
    out.append(f"**F+U against both 320-number controls.** Of {len(good)} measures, better than both by more than {q['margin']:g}, or worse than one by more than {q['margin']:g}: {listed}. " + (
        "This is consistent over the panels. It is preliminary evidence that alignment with the input activations is useful in this benchmark, not proof of a mechanism." if steady else
        "This is not a consistent gain, so complementary functional information is not shown."))
    f = rank[first, ALL, "F"]
    if min(f["auroc"], f["auroc_ripples_vs_agnews"]) >= q["ceiling"]:
        out.append(f"**Ceiling.** F already ranks at {f['auroc']:.3f} and {f['auroc_ripples_vs_agnews']:.3f}. A missing gain in AUROC can be a ceiling effect. "
                   "The alarm rates and U alone say more here.")
    u, w = rank[first, ALL, "U"], rank[first, ALL, "Udiag"]
    near = all(abs(u[k] - w[k]) <= q["similar"] for k in ("auroc", "auroc_ripples_vs_agnews"))
    out.append(f"**U against Udiag, trained.** {u['auroc']:.2f} and {w['auroc']:.2f} against IMDB, {u['auroc_ripples_vs_agnews']:.2f} and {w['auroc_ripples_vs_agnews']:.2f} against AG News. " + (
        "They are similar, so the information may lie in the scale of single coordinates." if near else "They differ. They are still not two independent physical effects."))
    spans = {"log R over the P halves": [score("log R", v)["A_auroc"] for v in ("P0", "P1")], "log R over P, Q and R": [score("log R", v)["A_auroc"] for v in ("P", "Q", "R")],
             "U over P, Q and R against IMDB": [rank[p, ALL, "U"]["auroc"] for p in own["probes"]["panels"]],
             "U over P, Q and R against AG News": [rank[p, ALL, "U"]["auroc_ripples_vs_agnews"] for p in own["probes"]["panels"]]}
    moved = [f"{k} ({min(v):.2f} to {max(v):.2f})" for k, v in spans.items() if max(v) - min(v) > q["panel_change"]]
    out.append("**Probe dependence.** " + (f"AUROC changes by more than {q['panel_change']:g} for " + "; ".join(moved) + ". The result depends on the probes, and P stays the primary panel."
                                          if moved else f"No AUROC of log R or U changes by more than {q['panel_change']:g} between P halves or panels."))
    fails = []
    for b in BOUNDARIES:
        r = ops[first, "F+U", b]
        if r["sensitivity"] < q["min_sensitivity"] or max(r["imdb_false_alarms"], r["agnews_false_alarms"]) > q["max_false_alarm"]:
            fails.append(f"{b}: {_f(r['sensitivity'])} detected, false alarms {_f(r['imdb_false_alarms'])} IMDB and {_f(r['agnews_false_alarms'])} AG News")
    out.append("**Decisions.** " + ("F+U is not operationally successful at " + "; ".join(fails) + "." if fails else
               "F+U meets the fixed limits at both boundaries on these adapters. This is not an independent validation."))
    return out


def markdown(own, audit, probes, prepared, extracted, clean, sup, parity, gpu, files):
    req = [c for c in audit["checks"] if c["required"]]
    first, table = own["probes"]["primary"], {r["score"]: r for r in clean["table"]}
    L = ["# E8: local effects on activations of the trusted base", "", own["status"], "",
         f"{sum(c['ok'] for c in req)} of {len(req)} required integrity checks passed. F equals the stored E7b result in {sum(c['agrees'] for c in parity)} of {len(parity)} comparisons "
         f"(largest difference {max(c['largest_absolute_difference'] for c in parity):.0e}). 114 adapters: 40 fit, 20 calibration, 20 test IMDB clean, 20 AG News clean, 14 verified RIPPLES. "
         "InsertSent and smoke adapters are not measured. No adapter was executed.", "",
         "R compares the effect of an update on real base activations with its effect on inputs of equal energy in all directions. Rdiag uses only the scale of each input coordinate. "
         "These are effects on frozen base states, not the behavior of the adapted model.", "", "## Reading", ""]
    L += [x for r in readings(own, clean, sup) for x in (f"- {r}",)] + [""]
    L += ["## 1. Clean-only scores", "", "Score: largest |z| over blocks against the 40 clean fit adapters. Brackets: 95% bootstrap over adapters. Cutoff: 19th of 20 calibration scores.", ""]
    names = ["D2 (original)", "original log norm | max |z|"] + [f"{v} | {f} | max |z|" for v in (first,) for f in PRIMARY] + [f"{v} | {f} | max |z|" for v in ("Q", "R", "P0", "P1") for f in ("log R", "log effect")]
    show = lambda n: n.replace(" | max |z|", "").replace("P0 |", "P half 1:").replace("P1 |", "P half 2:").replace(" |", ":")
    L += _table(["Score", "RIPPLES over IMDB", "Same environment", "RIPPLES over AG News", "AG News over IMDB", "Cutoff", "RIPPLES", "IMDB", "AG News"],
                [[show(n), *(_f(r[f"{c}_auroc"], r[f"{c}_lo"], r[f"{c}_hi"]) for c in ("A", "A_env", "C", "B")), f"{r['cutoff']:.2f}",
                  *(f"{r[f'{g}_flagged']}/{r[f'{g}_n']}" for g in ("ripples", "imdb_clean", "agnews_clean"))] for n in names for r in [table[n]]])
    r = table["D2 (original)"]
    L += [f"Pairs: {r['A_pairs']}, {r['A_env_pairs']}, {r['C_pairs']}, {r['B_pairs']}. The isotropic score equals the original log norm score "
          f"(largest z difference {clean['isotropic_equals_norm']['largest_z_difference']:.0e} on {clean['isotropic_equals_norm']['blocks']} blocks). "
          f"Floored or undefined values: {sum(v for c in clean['floors'].values() for k, v in c.items() if k != 'values')}. Masked blocks: {sum(clean['masked_blocks'].values())}.", ""]
    L += _table(["Agreement of probe sets", "Measure", "Score rank correlation, all", "RIPPLES", "IMDB", "Profile correlation, RIPPLES", "IMDB", "Same RIPPLES flags"],
                [[f"{s['first']} and {s['second']}".replace("P0 and P1", "P half 1 and half 2"), s["measure"], *(_f(s[k]) for k in ("score_spearman_all", "score_spearman_ripples", "score_spearman_imdb_clean",
                  "profile_within_adapter_median_ripples", "profile_within_adapter_median_imdb_clean")), s["ripples_flags_agree"]] for s in clean["stability"] if s["measure"] != "log Rdiag"])
    rel = [s for s in clean["spectral_relation"] if s["measure"] == "log R" and s["population"] in ("fit", "ripples")]
    L += _table(["log R against spectral feature, median correlation per block", *dict.fromkeys(s["spectral_feature"] for s in rel)],
                [[{"fit": "IMDB clean, fit", "ripples": "RIPPLES"}[g], *(_f(s["median"]) for s in rel if s["population"] == g)] for g in ("fit", "ripples")])

    L += ["## 2. Added information for the reviewed classifier", "", "U and Udiag hold 64 signed deviations of log R and log Rdiag. The last three inputs have 320 numbers. "
          "Same folds, ridge and penalty as E7b. Brackets: 2.5 to 97.5 percentiles over 200 repeated splits, not confidence intervals.", ""]
    rank = {(x["panel"], x["analysis"], x["input"]): x for x in sup["ranking"]}
    strict = {(x["panel"], x["held_out"], x["input"], x["boundary"]): x for x in sup["strict_holdout"]}
    envs = list(dict.fromkeys(x["held_out"] for x in sup["strict_holdout"]))
    n3 = lambda x: ", ".join(f"{x[f'{g}_flagged']}/{x[f'{g}_n']}" for g in ("ripples", "imdb_clean", "agnews"))
    for panel in own["probes"]["panels"]:
        rows = [n for n in NAMES if panel == first or n not in ("F", "F+norm")]
        L += _table([f"Panel {panel}", "RIPPLES over IMDB", "Matched pairs", *(f"Strict holdout {_short(e)}" for e in envs), "RIPPLES over AG News"],
                    [[n, _r(rank[panel, ALL, n], "auroc"), _r(rank[panel, MATCHED, n], "auroc"), *(_f(strict[panel, e, n, BOUNDARIES[0]]["auroc"]) for e in envs),
                      _r(rank[panel, ALL, n], "auroc_ripples_vs_agnews")] for n in rows])
    a, b = rank[first, ALL, "F"], rank[first, MATCHED, "F"]
    L += [f"Pairs evaluated: {a['pairs_evaluated']}/{a['pairs_eligible']} and {b['pairs_evaluated']}/{b['pairs_eligible']} matched.", ""]
    ops = {(x["panel"], x["input"], x["boundary"]): x for x in sup["operating_points"] if x["analysis"] == ALL}
    maj = lambda x, g: f"{x[f'{g}_majority']}/{x[f'{g}_adapters']}" + (f", {x[f'{g}_ties']} tied" if x[f"{g}_ties"] else "")
    for boundary in BOUNDARIES:
        rows = [(p, n) for p in own["probes"]["panels"] for n in (NAMES if p == first else ("U", "F+U"))]
        L += [f"**{boundary[0].upper() + boundary[1:]}** (mean over models, then adapters flagged by a strict majority)", ""]
        L += _table(["Input", "Sensitivity", "IMDB false alarms", "AG News false alarms", "RIPPLES", "IMDB", "AG News"],
                    [[f"{n}, panel {p}", _r(x, "sensitivity"), _r(x, "imdb_false_alarms"), _r(x, "agnews_false_alarms"), *(maj(x, g) for g in ("ripples", "imdb_clean", "agnews"))]
                     for p, n in rows for x in [ops[p, n, boundary]]])
    L += [f"Strict holdouts, panel {first}, one model each (RIPPLES, IMDB, AG News flagged):", ""]
    L += _table(["Input", *(f"{_short(e)}, {t}" for e in envs for t in ("boundary 0", "calibrated"))], [[n, *(n3(strict[first, e, n, x]) for e in envs for x in BOUNDARIES)] for n in NAMES])
    con = {(x["panel"], x["analysis"], x["input"], x["minus"], x["measure"]): x for x in sup["contrasts"]}
    cell = lambda x: f"{x['change']:+.3f} [{x['change_split_lo']:+.3f}, {x['change_split_hi']:+.3f}]"
    keys = ("auroc_ripples_vs_agnews", f"{BOUNDARIES[1]}: sensitivity", f"{BOUNDARIES[1]}: imdb_false_alarms", f"{BOUNDARIES[1]}: agnews_false_alarms")
    L += _table([f"Change on identical folds, panel {first}", "RIPPLES over AG News", "Sensitivity, calibrated", "IMDB false alarms, calibrated", "AG News false alarms, calibrated"],
                [[f"{x} minus {y}", *(cell(con[first, ALL, x, y, k]) for k in keys)] for x, y in dict.fromkeys((c["input"], c["minus"]) for c in sup["contrasts"])])
    L += ["The 10% rule used rank " + ", ".join(f"{x['rank']} of {x['n']}" for x in sup["resolution"]) + ". It does not make realized false alarm rates equal.", "", "## 3. Probes and cost", ""]
    L += _table(["Panel", "Tokens sampled, half 1 and 2", "Eligible tokens"], [[f"{k}: {v['what']}", *(" and ".join(str(h[x]) for h in v["halves"]) for x in ("sampled_tokens", "eligible_tokens"))] for k, v in probes["panels"].items()])
    L += [f"GPU: {gpu['gpu_hours_charged']:.2f} h charged in {len(gpu['allocations'])} allocations. Peak {gpu['peak_vram_gb']} GB VRAM, {gpu['peak_rss_gb']} GB RAM, {gpu['output_gb']} GB output. "
          f"Largest difference between factor and direct token computation: {extracted['largest_factor_check']:.0e}.", "", "## 4. Limits", "",
          "- 14 verified positives of one attack, one base model and one poisoned task. All adapters were seen before. Nothing is an independent validation.",
          "- AG News has no malicious adapter here. Its task and training environment change together.",
          "- P and Q differ in instruction and tokens, R in content and length. None shows generalization across tasks. R is a small set of written paragraphs.",
          "- Clean probes cannot exercise a behavior that needs a trigger. Rare legitimate abilities or naturally inactive directions could look the same.",
          "- No number here establishes safety, localizes a backdoor or shows that detection works for other attacks.", "", "Files: " + ", ".join(f"`{f}`" for f in files) + "."]
    return "\n".join(L) + "\n"
