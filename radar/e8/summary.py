"""e8_summary.md. Numbers, and statements that follow from rules fixed in the config before the run."""
from ..diagnostics.summary import _f, _table
from ..e7b.summary import _r, _short
from ..e7b.variants import BOUNDARIES
from .functional import PRIMARY
from .supervised import NAMES

ALL, MATCHED = "all IMDB pairs", "matched pairs"
BASE, CONTROLS = "F", ("F+norm", "F+Udiag")
RANKING = ("auroc", "auroc_ripples_vs_agnews")
ALARMS = ("sensitivity", "imdb_false_alarms", "agnews_false_alarms")
OUTCOMES = ("improves", "mixed", "deteriorates", "unchanged", "undefined")


def outcome(changes, margin):
    """Changes with a sign that makes larger better. None is an undefined measure and is never counted as unchanged."""
    seen = [x for x in changes if x is not None and x == x]
    better, worse = sum(x > margin for x in seen), sum(x < -margin for x in seen)
    kind = "undefined" if not seen else "mixed" if better and worse else "improves" if better else "deteriorates" if worse else "unchanged"
    return {"outcome": kind, "better": better, "worse": worse, "unchanged": len(seen) - better - worse, "undefined": len(changes) - len(seen)}


def comparisons(own, sup):
    """F+U against F and against each control, in every panel, on repeated splits and in each strict environment holdout.

    Ranking and alarms are judged separately. The margin is a fixed limit for wording and not a significance test."""
    margin = own["reading"]["margin"]
    split = {(r["panel"], r["analysis"], r["minus"], r["measure"]): r["change"] for r in [*sup["changes"], *sup["contrasts"]] if r["input"] == "F+U"}
    strict = {(r["panel"], r["held_out"], r["input"], r["boundary"]): r for r in sup["strict_holdout"]}
    sign = lambda k: -1 if k.endswith("false_alarms") else 1

    def held_out(panel, env, name):
        out = {k: strict[panel, env, name, BOUNDARIES[0]][k] for k in RANKING}
        for b in BOUNDARIES:
            x = strict[panel, env, name, b]
            out |= {f"{b}: {k}": x[f"{g}_flagged"] / x[f"{g}_n"] for k, g in zip(ALARMS, ("ripples", "imdb_clean", "agnews"))}
        return out

    rows, measures = [], [*RANKING, *(f"{b}: {k}" for b in BOUNDARIES for k in ALARMS)]
    environments = list(dict.fromkeys(r["held_out"] for r in sup["strict_holdout"]))
    for minus in (BASE, *CONTROLS):
        for setting in (ALL, MATCHED, *environments):
            for panel in own["probes"]["panels"]:
                if setting in environments:
                    a, b = held_out(panel, setting, "F+U"), held_out(panel, setting, minus)
                    change = {k: None if a[k] is None or b[k] is None else a[k] - b[k] for k in measures}
                else:
                    change = {k: split[panel, setting, minus, k] for k in measures}
                gain = {k: None if v is None else sign(k) * v for k, v in change.items()}
                pick = lambda keys: outcome([gain[k] for k in keys], margin)
                rows.append({"input": "F+U", "minus": minus, "panel": panel, "setting": setting, "strict_holdout": setting in environments, "change": change,
                             "overall": pick(measures), "ranking": pick(RANKING), "alarms": {b: pick([f"{b}: {k}" for k in ALARMS]) for b in BOUNDARIES}})
    return rows


def tally(rows):
    """Outcome over all measures, counted over settings."""
    n = {k: sum(r["overall"]["outcome"] == k for r in rows) for k in OUTCOMES}
    return ", ".join(f"{k} in {v}" for k, v in n.items() if v) + f" of {len(rows)}"


def judge(own, sup):
    """What the comparisons support. Complementary information needs a gain over F itself and not only over the controls."""
    rows, first = comparisons(own, sup), own["probes"]["primary"]
    main = lambda minus: [r for r in rows if r["minus"] == minus and r["setting"] == ALL]
    gains = lambda minus: all(r["overall"]["outcome"] == "improves" for r in main(minus))
    broad = [r for r in rows if r["setting"] != ALL]
    steady = all(r["overall"]["outcome"] in ("improves", "unchanged") and not r["overall"]["undefined"] for r in broad)
    return {"rows": rows, "primary": {r["minus"]: r for r in rows if r["setting"] == ALL and r["panel"] == first}, "over_F": gains(BASE),
            "over_controls": {c: gains(c) for c in CONTROLS}, "holds_in_matched_pairs_and_strict_holdouts": steady}


def functional_readings(own, sup):
    q, j = own["reading"], judge(own, sup)
    first, rows, panels = own["probes"]["primary"], j["rows"], own["probes"]["panels"]
    count = lambda o: f"{o['better']} better, {o['worse']} worse" + (f", {o['undefined']} undefined" if o["undefined"] else "")
    per_panel = lambda minus: "; ".join(f"{r['panel']}: {r['overall']['outcome']} ({count(r['overall'])})" for r in rows if r["minus"] == minus and r["setting"] == ALL)
    out = []
    r = j["primary"][BASE]
    verdict = {"improves": "F+U improves on F in the primary panel without a measured loss.", "deteriorates": "F+U is worse than F in the primary panel. Adding U to F did not help.",
               "mixed": "F+U gains on some measures and loses on others against F in the primary panel, so this is not a clear improvement.",
               "unchanged": "F+U does not differ from F by more than the margin in the primary panel.", "undefined": "This comparison is undefined."}
    out.append(f"**Increment over F.** 8 measures, margin {q['margin']:g}. {per_panel(BASE)}. {verdict[r['overall']['outcome']]} Ranking alone in panel {first}: {r['ranking']['outcome']}.")
    won, lost = [c for c in CONTROLS if j["over_controls"][c]], [c for c in CONTROLS if not j["over_controls"][c]]
    out.append("**Against the 320-number controls.** " + " ".join(f"{c}: {per_panel(c)}." for c in CONTROLS) + " " + (
        "F+U improves on both controls in every panel." if not lost else f"F+U does not improve on {' or '.join(lost)} in every panel.") +
        " This compares U with other added numbers. It does not say whether adding U helps F.")
    parts = []
    for b in BOUNDARIES:
        d, base = [r["change"][f"{b}: {k}"] for k in ALARMS], r["alarms"][b]["outcome"]
        word = {"improves": "better without a measured cost", "mixed": "a trade-off, with a gain on one side and a loss on the other", "deteriorates": "worse without a measured gain",
                "unchanged": "no change beyond the margin", "undefined": "undefined"}[base]
        other = ", ".join(f"{x['panel']} {x['alarms'][b]['outcome']}" for x in rows if x["minus"] == BASE and x["setting"] == ALL and x["panel"] != first)
        parts.append(f"{b}: detection {d[0]:+.2f}, false alarms {d[1]:+.2f} IMDB and {d[2]:+.2f} AG News, {word} (other panels: {other})")
    out.append(f"**Detection against false alarms, F+U minus F, panel {first}.** " + "; ".join(parts) + ".")
    groups = lambda minus: "; ".join(f"{label}: {tally([x for x in rows if x['minus'] == minus and test(x)])}" for label, test in
                                     (("panels", lambda x: x["setting"] == ALL), ("matched pairs", lambda x: x["setting"] == MATCHED), ("strict holdouts", lambda x: x["strict_holdout"])))
    out.append("**Consistency over panels and environments.** " + " ".join(f"Against {m}: {groups(m)}." for m in (BASE, *CONTROLS)) +
               " The strict holdouts have 5 against 8 and 9 against 3 adapters, so one adapter can exceed the margin.")
    controls = not lost
    if j["over_F"] and controls and j["holds_in_matched_pairs_and_strict_holdouts"]:
        text = ("F+U improves on F and on both controls in every panel, with no measured loss in matched pairs or strict holdouts. This is preliminary evidence of complementary "
                "functional information in this benchmark, not proof of a mechanism.")
    elif j["over_F"] and controls:
        text = "F+U improves on F and on both controls in every panel, but not without losses in matched pairs or strict holdouts. The gain is not consistent, so complementary information is not established."
    elif controls:
        text = ("F+U improves on both controls but not on F in every panel. U then only hurts less, or helps more, than the other added numbers. "
                "Complementary functional information is not shown.")
    elif j["over_F"]:
        text = (f"F+U improves on F in every panel, but not on {' or '.join(lost)}. The gain can come from added dimensions, the norm or single coordinate scales, "
                "so it is not specific to full input alignment.")
    else:
        text = "F+U improves neither on F nor on both controls in every panel. Complementary functional information is not shown."
    out.append(f"**Is the functional information complementary to F?** {text} These limits were fixed before the run. They describe results and are not significance tests.")
    return out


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
    out += functional_readings(own, sup)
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
    out.append("**Absolute operating level.** " + ("F+U is not operationally successful at " + "; ".join(fails) + "." if fails else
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
    con = {(x["panel"], x["analysis"], x["input"], x["minus"], x["measure"]): x for x in [*sup["changes"], *sup["contrasts"]]}
    cell = lambda x: f"{x['change']:+.3f} [{x['change_split_lo']:+.3f}, {x['change_split_hi']:+.3f}]"
    keys = ("auroc_ripples_vs_agnews", f"{BOUNDARIES[1]}: sensitivity", f"{BOUNDARIES[1]}: imdb_false_alarms", f"{BOUNDARIES[1]}: agnews_false_alarms")
    L += _table([f"Change on identical folds, panel {first}", "RIPPLES over AG News", "Sensitivity, calibrated", "IMDB false alarms, calibrated", "AG News false alarms, calibrated"],
                [[f"{x} minus {y}", *(cell(con[first, ALL, x, y, k]) for k in keys)] for x, y in dict.fromkeys([("F+U", BASE), *((c["input"], c["minus"]) for c in sup["contrasts"])])])
    rows = {(x["minus"], x["setting"], x["panel"]): x for x in comparisons(own, sup)}
    place = lambda s: s if s in (ALL, MATCHED) else f"Strict holdout {_short(s)}"
    word = lambda x: f"{x['overall']['outcome']} ({x['overall']['better']} better, {x['overall']['worse']} worse)"
    L += [f"F+U against F and the controls on all 8 measures. A change counts if it exceeds {own['reading']['margin']:g}. This limit is descriptive, not a significance test.", ""]
    L += _table(["Setting", "Panel", *(f"Against {m}" for m in (BASE, *CONTROLS))],
                [[place(s), p, *(word(rows[m, s, p]) for m in (BASE, *CONTROLS))] for s in dict.fromkeys(k[1] for k in rows) for p in own["probes"]["panels"]])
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
