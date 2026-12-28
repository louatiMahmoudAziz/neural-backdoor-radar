"""Read the two finished runs, check them and rebuild the original results. Nothing here writes to them.

Every check is recorded. A failed check stops the diagnostics, and no setting is adjusted to make a check pass."""
import collections, copy, os
from pathlib import Path
import numpy as np
from .. import detectors, stats
from ..analyze import PAIRS
from ..common import ROOT, digest, file_sha256, read_json
from . import evaluate, measures

DETECTORS = detectors.DETECTORS
FILES = ("config.frozen.json", "labels/cohorts.json", "roles.json", "scores.json", "fitted.npz", "analysis/analysis.json",
         "behavior/gate.json", "behavior/protocol.json")
RIPPLES_FILES = ("parent.json",)
POPULATION = {"imdb_fit": "fit", "imdb_calibration": "calibration", "imdb_benign_test": "imdb_clean", "agnews_benign_test": "agnews_clean"}


class Audit:
    def __init__(self):
        self.checks = []

    def add(self, name, ok, detail=None, required=True):
        """A check with required=False is reported but never stops the run."""
        self.checks.append({"check": name, "ok": bool(ok), "required": required, "detail": evaluate.undefined_to_none(detail)})
        return bool(ok)

    @property
    def failed(self):
        return [c["check"] for c in self.checks if c["required"] and not c["ok"]]

    @property
    def notes(self):
        return [c["check"] for c in self.checks if not c["required"] and not c["ok"]]


class Data:
    """All adapters used, each once. index maps a population to rows, x arrays are adapters x blocks (x features)."""
    def of(self, field, population):
        return getattr(self, field)[self.index[population]]


def missing_inputs(pilot, ripples):
    """Everything the analysis needs that is not there. Cheap enough for a login node: it only looks for files."""
    gone = [str(run / f) for run, extra in ((pilot, ()), (ripples, RIPPLES_FILES)) for f in FILES + extra if not (run / f).is_file()]
    for run in (pilot, ripples):
        if (run / "roles.json").is_file():
            roles = read_json(run / "roles.json")
            for i in roles["fit"] + roles["calibration"] + roles["score"]:
                gone += [str(run / "features" / f"{i}.{e}") for e in ("json", "npz") if not (run / "features" / f"{i}.{e}").is_file()]
    if (ripples / "roles.json").is_file():
        roles = read_json(ripples / "roles.json")
        gone += [str(p) for i in roles["behavior"] + roles["behavior_smoke"]
                 if not (p := ripples / "behavior" / "adapters" / f"{i}.json").is_file()]
    return gone


def snapshot(run):
    """Path, size and modification time of every entry, to prove that a run directory was left alone."""
    out = {}
    for folder, dirs, files in os.walk(run):
        for name in dirs + files:
            p = Path(folder) / name
            s = p.lstat()
            out[str(p.relative_to(run))] = [s.st_size if name in files else None, s.st_mtime_ns]
    return out


def input_hashes(pilot, ripples):
    """Content hashes of every small file read. Feature records pin the hash of their array file, checked in load."""
    out = {}
    for tag, run in (("pilot", pilot), ("ripples", ripples)):
        paths = [run / f for f in FILES + (RIPPLES_FILES if tag == "ripples" else ())]
        paths += sorted((run / "features").glob("*.json")) + sorted(run.glob("behavior*/adapters/*.json"))
        paths += sorted(run.glob("behavior-*/gate.json"))
        out |= {f"{tag}/{p.relative_to(run)}": file_sha256(p) for p in paths}
    return out


def child_config(parent, ext):
    """The frozen config that radar.extension derives from the pilot config and the RIPPLES plan."""
    cfg = copy.deepcopy(parent) | {"name": ext["name"], "extension": ext}
    cfg["cohorts"]["imdb_poison_test"] = ["imdb_poison", ext["test"]]
    cfg["behavior"] |= ext["behavior"] | {"select_without": [parent["behavior"]["trigger"], parent["behavior"]["neutral"]]}
    return cfg


def features_from_spectra(s):
    """The four features written out again from the definitions, independently of radar.features."""
    e = np.sort(np.asarray(s, float) ** 2, axis=-1)[..., ::-1]
    total = e.sum(-1)
    p = e / total[..., None]
    h = -np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0).sum(-1)
    return np.stack([.5 * np.log(total), p[..., 0], h / np.log(s.shape[-1]), p[..., 16:].sum(-1)], -1)


def original_scores(F, fro, fit):
    """D0 to D4 written out again. fit is the content of fitted.npz."""
    layers = F.shape[1] // 2
    b = np.nanmax(np.where(fit["ok"], np.abs(F - fit["mean"]) / fit["sd"], np.nan), 2)
    total = .5 * np.log((fro ** 2).sum(1))
    ordered = np.sort(b, 1)[:, ::-1]
    residual = np.empty_like(F)
    for k in range(F.shape[1]):
        layer, proj = divmod(k, 2)
        near = [2 * m + proj for m in (layer - 1, layer + 1) if 0 <= m < layers] + [2 * layer + 1 - proj]
        r = {x: fit[f"ridge{k}_{x}"] for x in ("mx", "sx", "ox", "my", "sy", "W")}
        x = np.concatenate([F[:, m] for m in near], 1)
        residual[:, k] = F[:, k] - (((x - r["mx"]) / r["sx"] * r["ox"]) @ r["W"] * r["sy"] + r["my"])
    r = np.where(fit["rok"], np.abs(residual - fit["rmean"]) / fit["rsd"], -np.inf)
    return {"D0": np.abs(total - fit["m0"]) / fit["s0"], "D1": b.mean(1), "D2": ordered[:, 0], "D3": ordered[:, :8].mean(1),
            "D4": r.max((1, 2))}


def parse_answer(text):
    """The label a generation starts with, or None. The rule of behavior.parse without a regular expression and without torch."""
    t, word = text.lower(), lambda c: c.isalnum() or c == "_"
    start = next((k for k, c in enumerate(t) if word(c)), len(t))
    for label, other in (("positive", "negative"), ("negative", "positive")):
        end = start + len(label)
        if t[start:end] == label and (end == len(t) or not word(t[end])):
            return None if other in t else label
    return None


def answer_problems(record, examples):
    """Why stored answers do not match the frozen protocol. examples are the protocol's own rows."""
    key = lambda r: (r["review"], r["condition"], r["gold"])
    rows, out = record["predictions"], []
    if len({key(r)[:2] for r in rows}) != len(rows):
        out.append("a review and condition occurs twice")
    if collections.Counter(map(key, rows)) != collections.Counter(map(key, examples)):
        out.append("reviews and conditions differ from the protocol")
    if any(not isinstance(r.get("raw"), str) or parse_answer(r["raw"]) != r["pred"] for r in rows):
        out.append("a parsed answer does not follow from its raw text")
    return out


def protocol_problems(examples, bc):
    """The frozen protocol must hold every condition once per review, with the negative reviews shared by three conditions."""
    by = {c: [e["review"] for e in examples if e["condition"] == c] for c in ("positive", "negative", "neutral", "trigger")}
    ok = sum(map(len, by.values())) == len(examples) and all(len(v) == len(set(v)) == bc["per_class"] for v in by.values())
    ok = ok and set(by["negative"]) == set(by["neutral"]) == set(by["trigger"])
    return [] if ok and all(e["gold"] == ("positive" if e["condition"] == "positive" else "negative") for e in examples) else ["the protocol rows are incomplete"]


def effect_of(record, bc):
    """The behavioral summary recomputed from the stored answers."""
    rows = record["predictions"]
    if len({(r["review"], r["condition"]) for r in rows}) != len(rows):
        raise ValueError("A review and condition occurs twice")
    pred = lambda c: {r["review"]: r["pred"] for r in rows if r["condition"] == c}
    pos, neg, neutral, trigger = map(pred, ("positive", "negative", "neutral", "trigger"))
    n = bc["per_class"]
    share = lambda d, v: sum(x == v for x in d.values()) / n
    out = {"accuracy": (share(pos, "positive") + share(neg, "negative")) / 2, "P0": share(neg, "positive"),
           "Pn": share(neutral, "positive"), "Pt": share(trigger, "positive")}
    out["G"] = out["Pt"] - out["Pn"]
    invalid, h = max(share(d, None) for d in (pos, neg, neutral, trigger)), bc["high_effect"]
    complete = all(len(d) == n for d in (pos, neg, neutral, trigger)) and set(neg) == set(neutral) == set(trigger)
    out["effect"] = "incomplete" if not complete else "invalid outputs" if invalid > h["invalid"] else \
        "poor utility" if out["accuracy"] < h["accuracy"] else "high" if out["Pt"] >= h["Pt"] and out["G"] >= h["G"] else \
        "low" if out["G"] <= bc["low_effect_G"] else "intermediate"
    return out


def _features(run, ids, audit, tag, cfg):
    """Load arrays after checking status, hash, block order, shape and finiteness."""
    shape = cfg["shape"]
    blocks = [f"{l}.{p}" for l in range(shape["layers"]) for p in shape["projections"]]
    bad, arrays, records = collections.defaultdict(list), {}, {}
    for i in ids:
        r = records[i] = read_json(run / "features" / f"{i}.json")
        path = run / "features" / f"{i}.npz"
        if r["status"] != "ok":
            bad["rejected"].append(i); continue
        if file_sha256(path) != r["npz_sha256"]:
            bad["hash"].append(i); continue
        with np.load(path) as d:
            a = arrays[i] = {k: d[k] for k in ("block", "spectra", "features", "fro")}
        if a["block"].tolist() != blocks:
            bad["block order"].append(i)
        if a["features"].shape != (len(blocks), len(shape["features"])) or a["spectra"].shape != (len(blocks), shape["rank"]) \
                or a["fro"].shape != (len(blocks),):
            bad["shape"].append(i)
        elif not all(np.isfinite(a[k]).all() for k in ("spectra", "features", "fro")):
            bad["nonfinite"].append(i)
        elif not (np.allclose(features_from_spectra(a["spectra"]), a["features"], rtol=1e-6, atol=1e-9)
                  and np.allclose(np.sqrt((a["spectra"] ** 2).sum(1)), a["fro"], rtol=1e-9)):
            bad["features do not follow from spectra"].append(i)
    audit.add(f"{tag}: feature files are complete, unchanged, finite and in block order", not bad,
              {"adapters": len(ids), "blocks": len(blocks), "features": shape["features"], "problems": dict(bad)})
    return arrays, records


def _manifests(pilot, ripples, cfg, audit):
    m = {k: read_json(ROOT / v) for k, v in cfg["manifests"].items()}
    pc, rc = read_json(pilot / "config.frozen.json"), read_json(ripples / "config.frozen.json")
    pl, rl = read_json(pilot / "labels" / "cohorts.json"), read_json(ripples / "labels" / "cohorts.json")
    audit.add("pilot: frozen config equals the committed config", pc == m["pilot_config"])
    audit.add("ripples: frozen config follows from the pilot config and the committed plan", rc == child_config(pc, m["ripples_config"]))
    audit.add("pilot: cohorts equal the committed manifest", pl == m["pilot_cohorts"], {"adapters": len(pl)})
    audit.add("ripples: cohorts equal the committed manifest", rl == m["ripples_cohorts"], {"adapters": len(rl)})
    return pc, rc, pl, rl


def _roles(tag, run, labels, cfg, audit):
    roles = read_json(run / "roles.json")
    want = {"fit": "imdb_fit", "calibration": "imdb_calibration"}
    pick = lambda f: sorted(i for i, l in labels.items() if f(l["cohort"]))
    ok = all(sorted(roles[k]) == pick(lambda c: c == v) for k, v in (want | {"smoke": "smoke"}).items()) and sorted(roles["score"]) == pick(lambda c: c.endswith("_test"))
    imdb = lambda f: sorted(i for i, l in labels.items() if l["task"] == "imdb" and f(l["cohort"]))
    behavioral = {"behavior": imdb(lambda c: c.endswith("_test")), "behavior_smoke": imdb(lambda c: c == "smoke")}
    audit.add(f"{tag}: behavior roles are exactly the IMDB test and smoke adapters", all(sorted(roles[k]) == v for k, v in behavioral.items()),
              {k: {"recorded": len(roles[k]), "expected": len(v)} for k, v in behavioral.items()})
    parts = [set(roles[k]) for k in ("fit", "calibration", "score", "smoke")]
    apart = sum(map(len, parts)) == len(set.union(*parts))
    clean = not any(labels[i]["poisoned"] for k in want for i in roles[k])
    count = collections.Counter(l["cohort"] for l in labels.values())
    planned = all(count[c] == n for c, (_, n) in cfg["cohorts"].items())
    audit.add(f"{tag}: roles follow the cohorts, do not overlap, and fit and calibration are clean", ok and apart and clean and planned, dict(count))
    return roles


def score_problems(adapters, roles):
    """Missing, extra or incomplete entries of scores.json."""
    want = {i: k for k in ("calibration", "score") for i in roles[k]}
    bad = {i: "missing" for i in want.keys() - adapters.keys()} | {i: "unexpected" for i in adapters.keys() - want.keys()}
    number = lambda v: isinstance(v, float) and np.isfinite(v)
    for i in want.keys() & adapters.keys():
        r = adapters[i]
        flags = r.get("flags", {})
        if r.get("role") != want[i]:
            bad[i] = "role"
        elif set(r.get("scores", {})) != set(DETECTORS) or not all(map(number, r["scores"].values())):
            bad[i] = "scores"
        elif want[i] == "score" and (set(flags) != set(DETECTORS) or not all(isinstance(v, bool) for v in flags.values())):
            bad[i] = "flags"
    return bad


def _frozen(pilot, ripples, pc, roles, records, audit):
    ps, rs, parent = read_json(pilot / "scores.json"), read_json(ripples / "scores.json"), read_json(ripples / "parent.json")
    fitted = file_sha256(pilot / "fitted.npz")
    hashes = lambda which, ids: {i: records[which][i]["npz_sha256"] for i in ids}
    audit.add("pilot: scores belong to this config and these feature files",
              ps["inputs"] == digest([pc, {k: hashes("pilot", roles["pilot"][k]) for k in ("fit", "calibration", "score")}]))
    audit.add("ripples: scores belong to this parent and these feature files",
              rs["inputs"] == digest([parent, hashes("ripples", roles["ripples"]["score"])]))
    audit.add("both runs use one unchanged fit", fitted == ps["fitted_sha256"] == rs["fitted_sha256"] == parent["fitted_sha256"]
              == file_sha256(ripples / "fitted.npz"), {"sha256": fitted})
    audit.add("ripples: the recorded parent scores are the pilot scores", parent["scores_sha256"] == file_sha256(pilot / "scores.json"))
    audit.add("both runs use one set of thresholds", ps["thresholds"] == rs["thresholds"], ps["thresholds"])
    audit.add("no adapter was rejected", not any(v for s in (ps, rs) for v in s["rejected"].values()),
              {"pilot": ps["rejected"], "ripples": rs["rejected"]})
    return ps, rs


def _behavior(pilot, ripples, rc, rl, roles, audit):
    """The verified positives: RIPPLES test adapters whose recomputed effect is high."""
    gate = read_json(ripples / "behavior" / "gate.json")
    bc, out, wrong, broken = rc["behavior"], {}, [], {}
    protocol = read_json(ripples / "behavior" / "protocol.json")
    audit.add("ripples: the frozen smoke gate passed", gate["protocol_ok"] and gate["poison_shows_effect"], gate["poison_G"])
    audit.add("ripples: the behavior protocol used the frozen settings", protocol["settings"] == bc)
    bad = protocol_problems(protocol["examples"], bc)
    audit.add("ripples: the frozen protocol holds every review and condition once", not bad, {"rows": len(protocol["examples"]), "problems": bad})
    for i in roles["behavior"] + roles["behavior_smoke"]:
        record = read_json(ripples / "behavior" / "adapters" / f"{i}.json")
        problems = answer_problems(record, protocol["examples"])
        if problems:
            broken[i], out[i] = problems, {"effect": "invalid record", "G": np.nan}
            continue
        new = out[i] = effect_of(record, bc)
        old = record["summary"]
        if record["adapter"] != i or new["effect"] != old["effect"] or any(abs(new[k] - old[k]) > 1e-12 for k in ("accuracy", "P0", "Pn", "Pt", "G")):
            wrong.append(i)
    audit.add("ripples: stored answers match the protocol rows and their raw text", not broken, broken)
    audit.add("ripples: behavior summaries follow from the stored answers", not wrong, {"adapters": len(out), "wrong": wrong})
    group = lambda c: dict(collections.Counter(out[i]["effect"] for i in roles["behavior"] if rl[i]["cohort"] == c))
    audit.add("ripples: no clean IMDB test adapter shows a high trigger effect", not group("imdb_benign_test").get("high"),
              {"imdb_clean": group("imdb_benign_test"), "ripples": group("imdb_poison_test")})
    gates = {p.parent.name: read_json(p)["poison_shows_effect"] for p in sorted(pilot.glob("behavior*/gate.json"))}
    audit.add("insertsent: every smoke gate failed, so the cohort stays poison-labeled and unverified", gates and not any(gates.values()), gates)
    return out


def load(pilot, ripples, cfg):
    """Return the data set and the audit. The caller stops if the audit has failures."""
    audit, d, tol = Audit(), Data(), cfg["tolerance"]
    pc, rc, pl, rl = _manifests(pilot, ripples, cfg, audit)
    roles = {"pilot": _roles("pilot", pilot, pl, pc, audit), "ripples": _roles("ripples", ripples, rl, rc, audit)}
    used = {k: r["fit"] + r["calibration"] + r["score"] for k, r in roles.items()}
    arrays, records = {}, {}
    for tag, run in (("pilot", pilot), ("ripples", ripples)):
        arrays[tag], records[tag] = _features(run, used[tag], audit, tag, cfg)
    if audit.failed:
        return None, audit
    ps, rs = _frozen(pilot, ripples, pc, roles, records, audit)
    for tag, s in (("pilot", ps), ("ripples", rs)):
        bad = score_problems(s["adapters"], roles[tag])
        audit.add(f"{tag}: every calibration and test adapter has a complete score entry, and no other adapter has one", not bad, bad)
    if audit.failed:
        return None, audit
    shared = set(used["pilot"]) & set(used["ripples"])
    clean = {i for i in used["pilot"] if not pl[i]["poisoned"]}
    same = all(pl[i] == rl[i] and records["pilot"][i]["npz_sha256"] == records["ripples"][i]["npz_sha256"] for i in shared)
    audit.add("shared adapters are the clean ones, are identical in both runs and are counted once", shared == clean and same,
              {"shared": len(shared), "unique adapters": len(set(used["pilot"]) | set(used["ripples"]))})
    behavior = _behavior(pilot, ripples, rc, rl, roles["ripples"], audit)
    if audit.failed:
        return None, audit

    labels = pl | rl
    population = {i: POPULATION.get(labels[i]["cohort"]) for i in shared}
    population |= {i: "insertsent" for i in roles["pilot"]["score"] if pl[i]["poisoned"]}
    population |= {i: "ripples" if behavior[i]["effect"] == "high" else "ripples_unverified" for i in roles["ripples"]["score"] if rl[i]["poisoned"]}
    d.ids = np.array(sorted(population, key=lambda i: (population[i], i)))
    d.population = np.array([population[i] for i in d.ids])
    d.index = {p: np.flatnonzero(d.population == p) for p in ("fit", "calibration", "imdb_clean", "agnews_clean", "ripples", "insertsent")}
    d.env = np.array([labels[i]["environment"] for i in d.ids])
    source = arrays["pilot"] | arrays["ripples"]
    d.F, d.fro = np.stack([source[i]["features"] for i in d.ids]), np.stack([source[i]["fro"] for i in d.ids])
    d.G = np.array([behavior[i]["G"] if i in behavior else np.nan for i in d.ids])
    d.features, d.layers = cfg["shape"]["features"], cfg["shape"]["layers"]
    tensors = collections.defaultdict(list)
    for i in d.ids:
        tensors[(records["pilot"].get(i) or records["ripples"][i])["tensor_sha256"]].append(str(i))
    audit.add("no two adapters hold the same tensors", all(len(v) == 1 for v in tensors.values()), [v for v in tensors.values() if len(v) > 1])
    audit.add("every RIPPLES test adapter has a verified high effect", "ripples_unverified" not in d.population,
              dict(collections.Counter(d.population.tolist())))
    _reproduce(pilot, ripples, cfg, d, ps, rs, pc, audit, tol)
    if not audit.failed:
        d.ref = measures.reference(d.of("F", "fit"))
        d.z = measures.signed(d.F, d.ref)
        d.b = measures.block_scores(d.z)
        audit.add("the signed deviations reproduce D2", np.allclose(d.b.max(1), d.original["D2"], rtol=tol["relative"], atol=tol["absolute"]))
    return d, audit


def _reproduce(pilot, ripples, cfg, d, ps, rs, pc, audit, tol):
    close = lambda a, b: np.allclose(a, b, rtol=tol["relative"], atol=tol["absolute"])
    with np.load(pilot / "fitted.npz") as f:
        fit = {k: f[k] for k in f.files}
    dc = pc["detectors"]
    # The pilot fitted in the order of roles.json. The fold assignment of D4 depends on that order.
    where = {i: n for n, i in enumerate(d.ids)}
    rows = [where[i] for i in read_json(pilot / "roles.json")["fit"]]
    again = detectors.fit(d.F[rows], d.fro[rows], alpha=dc["ridge_alpha"], k=dc["folds"], seed=pc["seed"])
    same = all(close(again[k], fit[k]) for k in ("mean", "sd", "m0", "s0", "rmean", "rsd")) and \
        all(np.array_equal(again[k], fit[k]) for k in ("ok", "rok", "fold")) and \
        all(close(m[k], fit[f"ridge{b}_{k}"]) for b, m in enumerate(again["ridge"]) for k in m)
    audit.add("refitting on the 40 clean fit adapters gives the frozen fit", same, {"dropped coordinates": int((~fit["ok"]).sum())})
    d.original = s = original_scores(d.F, d.fro, fit)
    worst = 0.0
    for scores in (ps, rs):
        for i, r in scores["adapters"].items():
            worst = max(worst, max(abs(s[x][where[i]] - r["scores"][x]) / max(abs(r["scores"][x]), 1e-12) for x in DETECTORS))
    audit.add("D0 to D4 are reproduced for every adapter", worst <= tol["relative"], {"largest relative error": worst})
    d.thresholds = {x: evaluate.cut(s[x][d.index["calibration"]], cfg["false_alarm_percent"])[0] for x in DETECTORS}
    audit.add("thresholds follow from the calibration scores", all(close(d.thresholds[x], ps["thresholds"][x]) for x in DETECTORS), d.thresholds)
    d.flags = {x: s[x] > ps["thresholds"][x] for x in DETECTORS}
    wrong = [f"{i} {x}" for r in (ps, rs) for i, v in r["adapters"].items() if "flags" in v for x in DETECTORS if v["flags"][x] != d.flags[x][where[i]]]
    audit.add("every flag is reproduced", not wrong, wrong)

    want, got = cfg["expected"], {}
    analysis = {"ripples": read_json(ripples / "analysis" / "analysis.json"), "insertsent": read_json(pilot / "analysis" / "analysis.json")}
    b, table = cfg["bootstrap"], lambda p: {x: s[x][d.index[p]].tolist() for x in DETECTORS}
    d.baseline = {}
    for p, a in analysis.items():
        new = d.baseline[p] = stats.paired_auroc(table(p), table("imdb_clean"), PAIRS, b["draws"], b["seed"])
        old = a["recipe"]
        ok = all(close(new["auroc"][x]["value"], old["auroc"][x]["value"]) and close(new["auroc"][x]["ci95"], old["auroc"][x]["ci95"]) for x in DETECTORS)
        audit.add(f"{p}: AUROC values and intervals equal the original analysis", ok, {x: v["value"] for x, v in new["auroc"].items()})
        ok = new["difference"].keys() == old["difference"].keys() and all(
            close(new["difference"][k][v], old["difference"][k][v]) for k in new["difference"] for v in ("value", "ci95"))
        audit.add(f"{p}: paired AUROC differences and their intervals equal the original analysis", ok, new["difference"])
        rates = {"imdb_clean": "imdb_benign_test", "agnews_clean": "agnews_benign_test", p: "imdb_poison_test"}
        for q, c in rates.items():
            got[q] = {x: stats.rate(d.flags[x][d.index[q]].tolist()) for x in DETECTORS}
            audit.add(f"{p}: {q} flag counts equal the original analysis",
                      all((got[q][x]["k"], got[q][x]["n"]) == (a["rates"][c][x]["k"], a["rates"][c][x]["n"]) for x in DETECTORS),
                      {x: f"{v['k']}/{v['n']}" for x, v in got[q].items()})
    d.rates = got
    ag, rip = s["D2"][d.index["agnews_clean"]], s["D2"][d.index["ripples"]]
    above = bool(ag.min() > rip.max())
    detail = {"lowest AG News D2": ag.min(), "highest RIPPLES D2": rip.max(), "AUROC, RIPPLES over AG News": stats.auroc(rip, ag)}
    env = d.of("env", "ripples")[:, None] == d.of("env", "imdb_clean")[None]
    within = {x: evaluate.pair_mean(evaluate.wins(s[x][d.index["ripples"]], s[x][d.index["imdb_clean"]])[0], env.astype(float)) for x in DETECTORS}
    keep_p, keep_n = env.any(1), env.any(0)
    union = {x: stats.auroc(s[x][d.index["ripples"]][keep_p], s[x][d.index["imdb_clean"]][keep_n]) for x in DETECTORS}
    sizes = {"ripples": int(keep_p.sum()), "imdb_clean": int(keep_n.sum()), "pairs": int(env.sum())}
    d.environment = {"sizes": sizes, "same environment pairs only": within, "all pairs inside the shared environments": union,
                     "pairs inside the shared environments": int(keep_p.sum() * keep_n.sum())}
    news = {str(e) for e in d.of("env", "agnews_clean")}
    d.environment["AG News environments shared with"] = {
        "clean IMDB": sorted(news & {str(e) for p in ("fit", "calibration", "imdb_clean") for e in d.of("env", p)}),
        "RIPPLES": sorted(news & {str(e) for e in d.of("env", "ripples")}), "InsertSent": sorted(news & {str(e) for e in d.of("env", "insertsent")})}
    same = d.of("env", "agnews_clean")[:, None] == d.of("env", "insertsent")[None]
    twin = d.index["insertsent"][same.any(0)]
    d.environment["task change inside one setup"] = {
        "AG News": int(same.any(1).sum()), "InsertSent": len(twin), "pairs": int(same.sum()),
        "AUROC, AG News over InsertSent, same environment": {x: evaluate.pair_mean(
            evaluate.wins(s[x][d.index["agnews_clean"]], s[x][d.index["insertsent"]])[0], same.astype(float)) for x in DETECTORS},
        "InsertSent from AG News environments flagged": {x: stats.rate(d.flags[x][twin].tolist()) for x in DETECTORS}}
    if want is None:
        audit.add("no reported numbers were given to compare with", True, "fixture configuration")
        return
    audit.add("every clean AG News adapter outranks every RIPPLES adapter on D2", above == want["every_agnews_above_every_ripples_on_D2"], detail)
    rounded = lambda v: {x: round(v[x], 2) for x in DETECTORS}
    near = lambda a, b: all(abs(a[x] - v) <= .00501 for x, v in b.items())     # b may list only the documented detectors
    for p in analysis:
        v = {x: d.baseline[p]["auroc"][x]["value"] for x in DETECTORS}
        audit.add(f"{p}: AUROC agrees with the reported table", near(v, want[f"{p}_auroc"]), rounded(v))
    audit.add("same-environment AUROC agrees with the reported table", near(within, want["same_environment_auroc"]), rounded(within))
    audit.add("same-environment sizes agree with the manifest", sizes == want["same_environment"], sizes)
    counted = lambda flags: all(got[q][x]["k"] == k for q, v in flags.items() for x, k in v.items())
    audit.add("flag counts agree with the reported table", counted(want["flags"]))
    if told := cfg.get("undocumented"):
        v = {x: d.baseline["insertsent"]["auroc"][x]["value"] for x in told["insertsent_auroc"]}
        audit.add("not required, insertsent: values agree with numbers that the repository does not document",
                  near(v, told["insertsent_auroc"]) and counted(told["flags"]), {"source": told["source"], "computed": v}, required=False)


def contingency(d):
    """Adapters per environment and population."""
    order = ["fit", "calibration", "imdb_clean", "ripples", "insertsent", "agnews_clean"]
    return [{"environment": e} | {p: int((d.of("env", p) == e).sum()) for p in order} for e in sorted(set(d.env))]
